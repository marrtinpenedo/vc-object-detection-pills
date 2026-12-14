"""Check repository-local links, syntax and committed SHA-256 inventories."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import unicodedata
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^[ \t]*```([^\n]*)\n(.*?)^[ \t]*```[ \t]*$", re.M | re.S)
LINK = re.compile(r"\]\((?:<([^>]+)>|([^\s)]+))(?:\s+\"[^\"]*\")?\)|\bsrc=\"([^\"]+)\"")
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.M)


def tracked():
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, text=True)
    return [ROOT / key for key in names.split("\0") if key and (ROOT / key).is_file()]


def github_anchors(body):
    anchors, seen = set(), {}
    for value in HEADING.findall(body):
        value = value.strip().lower().replace(" ", "-")
        slug = "".join(c for c in value if c in "-_" or unicodedata.category(c)[0] in "LN")
        index = seen.get(slug, 0)
        anchors.add(f"{slug}-{index}" if index else slug)
        seen[slug] = index + 1
    anchors.update(re.findall(r'<a\s+(?:name|id)="([^"]+)"', body))
    return anchors


def check_docs(files, errors):
    docs = {p: p.read_text(encoding="utf-8") for p in files if p.suffix.lower() == ".md"}
    anchors = {p: github_anchors(FENCE.sub("", body)) for p, body in docs.items()}
    links = blocks = 0
    for p, body in docs.items():
        for label, script in FENCE.findall(body):
            if label.strip() in {"bash", "sh", "shell"}:
                result = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
                if result.returncode:
                    errors.append(f"{p.relative_to(ROOT)}: {result.stderr.strip()}")
                blocks += 1
        for match in LINK.findall(FENCE.sub("", body)):
            href = next(filter(None, match))
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            path = Path(unquote(url.path))
            target = ((ROOT / str(path).lstrip("/")) if path.is_absolute() else p.parent / path).resolve() if url.path else p
            anchor = unquote(url.fragment)
            if not target.is_relative_to(ROOT) or not target.exists():
                errors.append(f"{p.relative_to(ROOT)}: broken local link {href}")
            elif anchor and target in anchors and anchor not in anchors[target]:
                errors.append(f"{p.relative_to(ROOT)}: missing anchor {href}")
            links += 1
    return links, blocks


def check_syntax(files, errors):
    count = 0
    for p in files:
        if p.suffix == ".py":
            try:
                compile(p.read_bytes(), str(p.relative_to(ROOT)), "exec")
            except SyntaxError as error:
                errors.append(str(error))
            count += 1
        elif p.suffix == ".sh":
            result = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
            if result.returncode:
                errors.append(f"{p.relative_to(ROOT)}: {result.stderr.strip()}")
            count += 1
    return count


def check_evidence(files, errors):
    receipts, members = 0, 0
    for manifest in files:
        if manifest.name in {"SHA256SUMS", "evidence.sha256"}:
            for row in manifest.read_text(encoding="utf-8").splitlines():
                expected, name = row.split(maxsplit=1)
                path = (manifest.parent / name.removeprefix("*")).resolve()
                if not path.is_relative_to(ROOT) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                    errors.append(f"{manifest.relative_to(ROOT)}: digest mismatch for {name}")
                receipts += 1
        elif manifest.name.endswith((".tar.xz", ".tar.gz")) and "evidence" in manifest.parts:
            with tarfile.open(manifest) as package:
                entries = [item.name for item in package if item.isfile()]
                if "export.sha256.json" not in entries:
                    continue
                inventory = json.load(package.extractfile("export.sha256.json"))
                if len(entries) != len(inventory) + 1 or set(entries) != set(inventory) | {"export.sha256.json"}:
                    errors.append(f"{manifest.relative_to(ROOT)}: archive inventory differs")
                    continue
                for name, expected in inventory.items():
                    with package.extractfile(name) as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                            errors.append(f"{manifest.relative_to(ROOT)}: digest mismatch for {name}")
                    members += 1
    return receipts, members


def main():
    files, errors = tracked(), []
    links, blocks = check_docs(files, errors)
    sources = check_syntax(files, errors)
    receipts, members = check_evidence(files, errors)
    print(f"{links} local links, {blocks} documented shell blocks, {sources} source files")
    print(f"{receipts} evidence checksum entries, {members} inventoried archive members")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
