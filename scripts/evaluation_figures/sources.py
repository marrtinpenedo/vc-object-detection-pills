"""Read the committed exports and the pinned dataset without extracting or changing evidence."""

import csv
import hashlib
import json
import math
import subprocess
import tarfile
from collections import Counter
from copy import deepcopy
from pathlib import Path, PurePosixPath

from scripts.baseline_data import ANNOTATIONS, SPLITS, class_mapping, convert_split, index_records
from scripts.baseline_metrics import OPERATING_IOU, OPERATING_SCORE, coco_eval, report

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_NAMES = {
    "history.csv", "status.json", "staged_transfer.json", "metrics.json", "metrics-ensemble.json",
    "predictions.json", "pr_curves.json", "prepared-manifest.json",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def tracked_paths():
    return subprocess.check_output(["git", "ls-files", "-z", "experiments"], cwd=ROOT).decode().split("\0")


def exports(extra_names=(), *, inventory=False):
    names = ARTIFACT_NAMES | set(extra_names)
    direct = {}
    packages = {}
    for path in filter(None, tracked_paths()):
        if path.endswith((".tar.gz", ".tar.xz")):
            with tarfile.open(ROOT / path) as archive:
                files = {}
                for member in archive:
                    if member.isfile():
                        selected = PurePosixPath(member.name).name in names
                        if selected or inventory:
                            files[member.name] = archive.extractfile(member).read() if selected else None
                if files:
                    packages[path] = files
        elif "/results/" in path:
            selected = PurePosixPath(path).name in names
            if selected or inventory:
                direct[path] = (ROOT / path).read_bytes() if selected else None
    return {"": direct, **packages}


def reference(archive, member):
    return f"{archive} :: {member}" if archive else member


def experiment(path):
    return PurePosixPath(path).parts[1].removeprefix("exp-")[:3] if "experiments/exp-" in path else "baseline"


def table(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def dataset(path):
    raw = {split: json.loads((path / split / ANNOTATIONS).read_bytes()) for split in SPLITS}
    classes = class_mapping(index_records(raw["train"]["categories"], "category"),
                            [ann for split in raw.values() for ann in split["annotations"]])
    return raw, {split: convert_split(records, classes)[0] for split, records in raw.items()}


def equivalent(first, second):
    if isinstance(first, dict):
        return isinstance(second, dict) and first.keys() == second.keys() and all(
            equivalent(first[key], second[key]) for key in first
        )
    if isinstance(first, list):
        return isinstance(second, list) and len(first) == len(second) and all(
            equivalent(a, b) for a, b in zip(first, second)
        )
    if type(first) is float:
        return isinstance(second, (int, float)) and math.isclose(first, second, abs_tol=1e-12, rel_tol=0)
    return first == second


def assignment_ids(groups):
    return sorted((int(image), kind, int(row["id"]), int(row["category_id"]), row["bbox"], row.get("score"))
                  for image, matches in groups.items() for kind, rows in matches.items() for row in rows)


def verify_assignments(ev, assignments):
    """Compare every exported box assignment to the COCO match records by image and row ID."""
    hits = Counter()
    iou_index = min(range(len(ev.params.iouThrs)), key=lambda i: abs(ev.params.iouThrs[i] - OPERATING_IOU))
    for row in ev.evalImgs:
        if row is None or list(row["aRng"]) != list(ev.params.areaRng[0]):
            continue
        selected = {
            j for j, score in enumerate(row["dtScores"])
            if score >= OPERATING_SCORE and not row["dtIgnore"][iou_index, j]
        }
        pairs = {j: int(row["dtMatches"][iou_index, j]) for j in selected}
        image = row["image_id"]
        hits.update((image, "tp" if g else "fp", int(row["dtIds"][j])) for j, g in pairs.items())
        matched = set(pairs.values())
        hits.update((image, "fn", int(g)) for j, g in enumerate(row["gtIds"])
                    if g not in matched and not row["gtIgnore"][j])
    if Counter((image, kind, ident) for image, kind, ident, *_ in assignments) != hits:
        raise ValueError("TP/FP/FN assignments differ from the COCO match records")


def score_export(files, parent, truth, truth_hashes, cache):
    path = parent + "/predictions.json"
    archived = next(json.loads(files[parent + "/" + key])
                    for key in ("metrics.json", "metrics-ensemble.json") if parent + "/" + key in files)
    split = archived.get("split", "valid")
    prediction_hash = digest(files[path])
    cache_key = (split, prediction_hash)
    if cache_key not in cache:
        # COCOeval adds ignore flags to its ground-truth records. Keep the pinned input intact.
        ev = coco_eval(deepcopy(truth[split]), json.loads(files[path]))
        metrics, curves, groups = report(ev)
        assigned = assignment_ids(groups)
        verify_assignments(ev, assigned)
        cache[cache_key] = (metrics, curves, groups, digest(json_bytes(assigned)))
    metrics, curves, groups, assignment_hash = cache[cache_key]
    check = {
        "metrics": all(equivalent(value, archived[key]) for key, value in metrics.items() if key in archived),
        "pr": equivalent(curves, json.loads(files[parent + "/pr_curves.json"])),
        "coco": archived.get("coco_sha256") in (None, truth_hashes[split]),
    }
    if not all(check.values()):
        raise ValueError(f"{path}: replay mismatch {check}")
    if not {"map", "per_class", "operating_point"} <= archived.keys():
        raise ValueError(f"{path}: expected archived metric fields are absent")
    return archived, metrics, curves, groups, prediction_hash, assignment_hash


def read_histories(packages):
    for archive, files in packages.items():
        for path, data in files.items():
            parent = path.rsplit("/", 1)[0]
            if not path.endswith("/history.csv") or any(token in parent for token in ("smoke", "preflight")):
                continue
            status = json.loads(files[parent + "/status.json"])
            stage = json.loads(files.get(parent + "/staged_transfer.json", "{}"))
            rows = [{key: float(value) for key, value in row.items() if value}
                    for row in csv.DictReader(data.decode().splitlines())]
            yield archive, path, rows, status, stage.get("thaw_epoch")
