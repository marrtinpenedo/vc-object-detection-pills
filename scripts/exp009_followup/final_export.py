"""Export the completed final evaluation and its SLURM accounting without weights or images."""
import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

FILES = (
    "launch.json", "eval.job", "verified.ok", "yolo.train.sacct", "cascade.train.sacct",
    *(f"{name}/{file}" for name in ("yolo", "cascade")
      for file in ("metrics.json", "predictions.json", "pr_curves.json", "pr_curves.png")),
)


def export(root, output, *, new=False):
    job = (root / "eval.job").read_text().strip()
    launch = json.loads((root / "launch.json").read_text())
    if not job.isdecimal() or launch["job_id"] != job or launch["split"] != "test" or not launch.get("selection_sha256"):
        raise ValueError("El directorio no pertenece a la evaluación final fijada")
    files = FILES
    execution = launch.get("execution")
    if new:
        selection_bytes = (root / "selection.json").read_bytes()
        selection = json.loads(selection_bytes)
        identity = {key: selection[key] for key in ("mode", "run_id", "snapshot_sha256")}
        if identity["mode"] != "exp009-new-v1" or execution != identity or (
            hashlib.sha256(selection_bytes).hexdigest() != launch["selection_sha256"]
        ):
            raise ValueError("Recibo final y selección de la cohorte nueva incompatibles")
        files = (*files, "selection.json")
    elif execution is not None:
        raise ValueError("Usa --new para exportar una ejecución nueva")
    fields = "JobIDRaw,JobName%128,State,ExitCode" if new else "JobIDRaw,State,ExitCode"
    expected = f"{job}|{launch['job_name']}|COMPLETED|0:0" if new else f"{job}|COMPLETED|0:0"
    accounting = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", job, "-o", fields], text=True)
    if accounting.strip().removesuffix("|") != expected:
        raise ValueError(f"Se esperaba {expected}; figura {accounting.strip()}")
    entries = {name: (root / name).read_bytes() for name in files}
    entries["new-final-sacct.txt" if new else "final-eval-sacct.txt"] = accounting.encode()
    inventory = {name: hashlib.sha256(content).hexdigest() for name, content in entries.items()}
    entries["export.sha256.json"] = (json.dumps(inventory, indent=2) + "\n").encode()
    with output.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as tar:
        for name, content in entries.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--new", action="store_true", help="Exporta una evaluación nueva con su selección")
    args = parser.parse_args()
    export(args.root, args.output, new=args.new)
