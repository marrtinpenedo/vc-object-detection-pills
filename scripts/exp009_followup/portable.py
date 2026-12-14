"""Deploy EXP-009 in a new account and record the selection from its own validation."""
import argparse
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import re
import subprocess
from uuid import uuid4

from scripts import campaign as engine
from scripts.baseline_data import read_json, sha256, write_json
from scripts.gpu_paths import work_root
from scripts.exp009_followup.recipes import CONFIRMATION_ARMS, SMOKE, graph, recipe, smoke_recipe, verify_plan

NEW = "exp009-new-v1"
PLANS = {"A": engine.EXP009_A, "008": engine.EXP008, **{
    phase: Path(f"configs/campaign/new-exp-009-{phase.lower()}.json") for phase in ("B", "C", "D")
}}
PARENTS = {"A": (), "008": (), "B": ("A",), "C": ("A", "B"), "D": ("008",)}
BACKEND = {"A": "yolo", "B": "yolo", "C": "yolo", "008": "cascade", "D": "cascade"}
EVALUATOR = "scripts/evaluate_baseline.py"


def phase_plan(phase):
    path = engine.REPO / PLANS[phase]
    if path.is_file():
        return read_json(path)
    plan = read_json(engine.REPO / "configs/campaign" / f"exp-009-{phase.lower()}.json")
    native = read_json(engine.REPO / PLANS["008" if phase == "D" else "A"])
    verify_plan(plan, native, engine.condition_config)
    plan["reference"] = {
        "arms": {name: {key: row[key] for key in ("condition", "config", "phase") if key in row}
                 for name, row in plan["reference"]["arms"].items()},
        **({"cohorts": {"A": {}, "B": {}}} if phase == "C" else {}),
    }
    return plan


def bundle(output):
    plans = {PLANS[phase].as_posix(): (json.dumps(phase_plan(phase), indent=2) + "\n").encode()
             for phase in ("B", "C", "D")}
    engine.bundle(output, engine.EXP009_A, extra_entries=plans, extra_sources=(
        engine.EXP008, Path("slurm/evaluate.sh"), Path("slurm/evaluate.py"),
        Path("scripts/exp009_followup/portable.py"), Path("scripts/exp009_followup/selection.py"),
        Path("scripts/exp009_followup/recipes.py"), Path("scripts/exp009_followup/final_export.py"),
        Path("scripts/exp009_followup/ranking.py"),
    ))


def cohort_root(work, run_id):
    engine.require(isinstance(run_id, str) and re.fullmatch(r"[a-f0-9]{32}", run_id), "ID de cohorte inválido")
    directory = work / "results" / "exp009-new" / run_id
    engine.require(directory.resolve() == directory, "La raíz de la cohorte debe estar dentro de PILLS_WORK")
    return directory


def identity(path, run_id):
    receipt = read_json(path / "cohort.json")
    engine.require(receipt["mode"] == NEW and receipt["run_id"] == run_id,
                   "La raíz no pertenece a esta ejecución nueva")
    return receipt


def initialize(work):
    snapshot, _ = engine.verify_source()
    run_id = uuid4().hex
    root = cohort_root(work, run_id)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "cohort.json", {"mode": NEW, "run_id": run_id, "snapshot_sha256": snapshot})
    return run_id


def expected_nodes(phase, plan):
    return graph(plan) if phase in ("B", "C", "D") else engine.graph(plan)


def completed(root, manifest, ledger, states):
    accepted = {}
    identity = manifest["execution"]
    original = Path(manifest["work"]) / "results" / "exp009-new" / identity["run_id"] / identity["phase"].lower()
    location = hashlib.sha256(str(original).encode()).hexdigest()[:8]
    engine.require(ledger.keys() == manifest["nodes"].keys(), "Faltan nodos del ledger")
    for name, node in manifest["nodes"].items():
        matches = [row for row in ledger[name] if states.get(row["id"]) == "COMPLETED"]
        engine.require(len(matches) == 1, f"Se espera un trabajo completado para {name}")
        row, = matches
        parent = accepted[node["requires"]]["id"] if node["requires"] else None
        snapshot = manifest["snapshot_sha256"]
        job_name = f"pills-{location}-{snapshot[:8]}-{name}-{row['attempt']:02d}"
        engine.require(row["job_name"] == job_name and row["parent_id"] == parent and row["snapshot_sha256"] == snapshot
                       and engine.disposition(root, name, row, states, manifest) == "COMPLETE",
                       f"Cadena de trabajos distinta del recibo: {name}")
        accepted[name] = row
    ids = {row["id"] for row in accepted.values()}
    engine.require(None not in ids and len(ids) == len(accepted), "ID de trabajo repetido o ausente")
    return accepted


def phase_manifest(root, phase, run_id, snapshot):
    manifest = read_json(root / "manifest.json")
    plan = phase_plan(phase)
    engine.require(manifest.get("execution") == {"mode": NEW, "run_id": run_id, "phase": phase}
                   and manifest["snapshot_sha256"] == snapshot and manifest["plan"] == plan
                   and manifest["nodes"] == expected_nodes(phase, plan), "Fase ajena al contrato de ejecución nueva")
    engine.require(sha256(root / "prepared-manifest.json") == plan["dataset_manifest_sha256"],
                   "Manifiesto de datos incompatible")
    engine.snapshot_file(root, manifest, snapshot)
    return manifest


def phase_reference(root, accepted):
    return {"manifest_sha256": sha256(root / "manifest.json"),
            "jobs": {name: row["id"] for name, row in accepted.items()}}


def allocation_receipt(accepted, *, snapshot=None):
    """Check SLURM's name and exit code against this launch, including after relogin."""
    wanted = {row["id"]: row["job_name"] for row in accepted.values()}
    engine.require(wanted and None not in wanted and len(wanted) == len(accepted)
                   and all(re.fullmatch(r"[0-9]+", ident) for ident in wanted), "IDs de SLURM inválidos")
    if snapshot:
        engine.require(all(row["snapshot_sha256"] == snapshot for row in accepted.values()), "Snapshot de trabajo distinto")
    result = subprocess.check_output(
        ["sacct", "-X", "-n", "-P", "-j", ",".join(sorted(wanted)), "-o", "JobIDRaw,JobName%128,State,ExitCode"],
        text=True,
    )
    verify_accounting(result, accepted)
    return result


def verify_accounting(receipt, accepted):
    expected = {(row["id"], row["job_name"], "COMPLETED", "0:0") for row in accepted.values()}
    rows = [tuple(x.strip() for x in line.rstrip("|").split("|")) for line in receipt.splitlines() if line.strip()]
    engine.require(len(rows) == len(expected) and set(rows) == expected,
                   "sacct no confirma ID, nombre y finalización de los trabajos de esta ejecución")


def live_phase(root, phase, run_id, snapshot):
    manifest = phase_manifest(root, phase, run_id, snapshot)
    ledger = read_json(root / "jobs.json")
    accepted = completed(root, manifest, ledger, engine.job_states(ledger))
    return manifest, accepted


def configure_engine(phase, run_id, parents):
    """Use the native DAG and recipes with the new deployment metadata."""
    native_deployment, native_graph, native_recipe, native_train = (
        engine.deployment, engine.graph, engine.condition_config, engine.train
    )
    if phase in ("B", "C", "D"):
        # The same engine handles the ordinary train/eval nodes and the SLURM ledger.
        engine.graph = lambda plan: graph(plan) if "phase" in plan else native_graph(plan)
        engine.condition_config = lambda plan, condition: recipe(plan, condition) if "phase" in plan else native_recipe(plan, condition)

        def train(root, manifest, arm, backend, data, weights, output, initialize=False):
            if arm != SMOKE:
                return native_train(root, manifest, arm, backend, data, weights, output, initialize)
            plan = manifest["plan"]
            engine.require(backend == "yolo" and initialize and sha256(weights) == plan["weights"][backend]["sha256"],
                           "Entradas incompatibles para el smoke compuesto")
            config = output.with_suffix(".json")
            write_json(config, smoke_recipe(plan))
            engine.run_module("scripts.train_baseline", backend, "--data", data, "--weights", weights,
                              "--config", config, "--output", output)
            runtime = read_json(output / "ultralytics_runtime.json")
            audit = read_json(output / "staged_transfer.json")
            engine.require(read_json(output / "status.json")["status"] == "complete"
                           and runtime["train_transforms"] == ["YoloMosaic", "YoloGeometry", "YoloPhotometric", "LetterBox", "Format"]
                           and runtime["args"]["close_mosaic"] == 0 and runtime["args"]["mosaic"] == plan["mosaic_probability"]
                           and [row["epoch"] for row in audit["epochs"]] == [1, 2, 3] and audit["thaw_epoch"] == 2
                           and [row["adamw_steps"]["backbone"] for row in audit["epochs"]] == [0, 40, 80],
                           "Falló el smoke compuesto y la descongelación")

        engine.train = train

    def deployment(work, plan_path):
        return {**native_deployment(work, plan_path),
                "execution": {"mode": NEW, "run_id": run_id, "phase": phase}, "inputs": parents}

    engine.deployment = deployment


def launch(work, run_id, phase, retry):
    root = cohort_root(work, run_id)
    marker = identity(root, run_id)
    snapshot, _ = engine.verify_source(marker["snapshot_sha256"])
    parents = {}
    for parent in PARENTS[phase]:
        source = root / parent.lower()
        _, accepted = live_phase(source, parent, run_id, snapshot)
        allocation_receipt(accepted)
        parents[parent] = phase_reference(source, accepted)
    configure_engine(phase, run_id, parents)
    engine.launch(work, root / phase.lower(), retry, plan_path=PLANS[phase])


def run_job(work, backend, root, name, attempt):
    # The shell gets the interpreter from this manifest even with --export=NONE.
    receipt = read_json(root / "manifest.json")
    info = receipt["execution"]
    run_id, phase = info["run_id"], info["phase"]
    cohort = cohort_root(work, run_id)
    engine.require(root == cohort / phase.lower() and bool(os.getenv("SLURM_JOB_ID")),
                   "El trabajo no pertenece a la raíz de la cohorte")
    marker = identity(cohort, run_id)
    phase_manifest(root, phase, run_id, marker["snapshot_sha256"])
    configure_engine(phase, run_id, receipt["inputs"])
    engine.job(work, backend, root, name, attempt, plan_path=PLANS[phase])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    pack = sub.add_parser("bundle")
    pack.add_argument("output", type=Path)
    start = sub.add_parser("init")
    start.add_argument("--work", type=Path)
    for mode in ("launch", "status", "collect", "reconcile"):
        action = sub.add_parser(mode)
        action.add_argument("phase", choices=PLANS)
        action.add_argument("run_id")
        action.add_argument("--work", type=Path)
        if mode == "launch":
            action.add_argument("--retry-failed", action="store_true")
        if mode == "collect":
            action.add_argument("output", type=Path)
        if mode == "reconcile":
            action.add_argument("node")
            choice = action.add_mutually_exclusive_group(required=True)
            choice.add_argument("--job-id")
            choice.add_argument("--confirmed-not-submitted", action="store_true")
    job = sub.add_parser("job")
    for name in ("work", "backend", "root", "name", "attempt"):
        job.add_argument(name, type={"work": Path, "root": Path, "attempt": int}.get(name, str))
    selection = sub.add_parser("select")
    for name in ("imports", "dataset", "output"):
        selection.add_argument(name, type=Path)
    verify = sub.add_parser("verify-final")
    for name in ("imported", "prepared_manifest", "dataset", "output"):
        verify.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "bundle":
            return bundle(args.output)
        if args.mode == "select":
            select = import_module("scripts.exp009_followup.selection").select
            return select(args.imports, args.dataset, args.output)
        if args.mode == "verify-final":
            verify_final = import_module("scripts.exp009_followup.selection").verify_final
            return verify_final(args.imported, args.prepared_manifest, args.dataset, args.output)
        work = work_root(args.work)
        if args.mode == "init":
            print(initialize(work))
        elif args.mode == "job":
            run_job(work, args.backend, args.root, args.name, args.attempt)
        elif args.mode == "launch":
            launch(work, args.run_id, args.phase, args.retry_failed)
        else:
            cohort = cohort_root(work, args.run_id)
            root = cohort / args.phase.lower()
            snapshot = identity(cohort, args.run_id)["snapshot_sha256"]
            phase_manifest(root, args.phase, args.run_id, snapshot)
            if args.mode == "status":
                engine.status(root)
            elif args.mode == "reconcile":
                engine.reconcile(root, args.node, args.job_id, args.confirmed_not_submitted)
            else:
                _, accepted = live_phase(root, args.phase, args.run_id, snapshot)
                engine.collect(root, args.output, accounting=allocation_receipt(accepted, snapshot=snapshot))
    except (KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
