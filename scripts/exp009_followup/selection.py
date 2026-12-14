"""Generate and validate the selection receipt for a new EXP-009 cohort."""
from importlib import import_module
from pathlib import Path
from statistics import mean

from scripts import campaign as engine
from scripts.baseline_data import read_json, sha256, write_json
from scripts.exp009_followup import portable
from scripts.exp009_followup.ranking import SENSITIVITY, score_winners
from scripts.gpu_paths import numerical_versions
from scripts.exp009_followup.recipes import CONFIRMATION_ARMS, SMOKE, recipe

PROTOCOL = {"split": "test", "checkpoint": "best", "benchmark": True, "warmup": 20,
            "iterations": 100, "examples": 5, "check_slurm": True}
OPERATING_POINT = {"score": .25, "iou": .50}


def validate_imports(imports, dataset):
    from scripts.campaign_analysis.analyze import evaluate_condition, load_dataset
    from scripts.campaign_analysis.import_results import verify_inventory

    confirmation = import_module("experiments.exp-009-final-optimization.confirmation")
    first = read_json(imports / "a/manifest.json")
    engine.require(first.get("execution", {}).get("mode") == portable.NEW,
                   "Solo se admiten exportaciones de una cohorte nueva")
    run_id = first["execution"]["run_id"]
    snapshot = first["snapshot_sha256"]
    work = Path(first["work"])
    engine.require(work.is_absolute(), "La raíz de lanzamiento original debe ser absoluta")
    cohorts, rows, jobs = {}, {}, set()
    for phase in ("A", "008", "B", "C", "D"):
        root = imports / phase.lower()
        verify_inventory(root)
        manifest = portable.phase_manifest(root, phase, run_id, snapshot)
        engine.require(manifest["work"] == str(work), "Las fases tienen raíces de lanzamiento distintas")
        ledger = read_json(root / "jobs.json")
        states = read_json(root / "slurm-states.json")
        accepted = portable.completed(root, manifest, ledger, states)
        ids = {row["id"] for row in accepted.values()}
        engine.require(not ids & jobs, "ID SLURM reutilizado entre fases de la cohorte nueva")
        jobs.update(ids)
        portable.verify_accounting((root / "new-accounting.txt").read_text(), accepted)
        engine.require(manifest["inputs"] == {p: cohorts[p]["reference"] for p in portable.PARENTS[phase]},
                       "La fase no enlaza los recibos de sus referencias")
        plan = manifest["plan"]
        snapshot_record = read_json(root / "snapshot.json")
        truth, splits = load_dataset(dataset, root, plan)
        snapshots = {snapshot: snapshot_record}
        follows = phase in ("B", "C", "D")
        if phase in ("B", "C"):
            confirmation.followup.verify_composed_smoke(root, ledger, snapshot_record, plan,
                accepted["preflight-yolo"]["id"], splits["train"]["images"])
        needed = set(CONFIRMATION_ARMS.values())
        conditions = [c for c in plan["conditions"] if phase not in ("A", "008") or
                      (c["name"] in needed if phase == "A" else c["name"] == "e100-f000")]
        for condition in conditions:
            name = condition["name"]
            row = evaluate_condition(root, manifest, snapshots, ledger, states, condition, truth, splits,
                **({"recipe_resolver": recipe, "extra_smokes": (SMOKE,)} if follows else {}))
            engine.require(row is not None, f"Falta la reevaluación de validación de {phase}/{name}")
            rows[phase, name] = row
        cohorts[phase] = {"root": root, "manifest": manifest, "accepted": accepted,
                          "reference": portable.phase_reference(root, accepted)}
    return run_id, snapshot, work, cohorts, rows


def validation_inputs():
    yolo = {}
    for arm, name in CONFIRMATION_ARMS.items():
        yolo[arm, 2026] = ("B" if name.endswith("-photo") else "A", name)
        for seed in (2027, 2028):
            yolo[arm, seed] = ("C", f"{arm.lower()}-s{seed}")
    return yolo, [("008", "e100-f000"), ("D", "e100-f000-s2027"), ("D", "e100-f000-s2028")]


def validation_file(cohort, name):
    node = f"eval-{name}"
    attempt = cohort["accepted"][node]["attempt"]
    return engine.attempt_dir(cohort["root"], node, attempt) / "evaluation/metrics.json"


def finalists(rows):
    confirmation = import_module("experiments.exp-009-final-optimization.confirmation")
    provenance, cascade = validation_inputs()
    for arm, name in CONFIRMATION_ARMS.items():
        phase = "B" if name.endswith("-photo") else "A"
        reference = rows[phase, name]
        if phase == "B":
            previous = rows["A", name.removesuffix("-photo")]
            engine.require(previous["effective"] == reference["effective"],
                           f"Receta de B no comparable con A: {name}")
        for seed in confirmation.CONFIRMATION_SEEDS:
            key = "C", f"{arm.lower()}-s{seed}"
            new = rows[key]
            effective = reference["effective"]
            engine.require({**effective, "args": {**effective["args"], "seed": seed}} == new["effective"],
                           f"Receta de C no comparable con su referencia: {key[1]}")
    original = rows[cascade[0]]["effective"]
    for seed, key in zip(confirmation.CONFIRMATION_SEEDS, cascade[1:], strict=True):
        engine.require({**original, "SEED": seed} == rows[key]["effective"], f"Receta Cascade distinta: {key[1]}")
    for backend, keys in (("yolo", provenance.values()), ("cascade", cascade)):
        versions = [numerical_versions(backend, rows[key]["packages"][stage],
                                      rows[key]["audit"][f"{stage}_hardware"]["python"])
                    for key in keys for stage in ("training", "evaluation")]
        engine.require(all(row == versions[0] for row in versions),
                       f"Versiones no comparables entre entrenamiento y validación: {backend}")
    return score_winners({key: row["values"] for key, row in rows.items()}, provenance, cascade)


def candidate(work, run_id, phase, name, cohort, result):
    root, manifest, accepted = (cohort[key] for key in ("root", "manifest", "accepted"))
    training, evaluation = f"train-{name}", f"eval-{name}"
    attempts = {kind: accepted[node] for kind, node in (("training", training), ("evaluation", evaluation))}
    stored = {kind: engine.attempt_dir(root, node, attempts[kind]["attempt"]) for kind, node in
              (("training", training), ("evaluation", evaluation))}
    physical = {kind: Path("results") / "exp009-new" / run_id / phase.lower() / path.relative_to(root)
                for kind, path in stored.items()}
    files = {kind: physical[kind] / kind for kind in physical}
    status = read_json(stored["training"] / "training/status.json")
    checkpoint = files["training"] / status["best_checkpoint"]
    engine.require(work / checkpoint == Path(result["audit"]["checkpoint_path"]),
                   "La ruta evaluada no pertenece a la raíz del entrenamiento nuevo")
    backend = manifest["nodes"][training]["backend"]
    return {"phase": phase, "arm": name, "recipe": manifest["recipes"][name],
            "numerical_versions": numerical_versions(backend, result["packages"]["evaluation"],
                                                     result["audit"]["evaluation_hardware"]["python"]),
            "validation": {k: result["values"][k] for k in ("map", SENSITIVITY, "best_epoch")},
            "checkpoint": str(checkpoint), "checkpoint_sha256": result["audit"]["checkpoint_sha256"],
            "best_step": status["best_step"], "jobs": attempts, "runs": {k: str(v) for k, v in files.items()},
            "run_sha256": sha256(stored["training"] / "training/run.json"),
            "status_sha256": sha256(stored["training"] / "training/status.json"),
            "validation_sha256": sha256(stored["evaluation"] / "evaluation/metrics.json")}


def select(imports, dataset, output):
    run_id, snapshot, work, cohorts, rows = validate_imports(imports, dataset)
    selected, eligible = finalists(rows)
    yolo, cascade = validation_inputs()
    required = set(yolo.values()) | set(cascade)
    prepared = cohorts["C"]["root"] / "prepared-manifest.json"
    code = read_json(cohorts["C"]["root"] / "snapshot.json")
    record = {"mode": portable.NEW, "run_id": run_id, "snapshot_sha256": snapshot, "selected_on": "valid",
              "protocol": PROTOCOL, "operating_point": OPERATING_POINT,
              "dataset_sha256": sha256(prepared), "coco_sha256": read_json(prepared)["files"]["coco/test.json"],
              "evaluator_sha256": code["sha256"][portable.EVALUATOR],
              "sources": {phase: cohort["reference"] | {
                  "inventory_sha256": sha256(cohort["root"] / "export.sha256.json")
              } for phase, cohort in cohorts.items()},
              "validation_exports": {f"{phase}/{name}": sha256(validation_file(cohorts[phase], name))
                                     for phase, name in sorted(required)},
              "eligible_yolo_recipes": eligible, "candidates": {
                  key: candidate(work, run_id, phase, name, cohorts[phase], rows[phase, name])
                  for key, (phase, name) in selected.items()
              }}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "selection.json", record)
    print(output / "selection.json")


def safe_path(root, filename):
    path = Path(filename)
    engine.require(not path.is_absolute() and ".." not in path.parts, "Se exige una ruta relativa a la raíz nueva")
    selected = (root / path).resolve(strict=True)
    engine.require(selected == root / path, "La ruta resuelta difiere de la registrada")
    return selected


def confirm_winners(receipt, root, snapshot):
    yolo, cascade = validation_inputs()
    required = set(yolo.values()) | set(cascade)
    engine.require(set(receipt["validation_exports"]) == {f"{phase}/{name}" for phase, name in required},
                   "Faltan resultados para repetir la regla de selección")
    cohorts, values = {}, {}
    for phase in sorted({p for p, _ in required}):
        phase_root = root / phase.lower()
        manifest, accepted = portable.live_phase(phase_root, phase, receipt["run_id"], snapshot)
        reference = receipt["sources"][phase]
        engine.require(portable.phase_reference(phase_root, accepted) ==
                       {key: reference[key] for key in ("manifest_sha256", "jobs")},
                       f"Los recibos de validación cambiaron: {phase}")
        cohorts[phase] = {"root": phase_root, "manifest": manifest, "accepted": accepted}
    for phase, name in sorted(required):
        cohort = cohorts[phase]
        path = validation_file(cohort, name)
        scores = read_json(path)
        plan = cohort["manifest"]["plan"]
        job = cohort["accepted"][f"eval-{name}"]
        engine.require(sha256(path) == receipt["validation_exports"][f"{phase}/{name}"]
                       and (scores["split"], scores["checkpoint_kind"]) == ("valid", "best")
                       and scores["hardware"]["job_id"] == job["id"]
                       and scores["coco_sha256"] == plan["valid_coco_sha256"]
                       and scores["dataset_manifest_sha256"] == plan["dataset_manifest_sha256"]
                       and scores["model_config"] == cohort["manifest"]["recipes"][name],
                       f"Exportación de validación incompatible: {phase}/{name}")
        values[phase, name] = {"map": scores["map"], SENSITIVITY: mean(
            row["ap"] for row in scores["per_class"] if row["name"] != "Ibuphil 600 mg"
        )}
    winners, eligible = score_winners(values, yolo, cascade)
    engine.require(receipt["eligible_yolo_recipes"] == eligible and
                   set(receipt["candidates"]) == set(winners),
                   "La selección no coincide con la regla de selección en validación")
    for backend, key in winners.items():
        candidate = receipt["candidates"][backend]
        engine.require((candidate["phase"], candidate["arm"]) == key and
                       all(candidate["validation"][field] == value for field, value in values[key].items()),
                       f"{backend}: el candidato no coincide con la regla de selección en validación")
    return cohorts


def resolve_final(selection, work, output_name):
    engine.require(selection.get("mode") == portable.NEW and selection.get("selected_on") == "valid"
                   and selection["protocol"] == PROTOCOL and selection["operating_point"] == OPERATING_POINT,
                   "Se exige una selección nueva de validación y el protocolo final fijado")
    run_id = selection["run_id"]
    root = portable.cohort_root(work, run_id)
    marker = portable.identity(root, run_id)
    snapshot, code = engine.verify_source(marker["snapshot_sha256"])
    engine.require(snapshot == selection["snapshot_sha256"]
                   and code["sha256"][portable.EVALUATOR] == selection["evaluator_sha256"],
                   "Snapshot o evaluador distinto de la selección nueva")
    output = Path(output_name)
    engine.require(output.name == output_name and output_name not in (".", "..", "")
                   and output_name.startswith("final-"), "Usa un nombre nuevo final-* dentro de la cohorte")
    cohorts = confirm_winners(selection, root, snapshot)
    runs = []
    for backend in ("cascade", "yolo"):
        row = selection["candidates"][backend]
        phase, arm = row["phase"], row["arm"]
        engine.require(phase in (("008", "D") if backend == "cascade" else ("A", "B", "C")),
                       "La fase del candidato pertenece a otro backend")
        cohort = cohorts[phase]
        phase_root, manifest, accepted = (cohort[key] for key in ("root", "manifest", "accepted"))
        engine.require(row["recipe"] == manifest["recipes"][arm], "Receta distinta de los recibos seleccionados")
        for kind, node in (("training", f"train-{arm}"), ("evaluation", f"eval-{arm}")):
            job = accepted[node]
            expected = engine.attempt_dir(phase_root, node, job["attempt"]) / kind
            actual = safe_path(work, row["runs"][kind])
            engine.require(job == row["jobs"][kind] and actual == expected,
                           "Ruta o ID de trabajo distinto del recibo de la cohorte")
        portable.allocation_receipt({kind: row["jobs"][kind] for kind in ("training", "evaluation")}, snapshot=snapshot)
        train = safe_path(work, row["runs"]["training"])
        evaluation = safe_path(work, row["runs"]["evaluation"])
        status = read_json(train / "status.json")
        checkpoint = safe_path(work, row["checkpoint"])
        scores = read_json(evaluation / "metrics.json")
        metadata = read_json(train / "run.json")
        engine.require(checkpoint == train / status["best_checkpoint"] and sha256(checkpoint) == row["checkpoint_sha256"]
                       and status["status"] == "complete" and status["best_step"] == row["best_step"]
                       and sha256(train / "status.json") == row["status_sha256"]
                       and sha256(train / "run.json") == row["run_sha256"]
                       and sha256(evaluation / "metrics.json") == row["validation_sha256"]
                       and metadata["run"]["config"] == scores["model_config"] == row["recipe"]
                       and metadata["run"]["backend"] == scores["backend"] == backend
                       and scores["split"] == "valid" and scores["checkpoint_kind"] == "best"
                       and scores["dataset_manifest_sha256"] == selection["dataset_sha256"]
                       and scores["coco_sha256"] == manifest["plan"]["valid_coco_sha256"]
                       and scores["checkpoint_sha256"] == row["checkpoint_sha256"]
                       and metadata["hardware"]["job_id"] == row["jobs"]["training"]["id"]
                       and scores["hardware"]["job_id"] == row["jobs"]["evaluation"]["id"],
                       "Checkpoint, configuración o validación distintos de la selección")
        engine.require(numerical_versions(backend, metadata["packages"], metadata["hardware"]["python"]) ==
                       numerical_versions(backend, scores["packages"], scores["hardware"]["python"]) == row["numerical_versions"],
                       f"{backend}: versiones numéricas distintas en entrenamiento y validación")
        runs.append((backend, train))
    return runs, root / output


def verify_final(root, prepared, dataset, output):
    """Check a new final export locally and replay COCO on its archived boxes."""
    from copy import deepcopy
    from types import SimpleNamespace

    from scripts.campaign_analysis.import_results import verify_inventory
    from scripts.exp009_followup.final_export import FILES
    from scripts.verify_baseline import verify_evaluation

    historical = import_module("experiments.exp-009-final-optimization.final_analysis")
    benchmark_signature = import_module("slurm.evaluate").benchmark_signature
    verify_inventory(root)
    inventory = read_json(root / "export.sha256.json")
    engine.require(set(inventory) == {*FILES, "selection.json", "new-final-sacct.txt"},
                   "Se exige un export final de una cohorte nueva")
    receipt = read_json(root / "selection.json")
    launch = read_json(root / "launch.json")
    execution = {key: receipt[key] for key in ("mode", "run_id", "snapshot_sha256")}
    job = (root / "eval.job").read_text().strip()
    engine.require(receipt["mode"] == portable.NEW and receipt["selected_on"] == "valid"
                   and receipt["protocol"] == PROTOCOL and receipt["operating_point"] == OPERATING_POINT
                   and launch["execution"] == execution and job == launch["job_id"]
                   and launch["selection_sha256"] == sha256(root / "selection.json")
                   and launch["dataset_manifest_sha256"] == receipt["dataset_sha256"]
                   and launch["coco_sha256"] == receipt["coco_sha256"]
                   and (launch["split"], launch["checkpoint_kind"], launch["benchmark"], launch["warmup"],
                        launch["iterations"], launch["examples"]) == ("test", "best", True, 20, 100, 5)
                   and set(launch["runs"]) == set(receipt["candidates"]) == {"yolo", "cascade"},
                   "La evaluación y la selección nueva difieren")
    portable.verify_accounting((root / "new-final-sacct.txt").read_text(),
                               {"final": {"id": job, "job_name": launch["job_name"]}})
    truth = historical.test_truth(dataset, prepared, {
        "dataset_manifest_sha256": receipt["dataset_sha256"],
        "test_coco_expected_sha256_from_manifest": receipt["coco_sha256"],
    })
    arguments = SimpleNamespace(benchmark=True, warmup=20, iterations=100)
    images = [image["file_name"] for image in truth["images"][:16]]
    verified, signature = {}, None
    for backend, entry in launch["runs"].items():
        candidate = receipt["candidates"][backend]
        scored = verify_evaluation(root / backend, deepcopy(truth), receipt["coco_sha256"], receipt["dataset_sha256"], "test")
        engine.require(scored["backend"] == entry["backend"] == backend and scored["checkpoint_kind"] == "best"
                       and scored["checkpoint"] == entry["checkpoint"]
                       and Path(entry["checkpoint"]).parts[-len(Path(candidate["checkpoint"]).parts):]
                       == Path(candidate["checkpoint"]).parts
                       and scored["checkpoint_sha256"] == candidate["checkpoint_sha256"] == entry["checkpoint_sha256"]
                       and scored["model_config"] == candidate["recipe"] and entry["imgsz"] == 640
                       and entry["training_job_id"] == candidate["jobs"]["training"]["id"]
                       and entry["training_slurm"] == "COMPLETED|0:0"
                       and scored["hardware"]["job_id"] == job
                       and scored["code_sha256"][portable.EVALUATOR] == receipt["evaluator_sha256"]
                       and numerical_versions(backend, scored["packages"], scored["hardware"]["python"])
                       == candidate["numerical_versions"]
                       == entry["numerical_versions"],
                       f"Procedencia de evaluación distinta para {backend}")
        current = benchmark_signature(scored, arguments, [640, 640], images)
        engine.require(signature is None or signature == current, "Las mediciones proceden de asignaciones distintas")
        signature = current
        verified[backend] = {key: scored[key] for key in ("map", "ap50", "ap75", "operating_point", "benchmark")}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "evaluation.json", {
        **execution, "job_id": job, "selection_sha256": launch["selection_sha256"],
        "inventory_sha256": sha256(root / "export.sha256.json"), "results": verified,
    })
    print(output / "evaluation.json")
