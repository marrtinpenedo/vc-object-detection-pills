"""Generate the public index from tracked evidence without copying its contents."""
import argparse
from collections import defaultdict
import json
from pathlib import Path, PurePosixPath
import re

from scripts.download_dataset import REVISION
from scripts.evaluation_figures.__main__ import bucket, run_id
from scripts.evaluation_figures.sources import ROOT, digest, exports, json_bytes
from scripts.exp009_followup.recipes import CONFIRMATION_ARMS

EXTRA = {"run.json", "launch.json", "provenance.json", "best.sha256"}
TRAIN_FILES = {"run.json", "history.csv", "status.json", "staged_transfer.json", "training.png",
               "cascade_runtime.json", "detectron2.yaml", "ultralytics_runtime.json", "best.sha256"}
EVAL_FILES = {"metrics.json", "metrics-ensemble.json", "predictions.json", "pr_curves.json",
              "pr_curves.png", "provenance.json"}


def source(archive, folder):
    return {"path": archive, "member": folder} if archive else {"path": folder}


def available(files, folder, allowed):
    return sorted(name for name in allowed if f"{folder}/{name}" in files)


def labels(archive, member, backend, seed):
    exp = bucket(archive, member)
    parent = PurePosixPath(member).parent
    attempt = None
    if parent.parts[0] == "jobs":
        _, node, attempt_label, *_ = parent.parts
        phase_id = re.match(r"exp009-([a-z])-", PurePosixPath(archive).name)
        phase = phase_id[1] if phase_id else "main"
        variant = re.sub(r"^(train|eval)-(exp00[45]-)?", "", node)
        variant = re.sub(r"-s\d{4}$", "", variant)
        attempt = int(attempt_label.removeprefix("attempt-"))
    elif archive:
        phase, variant = "test", backend
    else:
        parts = parent.parts[3:]
        phase = next((p.removeprefix("phase-") for p in parts if p.startswith("phase-")), "main")
        ignored = {"train", "training", "evaluation", "cascade", "yolo"}
        options = [p for p in parts if p not in ignored and not p.startswith(("phase-", "eval-"))
                   and not re.fullmatch(r"s\d{4}", p)]
        variant = options[-1] if options else "ensemble" if exp == "exp-003" else "control"
    return {"experiment": exp, "phase": phase, "detector": backend, "seed": seed,
            "variant": variant, "attempt": attempt}


def identity(kind, row):
    parts = [kind, row["experiment"], row["phase"], row["detector"],
             f"s{row['seed']}" if row["seed"] is not None else "unrecorded", row["variant"]]
    if kind == "evaluation":
        parts.extend((row["split"], row["checkpoint_kind"] or "fusion"))
    if row["attempt"] is not None:
        parts.append(f"attempt-{row['attempt']:02d}")
    if not all(re.fullmatch(r"[a-z0-9][a-z0-9-]*", part) for part in parts):
        raise ValueError(f"Unexpected catalog identity: {parts}")
    return "/".join(parts)


def saved_checkpoint(config, archive, lineage, metadata, folder, files, by_job, by_path, by_source):
    checkpoint = PurePosixPath(metadata["checkpoint"])
    launch_path = f"{PurePosixPath(folder).parent}/launch.json"
    if archive and lineage["phase"] == "test":
        launch_path = "launch.json"
    receipt = json.loads(files[launch_path])["runs"][PurePosixPath(folder).name] if launch_path in files else None
    if receipt and receipt.get("training_job_id"):
        if (receipt["checkpoint"], receipt["checkpoint_sha256"]) != (str(checkpoint), metadata["checkpoint_sha256"]):
            raise ValueError(f"Evaluation launch and checkpoint differ in {folder}")
        candidates = by_job[str(receipt["training_job_id"])]
        relation = "launch_receipt"
    else:
        candidates = [by_path[str(p)] for p in checkpoint.parents if str(p) in by_path]
        relation = "training_output"
        parent = str(PurePosixPath(folder).parent)
        if not candidates and not archive:
            candidates = [by_source["", parent + "/training"]]
            relation = "exported_run_slot"
    candidates = [run for run in candidates if run["detector"] == lineage["detector"]
                  and config[run["id"]] == metadata["model_config"]
                  and checkpoint.parts[-len(run["best_path"].parts):] == run["best_path"].parts]
    if len(candidates) != 1:
        raise ValueError(f"Expected one training for {folder}, found {len(candidates)}")
    return candidates[0], relation, launch_path if receipt else None


def build():
    packages = exports(EXTRA, inventory=True)
    training, evaluations, pending, by_group = {}, {}, [], defaultdict(list)
    by_job, by_path, by_source, configs = defaultdict(list), {}, {}, {}
    for archive, files in packages.items():
        for member in sorted(files):
            if not member.endswith("/history.csv") or any(p.startswith(("preflight", "smoke"))
                                                           for p in PurePosixPath(member).parts):
                continue
            folder = str(PurePosixPath(member).parent)
            run, state = (json.loads(files[f"{folder}/{name}"]) for name in ("run.json", "status.json"))
            config = run["run"]["config"]
            row = labels(archive, member, run["run"]["backend"], config["seed"])
            key = identity("training", row)
            checkpoint = PurePosixPath(state["best_checkpoint"])
            if key in training or checkpoint.is_absolute() or ".." in checkpoint.parts or state["status"] != "complete":
                raise ValueError(f"Ambiguous or incomplete training {key}")
            checksums = {}
            if files.get(f"{folder}/best.sha256"):
                checksums["best"] = files[f"{folder}/best.sha256"].decode().strip()
            row.update(id=key, source=source(archive, folder), artifacts=available(files, folder, TRAIN_FILES),
                       split="train", checkpoint_kind="best", best_step=state["best_step"],
                       step_unit=state.get("step_unit", "epoch" if row["detector"] == "yolo" else "iteration"),
                       checkpoint_sha256=checksums, figure=f"{row['experiment']}/training/{run_id(archive, member)}/history.png")
            training[key] = row
            configs[key] = config
            internal = {**row, "best_path": checkpoint}
            by_source[archive, folder] = internal
            output = run["invocation"][run["invocation"].index("--output") + 1]
            if output in by_path:
                raise ValueError(f"Training output identity is ambiguous for {key}")
            by_path[output] = internal
            job = run["hardware"]["job_id"]
            if job:
                by_job[str(job)].append(internal)

    for archive, files in packages.items():
        for member in sorted(files):
            if not member.endswith("/predictions.json"):
                continue
            folder = str(PurePosixPath(member).parent)
            metrics_name = next(f"{folder}/{name}" for name in ("metrics.json", "metrics-ensemble.json")
                                if files.get(f"{folder}/{name}") is not None)
            meta = json.loads(files[metrics_name])
            if "backend" not in meta:
                pending.append((archive, member, folder, files, meta))
                continue
            row = labels(archive, member, meta["backend"], meta["model_config"]["seed"])
            checkpoint = meta["checkpoint_sha256"]
            linked, relation, launch = saved_checkpoint(configs, archive, row, meta, folder, files,
                                                        by_job, by_path, by_source)
            kind = meta["checkpoint_kind"]
            digests = training[linked["id"]]["checkpoint_sha256"]
            if digests.setdefault(kind, checkpoint) != checkpoint:
                raise ValueError(f"Conflicting checkpoint digests for {linked['id']}")
            row = evaluation_row(row, archive, member, folder, files, meta, kind)
            if row["id"] in evaluations:
                raise ValueError(f"Duplicate evaluation identity {row['id']}")
            row.update(checkpoint_sha256=checkpoint, training_ids=[linked["id"]], lineage=relation)
            if launch:
                row["launch"] = source(archive, launch)
            hardware = meta.get("hardware", {})
            # Allocation metadata is used for grouping in memory and omitted from both public views.
            if hardware.get("job_id"):
                allocation = (row["experiment"], row["phase"], row["split"], row["coco_sha256"],
                              hardware["job_id"], hardware.get("host"))
                by_group[allocation].append(row["id"])
            evaluations[row["id"]] = row

    for archive, member, folder, files, meta in pending:
        p = json.loads(files[f"{folder}/provenance.json"])
        inputs = {}
        for backend, original in p["inputs"].items():
            matches = [r for r in evaluations.values() if
                       (r["detector"], r["prediction_sha256"], r["checkpoint_sha256"]) ==
                       (backend, original["predictions_sha256"], original["checkpoint_sha256"])]
            match, = matches
            inputs[backend] = match
        seed, = {r["seed"] for r in inputs.values()}
        row = labels(archive, member, "ensemble", seed)
        row = evaluation_row(row, archive, member, folder, files, {**meta, **{
            "split": p["split"], "coco_sha256": p["coco_sha256"],
        }}, None)
        row.update(checkpoint_sha256=None, training_ids=[run for r in inputs.values() for run in r["training_ids"]],
                   input_evaluation_ids={backend: r["id"] for backend, r in inputs.items()}, lineage="prediction_fusion",
                   benchmark=False, exceptions=["fused_predictions_no_checkpoint", "coco_hash_in_provenance"])
        evaluations[row["id"]] = row

    joint = {}
    for members in by_group.values():
        if len(members) < 2:
            continue
        members.sort()
        first = evaluations[members[0]]
        key = "/".join(("joint", first["experiment"], first["phase"], digest(json_bytes(members))[:12]))
        joint[key] = {"experiment": first["experiment"], "phase": first["phase"], "split": first["split"],
                      "evaluations": members,
                      "trainings": sorted({r for member in members for r in evaluations[member]["training_ids"]})}
        for member in members:
            evaluations[member]["joint_evaluation_id"] = key
    return {"schema_version": 1, "dataset_revision": REVISION, "trainings": dict(sorted(training.items())),
            "evaluations": dict(sorted(evaluations.items())), "joint_evaluations": dict(sorted(joint.items())),
            "reused_controls": reused_controls(evaluations)}


def evaluation_row(row, archive, member, folder, files, meta, kind):
    row.update(split=meta["split"], checkpoint_kind=kind, source=source(archive, folder),
               artifacts=available(files, folder, EVAL_FILES), coco_sha256=meta.get("coco_sha256"),
               prediction_sha256=digest(files[member]), benchmark=meta.get("benchmark") is not None,
               gpu=meta.get("hardware", {}).get("gpu"), figure=f"{row['experiment']}/evaluation/{run_id(archive, member)}/pr.png")
    row["id"] = identity("evaluation", row)
    return row


def reused_controls(evaluations):
    references = {}
    for phase in ("b", "c", "d"):
        spec = f"configs/campaign/exp-009-{phase}.json"
        plan = json.loads((ROOT / spec).read_bytes())
        items = []
        for name, reference in plan["reference"]["arms"].items():
            match, = [r for r in evaluations.values() if r["variant"] == name and r["split"] == "valid"
                      and (r["prediction_sha256"], r["checkpoint_sha256"]) ==
                      (reference["predictions_sha256"], reference["best_sha256"])]
            items.append({"variant": name, "evaluation_id": match["id"], "training_ids": match["training_ids"]})
        references[f"exp-009/{phase}"] = {"source": spec, "inputs": items}
    return references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Compare the generated index with the committed copy")
    modes.add_argument("--write", action="store_true", help="Refresh the committed derivative")
    args = parser.parse_args()
    index = build()
    output = ROOT / "docs/results-index.json"
    contents = json_bytes(index)
    if args.check and output.read_bytes() != contents:
        parser.exit(1, "Results index is stale. Run python -m scripts.results_index --write.\n")
    if args.write:
        output.write_bytes(contents)
    print(f"{len(index['trainings'])} trainings, {len(index['evaluations'])} evaluations, "
          f"{len(index['joint_evaluations'])} joint allocations")


if __name__ == "__main__":
    main()
