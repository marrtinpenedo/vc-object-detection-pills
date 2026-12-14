"""Simulate an EXP-009 launch, collection and selection in independent account layouts."""
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import campaign as engine
from scripts.baseline_data import read_json, sha256, write_json
from scripts.campaign_analysis.import_results import import_results
from scripts.exp009_followup import portable, selection

confirmation = import_module("experiments.exp-009-final-optimization.confirmation")


class PortableCampaignTest(unittest.TestCase):
    def setUp(self):
        shelf = TemporaryDirectory()
        self.addCleanup(shelf.cleanup)
        self.root = Path(shelf.name)
        self.bundle = self.root / "portable.tar.gz"
        portable.bundle(self.bundle)

    def inputs(self, folder):
        runtime, work = folder / "checkout", folder / "lab work"
        runtime.mkdir(parents=True)
        with tarfile.open(self.bundle) as archive:
            archive.extractall(runtime, filter="data")
        data = work / "data/pills-prepared"
        (data / "coco").mkdir(parents=True)
        for split in ("valid", "test"):
            write_json(data / f"coco/{split}.json", {"fixture": split})
        write_json(data / "manifest.json", {"files": {"coco/test.json": sha256(data / "coco/test.json")}})
        for path in portable.PLANS.values():
            path = runtime / path
            plan = read_json(path)
            plan["dataset_manifest_sha256"] = sha256(data / "manifest.json")
            plan["valid_coco_sha256"] = sha256(data / "coco/valid.json")
            for backend, spec in plan["weights"].items():
                weights = work / spec["path"]
                weights.parent.mkdir(exist_ok=True)
                weights.write_text(f"initial {backend}")
                spec["sha256"] = sha256(weights)
            write_json(path, plan)
        snapshot = read_json(runtime / "snapshot.json")
        snapshot["sha256"] = {name: sha256(runtime / name) for name in snapshot["sha256"]}
        write_json(runtime / "snapshot.json", snapshot)
        envs = folder / "different envs"
        for backend in ("cascade", "yolo"):
            python = envs / backend / "bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
        return runtime, work, envs

    def simulate_results(self, root, scheduler):
        ledger = read_json(root / "jobs.json")
        manifest = read_json(root / "manifest.json")
        for node, attempts in ledger.items():
            entry = attempts[-1]
            job_id = entry["id"]
            attempt = engine.attempt_dir(root, node, entry["attempt"])
            write_json(attempt / "done.json", {"job_id": job_id, "snapshot_sha256": entry["snapshot_sha256"]})
            scheduler[job_id][1] = "COMPLETED"
            stage = manifest["nodes"][node]["stage"]
            if stage != "eval":
                continue
            backend = manifest["nodes"][node]["backend"]
            arm = manifest["nodes"][node]["condition"]
            train_ref = ledger[f"train-{arm}"][-1]
            train = engine.attempt_dir(root, f"train-{arm}", train_ref["attempt"]) / "training"
            checkpoint = train / ("weights/best.pt" if backend == "yolo" else "best/model_best.pth")
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_text(f"synthetic checkpoint {train_ref['id']} for {arm}")
            config = manifest["recipes"][arm]
            versions = {key: "synthetic" for key in (*confirmation.NUMERICAL_PACKAGES, "detectron2")}
            score = .70 + (config["seed"] - 2026) * .01
            write_json(train / "run.json", {"hardware": {"job_id": train_ref["id"], "python": "3.11.18"},
                                            "run": {"backend": backend, "config": config}, "packages": versions})
            write_json(train / "status.json", {"status": "complete", "best_checkpoint": str(checkpoint.relative_to(train)),
                                               "best_step": 30 if backend == "yolo" else 30 * 79})
            (attempt / "evaluation").mkdir()
            write_json(attempt / "evaluation/metrics.json", {
                "map": score, "model_config": config, "packages": versions,
                "per_class": [{"name": "pink", "ap": score}, {"name": "Ibuphil 600 mg", "ap": score}],
                "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                "split": "valid", "checkpoint_kind": "best", "backend": backend, "hardware": {"job_id": job_id, "python": "3.11.18"},
                "dataset_manifest_sha256": manifest["plan"]["dataset_manifest_sha256"],
                "coco_sha256": manifest["plan"]["valid_coco_sha256"],
            })

    def score_stub(self, root, manifest, snapshots, ledger, states, condition, truth, splits, **options):
        name, backend = condition["name"], condition["backend"]
        job = ledger[f"eval-{name}"][-1]
        scores = read_json(engine.attempt_dir(root, f"eval-{name}", job["attempt"]) / "evaluation/metrics.json")
        seed = scores["model_config"]["seed"]
        return {"values": {"map": scores["map"], selection.SENSITIVITY: scores["map"], "best_epoch": 30},
                "effective": {"args": {"seed": seed}} if backend == "yolo" else {"SEED": seed},
                "packages": {stage: scores["packages"] for stage in ("training", "evaluation")},
                "audit": {"checkpoint_path": scores["checkpoint"], "checkpoint_sha256": scores["checkpoint_sha256"],
                          "training_hardware": scores["hardware"], "evaluation_hardware": scores["hardware"]}}

    def exercise(self, folder, base_job):
        runtime, work, envs = self.inputs(folder)
        scheduler = {}

        def sbatch(command, **kwargs):
            self.assertEqual(kwargs["cwd"], runtime)
            self.assertIn("--export=NONE", command)
            job = str(base_job + len(scheduler))
            name = next(arg.split("=", 1)[1] for arg in command if arg.startswith("--job-name="))
            scheduler[job] = [name, "PENDING"]
            return subprocess.CompletedProcess(command, 0, stdout=f"{job}\n", stderr="")

        def accounting(command, **kwargs):
            ids = command[command.index("-j") + 1].split(",")
            return "".join(f"{j}|{scheduler[j][0]}|{scheduler[j][1]}|0:0\n" for j in ids)

        imports = folder / "offline imports"
        imports.mkdir()
        original = {key: getattr(engine, key) for key in ("deployment", "graph", "condition_config", "train")}
        with patch.object(engine, "REPO", runtime), patch.dict(os.environ, {"PILLS_WORK": str(work), "PILLS_ENVS": str(envs)}), \
                patch("subprocess.run", side_effect=sbatch), patch("subprocess.check_output", side_effect=accounting), \
                patch.object(engine, "job_states", side_effect=lambda ledger: {k: v[1] for k, v in scheduler.items()}):
            run_id = portable.initialize(work)
            cohort = portable.cohort_root(work, run_id)
            with self.assertRaises(FileNotFoundError):
                portable.launch(work, run_id, "C", retry=False)
            for phase in ("A", "B", "C", "008", "D"):
                with patch.multiple(engine, **original):
                    portable.launch(work, run_id, phase, retry=False)
                root = cohort / phase.lower()
                manifest = read_json(root / "manifest.json")
                self.assertEqual(manifest["execution"]["run_id"], run_id)
                self.assertEqual(manifest["interpreters"][portable.BACKEND[phase]],
                                 str(envs / portable.BACKEND[phase] / "bin/python"))
                self.simulate_results(root, scheduler)
                _, accepted = portable.live_phase(root, phase, run_id, manifest["snapshot_sha256"])
                output = folder / f"{phase}.tar.gz"
                engine.collect(root, output, accounting=portable.allocation_receipt(accepted))
                import_results(output, imports / phase.lower())
            record_dir = folder / "selection"
            with patch("scripts.campaign_analysis.analyze.evaluate_condition", side_effect=self.score_stub), \
                    patch("scripts.campaign_analysis.analyze.load_dataset", return_value=({}, {"train": {"images": 316}})), \
                    patch.object(confirmation.followup, "verify_composed_smoke"):
                selection.select(imports, folder / "raw", record_dir)
            receipt = read_json(record_dir / "selection.json")
            runs, output = selection.resolve_final(receipt, work, "final-first")
            self.assertEqual([backend for backend, _ in runs], ["cascade", "yolo"])
            self.assertEqual(output, cohort / "final-first")
            self.assertNotIn(str(work), (record_dir / "selection.json").read_text())
            self.assertEqual(receipt["candidates"]["yolo"]["recipe"]["seed"], 2027)
            self.assertEqual(receipt["candidates"]["cascade"]["recipe"]["seed"], 2027)
            if base_job == 30000:
                # Swap in the valid best checkpoint from the same recipe and seed 2028.
                # All hashes, paths, scores, versions and receipts describe that other run.
                snapshot = receipt["snapshot_sha256"]
                phase_root = cohort / "c"
                same_manifest, accepted = portable.live_phase(phase_root, "C", run_id, snapshot)
                alternate = "a-s2028"
                result = self.score_stub(phase_root, same_manifest, None, read_json(phase_root / "jobs.json"),
                                         None, {"name": alternate, "backend": "yolo"}, None, None)
                coherent = read_json(record_dir / "selection.json")
                coherent["candidates"]["yolo"] = selection.candidate(
                    work, run_id, "C", alternate, {"root": phase_root, "manifest": same_manifest,
                                                    "accepted": accepted}, result)
                with self.assertRaisesRegex(ValueError, "regla de selección"):
                    selection.resolve_final(coherent, work, "final-substitution")
                invalid = read_json(record_dir / "selection.json")
                invalid["candidates"]["yolo"]["jobs"]["training"]["id"] = "12345"
                with self.assertRaisesRegex(ValueError, "ID de trabajo"):
                    selection.resolve_final(invalid, work, "final-foreign")
                invalid = read_json(record_dir / "selection.json")
                invalid["candidates"]["yolo"]["checkpoint"] = "/outside/old.pt"
                with self.assertRaisesRegex(ValueError, "ruta relativa"):
                    selection.resolve_final(invalid, work, "final-foreign")
                with self.assertRaisesRegex(ValueError, "selección nueva"):
                    selection.resolve_final({"status": "pendiente_sha256_fisico"}, work, "final-foreign")
                with self.assertRaisesRegex(ValueError, "nombre nuevo"):
                    selection.resolve_final(receipt, work, "../output")
                _, chosen = runs[0]
                (chosen / "best/model_best.pth").write_text("different bytes")
                with self.assertRaisesRegex(ValueError, "Checkpoint"):
                    selection.resolve_final(receipt, work, "final-tampered")
        return work, receipt

    def test_two_roots_and_no_legacy_or_cross_cohort_receipts(self):
        first_work, first = self.exercise(self.root / "account one", base_job=30000)
        second_work, second = self.exercise(self.root / "account two", base_job=40000)
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertNotEqual(first["candidates"]["yolo"]["jobs"]["training"]["id"],
                            second["candidates"]["yolo"]["jobs"]["training"]["id"])
        with self.assertRaises(FileNotFoundError):
            selection.resolve_final(first, second_work, "final-foreign")
        with self.assertRaises(FileNotFoundError):
            selection.resolve_final(second, first_work, "final-foreign")

    def test_worker_shell_uses_manifest_interpreter_without_root_environment(self):
        folder = self.root / "simulated worker"
        runtime, work, _ = self.inputs(folder)
        commands = folder / "commands"
        commands.mkdir()
        module = commands / "module"
        module.write_text("#!/bin/bash\nexit 0\n")
        module.chmod(0o755)
        interpreter = folder / "recorded python"
        interpreter.write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\n")
        interpreter.chmod(0o755)
        root = work / "phase C"
        root.mkdir()
        write_json(root / "manifest.json", {"interpreters": {"yolo": str(interpreter)},
                                           "execution": {"mode": portable.NEW}})
        result = subprocess.run(
            ["bash", str(runtime / "slurm/campaign.sh"), "job", str(work), "yolo", str(root), "train-a-s2027", "1"],
            cwd=folder, env={"PATH": f"{commands}:{os.environ['PATH']}", "SLURM_SUBMIT_DIR": str(runtime),
                             "SLURM_JOB_ID": "818"}, text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            "-m", "scripts.exp009_followup.portable", "job", str(work), "yolo", str(root), "train-a-s2027", "1",
        ])

    def test_package_recipe_templates_exclude_historical_receipts(self):
        with tarfile.open(self.bundle) as archive:
            for phase in ("B", "C", "D"):
                with archive.extractfile(portable.PLANS[phase].as_posix()) as source:
                    plan = json.load(source)
                self.assertNotIn("snapshot_sha256", plan["reference"])
                for row in plan["reference"]["arms"].values():
                    self.assertLessEqual(row.keys(), {"condition", "config", "phase"})
