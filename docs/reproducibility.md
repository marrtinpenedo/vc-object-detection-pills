# Reproducing the EXP-009 comparison

## 1. Read the archived results

Start with the [final report](../experiments/exp-009-final-optimization/final-results.md). The [test analysis directory](../experiments/exp-009-final-optimization/results/analysis/test/) contains ready-to-read figures and CSVs. The [evidence inventory](../experiments/exp-009-final-optimization/results/evidence/README.md) describes the archived predictions, deployment packages, validation records, hashes and SLURM receipts. Browsing these artifacts requires no local setup. The [results index](results-index.md) maps runs to their archived evidence and revised figures.

## 2. Replay the final test on CPU

Use Bash, GNU coreutils, and a dedicated Python 3.11 environment. From the repository root, install the evaluation dependencies with `uv`:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r configs/requirements-cpu-evaluation.txt
```

With a fresh Python 3.11 environment created using `python3.11 -m venv .venv`, the equivalent install command is `.venv/bin/python -m pip install -r configs/requirements-cpu-evaluation.txt`. The repository's `pyproject.toml` and `uv.lock` cover the exploratory notebook workflow. The evaluation requirements pin NumPy, pycocotools, Pillow, Matplotlib and PyYAML to the replay versions. Hugging Face Hub is used by the optional downloader.

Download and validate the [pinned dataset revision](https://huggingface.co/datasets/Francesco/pills-sxdht/tree/f599e8469b24e0474723fed566bca04c59c477f0) with the existing script. It stores the data in the ignored directory `data/pills-sxdht/`.

```bash
.venv/bin/python scripts/download_dataset.py
```

Run the replay:

```bash
PILLS_PYTHON=.venv/bin/python bash scripts/replay_exp009_test.sh
```

For an existing dataset copy, set `PILLS_DATASET` to its root. Relative paths in `PILLS_DATASET` and `PILLS_PYTHON` are resolved from the repository root. An annotation-only copy needs the original `test/_annotations.coco.json` with its exact archived bytes. The evaluator checks the original annotation hash and the reconstructed COCO hash. The photos are optional and used to regenerate the error panel when their hashes match.

The command verifies the archive SHA-256 inventory, imports phase C's snapshot and manifest and the final-test predictions, and runs the existing EXP-009 analyzer with the frozen validation selection and final SLURM receipt. It writes into a new ignored directory under `results/exp009-test-replay.*/test/`. Compare `resumen.csv` with the [archived metrics CSV](../experiments/exp-009-final-optimization/results/analysis/test/resumen.csv). The replay scores the archived boxes and recalculates the A100 timing summaries from stored samples. It requires no model weights, CUDA, Ultralytics or Detectron2.

To regenerate phases A–D and rederive the checkpoint selection as well, use the [full evidence replay](../experiments/exp-009-final-optimization/results/evidence/README.md#reproducción-local). That procedure needs the original annotations for validation and test.

For the baselines and EXP-001–009, [regenerate the 345-figure catalog](evaluation-figures.md#reproduce-the-catalog-on-cpu) or use its `--verify-only` mode to replay all 95 evaluation exports with annotation files alone. The derived catalog uses separate output directories and leaves the archived figures available for comparison.

The [CPU workflow](../.github/workflows/cpu.yml) checks the result index, local links, shell and Python syntax, evidence hashes and compatible tests. Tests that require an optional local dataset or unavailable tooling report their skip reasons. With a local dataset and the CPU environment active, run `python -m unittest discover -s tests -v` from the repository root to exercise the applicable dataset checks.

## 3. Retrain and evaluate on GPU

The [CESGA guide](cesga.md#entornos-y-dependencias) documents the two model-specific environments, data preparation, pretrained weights and SLURM launchers for FinisTerrae III. It uses Python 3.11, PyTorch 2.5.1 with CUDA 12.1, Ultralytics 8.3.161 for YOLOv10-S and Detectron2 0.6 at a pinned commit for Cascade R-CNN. Start with the [baseline protocol](../experiments/baseline/README.md#i-protocolo-experimental-en-finisterrae-iii) and follow the [EXP-009 campaign](../experiments/exp-009-final-optimization/README.md) for the final recipes. Use your own cluster account and storage paths.

The [historical final evaluation procedure](../experiments/exp-009-final-optimization/final-evaluation.md#reproducción-del-despliegue-histórico) records the original checkpoint paths and hashes. The [new-account workflow](../experiments/exp-009-final-optimization/final-evaluation.md#ejecución-nueva-desde-otra-cuenta) uses configurable roots and generates its own validation selection and SLURM receipts. Repeating inference with those checkpoints requires authorized access to the exact weight files. A fresh training run would produce its own weights and metrics. The historical benchmark used both original checkpoints in the same A100 assignment.
