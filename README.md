# Pharmaceutical Pill Detection — YOLOv10-S vs. Cascade R-CNN

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![YOLOv10](https://img.shields.io/badge/YOLOv10-E34F26?style=for-the-badge&logo=ultralytics&logoColor=white) ![Detectron2](https://img.shields.io/badge/Detectron2-1264A3?style=for-the-badge) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white) ![Slurm](https://img.shields.io/badge/Slurm-0B6A89?style=for-the-badge)

[Leer en español](README.es.md) · [Final report](experiments/exp-009-final-optimization/final-results.md) · [Reproduce the results](docs/reproducibility.md)

**Stack** · Python · PyTorch · Ultralytics · Detectron2 · OpenCV · SLURM · CUDA · COCO API

## Project overview

This academic computer vision project compares two COCO-pretrained object detectors on eight pill classes: one-stage YOLOv10-S and two-stage Cascade R-CNN. It was developed for the Bachelor's Degree in Artificial Intelligence at the University of Santiago de Compostela (USC), using the FinisTerrae III supercomputer at the Galicia Supercomputing Center (CESGA). The comparison measures detection quality, localization and inference speed under a shared evaluation protocol.

<img src="docs/assets/exp009-cascade-test-example.jpg" width="360" alt="Cascade R-CNN correctly detects a round pink pill. The green box is the model prediction.">

Cascade R-CNN true positive on held-out EXP-009 test image 3. The photo and the test error-panel images are by Mohamed Attia, provided by Roboflow through [Roboflow 100](https://universe.roboflow.com/roboflow-100/pills-sxdht) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project authors added the detection and annotation overlays.

## Key results

**Cascade R-CNN leads by 2.17 percentage points in COCO mAP. YOLOv10-S delivers 2.72× the throughput.** Both recovered all 47 annotated pills in the held-out split of **45 images**.

| Model | COCO mAP | Precision | Recall | Mean latency | FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv10-S | 89.71% | 97.92% | 100% | 10.74 ms | 93.09 |
| Cascade R-CNN | 91.89% | 94.00% | 100% | 29.24 ms | 34.20 |

COCO mAP averages bounding-box AP over IoU 0.50–0.95. Precision and recall use score ≥ 0.25 and IoU ≥ 0.50. Both checkpoints were selected on validation before test. Latency was measured sequentially on the same NVIDIA A100 PCIe (40 GB), in FP32 at batch size 1 and nominal size 640. Each detector used 20 warm-up passes and 100 timed runs on the same 16 decoded test images. Timing includes pre-processing and the return of detections to CPU. FPS is the inverse of mean latency. [Final report](experiments/exp-009-final-optimization/final-results.md) · [Metrics CSV](experiments/exp-009-final-optimization/results/analysis/test/resumen.csv)

## Visual results

![AP by IoU threshold. Both detectors have perfect AP through IoU 0.80. YOLOv10-S leads at 0.85 and Cascade R-CNN leads at 0.90 and 0.95.](docs/assets/issue-5/test-ap-by-iou.png)

![A100 speed comparison. YOLOv10-S averages 10.74 ms and 93.09 FPS, while Cascade R-CNN averages 29.24 ms and 34.20 FPS.](experiments/exp-009-final-optimization/results/analysis/test/velocidad_test.png)

[Test error cases](docs/evaluation-figures.md#held-out-test-errors) · [AP by class and support](docs/assets/issue-5/test-ap-by-class.png) · [Per-class CSV](experiments/exp-009-final-optimization/results/analysis/test/por_clase.csv) · [Regenerate the 345-figure catalog](docs/evaluation-figures.md#reproduce-the-catalog-on-cpu)

## Experimental methodology

```mermaid
flowchart LR
    A["Pinned dataset and fixed splits"] --> B["Two COCO-pretrained baselines"]
    B --> C["EXP-001–009: train and compare on validation"]
    C --> D["Freeze checkpoints and evaluation protocol"]
    D --> E["Held-out test: COCO metrics, latency and errors"]
```

The two [baselines](experiments/baseline/README.md) fine-tuned YOLOv10-S and Cascade R-CNN (ResNet-50 with FPN) without data augmentation. Nine campaigns then tested changes on the fixed validation split.

| Campaign | Question |
| --- | --- |
| [EXP-001](experiments/exp-001-yolo-lr/) | How does the initial learning rate affect YOLOv10-S? |
| [EXP-002](experiments/exp-002-photometric/) | How does photometric augmentation affect each detector? |
| [EXP-003](experiments/exp-003-ensemble/) | Does ensembling the two detectors improve archived validation predictions? |
| [EXP-004](experiments/exp-004-yolo-factorial/) · [EXP-005](experiments/exp-005-cascade-geometric/) | How do training duration and affine augmentation interact? EXP-004 also isolates Mosaic in YOLOv10-S. |
| [EXP-006](experiments/exp-006-yolo-warmup/) | What changes when YOLOv10-S warm-up duration varies at a fixed initial learning rate? |
| [EXP-007](experiments/exp-007-yolo-staged-transfer/) · [EXP-008](experiments/exp-008-cascade-freezing/) | How does staged fine-tuning compare with a backbone kept unfrozen or frozen throughout? |
| [EXP-009](experiments/exp-009-final-optimization/) | Which combinations hold up across validation seeds, and how do the selected checkpoints compare on test? |

EXP-009 applied the pre-specified median-seed rule after comparing validation runs. It selected **YOLOv10-S with 80 frozen epochs, affine augmentation and Mosaic** (seed 2027, best epoch 97), and the **100-epoch Cascade R-CNN control** (seed 2027, best epoch 34). The held-out evaluation scored the two frozen checkpoints and analyzed unmatched detections and per-class AP. [Experiment index](experiments/README.md) · [Training and evaluation index](docs/results-index.md) · [Checkpoint selection and test protocol](experiments/exp-009-final-optimization/final-evaluation.md)

## Main findings

- **Localization.** Cascade R-CNN gained 10.47 points of AP at IoU 0.90 and 14.54 at 0.95, which explains its overall mAP lead. YOLOv10-S led at IoU 0.85. [AP by IoU CSV](experiments/exp-009-final-optimization/results/analysis/test/ap_por_iou.csv)
- **Operating errors.** YOLOv10-S produced one duplicate detection. Cascade R-CNN produced two class confusions and one box with zero overlap. All four images also contained a correct detection. [Error analysis CSV](experiments/exp-009-final-optimization/results/analysis/test/errores_operativos.csv)
- **Validation evidence.** The three-seed comparison supported the affine-plus-Mosaic recipe with backbone freezing for YOLOv10-S. The photometric gains appeared only in the exploratory runs. The Cascade controls led their frozen variants in validation. [EXP-009 findings](experiments/exp-009-final-optimization/findings.md) · [EXP-008 findings](experiments/exp-008-cascade-freezing/findings.md)

## Reproducibility

1. **Read the archived results.** The final report, tables, figures, predictions and provenance records are available in the repository. [Final report](experiments/exp-009-final-optimization/final-results.md) · [Evidence archive](experiments/exp-009-final-optimization/results/evidence/)
2. **Recompute the metrics on CPU.** With the original COCO test annotations and the separate Python 3.11 evaluation environment, run `PILLS_PYTHON=.venv/bin/python bash scripts/replay_exp009_test.sh`. This checks the archived predictions, reproduces the COCO and operating-point metrics, and recalculates latency summaries from the recorded GPU timings. [CPU setup and data instructions](docs/reproducibility.md#2-replay-the-final-test-on-cpu)
3. **Retrain and evaluate on GPU.** The reference procedure uses separate YOLO and Detectron2 environments on FinisTerrae III, versioned configurations and SLURM. [CESGA setup](docs/cesga.md) · [EXP-009 training and evaluation](docs/reproducibility.md#3-retrain-and-evaluate-on-gpu)

The dataset is [`Francesco/pills-sxdht` at revision `f599e8469b24e0474723fed566bca04c59c477f0`](https://huggingface.co/datasets/Francesco/pills-sxdht/tree/f599e8469b24e0474723fed566bca04c59c477f0). [Pinned downloader](scripts/download_dataset.py)

## Repository structure

| Path | Contents |
| --- | --- |
| [`experiments/`](experiments/) | Baselines, nine campaigns, final report and archived experimental evidence |
| [`configs/`](configs/) · [`slurm/`](slurm/) | Training recipes, dependency constraints and cluster launchers |
| [`scripts/`](scripts/) · [`tests/`](tests/) | Dataset preparation, training, shared COCO evaluation and verification |
| [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) · [`docs/`](docs/) | Exploratory analysis and operational documentation |

## Limitations

Ibuphil 600 mg has zero annotations in test. Its AP is undefined and COCO mAP averages the seven supported classes. The comparison reflects one fixed set of 45 images and one selected checkpoint per model. Validation used multiple training seeds on the same split. Results for other split seeds and other training seeds on test remain unknown. Clinical and industrial performance remain unvalidated. This is academic work and carries no pharmaceutical certification. [Limitations and validation-to-test comparison](experiments/exp-009-final-optimization/final-results.md#validación-frente-a-test)

## Authors and acknowledgements

- **Martín Rodríguez Penedo** · [GitHub](https://github.com/marrtinpenedo)
- **Santiago Pereira Olmeda** · [GitHub](https://github.com/santipereeira)

Academic project at USC, with computing infrastructure provided by CESGA. Thanks to Mohamed Attia, the Roboflow 100 dataset contributors, and the maintainers of YOLOv10, Ultralytics, Detectron2 and the COCO evaluation tools. [Roboflow 100 benchmark](https://arxiv.org/abs/2211.13523) · [Original repository](https://github.com/marrtinpenedo/vc-object-detection-pills)
