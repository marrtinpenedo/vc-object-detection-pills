# Evaluation and diagnostic figures

## Held-out test errors

The boxes follow the archived assignments at score ≥ 0.25 and IoU ≥ 0.50. The key records the class and prediction score for each TP and FP. An FN is identified by its ground-truth class. The labels use image IDs from the fixed test split. [Source error table](../experiments/exp-009-final-optimization/results/analysis/test/errores_operativos.csv) · [Historical panel](../experiments/exp-009-final-optimization/results/analysis/test/errores_operativos.png)

| Case | Annotated image |
| --- | --- |
| Cascade R-CNN · class confusion | [Image 18](assets/issue-5/test-error-1.png) |
| Cascade R-CNN · class confusion | [Image 28](assets/issue-5/test-error-3.png) |
| YOLOv10-S · duplicate detection | [Image 3](assets/issue-5/test-error-4.png) |

Photos by Mohamed Attia, provided by Roboflow through [Roboflow 100](https://universe.roboflow.com/roboflow-100/pills-sxdht) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Martín Rodríguez Penedo and Santiago Pereira Olmeda added the detection overlays.

The [source table](../experiments/exp-009-final-optimization/results/analysis/test/errores_operativos.csv) includes all four errors, including the Cascade R-CNN localization error omitted from this gallery.

## Before and after

| Diagnostic | Historical figure | Revised figure |
| --- | --- | --- |
| EXP-009 · Exact overlap through IoU 0.80 | [AP by IoU](../experiments/exp-009-final-optimization/results/analysis/test/ap_por_iou.png) | [AP by IoU with the overlapping range marked](assets/issue-5/test-ap-by-iou.png) |
| EXP-009 · Class support | [Test AP by class](../experiments/exp-009-final-optimization/results/analysis/test/ap_por_clase.png) | [Test AP with annotation counts](assets/issue-5/test-ap-by-class.png) |
| EXP-009 · Coincident precision–recall curves | [Final projection with the archived PR PNGs](../experiments/exp-009-final-optimization/results/evidence/exp009-final-test-projection.tar.xz) | [YOLOv10-S test PR grouped by exact equality](assets/issue-5/test-yolo-pr.png) |
| EXP-007 · Freeze-25, seed 2028 | [Training history](../experiments/exp-007-yolo-staged-transfer/results/phase-c/s2028/freeze-25/train/training.png) | [Internal history and common reevaluation](assets/issue-5/freeze-25-s2028.png) |
| EXP-009 · Duplicate prediction over a TP | [Test error panel](../experiments/exp-009-final-optimization/results/analysis/test/errores_operativos.png) | [Numbered boxes and separate labels](assets/issue-5/test-error-4.png) |
| EDA · Crowded log ticks and size key | [Notebook output](../notebooks/01_eda.ipynb) | [Annotation geometry](assets/issue-5/eda-geometry.png) |

## Reproduce the catalog on CPU

The full catalog contains 345 figures. The comparison above links a small published selection. The complete set is generated locally from archived evidence.

Use the [evaluation environment and pinned dataset](reproducibility.md#2-replay-the-final-test-on-cpu) from the repository root. Supply a new output directory. With all three source annotation files, `--verify-only` replays the metrics and writes the evaluation index and `--annotations-only` also draws the numeric figures. Full generation verifies each source photo against the archived dataset manifest.

```bash
.venv/bin/python -m scripts.evaluation_figures \
  --dataset data/pills-sxdht \
  --output results/evaluation-figures
```

The generated directories group figures by experiment. `evaluations.tsv` records prediction, annotation, PR and assignment digests. `histories.tsv` identifies the archived CSV for each individual history. `photos.tsv` maps each historical example to its predictions, image ID, operating-point counts and derivative. `coincident-history-segments.tsv` records the memberships of coincident trajectories in the campaign overview histories. The thinner dashed lines mark the first unfrozen epoch and diamonds mark the training run's internal best value.

The two PR panels use IoU 0.50 and 0.75. The CPU replay checks the complete archived precision tensor projection across all ten IoUs. The EXP-007 common reevaluation point comes from the same archived best checkpoint and is displayed separately from the internal epoch series. Its cause remains undetermined. [EXP-007 evidence](../experiments/exp-007-yolo-staged-transfer/findings.md#auditoría-de-la-discrepancia-en-freeze-25-semilla-2028)

## Catalog by experiment

The paths below are relative to the generated catalog. Use the [canonical results index](results-index.md) to find a particular run's `figure` and its archived source. The experiments retain their original figures as historical evidence.

### Baseline

See `baseline/training/{cascade,yolo}/history.png` for the individual histories and `baseline/evaluation/` for validation PR curves.

### EXP-001

See `exp-001/history-yolo.png` and `exp-001/late-validation-loss.png` for the learning-rate runs and late losses.

### EXP-002

See `exp-002/ap-by-class.png`, `exp-002/history-{cascade,yolo}.png` and `exp-002/photometry-preview-{1,2}.png` for the effects by class, training histories and annotated recipe previews.

### EXP-003

See `exp-003/evaluation/ensemble/pr.png` for validation PR. The index links it to the two EXP-002 input exports.

### EXP-004

See `exp-004/history-yolo.png`, `exp-004/late-validation-loss.png`, `exp-004/ap-by-class.png` and the shared `exp-004-005/map-by-condition.png`.

### EXP-005

See `exp-005/history-cascade.png`, `exp-005/ap-by-class.png` and the shared `exp-004-005/map-by-condition.png`.

### EXP-006

See `exp-006/history-yolo.png` for the warm-up comparison, with the early diagnostic window and coincident learning rates marked.

### EXP-007

See `exp-007/freeze-duration.png`, `exp-007/frozen-prefix.png` and `exp-007/history-phase-*-s*.png`. The [freeze-25, seed 2028 diagnostic](assets/issue-5/freeze-25-s2028.png) distinguishes internal training metrics and common validation reevaluation.

### EXP-008

See `exp-008/map-by-budget.png` and `exp-008/thaw-window-{30,100}.png` for both budgets and the transition.

### EXP-009

See `exp-009/history-a.png`, `exp-009/phase-{b,c,d}-*.png` and `exp-009/validation-selection.png`. For test, start with [AP by IoU](assets/issue-5/test-ap-by-iou.png), [AP by class](assets/issue-5/test-ap-by-class.png), [YOLO PR](assets/issue-5/test-yolo-pr.png) and the [operating-point examples](#held-out-test-errors).

## Issue #5 coverage

Paths in this table are relative to the generated catalog unless a published figure is linked above.

| Finding | Figure or verification |
| --- | --- |
| V01 | `*/evaluation/**/pr.png` groups identical curves and identifies support, detector, split and run. The two test panels each have seven identical supported curves. |
| V02 | `photos.tsv` connects the audited examples to numbered, collision-checked callouts. TP and FP show class and score. FN shows the annotation class. |
| V03 | `baseline/training/cascade/history.png` separates total, RPN and ROI losses. The horizontal axis uses recorded iterations and the best point is marked. |
| V04 | `baseline/training/yolo/history.png` separates train and validation losses, keeps the classification peak at epoch 2 and marks the best point. |
| V05 | `exp-001/history-yolo.png` identifies the epochs 1–5 diagnostic window and best points. `exp-001/late-validation-loss.png` makes the post-window losses visible. |
| V06 | `exp-002/ap-by-class.png` includes the full −80 pp case and a ±10 pp detail, with validation support. The histories separate the detectors’ loss quantities. A YOLO detail isolates validation losses after epoch 5. |
| V07 | `exp-002/photometry-preview-{1,2}.png` splits the existing recipe demonstration into two four-row blocks with repeated column headings and attribution. |
| V08 | `exp-00{4,5}/ap-by-class.png` uses identical diverging scales and labels each class with its validation support. |
| V09 | The histories for EXP-004, EXP-005 and EXP-008 identify coincident segments, place keys outside data and scale positive losses logarithmically. EXP-004 also shows late validation loss in detail. |
| V10 | `exp-004-005/map-by-condition.png` puts the shared legend and detector names outside the bars. The archived factorial effects remain available. |
| V11 | `exp-006/history-yolo.png` shows positive loss ticks, overlapping LR segments and the diagnostic window. |
| V12 | `exp-007/history-phase-*-s*.png` identifies exact overlaps, internal best points and the first unfrozen epoch across the available runs. |
| V13 | `exp-007/freeze-duration.png` shows the common reevaluation, the sample SD and the score/IoU for precision and recall. |
| V14 | `exp-007/frozen-prefix.png` represents six coincident arms as one trace per matching seed and quantity in epochs 1–5. |
| V15 | `exp-007/training/phase-c/s2028/freeze-25/history.png` plots the internal trajectory and compares 83.857% internal with 78.232% common mAP separately. Internal epoch-30 boxes and PR are unavailable. |
| V16 | `exp-008/map-by-budget.png` has an external key. The 30- and 100-epoch thaw plots share a validation scale across both budgets and label the transition. |
| V17 | `exp-009/history-a.png` aligns the scales by metric across the two recipes. `thaw-window-a.png` identifies exact overlaps and the first unfrozen epoch. |
| V18 | `exp-009/phase-b-{validation,history}.png` separates the reevaluation and training views. `phase-c-{abc,def}.png` gives each recipe a panel with seed, best and thaw keys. |
| V19 | `exp-009/phase-d-{validation,history}.png` labels all three seeds consistently and leaves the 88.8% label clear of the legend. |
| V20 | `exp-009/validation-{selection,contrasts}.png` identifies the seeds with different symbols and places the keys outside the plots. |
| V21 | `exp-009/test-ap-by-class.png` includes annotation counts and shows undefined AP for Ibuphil 600 mg. The archived speed and validation-to-test figures remain in use. |
| V22 | `exp-009/test-ap-by-iou.png` identifies the exact common range from IoU 0.50 to 0.80. |
| V23 | The four `exp-009/test-error-*.png` cards give the test errors enough space and include the TP, the error, class and scores. |
| V24 | `eda/geometry.png` uses fixed, spaced log ticks and an external key. The notebook and its saved output are retained. The interactive cells still require Jupyter execution to construct widget state. |
