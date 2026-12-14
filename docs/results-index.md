# Results index

The [JSON index](results-index.json) covers the 84 archived training histories and 95 evaluation exports across the baselines and EXP-001–009. It links each result to the original evidence and to a path in the [regenerated figure catalog](evaluation-figures.md#reproduce-the-catalog-on-cpu). Browse the experiment reports for methodology and findings.

| Experiment | Training histories | Evaluations | Revised figures |
| --- | ---: | ---: | --- |
| [Baseline](../experiments/baseline/) | 2 | 2 | [Baseline](evaluation-figures.md#baseline) |
| [EXP-001](../experiments/exp-001-yolo-lr/) | 6 | 6 | [EXP-001](evaluation-figures.md#exp-001) |
| [EXP-002](../experiments/exp-002-photometric/) | 4 | 4 | [EXP-002](evaluation-figures.md#exp-002) |
| [EXP-003](../experiments/exp-003-ensemble/) | 0 | 1 | [EXP-003](evaluation-figures.md#exp-003) |
| [EXP-004](../experiments/exp-004-yolo-factorial/) | 5 | 5 | [EXP-004](evaluation-figures.md#exp-004) |
| [EXP-005](../experiments/exp-005-cascade-geometric/) | 4 | 4 | [EXP-005](evaluation-figures.md#exp-005) |
| [EXP-006](../experiments/exp-006-yolo-warmup/) | 2 | 2 | [EXP-006](evaluation-figures.md#exp-006) |
| [EXP-007](../experiments/exp-007-yolo-staged-transfer/) | 21 | 29 | [EXP-007](evaluation-figures.md#exp-007) |
| [EXP-008](../experiments/exp-008-cascade-freezing/) | 8 | 8 | [EXP-008](evaluation-figures.md#exp-008) |
| [EXP-009](../experiments/exp-009-final-optimization/) | 32 | 34 | [EXP-009](evaluation-figures.md#exp-009) |

## Record layout and lineage

- Training and evaluation IDs use experiment, phase, detector, seed and variant. Evaluation IDs add the split and checkpoint kind. An attempt suffix is used when an archived attempt is known. A JSON `null` means the archive did not record an explicit attempt. These identifiers describe archived result slots and work independently of the original account and filesystem layout.
- `source.path` is relative to the repository. When `source.member` is present, the path names an archive and the member identifies the original result directory within it. `artifacts` lists the available files there. `figure` is relative to the chosen generated catalog directory.
- `training_ids` links evaluations to existing trainings. In EXP-007, phase C reevaluates eight checkpoints from earlier phases. In EXP-009, `reused_controls` links phases B, C and D to their archived reference evaluations. Both final test evaluations link to the validation-selected training. EXP-003 lists its exact two EXP-002 input evaluations under `input_evaluation_ids`. It has no weights of its own.
- `joint_evaluations` groups 12 shared allocations, including the final A100 test, while retaining one score record per detector and checkpoint. The original job and host identifiers remain available in the source receipts when required for provenance.

For example, list the final test evaluations and the corresponding checkpoint-producing training:

```bash
jq -r '.evaluations[] | select(.experiment == "exp-009" and .split == "test") |
       [.id, (.training_ids | join(",")), .figure] | @tsv' docs/results-index.json
```

## Minimum evidence by result type

| Record | Common archived evidence | Exceptions and optional evidence |
| --- | --- | --- |
| Training | `run.json`, `history.csv`, `status.json`, best checkpoint step and unit | The weight files are outside Git. Their SHA-256 values come from linked evaluations or a standalone digest when available. Runtime manifests, configuration snapshots and diagnostic figures vary by campaign. |
| Evaluation | `metrics.json`, `predictions.json` and `pr_curves.json`, split, COCO hash and input lineage | EXP-003 records the COCO hash and checkpoint inputs in `provenance.json`. Benchmark timings and archived PNGs exist only for the runs that produced them. |
| Joint evaluation | Shared allocation membership and the corresponding training and evaluation records | The historical receipts retain accounting details. The index includes only the membership, split and experiment phase. |

The index covers result-bearing exports. Preflights, smoke tests and unsuccessful attempts remain in the campaign's operational records. For future exports, use experiment, phase, detector, seed and variant as logical groups, with separate training, evaluation by split, analysis and provenance. Retain the checkpoint digest and attempt with each export. Existing evidence stays in place and the index maps its physical locations.

Run `python -m scripts.results_index --write` after adding evidence and `python -m scripts.results_index --check` to verify the committed index. The index also records the pinned dataset revision. Use the [dataset and environment instructions](reproducibility.md#2-replay-the-final-test-on-cpu) to regenerate figures or replay scores.

## Historical metadata

Published Git history and some frozen receipts contain commit email addresses, account and storage identifiers, job IDs and node names. They can identify people or associate them with cluster activity. Receipt paths and scheduler records support audit of historical executions. Rewriting them would invalidate recorded hashes and would leave existing copies unaffected. The index uses relative repository paths and cohort-local record identifiers. Author credits, dataset attribution and hardware model remain public. New executions use the [configurable CESGA paths](cesga.md#acceso-y-almacenamiento) and produce their own receipts.
