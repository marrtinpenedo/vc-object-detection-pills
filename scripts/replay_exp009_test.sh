#!/usr/bin/env bash
# Recompute the final test from archived predictions and original annotations.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
experiment=experiments/exp-009-final-optimization
evidence="$experiment/results/evidence"
selection="$experiment/results/analysis/seleccion/seleccion-valid.json"
dataset="${PILLS_DATASET:-data/pills-sxdht}"
python="${PILLS_PYTHON:-python3}"

if [[ ! -f "$dataset/test/_annotations.coco.json" ]]; then
    printf 'Missing %s/test/_annotations.coco.json. See docs/reproducibility.md.\n' "$dataset" >&2
    exit 1
fi

export MPLBACKEND=Agg
(cd "$evidence" && sha256sum -c SHA256SUMS)
mkdir -p results
output=$(mktemp -d results/exp009-test-replay.XXXXXX)
printf 'Replay directory: %s\n' "$output"

"$python" -m scripts.campaign_analysis.import_results \
    "$evidence/exp009-c-validation.tar.xz" "$output/phase-c"
"$python" -m scripts.campaign_analysis.import_results \
    "$evidence/exp009-final-test-projection.tar.xz" "$output/predictions"
"$python" -m experiments.exp-009-final-optimization.final_analysis \
    "$output/predictions" "$selection" "$evidence/exp-009-final-test.tar.gz" \
    "$output/phase-c/snapshot.json" "$output/phase-c/prepared-manifest.json" \
    "$dataset" "$output/test" --slurm-accounting "$evidence/exp009-final-test-sacct.txt"

printf 'Final metrics: %s/test/resumen.csv\n' "$output"
