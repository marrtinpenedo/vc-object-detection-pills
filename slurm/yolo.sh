#!/bin/bash -l
#SBATCH --job-name=pills-yolo
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --open-mode=append
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:?Envía el trabajo desde la raíz del repositorio}"
test -f scripts/train_baseline.py || { printf '%s\n' 'Envía el trabajo desde la raíz del repositorio.' >&2; exit 1; }
source slurm/gpu-env.sh
set -u
python=$(python3 scripts/gpu_paths.py yolo)
if [[ -n ${PILLS_YOLO_CONFIG_DIR:-${YOLO_CONFIG_DIR:-}} ]]; then
    export YOLO_CONFIG_DIR="${PILLS_YOLO_CONFIG_DIR:-$YOLO_CONFIG_DIR}"
else
    work=$(python3 scripts/gpu_paths.py work)
    export YOLO_CONFIG_DIR="$work/cache/ultralytics"
fi
mkdir -p "$YOLO_CONFIG_DIR"
exec "$python" -m scripts.train_baseline yolo "$@"
