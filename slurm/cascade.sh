#!/bin/bash -l
#SBATCH --job-name=pills-cascade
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
python=$(python3 scripts/gpu_paths.py cascade)
exec "$python" -m scripts.train_baseline cascade "$@"
