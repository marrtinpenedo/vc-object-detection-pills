#!/bin/bash -l
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --open-mode=append
set -eo pipefail

# The submitter passes absolute paths as script arguments. The jobs can outlive the session.
campaign=()
login_backend=yolo
if [[ ${1:-} == exp008 ]]; then
    campaign=(--exp008)
    login_backend=cascade
    shift
elif [[ ${1:-} == exp009-a ]]; then
    campaign=(--exp009-a)
    shift
fi
mode="${1:?Uso: bash slurm/campaign.sh launch|status|collect|reconcile ...}"
shift
# SLURM runs the submitted script from its spool. The checkout is the submission directory.
if [[ "$mode" == job ]]; then
    cd -- "${SLURM_SUBMIT_DIR:?Falta el directorio de envío}"
    source slurm/gpu-env.sh
    set -u
    test -n "${SLURM_JOB_ID:-}" || { printf '%s\n' 'Usa sbatch para tareas GPU.' >&2; exit 1; }
    launch=$(python3 -c 'import json, sys; from pathlib import Path
manifest = json.loads((Path(sys.argv[1]) / "manifest.json").read_text())
print(manifest.get("execution", {}).get("mode", "campaign"))
print(manifest["interpreters"][sys.argv[2]])' "$3" "$2")
    execution="${launch%%$'\n'*}"
    python="${launch#*$'\n'}"
    if [[ "$execution" == exp009-new-v1 ]]; then
        exec "$python" -m scripts.exp009_followup.portable job "$@"
    fi
    exec "$python" -m scripts.campaign "${campaign[@]}" job "$@"
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source slurm/gpu-env.sh
set -u
work=$(python3 scripts/gpu_paths.py work)
python=$(python3 scripts/gpu_paths.py "$login_backend" --work "$work")
exec "$python" -m scripts.campaign "${campaign[@]}" "$mode" --work "$work" "$@"
