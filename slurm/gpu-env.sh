# Shared CESGA environment for the current launchers.
module --force purge
module load cesga/2022
module load miniconda3/22.11.1-1
module load cuda/12.1.1
unset PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
