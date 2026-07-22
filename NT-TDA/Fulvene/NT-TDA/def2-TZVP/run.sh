#!/bin/bash
#SBATCH -p amd_512
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 64
#SBATCH --array=0-3
#SBATCH --spread-job
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

source /public1/soft/modules/module.sh
module load miniforge/24.11
eval "$(conda shell.bash hook)"
conda activate nest-stable


cd /public1/home/scg0213/Jobs_QWX/final_test/Fulvene/def2-TZVP
mkdir -p logs
export OMP_NUM_THREADS=60

python -u calc.py

echo "Job End Time: $(date)"