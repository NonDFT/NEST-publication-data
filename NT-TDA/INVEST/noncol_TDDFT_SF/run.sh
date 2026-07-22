#!/bin/bash
#SBATCH -p amd_512
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --array=0-9
#SBATCH --spread-job
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

source /public1/soft/modules/module.sh
module load miniforge/24.11
eval "$(conda shell.bash hook)"
conda activate nest-stable


cd /public1/home/scg0213/Jobs_QWX/final_test/INVEST/noncol_TDDFT_SF
mkdir -p logs
export OMP_NUM_THREADS=30

python -u calc.py

echo "Job End Time: $(date)"