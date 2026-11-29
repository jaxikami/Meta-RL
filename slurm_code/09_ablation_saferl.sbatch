#!/bin/bash
# Step 9 (GPU, array over the seeds): each ablation seed's saferl, the
# reference row and the warm-start source of its variants. Needs step 1.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: saferl runs (steps 2 and 9) measured at most 1:16 and 8.28 GB, evaluation included.
#SBATCH --job-name=metarl-09-abl-saferl
#SBATCH --array=0-2
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=10G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
source slurm_code/env.sh
source slurm_code/ablation.sh
# Training stops itself here, inside the time limit, with its evaluation
# (if any) still to run.
export PLANT_TIME_BUDGET_H=1.3
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

ablation_run saferl "${SEEDS[$SLURM_ARRAY_TASK_ID]}"
echo "step 9 done: saferl seed ${SEEDS[$SLURM_ARRAY_TASK_ID]}"
