#!/bin/bash
# Step 9 (GPU, array over the seeds): each ablation seed's saferl, the
# reference row and the warm-start source of its variants. Needs step 1.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: saferl runs (steps 2 and 9) measured at most 1:16 and 8.28 GB, evaluation included,
# at 810-1,050 iterations; SCRATCH_MIN_ITERS now holds them to at least 1,300, so 3 h;
# x1.5 for slower clusters (env.sh), 4.5 h.
#SBATCH --job-name=metarl-09-abl-saferl
#SBATCH --array=0-2
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=10304M
#SBATCH --time=04:30:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
source cluster/env.sh
source cluster/ablation.sh
# Training stops itself here, inside the time limit, with its evaluation
# (if any) still to run.
export PLANT_TIME_BUDGET_H=4.2
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

ablation_run saferl "${SEEDS[$SLURM_ARRAY_TASK_ID]}"
echo "step 9 done: saferl seed ${SEEDS[$SLURM_ARRAY_TASK_ID]}"
