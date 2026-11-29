#!/bin/bash
# Step 2 (GPU): train saferl from scratch. Needs step 1. Writes
# policy/<tag>/saferl{,_best}.pth and results/log/<tag>/saferl_log.json.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: saferl runs (steps 2 and 9) measured at most 1:16 and 8.28 GB.
#SBATCH --job-name=metarl-02-saferl
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=10G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/%x-%j.out
source slurm_code/env.sh
# Training stops itself here, inside the time limit, with its evaluation
# (if any) still to run.
export PLANT_TIME_BUDGET_H=1.35
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

python -m metarl train_saferl
echo "step 2 done: policy/$PLANT_RUN_TAG/saferl.pth"
