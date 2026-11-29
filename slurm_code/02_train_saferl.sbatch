#!/bin/bash
# Step 2 (GPU): train saferl from scratch. Needs step 1. Writes
# policy/<tag>/saferl{,_best}.pth and results/log/<tag>/saferl_log.json.
#SBATCH --job-name=metarl-02-saferl
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=09:30:00
#SBATCH --output=slurm_logs/%x-%j.out
source slurm_code/env.sh
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

python -m metarl train_saferl
echo "step 2 done: policy/$PLANT_RUN_TAG/saferl.pth"
