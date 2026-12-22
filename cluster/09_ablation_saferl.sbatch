#!/bin/bash
# Step 9 (GPU, array over seeds): train and evaluate each ablation seed's
# saferl reference arm (both stages; metarl/ablation/).
# Leaves 3.2 h of the 14 h limit for the evaluation after training.
#SBATCH --job-name=metarl-09-abl-saferl
#SBATCH --array=0-2
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=10304M
#SBATCH --time=14:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
source cluster/env.sh
source cluster/ablation.sh
export PLANT_TIME_BUDGET_H=10.8
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

ablation_run saferl "${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}"
echo "step 9 done: saferl seed ${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}"
