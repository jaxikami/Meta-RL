#!/bin/bash
# Step 10 (GPU, array over config x seed): z x multi-task factorial ablation
# (4 configs x 3 seeds = 12 runs; metarl/ablation/). Needs step 9.
# Leaves 2.2 h of the 32 h limit for the evaluation after training.
#SBATCH --job-name=metarl-10-abl-factorial
#SBATCH --array=0-11
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=12352M
#SBATCH --time=32:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
source cluster/env.sh
source cluster/ablation.sh
export PLANT_TIME_BUDGET_H=29.8
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

pick_run FACTORIAL_CONFIGS
need_saferl "$seed"
ablation_run "$config" "$seed"
echo "step 10 done: $config seed $seed"
