#!/bin/bash
# Step 11 (GPU, array over config x seed): leave-one-out CERL layer ablation
# (4 configs x 3 seeds = 12 runs; metarl/ablation/). Needs step 9.
# Leaves 2.2 h of the 32 h limit for the evaluation after training.
#SBATCH --job-name=metarl-11-abl-layers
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

pick_run LAYER_CONFIGS
# no_warmstart trains from scratch; the others warm-start from the seed's saferl.
[ "$config" = no_warmstart ] || need_saferl "$seed"
ablation_run "$config" "$seed"
echo "step 11 done: $config seed $seed"
