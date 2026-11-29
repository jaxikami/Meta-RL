#!/bin/bash
# Step 10 (GPU, array over config x seed): train and evaluate the z x
# multi-task factorial (FACTORIAL_CONFIGS in ablation.sh, 4 configs x 3 seeds).
# Needs step 9 (its seed's saferl).
#SBATCH --job-name=metarl-10-abl-factorial
#SBATCH --array=0-11
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=09:45:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
source slurm_code/env.sh
source slurm_code/ablation.sh
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

pick_run FACTORIAL_CONFIGS
need_saferl "$seed"
ablation_run "$config" "$seed"
echo "step 10 done: $config seed $seed"
