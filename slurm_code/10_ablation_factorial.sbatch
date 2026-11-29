#!/bin/bash
# Step 10 (GPU, array over config x seed): train and evaluate the z x
# multi-task factorial (FACTORIAL_CONFIGS in ablation.sh, 4 configs x 3 seeds).
# Needs step 9 (its seed's saferl).
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: its 12 runs measured at most 3:03 and 10.11 GB, evaluation included.
#SBATCH --job-name=metarl-10-abl-factorial
#SBATCH --array=0-11
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=12352M
#SBATCH --time=04:30:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
source slurm_code/env.sh
source slurm_code/ablation.sh
# Training stops itself here, inside the time limit, with its evaluation
# (if any) still to run.
export PLANT_TIME_BUDGET_H=4.25
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

pick_run FACTORIAL_CONFIGS
need_saferl "$seed"
ablation_run "$config" "$seed"
echo "step 10 done: $config seed $seed"
