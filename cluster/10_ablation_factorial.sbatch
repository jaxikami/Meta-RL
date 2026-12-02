#!/bin/bash
# Step 10 (GPU, array over config x seed): train and evaluate the z x
# multi-task factorial (FACTORIAL_CONFIGS in ablation.sh, 4 configs x 3 seeds).
# Needs step 9 (its seed's saferl).
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: its 12 runs measured at most 3:03 and 10.11 GB, evaluation included.
# Narval (Dec 2026: A100, older CPUs than Rorqual's): sized as step 3 (30 h) plus an arm's
# evaluation (~1.4 h on Narval), so 32 h with 2.2 h kept for it.
#SBATCH --job-name=metarl-10-abl-factorial
#SBATCH --array=0-11
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=12352M
#SBATCH --time=32:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
source cluster/env.sh
source cluster/ablation.sh
# Training stops itself here, inside the time limit, with its evaluation
# (if any) still to run.
export PLANT_TIME_BUDGET_H=29.8
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

pick_run FACTORIAL_CONFIGS
need_saferl "$seed"
ablation_run "$config" "$seed"
echo "step 10 done: $config seed $seed"
