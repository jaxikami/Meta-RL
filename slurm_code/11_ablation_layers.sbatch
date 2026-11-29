#!/bin/bash
# Step 11 (GPU, array over config x seed): train and evaluate meta with each
# CERL layer (the Lagrangian, the stage mask, the APN) or the warm start
# removed (LAYER_CONFIGS in ablation.sh, 4 configs x 3 seeds). With step 10's
# full, no_z and no_multitask this is the full leave-one-out, the evidence for
# what each enforcement layer contributes. Needs step 9 (its seed's saferl);
# independent of step 10, so the two arrays can run side by side.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: its 12 runs measured at most 2:58 and 10.25 GB, evaluation included.
#SBATCH --job-name=metarl-11-abl-layers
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

pick_run LAYER_CONFIGS
# no_warmstart trains from scratch; the others start from the seed's saferl.
[ "$config" = no_warmstart ] || need_saferl "$seed"
ablation_run "$config" "$seed"
echo "step 11 done: $config seed $seed"
