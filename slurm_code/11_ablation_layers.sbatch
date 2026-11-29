#!/bin/bash
# Step 11 (GPU, array over config x seed): train and evaluate meta with each
# CERL layer (the Lagrangian, the stage mask, the APN) or the warm start
# removed (LAYER_CONFIGS in ablation.sh, 4 configs x 3 seeds). With step 10's
# full, no_z and no_multitask this is the full leave-one-out, the evidence for
# what each enforcement layer contributes. Needs step 9 (its seed's saferl);
# independent of step 10, so the two arrays can run side by side.
#SBATCH --job-name=metarl-11-abl-layers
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

pick_run LAYER_CONFIGS
# no_warmstart trains from scratch; the others start from the seed's saferl.
[ "$config" = no_warmstart ] || need_saferl "$seed"
ablation_run "$config" "$seed"
echo "step 11 done: $config seed $seed"
