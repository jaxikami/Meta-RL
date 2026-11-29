#!/bin/bash
# Step 9 (GPU, array over the seeds): each ablation seed's saferl, the
# reference row and the warm-start source of its variants. Needs step 1.
#SBATCH --job-name=metarl-09-abl-saferl
#SBATCH --array=0-2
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

ablation_run saferl "${SEEDS[$SLURM_ARRAY_TASK_ID]}"
echo "step 9 done: saferl seed ${SEEDS[$SLURM_ARRAY_TASK_ID]}"
