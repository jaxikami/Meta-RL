#!/bin/bash
# Step 10 (GPU, array over config x seed): train and evaluate every ablation
# variant. Task i runs CONFIGS[i / 3] with SEEDS[i % 3] (ablation.sh). Needs
# step 9 (its seed's saferl).
#SBATCH --job-name=metarl-10-abl-variants
#SBATCH --array=0-11
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=09:45:00
#SBATCH --output=%x-%A_%a.out
source slurm_code/env.sh
source slurm_code/ablation.sh
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

i="$SLURM_ARRAY_TASK_ID"
config="${CONFIGS[$((i / ${#SEEDS[@]}))]}"
seed="${SEEDS[$((i % ${#SEEDS[@]}))]}"
for f in saferl.pth saferl_best.pth; do
    [ -f "policy/$ABL_TAG/seed$seed/$f" ] || { echo "missing policy/$ABL_TAG/seed$seed/$f: run step 9 first"; exit 1; }
done

ablation_run "$config" "$seed"
echo "step 10 done: $config seed $seed"
