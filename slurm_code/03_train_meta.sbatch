#!/bin/bash
# Step 3 (GPU): train meta, warm-started from step 2's saferl in the same
# policy/<tag>/. Writes policy/<tag>/meta{,_best}.pth.
#SBATCH --job-name=metarl-03-meta
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=09:30:00
#SBATCH --output=slurm_logs/%x-%j.out
source slurm_code/env.sh
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }
for f in saferl.pth saferl_best.pth; do
    [ -f "policy/$PLANT_RUN_TAG/$f" ] || { echo "missing policy/$PLANT_RUN_TAG/$f: run step 2 first"; exit 1; }
done

python -m metarl train_meta
echo "step 3 done: policy/$PLANT_RUN_TAG/meta.pth"
