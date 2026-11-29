#!/bin/bash
# Step 7 (GPU): train meta5, the five-reactor sub-study's arm (from scratch,
# known mid-episode change). Needs step 1 only, so it can run alongside 2-6.
# Writes five_reactor/policy/<tag>/.
#SBATCH --job-name=metarl-07-five-train
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=09:30:00
#SBATCH --output=slurm_logs/%x-%j.out
source slurm_code/env.sh
# Five reactors make each replay row ~5/3 as large (a full buffer ~3 GB), so
# fewer workers than the three-reactor jobs.
workers 10
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

python -m five_reactor train
echo "step 7 done"
