#!/bin/bash
# Step 4 (CPU): evaluate saferl vs meta on tiers T1-T3 with the shared shield.
# Needs step 3. Writes results/log/<tag>/eval*.json and results/plot/<tag>/.
#SBATCH --job-name=metarl-04-evaluate
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=09:30:00
#SBATCH --output=slurm_logs/%x-%j.out
source slurm_code/env.sh
workers 14
banner

python -m metarl evaluate
echo "step 4 done: results/log/$PLANT_RUN_TAG/eval_summary.json"
