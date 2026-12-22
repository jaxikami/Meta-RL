#!/bin/bash
# Step 6 (CPU): five-reactor scripted-recipe calibration (five_reactor/calibrate.py).
# Writes five_reactor/results/log/<tag>/calibration.json.
#SBATCH --job-name=metarl-06-five-calibrate
#SBATCH --cpus-per-task=16
#SBATCH --mem=1088M
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
workers 14
banner

python -m five_reactor calibrate
echo "step 6 done"
