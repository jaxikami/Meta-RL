#!/bin/bash
# Step 6 (CPU): the five-reactor plant's scripted-recipe calibration, which
# backs the choice of the structural error (the retuned vs mean-tuned recipe
# at each change magnitude). No training; needs step 1 only. Writes
# five_reactor/results/log/<tag>/calibration.json.
#SBATCH --job-name=metarl-06-five-calibrate
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source slurm_code/env.sh
workers 14
banner

python -m five_reactor calibrate
echo "step 6 done"
