#!/bin/bash
# Step 6 (CPU): the five-reactor plant's scripted-recipe calibration, which
# backs the choice of the structural error (the retuned vs mean-tuned recipe
# at each change magnitude). No training; needs step 1 only. Writes
# five_reactor/results/log/<tag>/calibration.json.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: measured 1:23 and 0.58 GB.
# Narval (Dec 2026: A100, older CPUs than Rorqual's) timed out at 3:27, so 30 min.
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
