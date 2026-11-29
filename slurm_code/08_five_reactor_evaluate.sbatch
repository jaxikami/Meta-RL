#!/bin/bash
# Step 8 (CPU): evaluate meta5 (adaptive vs frozen z over the change
# magnitudes) and draw its figures. Needs step 7.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: measured 3:43 and 7.74 GB.
#SBATCH --job-name=metarl-08-five-eval
#SBATCH --cpus-per-task=16
# 9.5 GB, in MB: Slurm takes whole numbers.
#SBATCH --mem=9728M
#SBATCH --time=00:05:00
#SBATCH --output=slurm_logs/%x-%j.out
source slurm_code/env.sh
workers 14
banner

python -m five_reactor evaluate
python -m five_reactor plot
echo "step 8 done: five_reactor/results/"
