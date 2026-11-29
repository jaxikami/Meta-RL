#!/bin/bash
# Step 8 (CPU): evaluate meta5 (adaptive vs frozen z over the change
# magnitudes) and draw its figures. Needs step 7.
#SBATCH --job-name=metarl-08-five-eval
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=09:30:00
#SBATCH --output=slurm_logs/%x-%j.out
source slurm_code/env.sh
workers 14
banner

python -m five_reactor evaluate
python -m five_reactor plot
echo "step 8 done: five_reactor/results/"
