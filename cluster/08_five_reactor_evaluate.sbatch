#!/bin/bash
# Step 8 (CPU): evaluate both five-reactor arms and draw figures
# (five_reactor/evaluate.py, five_reactor/plots.py).
#SBATCH --job-name=metarl-08-five-eval
#SBATCH --cpus-per-task=16
#SBATCH --mem=9728M
#SBATCH --time=10:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
workers 14
banner

python -m five_reactor evaluate
python -m five_reactor plot
echo "step 8 done: five_reactor/results/"
