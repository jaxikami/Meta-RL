#!/bin/bash
# Step 8 (CPU): evaluate both five-reactor arms on the same tasks and draws
# (meta5 adaptive vs frozen z, and meta5 vs meta5u paired per task) and draw
# the figures. Needs both tasks of step 7.
# Sized from Rorqual (Nov 2026), one arm: measured 3:43 and 7.74 GB. The arms
# run one after the other, so the memory stays and the time doubles: 9.5 GB
# and 10 min.
# Narval (Dec 2026: A100, older CPUs than Rorqual's) timed out at 15 min and then at 2 h, with
# the slow workers step 4 describes, so 10 h. The log prints progress.
#SBATCH --job-name=metarl-08-five-eval
#SBATCH --cpus-per-task=16
# 9.5 GB, in MB: Slurm takes whole numbers.
#SBATCH --mem=9728M
#SBATCH --time=10:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
workers 14
banner

python -m five_reactor evaluate
python -m five_reactor plot
echo "step 8 done: five_reactor/results/"
