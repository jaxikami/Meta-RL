#!/bin/bash
# Step 4 (CPU): evaluate saferl vs meta on tiers T1-T3 with the shared shield.
# Needs step 3. Writes results/log/<tag>/eval*.json and results/plot/<tag>/.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: measured 4:42 and 9.10 GB.
# Narval (Dec 2026: A100, older CPUs than Rorqual's) timed out at 9 min and then at 2 h: its
# workers ran 15-35x slower than Rorqual's (an ablation arm's 4,600 episodes
# took 1.3-2.7 h against ~5 min) until they were held to one thread each
# (metarl/training/workers.py). 10 h covers that slowdown on two arms; the
# log now prints progress, so the pace shows within the first hour.
#SBATCH --job-name=metarl-04-evaluate
#SBATCH --cpus-per-task=16
#SBATCH --mem=11328M
#SBATCH --time=10:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
workers 14
banner

python -m metarl evaluate
echo "step 4 done: results/log/$PLANT_RUN_TAG/eval_summary.json"
