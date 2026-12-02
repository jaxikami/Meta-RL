#!/bin/bash
# Step 4 (CPU): evaluate saferl vs meta on tiers T1-T3 with the shared shield.
# Needs step 3. Writes results/log/<tag>/eval*.json and results/plot/<tag>/.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: measured 4:42 and 9.10 GB.
# Narval (Dec 2026: A100, older CPUs than Rorqual's) timed out at 9 min; an ablation arm's
# evaluation (4,600 episodes) took ~1.4 h there, so 2 h.
#SBATCH --job-name=metarl-04-evaluate
#SBATCH --cpus-per-task=16
#SBATCH --mem=11328M
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
workers 14
banner

python -m metarl evaluate
echo "step 4 done: results/log/$PLANT_RUN_TAG/eval_summary.json"
