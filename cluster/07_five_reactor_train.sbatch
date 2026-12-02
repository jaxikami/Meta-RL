#!/bin/bash
# Step 7 (GPU, array over the two arms): train the five-reactor sub-study's
# arms from scratch. Task 0 trains meta5 (told the known mid-episode change:
# every training episode carries it); task 1 trains meta5u (trained without
# any change). Needs step 1 only, so it can run alongside 2-6.
# Writes five_reactor/policy/<tag>/.
# Sized from Rorqual (Nov 2026): measured 4:41 and 5.19 GB, but its workers all
# failed (KeyError('meta5')) and it stopped at iteration 550 on a noisy reward.
# Now 10 live workers (~0.65 GB each) and a 1,300-iteration floor: ~6.5 GB more
# and several hours longer, so 14 GB and 9 h per arm until a measured run
# resizes it.
# Narval (Dec 2026: A100, older CPUs than Rorqual's) ran meta5 at 21-26 s/iteration and meta5u
# at 44-51; the 13.2 h budget stopped meta5u at 1,010 iterations. 1,300
# iterations of meta5u take ~17 h, so 30 h.
#SBATCH --job-name=metarl-07-five-train
#SBATCH --array=0-1
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=14400M
#SBATCH --time=30:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
source cluster/env.sh
# Training stops itself here, inside the time limit, with its evaluation
# (if any) still to run.
export PLANT_TIME_BUDGET_H=29.8
# Five reactors make each replay row ~5/3 as large (a full buffer ~3 GB), so
# fewer workers than the three-reactor jobs.
workers 10
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

ARMS=(meta5 meta5u)
ARM=${ARMS[${SLURM_ARRAY_TASK_ID:-0}]}
python -m five_reactor train "$ARM"
echo "step 7 done: $ARM"
