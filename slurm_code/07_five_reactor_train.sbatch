#!/bin/bash
# Step 7 (GPU): train meta5, the five-reactor sub-study's arm (from scratch,
# known mid-episode change). Needs step 1 only, so it can run alongside 2-6.
# Writes five_reactor/policy/<tag>/.
# Sized from Rorqual (Nov 2026): measured 4:41 and 5.19 GB, but its workers all
# failed (KeyError('meta5')) and it stopped at iteration 550 on a noisy reward.
# Now 10 live workers (~0.65 GB each) and a 1,300-iteration floor: ~6.5 GB more
# and several hours longer, so 14 GB and 9 h until a measured run resizes it.
#SBATCH --job-name=metarl-07-five-train
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=14400M
#SBATCH --time=09:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source slurm_code/env.sh
# Training stops itself here, inside the time limit, with its evaluation
# (if any) still to run.
export PLANT_TIME_BUDGET_H=8.8
# Five reactors make each replay row ~5/3 as large (a full buffer ~3 GB), so
# fewer workers than the three-reactor jobs.
workers 10
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

python -m five_reactor train
echo "step 7 done"
