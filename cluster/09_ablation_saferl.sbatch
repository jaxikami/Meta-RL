#!/bin/bash
# Step 9 (GPU, array over the seeds): each ablation seed's saferl (both
# stages, as step 2), the reference row and the warm-start source of its
# variants. Needs step 1.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: saferl runs (steps 2 and 9) measured at most 1:16 and 8.28 GB, evaluation included,
# at 810-1,050 iterations; SCRATCH_MIN_ITERS now holds them to at least 1,300, so 3 h.
# Narval (Dec 2026: A100, older CPUs than Rorqual's) ran saferl at 7-10 s/iteration; seeds 1 and
# 2 stopped training at 4.1 / 3.2 h and then timed out in their evaluation,
# which took 1.3-2.7 h on 12 workers before the workers were held to one
# thread each (metarl/training/workers.py). With stage 2 (2.0-2.4 h), training
# needs up to 7.3 h: 14 h, with 3.2 h kept for the evaluation.
#SBATCH --job-name=metarl-09-abl-saferl
#SBATCH --array=0-2
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=10304M
#SBATCH --time=14:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
source cluster/env.sh
source cluster/ablation.sh
# Training stops itself here, inside the time limit, with its evaluation
# (if any) still to run.
export PLANT_TIME_BUDGET_H=10.8
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

ablation_run saferl "${SEEDS[$SLURM_ARRAY_TASK_ID]}"
echo "step 9 done: saferl seed ${SEEDS[$SLURM_ARRAY_TASK_ID]}"
