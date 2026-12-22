#!/bin/bash
# Step 1 (CPU, under an hour):
#   1. delete every output trained before the storage run-out head
#      (cluster/remove_stale.py; current outputs stay, so re-running this
#      step is safe);
#   2. make sure the APN's KineticNet is current (retrained only if not);
#   3. validate the whole APN against the plant: the head accuracies and
#      certificates the manuscript reports, and am_plot/am_validation.png;
#   4. run both smoke tests, so a broken environment stops the chain before
#      it spends GPU hours.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: measured 12:38 and 2.19 GB with a KineticNet retrain.
# Narval (Dec 2026: A100, older CPUs than Rorqual's) measured 5:32 without a KineticNet retrain
# and timed out at 15:20 with one (the retrain alone ~14 min), so 45 min.
#SBATCH --job-name=metarl-01-apn-smoke
#SBATCH --cpus-per-task=16
# 2.5 GB, in MB: Slurm takes whole numbers.
#SBATCH --mem=2560M
#SBATCH --time=00:45:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
workers 12
banner

python cluster/remove_stale.py

if kinetic_current; then
    echo "policy/apn_kinetic.pth is current: not retraining it"
else
    echo "policy/apn_kinetic.pth is missing or stale: generating its data and training it"
    python -m metarl train_apn
    kinetic_current
fi

# A failed check is reported, not fatal: training does not depend on it.
python -c "import sys; from metarl.apn.validate import run_validation; sys.exit(0 if run_validation(workers=12) else 1)" \
    || echo "APN VALIDATION: SOME CHECKS FAILED (see above)"

# The smoke tests use their own scratch outputs, not the run tag's.
env -u PLANT_RUN_TAG -u PLANT_TIME_BUDGET_H -u PLANT_POMDP python tests/smoke_test.py
env -u PLANT_RUN_TAG -u PLANT_TIME_BUDGET_H -u PLANT_POMDP python five_reactor/smoke_test.py
echo "step 1 done"
