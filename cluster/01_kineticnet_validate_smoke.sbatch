#!/bin/bash
# Step 1 (CPU, under an hour):
#   1. ensure KineticNet is current (retrained only if missing or stale);
#   2. validate the shield against the plant (am_plot/am_validation.png);
#   3. run both smoke test suites (tests/checks_*.py in parallel + five_reactor).
# Sized for up to 7 parallel smoke-test processes (6 GB) and Narval's CPU speed.
#SBATCH --job-name=metarl-01-apn-smoke
#SBATCH --cpus-per-task=16
#SBATCH --mem=6144M
#SBATCH --time=00:45:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
workers 12
banner

if kinetic_current; then
    echo "policy/apn_kinetic.pth is current: not retraining it"
else
    echo "policy/apn_kinetic.pth is missing or stale: generating its data and training it"
    python -m metarl train_apn
    kinetic_current
fi

# A failed validation check is reported, not fatal.
python -c "import sys; from metarl.apn.validate import run_validation; sys.exit(0 if run_validation(workers=12) else 1)" \
    || echo "APN VALIDATION: SOME CHECKS FAILED (see above)"

# Smoke tests use scratch outputs and test both exact-MDP parity and POMDP.
env -u PLANT_RUN_TAG -u PLANT_TIME_BUDGET_H -u PLANT_POMDP python tests/smoke_test.py
env -u PLANT_RUN_TAG -u PLANT_TIME_BUDGET_H -u PLANT_POMDP python five_reactor/smoke_test.py
echo "step 1 done"
