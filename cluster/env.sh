#!/bin/bash
# Sourced by every job: the Python environment and the limits all jobs share.
# Jobs run from the repository root: submit them from there, as
# `sbatch cluster/NN_....sbatch`.
set -euo pipefail

VENV="${METARL_VENV:-$HOME/venvs/metarl}"
module load StdEnv/2023 python/3.12
source "$VENV/bin/activate"
cd "$SLURM_SUBMIT_DIR"

export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
# The main process steps the networks; each worker pins itself to one thread.
export OMP_NUM_THREADS=4
# Every job writes to policy/<tag>/ and results/{log,plot}/<tag>/ (the
# five-reactor study under five_reactor/), so one tag ties the steps together.
export PLANT_RUN_TAG="${PLANT_RUN_TAG:-fair5}"
export PLANT_POMDP="${PLANT_POMDP:-0}"
# GPU memory cap for the process, in GiB: 14 GiB = 15.0 GB. Training measured
# ~1.6 GB, so the cap only turns a runaway into an error.
export PLANT_GPU_MEM_GB=14
# Every job's --time is sized from Narval (Dec 2026), the slowest cluster run
# so far (2-9x Rorqual: the episodes run on the CPU); its comment gives both
# clusters' measurements.
# Each training job sets PLANT_TIME_BUDGET_H just under its own time limit:
# training then stops itself, saving its checkpoints and log as on an early
# stop, before Slurm would kill it.

# The process tree measured ~7 GB with 8 workers: ~0.65 GB per worker, plus
# the main process, plus up to ~1.9 GB of replay once the buffer is full.
# Each job sets its worker count to stay under its 16 GB --mem.
workers() {
    export PLANT_HELDOUT_WORKERS="$1"
    export PLANT_EVAL_WORKERS="$1"
    export PLANT_APN_WORKERS="$1"
}

# Exit status 0 when policy/apn_kinetic.pth exists and has every learned head.
kinetic_current() {
    python -c "import sys; from metarl.apn.apn import MultiHeadAPN; sys.exit(0 if MultiHeadAPN().load_kinetic(map_location='cpu') else 1)"
}

banner() {
    python -c "import os, torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', '| cpus usable:', len(os.sched_getaffinity(0)), '| run tag:', os.environ['PLANT_RUN_TAG'], '| pomdp:', os.environ.get('PLANT_POMDP', '0'), '| workers:', os.environ.get('PLANT_HELDOUT_WORKERS'))"
}
