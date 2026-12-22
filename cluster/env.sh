#!/bin/bash
# Sourced by every job: Python environment, shared limits and pre-flight checks.
# Submit from the repository root: `sbatch cluster/NN_....sbatch`.
set -euo pipefail

VENV="${METARL_VENV:-$HOME/venvs/metarl}"
module load StdEnv/2023 python/3.12
source "$VENV/bin/activate"
cd "$SLURM_SUBMIT_DIR"

export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
# The main process steps the networks; rollout workers pin themselves to 1 thread.
export OMP_NUM_THREADS=4
export PLANT_RUN_TAG="${PLANT_RUN_TAG:-main}"
export PLANT_POMDP="${PLANT_POMDP:-0}"
# Cap GPU memory at 14 GiB (~15.0 GB) so a runaway errors instead of growing.
export PLANT_GPU_MEM_GB=14

# Set the worker-pool size (~0.65 GB per worker, plus ~1.9 GB replay buffer).
workers() {
    export PLANT_HELDOUT_WORKERS="$1"
    export PLANT_EVAL_WORKERS="$1"
    export PLANT_APN_WORKERS="$1"
}

# Exit 0 when policy/apn_kinetic.pth exists and holds every learned head.
kinetic_current() {
    python -c "import sys; from metarl.apn.apn import MultiHeadAPN; sys.exit(0 if MultiHeadAPN().load_kinetic(map_location='cpu') else 1)"
}

# Require a trained checkpoint (best or final) for one arm under a run tag.
need_checkpoint() {
    local tag="$1" arm="$2" hint="${3:-}"
    if [ -f "policy/$tag/${arm}_best.pth" ] || [ -f "policy/$tag/${arm}.pth" ]; then
        return 0
    fi
    echo "missing policy/$tag/${arm}{_best,}.pth${hint:+: $hint}"
    exit 1
}

banner() {
    local rev
    rev="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
    python -c "import os, torch; print('commit:', '$rev', '| cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', '| cpus usable:', len(os.sched_getaffinity(0)), '| tag:', os.environ['PLANT_RUN_TAG'], '| pomdp:', os.environ.get('PLANT_POMDP', '0'), '| workers:', os.environ.get('PLANT_HELDOUT_WORKERS'))"
}
