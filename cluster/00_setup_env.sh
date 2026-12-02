#!/bin/bash
# Step 0, once, on a Rorqual LOGIN node (compute nodes have no internet):
# build the virtualenv from the Alliance wheelhouse.
#   bash cluster/00_setup_env.sh
set -euo pipefail

VENV="${METARL_VENV:-$HOME/venvs/metarl}"
module load StdEnv/2023 python/3.12
virtualenv --no-download "$VENV"
source "$VENV/bin/activate"
pip install --no-index --upgrade pip
# torch is pinned to Rorqual's version: from 2.14 (2.13 untested) clamp passes
# no gradient at its bound, so an action at exactly +-1 gives the APN's
# projection no lever and the shield weakens (the smoke test's storage
# check fails on Narval with 2.14.1).
pip install --no-index "torch==2.12.1" numpy numba matplotlib tqdm psutil ruff

python -c "import torch, numpy, numba, matplotlib; print('torch', torch.__version__, 'numpy', numpy.__version__, 'numba', numba.__version__, 'matplotlib', matplotlib.__version__)"
echo "virtualenv ready: $VENV"
