#!/bin/bash
# Step 0, once, on a Rorqual LOGIN node (compute nodes have no internet):
# build the virtualenv from the Alliance wheelhouse.
#   bash slurm_code/00_setup_env.sh
set -euo pipefail

VENV="${METARL_VENV:-$HOME/venvs/metarl}"
module load StdEnv/2023 python/3.12
virtualenv --no-download "$VENV"
source "$VENV/bin/activate"
pip install --no-index --upgrade pip
pip install --no-index torch numpy numba matplotlib tqdm psutil ruff

python -c "import torch, numpy, numba, matplotlib; print('torch', torch.__version__, 'numpy', numpy.__version__, 'numba', numba.__version__, 'matplotlib', matplotlib.__version__)"
echo "virtualenv ready: $VENV"
