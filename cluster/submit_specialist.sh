#!/bin/bash
# Submit the per-task headroom test (steps 16-17) on an ablation whose saferl
# (step 9) runs are already on disk under $ABL_TAG (ablation.sh).
# From the repository root:  bash cluster/submit_specialist.sh
set -euo pipefail
: "${SBATCH_ACCOUNT:?first: export SBATCH_ACCOUNT=def-yourpi}"
cd "$(dirname "$0")/.."
mkdir -p slurm_logs
source cluster/ablation.sh
for s in "${SEEDS[@]}"; do
    [ -f "policy/$ABL_TAG/seed$s/saferl_best.pth" ] || { echo "missing policy/$ABL_TAG/seed$s/saferl_best.pth: run step 9 first"; exit 1; }
done
j16=$(sbatch --parsable cluster/16_specialist.sbatch)
j17=$(sbatch --parsable --dependency=afterany:"$j16" cluster/17_specialist_summary.sbatch)
echo "submitted: 16=$j16 17=$j17 (tag $ABL_TAG)"
echo "watch: squeue -u $USER"
