#!/bin/bash
# Submit the headroom test (steps 14-15) on an ablation whose saferl (step 9)
# and full (step 10) runs are already on disk under $ABL_TAG (ablation.sh).
# From the repository root:  bash cluster/submit_oracle.sh
set -euo pipefail
: "${SBATCH_ACCOUNT:?first: export SBATCH_ACCOUNT=def-yourpi}"
cd "$(dirname "$0")/.."
mkdir -p slurm_logs
source cluster/ablation.sh
for s in "${SEEDS[@]}"; do
    for f in saferl_best.pth abl_full_best.pth; do
        [ -f "policy/$ABL_TAG/seed$s/$f" ] || { echo "missing policy/$ABL_TAG/seed$s/$f: run steps 9 and 10 first"; exit 1; }
    done
done
j14=$(sbatch --parsable cluster/14_oracle.sbatch)
j15=$(sbatch --parsable --dependency=afterok:"$j14" cluster/15_oracle_summary.sbatch)
echo "submitted: 14=$j14 15=$j15 (tag $ABL_TAG)"
echo "watch: squeue -u $USER"
