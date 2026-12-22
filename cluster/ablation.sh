#!/bin/bash
# Sourced by the ablation jobs (steps 9-12, metarl/ablation/):
#   FACTORIAL_CONFIGS  z x multi-task (splits ADAPT into inference vs faults)
#   LAYER_CONFIGS      remaining leave-one-out layers (Lagrangian, mask, APN, warm start)
FACTORIAL_CONFIGS=(full no_z no_multitask no_z_multitask)
LAYER_CONFIGS=(no_lagrangian no_mask no_apn no_warmstart)
SEEDS=(0 1 2)
ABL_TAG="${ABL_TAG:-ablation_${PLANT_RUN_TAG}}"

# Map SLURM_ARRAY_TASK_ID to (config, seed). Usage: pick_run FACTORIAL_CONFIGS
pick_run() {
    local -n configs="$1"
    local i="${SLURM_ARRAY_TASK_ID:-0}" n="${#SEEDS[@]}"
    config="${configs[$((i / n))]}"
    seed="${SEEDS[$((i % n))]}"
}

# Train and evaluate one (config, seed); skips runs whose record already has 'eval'.
ablation_run() {
    local config="$1" seed="$2"
    export PLANT_SEED="$seed"
    export PLANT_RUN_TAG="$ABL_TAG/seed$seed"
    local record="results/log/$PLANT_RUN_TAG/ablation_$config.json"
    if [ -f "$record" ] && python -c "import json, sys; sys.exit(0 if 'eval' in json.load(open('$record')) else 1)"; then
        echo "$config seed $seed already complete ($record): skipping"
        return 0
    fi
    echo "ablation: $config, seed $seed -> policy/$PLANT_RUN_TAG/"
    python -m metarl.ablation --_run "$config"
}

# Require the seed's saferl checkpoint from step 9.
need_saferl() {
    need_checkpoint "$ABL_TAG/seed$1" saferl "run step 9 first"
}
