"""The two-arm study (saferl vs meta): training, checkpoint selection, evaluation, figures.

    cli                entry point (``python -m metarl <mode>``)
    config             the study's settings
    fault_config       its faults: training ranges, evaluation scenarios
    arms               the arms, their checkpoints and agents
    train              training one arm: the loop
    warm_start         starting from another arm's checkpoint
    collect            training episodes and each iteration's updates
    es                 evolution strategies on the FiLM weights
    heldout            held-out scores and the gate's fault kinds
    selection          checkpoint selection from the held-out checks
    early_stopping     plateau / divergence stopping
    tasks              environments, task pools, fault schedules
    rollouts           training and deterministic episodes
    workers            worker processes for rollouts
    evaluate           every arm on every scenario
    scenarios          its task pools and scenarios
    eval_rows          its episodes and per-scenario metrics
    eval_stats         paired verdicts, tiers, corrected tests
    eval_report        the printed report
    z_informativeness  the latent gate
    metrics            separability, gate openings, paired statistics
    plots              figures
    trajectories       schedule and control charts
    logs               JSON logs
    train_report       what a training run prints
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
