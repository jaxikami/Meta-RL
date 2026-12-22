"""Train and evaluate safe RL against meta-RL on the three-reactor plant.

    arm       multi-task + latent z   Lagrangian   stage mask   APN
    -----------------------------------------------------------------------
    saferl          no                   yes          yes       hard: Safe PPO's multi-head APN
    meta           yes                   yes          yes       hard: the same APN, from
                                                                saferl's refined KineticNet

    ADAPT  = meta   - saferl      what meta-RL adds on top of safe RL

The lean study's protocol (``MetaRL_Lean/train_lean.py``) on the plant of
three heterogeneous reactors and a central storage tank. ``saferl`` trains
on the single undisturbed nominal task and meets uncertainty first at
evaluation; ``meta`` trains on a fresh prior task every episode, with
mid-episode faults on one reactor (or all, or the plant's feed tanks or its
storage tank). Both arms run Safe PPO's multi-head APN (``metarl.apn``):
exact heads for the mass balances and the titer floor, learned heads for
purity and the plant heat load, its L3 adaptation and its safety gradient.
Faults that hide from the observation remain for meta to adapt to. The plant is Fermentation-PPO's (``metarl.env``), and both arms run
on Safe PPO's environment. ``meta`` starts from saferl's trained policy,
acts through it until its adaptation gate opens, and its checkpoint must be
no worse than saferl on any held-out branch (``NO_REGRESS_*``).

Every table reports violations AND on-spec ethanol, and verdicts require both
axes.

Run ``python -m metarl <mode>`` from the repository root. Modes (default
``MODE``):

    train_saferl       train the safe-RL arm on the nominal task, in two
                       stages: saferl_scratch (skipped when trained), then
                       saferl from its best checkpoint
    train_saferl_scratch  stage 1 alone
    train_meta         meta-train PEARL over the disturbed task pool
    train_apn          generate the APN's KineticNet data and train it
    evaluate           every arm on every scenario, both metric axes
    z_informativeness  gate: does the meta arm's z carry task information
                       the actor acts on?
    plot_curves        redraw the training curves from the logs
    plot_eval          redraw the evaluation figures from eval.json
    report_eval        the corrected meta - saferl tests (per tier, Holm)
                       from eval.json, added to eval_summary.json
    plot_trajectories  schedule (Gantt) and control charts of both arms on
                       one task per scenario [scenario ...]
    all              train saferl -> meta -> evaluate -> z_informativeness

Environment variables: ``PLANT_SEED`` (default 0), ``PLANT_RUN_TAG``
(subfolder for checkpoints, logs and plots), ``PLANT_HELDOUT_WORKERS``,
``PLANT_DEVICE``.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import json
import os

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import (MIN_HARVEST_TITER, MIN_PRODUCT_TITER,
                               MAX_HEAT_LOAD, N_REACTORS, S_MAX, S_MIN)
from metarl.env.pomdp import POMDP_MODE
from metarl.apn.constants import KINETIC_PATH
from metarl.agent.common import LATENT_DIM
from metarl.training.config import (MODE, SEED, USE_FILM, AUX_MODE,
                                    POLICY_DIR, LOG_DIR)
from metarl.training.arms import ARMS, ARM_ORDER
from metarl.training.train import train_with_sources
from metarl.training.evaluate import evaluate
from metarl.training.plots import plot_eval, plot_training_curves
from metarl.training.z_informativeness import z_informativeness


def main(argv):
    """Dispatch to the requested mode; returns the process exit code."""
    mode = argv[1] if len(argv) > 1 else MODE
    print(f"plant saferl-vs-meta study ({N_REACTORS} reactors + central storage)   "
          f"mode={mode}   seed={SEED}   policy_dir={POLICY_DIR}   "
          f"log_dir={LOG_DIR}")
    print(f"latent_dim={LATENT_DIM}  film={USE_FILM}  aux={AUX_MODE}  "
          f"pomdp={'on' if POMDP_MODE else 'off'}  "
          f"specs: harvest {MIN_HARVEST_TITER:.0f} / purity "
          f"{MIN_PRODUCT_TITER:.0f} g/L; storage {S_MIN:.0f}..{S_MAX:.0f} kg; "
          f"heat load <= {MAX_HEAT_LOAD:.0f} kg CO2/h")
    print("arms: " + " | ".join(f"{a} ({ARMS[a].summary()})"
                                for a in ARM_ORDER))
    print(f"APN learned heads: {KINETIC_PATH}")

    # Every arm, the compared ones and the stages they start from
    # (saferl_scratch); each trains any missing source first.
    known = {f"train_{a}": a for a in ARMS if not a.startswith("abl_")}
    if mode in known:
        train_with_sources(known[mode])
    elif mode == "train_apn":
        from metarl.training.arms import _train_kinetic
        _train_kinetic()
    elif mode == "evaluate":
        evaluate()
    elif mode == "z_informativeness":
        z_informativeness()
    elif mode == "plot_curves":
        plot_training_curves()
    elif mode == "plot_eval":
        with open(os.path.join(LOG_DIR, "eval.json")) as f:
            results = json.load(f)
        tiers = {}
        summary_path = os.path.join(LOG_DIR, "eval_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path) as f:
                tiers = json.load(f).get("tiers", {})
        plot_eval(results, tiers)
    elif mode == "report_eval":
        from metarl.training.evaluate import report_eval
        report_eval()
    elif mode == "plot_trajectories":
        from metarl.training.trajectories import plot_trajectories
        plot_trajectories(argv[2:] or None)
    elif mode == "all":
        for a in ARM_ORDER:
            train_with_sources(a)
        evaluate()
        z_informativeness()
    else:
        print(f"unknown mode {mode!r}; expected one of "
              f"{', '.join(sorted(known))}, train_apn, evaluate, "
              f"z_informativeness, plot_curves, plot_eval, report_eval, "
              f"plot_trajectories, all")
        return 2
    return 0
