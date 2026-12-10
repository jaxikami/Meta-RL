"""The two arms (``ARMS``), their checkpoints and the agent each one runs."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.layout import PRIVILEGED_STATE_DIM
from metarl.agent.common import device
from metarl.agent.pearl import PEARLAgent
from metarl.training.config import (APN_DATA_WORKERS, APN_PENALTY_WEIGHT,
                                    APN_SAFETY_GRAD_WEIGHT,
                                    APN_ADAPTATION, SEED, NORMALIZE_REWARDS,
                                    REWARD_SCALE, USE_FILM,
                                    AUX_MODE, AUX_WEIGHT, AUX_SAMPLE_FRAC,
                                    META_AUX_STATE_TARGETS, NET_ACTOR_HIDDEN,
                                    NET_CRITIC_HIDDEN, NET_CRITIC_TOKEN_HIDDEN,
                                    NET_MIXER_LAYERS, NET_MIXER_HEADS,
                                    NET_HISTORY_HIDDEN, NET_HISTORY_LAYERS,
                                    NET_HISTORY_ATTN_DIM,
                                    NET_HISTORY_ATTN_HEADS, NET_HISTORY_SKIP,
                                    NET_DEPTH, NET_LAYER_NORM, NET_RESIDUAL,
                                    NET_OBS_NORM, NET_ENCODER_LAYER_NORM,
                                    NET_ENCODER_HIDDEN, NET_WEIGHT_DECAY,
                                    NET_HEAD_HIDDEN,
                                    POLICY_DIR, ALPHA_MIN, META_KL_LAMBDA,
                                    META_ENCODER_LR, GATE_LOSS_WEIGHT,
                                    GATE_SHARPNESS, GATE_INIT_BIAS,
                                    META_EXPLORE_NOISE_BETA,
                                    META_TRAIN_GATE_OPEN, META_FAULT_CLS_WEIGHT,
                                    META_ENCODER_UPDATE_EVERY,
                                    META_CRITIC_DETACH_Z, EVAL_CHECKPOINT,
                                    EVAL_SHARED_SHIELD)


class ArmSpec:
    """Static configuration for one trained arm (see the lean study's)."""

    def __init__(self, name, label, multitask, use_context, lagrangian,
                 action_mask, apn, blurb, apn_soft=False, warm_start=None,
                 oracle_task=False, gated=None, anchor_fault_frac=None,
                 anchor_weight=None, scenario=None, noregress="branch"):
        """Record one arm's configuration.

        Args:
            name: Arm key, used for checkpoint and log filenames.
            label: Display label.
            multitask: Train on the disturbed multi-task pool rather than the
                single nominal task.
            use_context: Enable the context encoder and latent z.
            lagrangian: Enable the environment's dual multipliers (False:
                fixed per-violation penalties, Fermentation-PPO's
                no-Lagrangian case study).
            action_mask: Enable the structural stage mask.
            apn: Hard shield: executed actions are projected by the APN.
            blurb: One-line description.
            apn_soft: Soft shield: the APN's safety gradient and mapping
                penalty only, never projected.
            warm_start: Key of an arm whose trained checkpoint this arm starts
                from; it is then anchored to that policy, selected against it
                (NO_REGRESS_*) and, with context, gated (GATE_*).
            oracle_task: z is the plant's true task descriptor, not inferred
                (the headroom test's upper bound on inference).
            gated: Act through the adaptation gate; None: ``arm_gated``'s
                rule.
            anchor_fault_frac: Share of the anchor kept after a fault; None:
                META_ANCHOR_FAULT_FRAC.
            anchor_weight: Pre-fault anchor weight; None: META_ANCHOR_WEIGHT.
            scenario: An evaluation scenario (``scenario_setup``) every
                training episode and held-out check runs: a specialist on one
                task, the per-task headroom test. Selection then scores that
                scenario alone, without no-regression.
            noregress: How a warm-started arm is held to its source.
                "branch": no held-out branch may regress (NO_REGRESS_*), and
                the anchor adapts per fault kind. "score": only the smoothed
                held-out score must beat the source's, and the source's own
                weights are the fallback (the crash guard of an arm trained
                freely, without the anchor).
        """
        self.name = name
        self.label = label
        self.multitask = bool(multitask)
        self.use_context = bool(use_context)
        self.lagrangian = bool(lagrangian)
        self.action_mask = bool(action_mask)
        self.apn = bool(apn)
        self.apn_soft = bool(apn_soft)
        self.warm_start = warm_start
        self.oracle_task = bool(oracle_task)
        self.gated = gated
        self.anchor_fault_frac = anchor_fault_frac
        self.anchor_weight = anchor_weight
        self.scenario = scenario
        if noregress not in ("branch", "score"):
            raise ValueError(f"noregress must be 'branch' or 'score', got "
                             f"{noregress!r}")
        self.noregress = noregress
        self.blurb = blurb

    def summary(self):
        """Render the arm's switches as a one-line string."""
        on = lambda b: "on" if b else "off"                # noqa: E731
        z = "oracle" if self.oracle_task else on(self.use_context)
        s = (f"multitask={on(self.multitask)} z={z} "
             f"lagrangian={on(self.lagrangian)} mask={on(self.action_mask)} "
             f"apn={on(self.apn)}")
        if self.apn_soft and not self.apn:
            s += " apn_soft=on"
        if self.warm_start:
            s += f" warm={self.warm_start}"
        if self.gated is not None:
            s += f" gate={on(self.gated)}"
        if self.anchor_fault_frac is not None:
            s += f" anchor_after_fault={self.anchor_fault_frac:g}"
        if self.anchor_weight is not None:
            s += f" anchor={self.anchor_weight:g}"
        if self.scenario:
            s += f" scenario={self.scenario}"
        if self.warm_start and self.noregress != "branch":
            s += f" noregress={self.noregress}"
        return s


# The CERL arm trains in two stages. From a random initialization its held-out
# score peaks and then drifts: on Narval (Dec 2026) saferl peaked at iteration
# 290 and collapsed at ~1,000 (training episodes 0 -> 79 violations while the
# critic's Q held), and seed 1 dipped twice. Trained on from that best
# checkpoint with the warm start's stabilizers (history frozen, anchor, L2-SP
# toward the source, no-regression selection), the same policy improved by
# +5.1 / +2.1 / +0.0% (seeds 0, 2, 1) over 1,300-1,690 iterations without a
# collapse. saferl is that second stage, so meta starts from a converged CERL
# agent and is compared against it.
#
# Stage 2 trains on meta's training distribution (fresh prior tasks, faults,
# plant-model mismatch), with no anchor and selected on the held-out score
# with stage 1 as the fallback (``noregress="score"``). Until Dec 2026 it
# trained on the nominal task under the anchor and per-branch no-regression,
# and a specialist trained that way on one leak scenario (Rorqual, Dec 9) beat
# it by +6.7% Pi on the undisturbed tasks and by +8 to +22% on four other
# scenarios: the nominal stage was under-trained, and meta, held to it, tied
# it. ADAPT = meta - saferl now differs in z alone, and meta drops the anchor
# for the same reason.
ARMS = {
    "saferl_scratch": ArmSpec(
        "saferl_scratch", "SAFERL_SCRATCH", multitask=False,
        use_context=False, lagrangian=True, action_mask=True, apn=True,
        apn_soft=False,
        blurb="CERL, stage 1: from a random initialization on the nominal "
              "regime"),
    "saferl": ArmSpec(
        "saferl", "SAFERL", multitask=True, use_context=False,
        lagrangian=True, action_mask=True, apn=True, apn_soft=False,
        warm_start="saferl_scratch", anchor_weight=0.0, noregress="score",
        blurb="constrained RL: duals + stage mask + action projection "
              "(stage 2: trained on from stage 1's best across fresh "
              "disturbed regimes, without task inference)"),
    "meta": ArmSpec(
        "meta", "META", multitask=True, use_context=True,
        lagrangian=True, action_mask=True, apn=True, apn_soft=False,
        warm_start="saferl", anchor_weight=0.0, noregress="score",
        blurb="meta-RL across fresh disturbed regimes: duals + stage mask + "
              "action projection + latent task inference, from saferl's "
              "policy, which acts until the latent detects a fault"),
}

ARM_ORDER = ("saferl", "meta")

# Modules outside metarl that add to ARMS when imported. Rollout workers
# import them at start-up: a spawned worker does not re-import a package's
# ``__main__`` (``python -m five_reactor``), so without this an arm registered
# there is missing in every worker (the Rorqual meta5 run collected and checked
# in-process after KeyError('meta5')).
ARM_MODULES = []

CONTRASTS = (
    ("ADAPT", "meta", "saferl",
     "meta - saferl : meta-RL on top of safe RL, across regimes"),
)


def arm_paths(arm):
    """Checkpoint paths (final, best) for one arm."""
    name = arm.name if isinstance(arm, ArmSpec) else arm
    return (os.path.join(POLICY_DIR, f"{name}.pth"),
            os.path.join(POLICY_DIR, f"{name}_best.pth"))


META_PATH, BEST_META_PATH = arm_paths("meta")


def get_arm(arm):
    """Resolve an arm key or spec to an ``ArmSpec``."""
    if isinstance(arm, ArmSpec):
        return arm
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}; expected one of "
                         f"{', '.join(ARMS)}")
    return ARMS[arm]


def warm_sources(arm):
    """The arms ``arm`` warm-starts from, nearest first (meta: saferl,
    saferl_scratch)."""
    out, src = [], get_arm(arm).warm_start
    while src:
        out.append(src)
        src = get_arm(src).warm_start
    return out


def _train_kinetic():
    """Generate the learned heads' data and fit KineticNet (Safe PPO's recipe).

    A dataset without the discharge profile (from before the storage run-out
    head) is regenerated too.
    """
    import numpy as np
    from metarl.apn.data import DATA_PATH, generate
    from metarl.apn.train import run_pretraining
    current = False
    if os.path.exists(DATA_PATH):
        with np.load(DATA_PATH) as data:
            current = "drain" in data.files
    if not current:
        generate(seed=SEED, workers=APN_DATA_WORKERS or None)
    run_pretraining(seed=SEED)


def _load_apn_for(spec, train_if_missing=False, quiet=False):
    """The APN when the arm calls for one: Safe PPO's multi-head APN.

    Without a trained KineticNet (``policy/apn_kinetic.pth``), or with one
    that predates a learned head, it is trained first when
    ``train_if_missing``; otherwise the APN runs its exact heads only, as
    Safe PPO does.
    """
    if not (spec.apn or spec.apn_soft):
        return None
    from metarl.apn.apn import KINETIC_PATH, MultiHeadAPN
    apn = MultiHeadAPN().to(device)
    if train_if_missing and not apn.load_kinetic(map_location=device):
        print(f"[apn] no current KineticNet at {KINETIC_PATH}: generating its "
              f"data and training it")
        _train_kinetic()
    if not apn.load_kinetic(map_location=device):
        if not quiet:
            print(f"WARNING: no current KineticNet at {KINETIC_PATH} (run "
                  f"python -m metarl.apn.data, then python -m "
                  f"metarl.apn.train); the APN runs its exact heads only.")
        apn = MultiHeadAPN(use_kinetic=False).to(device)
    return apn


def _build_agent(env, arm, train_apn_if_missing=False, quiet=False):
    """Construct the agent for one arm."""
    spec = get_arm(arm)
    apn = _load_apn_for(spec, train_if_missing=train_apn_if_missing,
                        quiet=quiet)
    kwargs = dict(reward_scale=REWARD_SCALE, normalize_rewards=NORMALIZE_REWARDS,
                  alpha_min=ALPHA_MIN,
                  use_film=USE_FILM, use_safeguard=spec.action_mask,
                  apn=apn, apn_penalty_weight=APN_PENALTY_WEIGHT,
                  apn_safety_grad_weight=APN_SAFETY_GRAD_WEIGHT,
                  apn_adaptation=APN_ADAPTATION,
                  apn_hard_project=spec.apn,
                  actor_hidden=NET_ACTOR_HIDDEN, critic_hidden=NET_CRITIC_HIDDEN,
                  critic_token_hidden=NET_CRITIC_TOKEN_HIDDEN,
                  mixer_layers=NET_MIXER_LAYERS, mixer_heads=NET_MIXER_HEADS,
                  net_depth=NET_DEPTH, layer_norm=NET_LAYER_NORM,
                  residual=NET_RESIDUAL, obs_norm=NET_OBS_NORM,
                  encoder_layer_norm=NET_ENCODER_LAYER_NORM,
                  encoder_hidden=NET_ENCODER_HIDDEN,
                  weight_decay=NET_WEIGHT_DECAY,
                  history_hidden=NET_HISTORY_HIDDEN,
                  history_layers=NET_HISTORY_LAYERS,
                  history_attn_dim=NET_HISTORY_ATTN_DIM,
                  history_attn_heads=NET_HISTORY_ATTN_HEADS,
                  history_skip=NET_HISTORY_SKIP,
                  head_hidden=NET_HEAD_HIDDEN,
                  # Every arm's critics read the task descriptor and the
                  # plant's privileged state (training only), so they are
                  # the same networks in every arm.
                  critic_task_context=True,
                  critic_privileged_dim=PRIVILEGED_STATE_DIM)
    if spec.use_context:
        kwargs.update(kl_lambda=META_KL_LAMBDA, encoder_lr=META_ENCODER_LR,
                      aux_mode=AUX_MODE, aux_weight=AUX_WEIGHT,
                      aux_sample_frac=AUX_SAMPLE_FRAC,
                      adapt_gate=arm_gated(spec),
                      gate_weight=GATE_LOSS_WEIGHT,
                      gate_sharpness=GATE_SHARPNESS,
                      gate_init_bias=GATE_INIT_BIAS,
                      explore_noise_beta=META_EXPLORE_NOISE_BETA,
                      aux_state_targets=(META_AUX_STATE_TARGETS
                                         if AUX_MODE == "task" else None),
                      fault_cls_weight=(META_FAULT_CLS_WEIGHT if spec.multitask
                                        else 0.0),
                      train_gate_open=META_TRAIN_GATE_OPEN,
                      encoder_update_every=(META_ENCODER_UPDATE_EVERY
                                            if spec.multitask else 1),
                      critic_detach_z=META_CRITIC_DETACH_Z,
                      oracle_task=spec.oracle_task)
    agent = PEARLAgent(env.stateDim, env.actionDim,
                       use_context=spec.use_context, **kwargs)
    if spec.oracle_task:
        agent.oracle_env = env
    return agent


def arm_gated(arm):
    """Whether an arm acts through the adaptation gate.

    Only a warm-started context arm trained on the disturbed pool. The gate's
    detector is fitted to the fault flag, so nominal-only training never
    opens it: in the Narval ablation (Dec 2026) no_multitask's gate stayed at
    0.00 and every seed evaluated digit for digit as its saferl. An arm's
    ``gated`` overrides the rule (on only with context and a warm start).
    """
    spec = get_arm(arm)
    if spec.gated is not None:
        return bool(spec.gated and spec.use_context and spec.warm_start)
    return bool(spec.use_context and spec.warm_start and spec.multitask)


def _load_preferring_best(agent, best_path, final_path, label, strict=False):
    """Load the ``EVAL_CHECKPOINT`` checkpoint if present, else the other one."""
    order = ((best_path, final_path) if EVAL_CHECKPOINT == "best"
             else (final_path, best_path))
    for p in order:
        if os.path.exists(p):
            try:
                agent.load(p)
            except ValueError as exc:
                raise SystemExit(f"[!] {label}: {exc}") from None
            print(f"[load] {label}: {p}")
            return
    msg = f"[!] {label}: no checkpoint at {best_path} or {final_path}"
    if strict:
        raise SystemExit(msg)
    print(msg + " -- using random weights")


def install_shared_shield(agent, spec):
    """Give ``agent`` the ``EVAL_SHARED_SHIELD`` arm's KineticNet from disk.

    The checkpoint is the one the evaluation loads for that arm
    (``EVAL_CHECKPOINT``), so an arm trained, selected and evaluated through
    this shield sees one shield throughout.

    Returns:
        The checkpoint path, or None when nothing is shared: no shared
        shield, ``spec`` is its source or one of the source's own warm-start
        stages (saferl_scratch, which refines the KineticNet saferl carries
        on), or the agent has no KineticNet.

    Raises:
        SystemExit: If the source arm has no checkpoint with a KineticNet.
    """
    src = EVAL_SHARED_SHIELD
    if (src is None or agent.kinetic is None
            or spec.name in [src] + warm_sources(src)):
        return None
    final_path, best_path = arm_paths(src)
    order = ((best_path, final_path) if EVAL_CHECKPOINT == "best"
             else (final_path, best_path))
    path = next((p for p in order if os.path.exists(p)), None)
    if path is None:
        raise SystemExit(f"[{spec.label}] the shared shield (EVAL_SHARED_SHIELD"
                         f"={src!r}) needs a trained {src} checkpoint "
                         f"({best_path} or {final_path}); train {src} first")
    ckpt = agent._torch_load_safe(path)
    if "apn_kinetic" not in ckpt:
        raise SystemExit(f"[{spec.label}] {path} holds no KineticNet to share")
    agent.install_kinetic(ckpt["apn_kinetic"])
    return path
