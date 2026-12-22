"""The two arms (``ARMS``), their checkpoints and the agent each one runs."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.agent.common import device
from metarl.agent.pearl import PEARLAgent
from metarl.training import config as cfg


class ArmSpec:
    """What distinguishes one arm from another: a few on/off switches."""

    def __init__(self, name, label, multitask, use_context, lagrangian,
                 action_mask, apn, blurb, warm_start=None):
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
            warm_start: Key of an arm whose trained checkpoint this arm starts
                from. Its smoothed held-out score must beat the source's,
                whose own weights are the fallback (a crash guard), and with
                context it is gated (GATE_*).
        """
        self.name = name
        self.label = label
        self.multitask = bool(multitask)
        self.use_context = bool(use_context)
        self.lagrangian = bool(lagrangian)
        self.action_mask = bool(action_mask)
        self.apn = bool(apn)
        self.warm_start = warm_start
        self.blurb = blurb

    def summary(self):
        """Render the arm's switches as a one-line string."""
        on = lambda b: "on" if b else "off"                # noqa: E731
        s = (f"multitask={on(self.multitask)} z={on(self.use_context)} "
             f"lagrangian={on(self.lagrangian)} mask={on(self.action_mask)} "
             f"apn={on(self.apn)}")
        if self.warm_start:
            s += f" warm={self.warm_start}"
        return s


# saferl trains in two stages: from random weights (saferl_scratch), whose
# score peaks and then collapses, and on from that run's best checkpoint
# (saferl), which stays stable. meta starts from saferl and is compared
# against it.
ARMS = {
    "saferl_scratch": ArmSpec(
        "saferl_scratch", "SAFERL_SCRATCH", multitask=False,
        use_context=False, lagrangian=True, action_mask=True, apn=True,
        blurb="CERL, stage 1: from a random initialization on the nominal "
              "regime"),
    "saferl": ArmSpec(
        "saferl", "SAFERL", multitask=False, use_context=False,
        lagrangian=True, action_mask=True, apn=True,
        warm_start="saferl_scratch",
        blurb="constrained RL on the nominal regime: duals + stage mask + "
              "action projection (stage 2: trained on freely from stage "
              "1's best)"),
    "meta": ArmSpec(
        "meta", "META", multitask=True, use_context=True,
        lagrangian=True, action_mask=True, apn=True,
        warm_start="saferl",
        blurb="meta-RL across fresh disturbed regimes: duals + stage mask + "
              "action projection + latent task inference, from saferl's "
              "policy, which acts until the latent detects a fault"),
}

ARM_ORDER = ("saferl", "meta")

# Modules that add arms to ARMS when imported (the ablation, five_reactor).
# Worker processes import them at start-up, because they start with a fresh
# Python that knows only the arms above.
ARM_MODULES = []

CONTRASTS = (
    ("ADAPT", "meta", "saferl",
     "meta - saferl : meta-RL on top of safe RL, across regimes"),
)


def arm_paths(arm):
    """Checkpoint paths (final, best) for one arm."""
    name = arm.name if isinstance(arm, ArmSpec) else arm
    return (os.path.join(cfg.POLICY_DIR, f"{name}.pth"),
            os.path.join(cfg.POLICY_DIR, f"{name}_best.pth"))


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
        generate(seed=cfg.SEED, workers=cfg.APN_DATA_WORKERS or None)
    run_pretraining(seed=cfg.SEED)


def _load_apn_for(spec, train_if_missing=False, quiet=False):
    """The APN when the arm calls for one: Safe PPO's multi-head APN.

    Without a trained KineticNet (``policy/apn_kinetic.pth``), or with one
    that predates a learned head, it is trained first when
    ``train_if_missing``; otherwise the APN runs its exact heads only, as
    Safe PPO does.
    """
    if not spec.apn:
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
    kwargs = dict(use_context=spec.use_context, use_mask=spec.action_mask,
                  apn=apn, pomdp=env.pomdp,
                  lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY,
                  gamma=cfg.GAMMA, tau=cfg.TAU, alpha_min=cfg.ALPHA_MIN,
                  apn_penalty_weight=cfg.APN_PENALTY_WEIGHT,
                  apn_safety_grad_weight=cfg.APN_SAFETY_GRAD_WEIGHT)
    if spec.use_context:
        kwargs.update(encoder_lr=cfg.META_ENCODER_LR,
                      kl_lambda=cfg.META_KL_LAMBDA,
                      aux_weight=cfg.AUX_WEIGHT,
                      aux_sample_frac=cfg.AUX_SAMPLE_FRAC,
                      aux_state_targets=cfg.META_AUX_STATE_TARGETS,
                      explore_noise_beta=cfg.META_EXPLORE_NOISE_BETA,
                      adapt_gate=arm_gated(spec),
                      gate_weight=cfg.GATE_LOSS_WEIGHT,
                      gate_sharpness=cfg.GATE_SHARPNESS,
                      gate_init_bias=cfg.GATE_INIT_BIAS)
        if spec.multitask:
            kwargs.update(fault_cls_weight=cfg.META_FAULT_CLS_WEIGHT,
                          encoder_update_every=cfg.META_ENCODER_UPDATE_EVERY)
    return PEARLAgent(env.stateDim, env.actionDim, **kwargs)


def arm_gated(arm):
    """Whether an arm acts through the adaptation gate.

    Only a warm-started context arm trained on the disturbed pool. The gate's
    detector is fitted to the fault flag, so without faults in training it
    never opens.
    """
    spec = get_arm(arm)
    return bool(spec.use_context and spec.warm_start and spec.multitask)


def _load_preferring_best(agent, best_path, final_path, label, strict=False):
    """Load the ``EVAL_CHECKPOINT`` checkpoint if present, else the other one."""
    order = ((best_path, final_path) if cfg.EVAL_CHECKPOINT == "best"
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
    src = cfg.EVAL_SHARED_SHIELD
    if (src is None or agent.kinetic is None
            or spec.name in [src] + warm_sources(src)):
        return None
    final_path, best_path = arm_paths(src)
    order = ((best_path, final_path) if cfg.EVAL_CHECKPOINT == "best"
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
