"""Starting an arm from another's checkpoint, and its reference score."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training import config as cfg
from metarl.training.arms import (arm_paths, get_arm, _build_agent,
                                  install_shared_shield)
from metarl.training.heldout import blended_heldout_score


def warm_start(spec, agent, n_collect):
    """Load the warm-start source and set the adaptation options.

    Returns:
        Tuple (source checkpoint path or None, actor warm-up iterations).
    """
    if not spec.warm_start:
        return None, 0
    label = spec.label
    actor_warmup = max(1, cfg.META_ACTOR_WARMUP_ITERS)
    src_final, src_best = arm_paths(spec.warm_start)
    src = next((p for p in (src_best, src_final) if os.path.exists(p)), None)
    if src is None:
        raise SystemExit(
            f"[{label}] warm start needs a trained {spec.warm_start} "
            f"checkpoint ({src_best} or {src_final}). Train "
            f"{spec.warm_start} first ('all' trains it before "
            f"{spec.name}), or set warm_start=None in "
            f"ARMS['{spec.name}'].")
    try:
        agent.warm_start_from(src)
    except ValueError as exc:
        raise SystemExit(
            f"[{label}] {exc} Run `python -m metarl "
            f"train_{spec.warm_start}` first, or `all`.") from None
    agent.freeze_obs_norm()
    if spec.use_context:
        agent.actor_z_mean = True
        agent.actor_nominal_weight = cfg.META_ACTOR_NOMINAL_WEIGHT
        n_free = (agent.restrict_actor_to_z(cfg.META_FILM_DECAY)
                  if cfg.META_Z_ONLY_ADAPT else
                  sum(p.numel() for p in agent.actor.parameters()
                      if p.requires_grad))
        print(f"  actor adapts {'only through z' if cfg.META_Z_ONLY_ADAPT else 'freely'}"
              f" ({n_free:,} trainable parameters); its update reads the "
              f"posterior mean, unlabelled transitions weigh "
              f"{cfg.META_ACTOR_NOMINAL_WEIGHT:g}"
              + (f"; FiLM weights decay {cfg.META_FILM_DECAY:g} toward saferl"
                 if cfg.META_Z_ONLY_ADAPT and cfg.META_FILM_DECAY > 0.0 else ""))
    print(f"  warm start: {src}; actor held for {actor_warmup} "
          f"iteration(s); selected above the source's held-out score (source "
          f"as fallback)")
    print(f"  adapting actor: weight decay toward {spec.warm_start}; "
          f"exploration noise "
          + ("white" if agent.explore_noise_beta == 0.0 else
             f"colored (1/f^{agent.explore_noise_beta:g})"))
    if agent.adapt_gate:
        print(f"  adaptation gate: {spec.warm_start}'s policy acts until "
              f"a detector on z (fitted to the privileged fault flag, "
              f"weight {cfg.GATE_LOSS_WEIGHT:g}) opens it; sharpness "
              f"{cfg.GATE_SHARPNESS:g}"
              + "; training rollouts act through the actor everywhere "
                "(gate open)")
    if agent.fault_head is not None:
        print(f"  fault-kind classifier on z: class-balanced, weight "
              f"{agent.fault_cls_weight:g} (privileged target, training "
              f"only)")
    if spec.use_context:
        print(f"  {n_collect} episodes per iteration; encoder steps on "
              f"1 update in {agent.encoder_update_every}")
    return src, actor_warmup


def training_shield(spec, agent):
    """Hold the evaluation's shared shield fixed, or refine the arm's own.

    An arm evaluated through ``EVAL_SHARED_SHIELD``'s KineticNet trains and
    is selected through it too; otherwise the held-out checks would reward a
    better shield that the evaluation then swaps out.
    """
    path = install_shared_shield(agent, spec)
    if path is None:
        agent.enable_refiner(cfg.APN_REFINE_EVERY, cfg.APN_REFINE_EPISODES, seed=cfg.SEED)
        return
    print(f"  shield: {cfg.EVAL_SHARED_SHIELD}'s KineticNet from {path}, held "
          f"fixed (the evaluation's shared shield)")


def source_score(spec, env, src, heldout):
    """The warm-start source's held-out result, as it runs."""
    src_spec = get_arm(spec.warm_start)
    ref_agent = _build_agent(env, src_spec)
    ref_agent.load(src)
    print(f"  scoring the reference ({src_spec.name}, "
          f"apn={'on' if src_spec.apn else 'off'}) ...")
    ref = blended_heldout_score(env, ref_agent, heldout,
                                disturbed=spec.multitask)
    print(f"  reference: undisturbed {ref['undisturbed_violations']:.2f}"
          f" viol / {ref['undisturbed_on_spec_ethanol']:.3e} on-spec "
          f"eth; panel {ref['disturbed_violations']:.2f} viol / "
          f"{ref['disturbed_on_spec_ethanol']:.3e} on-spec eth; "
          f"plant score {ref['score']:.4e}")
    return ref


def exempt_checks(spec, ref_score):
    """The checks on which the source itself exceeds the violation limits.

    They do not count against this arm.
    """
    skip = set()
    if ref_score is None:
        return skip
    for name, p in ref_score["panel"].items():
        if (name.split("@")[0] in cfg.SELECT_FAULT_KINDS
                and (p["violations"] > cfg.SELECT_MAX_VIOL
                     or p["viol_tail"] > cfg.SELECT_MAX_TAIL_VIOL)):
            skip.add(name)
    if skip:
        print(f"  {spec.warm_start} exceeds the violation limits on "
              + ", ".join(f"{n} ({ref_score['panel'][n]['violations']:.1f}"
                          f" mean, {ref_score['panel'][n]['viol_tail']:.1f}"
                          f" tail)" for n in sorted(skip))
              + "; not gated there")
    return skip
