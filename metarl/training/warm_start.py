"""Starting an arm from another's checkpoint, and its reference score."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────

try:
    import tqdm
    _trange = tqdm.trange
except ImportError:                                    # pragma: no cover
    _trange = range

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training.config import (APN_REFINE_EVERY, APN_REFINE_EPISODES,
                                    SEED, HELDOUT_Z_MODE, SELECT_MAX_VIOL,
                                    SELECT_MAX_TAIL_VIOL, GATE_FAULT_KINDS,
                                    META_ACTOR_WARMUP_ITERS, GATE_LOSS_WEIGHT,
                                    GATE_SHARPNESS, EVAL_SHARED_SHIELD,
                                    META_Z_ONLY_ADAPT, META_ACTOR_Z_MEAN,
                                    META_FILM_DECAY, META_ACTOR_NOMINAL_WEIGHT)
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
    actor_warmup = max(1, META_ACTOR_WARMUP_ITERS)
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
        agent.warm_start_from(src, decay_to_source=True)
    except ValueError as exc:
        raise SystemExit(
            f"[{label}] {exc} Run `python -m metarl "
            f"train_{spec.warm_start}` first, or `all`.") from None
    agent.freeze_obs_norm()
    if spec.use_context:
        agent.actor_z_mean = META_ACTOR_Z_MEAN
        agent.actor_nominal_weight = META_ACTOR_NOMINAL_WEIGHT
        n_free = (agent.restrict_actor_to_z(META_FILM_DECAY)
                  if META_Z_ONLY_ADAPT else
                  sum(p.numel() for p in agent.actor.parameters()
                      if p.requires_grad))
        print(f"  actor adapts {'only through z' if META_Z_ONLY_ADAPT else 'freely'}"
              f" ({n_free:,} trainable parameters); its update reads "
              f"{'the posterior mean' if META_ACTOR_Z_MEAN else 'a sampled z'}"
              f", unlabelled transitions weigh {META_ACTOR_NOMINAL_WEIGHT:g}"
              + (f"; FiLM weights decay {META_FILM_DECAY:g} toward saferl"
                 if META_Z_ONLY_ADAPT and META_FILM_DECAY > 0.0 else ""))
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
              f"weight {GATE_LOSS_WEIGHT:g}) opens it; sharpness "
              f"{GATE_SHARPNESS:g}"
              + ("; training rollouts act through the actor everywhere "
                 "(gate open)" if agent.train_gate_open else ""))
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
    is selected through it too. In the Rorqual run meta refined its own copy
    for 1,620 iterations: at its selected check the gate was shut (0.02) on
    the undisturbed tasks, so saferl's actor acted, yet it scored 1.25
    violations and 7.19e7 on-spec ethanol there against saferl's 2.94 and
    7.09e7. Selection and early stopping were ranking the refined shield,
    which the evaluation then swapped out.
    """
    path = install_shared_shield(agent, spec)
    if path is None:
        agent.enable_refiner(APN_REFINE_EVERY, APN_REFINE_EPISODES, seed=SEED)
        return
    print(f"  shield: {EVAL_SHARED_SHIELD}'s KineticNet from {path}, held "
          f"fixed (the evaluation's shared shield)")


def source_score(spec, env, src, heldout):
    """The warm-start source's held-out result, as it runs."""
    src_spec = get_arm(spec.warm_start)
    ref_agent = _build_agent(env, src_spec)
    ref_agent.load(src)
    print(f"  scoring the reference ({src_spec.name}, "
          f"apn={'on' if src_spec.apn else 'off'}) ...")
    ref = blended_heldout_score(env, ref_agent, heldout, z_mode=HELDOUT_Z_MODE,
                                disturbed=spec.multitask)
    print(f"  reference: undisturbed {ref['undisturbed_violations']:.2f}"
          f" viol / {ref['undisturbed_on_spec_ethanol']:.3e} on-spec "
          f"eth; panel {ref['disturbed_violations']:.2f} viol / "
          f"{ref['disturbed_on_spec_ethanol']:.3e} on-spec eth; "
          f"plant score {ref['score']:.4e}")
    return ref


def gate_skip_branches(spec, ref_score):
    """Panel checks the source itself fails the absolute gate on.

    The absolute gate leaves those out of a check's gated violations.
    """
    skip = set()
    if ref_score is None:
        return skip
    for name, p in ref_score["panel"].items():
        if (name.split("@")[0] in GATE_FAULT_KINDS
                and (p["violations"] > SELECT_MAX_VIOL
                     or p["viol_tail"] > SELECT_MAX_TAIL_VIOL)):
            skip.add(name)
    if skip:
        print(f"  {spec.warm_start} fails the absolute gate on "
              + ", ".join(f"{n} ({ref_score['panel'][n]['violations']:.1f}"
                          f" mean, {ref_score['panel'][n]['viol_tail']:.1f}"
                          f" tail)" for n in sorted(skip))
              + "; not gated there")
    return skip
