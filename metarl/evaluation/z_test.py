"""The z test: does meta's z say what is wrong, and do its actions follow it?"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import json
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.fault_tracking import CONSEQUENCE_ONLY_FAULTS
from metarl.training import config as cfg
from metarl.training.arms import (ARMS, BEST_META_PATH, META_PATH,
                                  _build_agent, _load_preferring_best)
from metarl.training.tasks import seed_everything, make_arm_env, make_task_pool
from metarl.training.rollouts import _start_episode, _advance, _episode_metrics
from metarl.evaluation.scenarios import EVAL_ID_SEED
from metarl.training.metrics import (latent_separability, gate_opening,
                                     _finite_mean, _paired_delta,
                                     _fmt_delta_sci)
from metarl.training.logs import _json_default


def _z_rollout(env, agent, task, disturbance=None, z_mode="mean", fixed_z=None,
               keep_states=False, index=0):
    """Roll out once, optionally deploying a caller-supplied latent.

    Returns:
        The episode's metrics (``_episode_metrics``) plus ``states`` and
        ``times`` (each acted-on observation and its inner step; empty
        without ``keep_states``) and ``gate_times`` (every decision's step).
    """
    prev = agent.z_mode
    try:
        agent.z_mode = z_mode
        ep = _start_episode(env, agent, task, disturbance, index,
                            keep_states=keep_states)
        if z_mode == "fixed" and fixed_z is not None:
            agent.set_fixed_z(fixed_z)
        _advance(env, agent, ep)
        out = _episode_metrics(env, agent, ep)
    finally:
        agent.z_mode = prev
    times = np.asarray(ep["t_traj"], dtype=int)
    out.update(states=ep["states"] or [],
               times=times.tolist() if keep_states else [],
               gate_times=times,
               gate_labels=np.asarray(ep["label_traj"], dtype=bool))
    return out


def _probe_states(states, times, split, after, n):
    """Up to ``n`` observations from one side of an inner step, evenly spaced."""
    idx = [i for i, t in enumerate(times) if (t > split) == bool(after)]
    if len(idx) > n:
        idx = [idx[int(k)] for k in np.linspace(0, len(idx) - 1, n)]
    return [states[i] for i in idx]


def _actions_under_z(agent, states, z_vec, gate=None):
    """Re-score fixed observations under a fixed latent (optionally forcing the gate)."""
    if not states:
        return np.zeros((0, agent.action_dim)), np.zeros((0, agent.action_dim))
    # The policy is recurrent: every state is scored from the same snapshot
    # of its history state, which is restored afterwards.
    snap, prev_gate = agent.posterior_state(), agent.gate_override
    z_t = torch.as_tensor(np.asarray(z_vec, dtype=np.float32),
                          device=agent.z.device).reshape(-1)
    try:
        agent.gate_override = gate
        safe, raw = [], []
        for s in states:
            agent.set_posterior_state(snap)
            agent.z = z_t
            a, r = agent.select_action(s, deterministic=True)
            safe.append(a)
            raw.append(r)
        return np.stack(safe), np.stack(raw)
    finally:
        agent.set_posterior_state(snap)
        agent.gate_override = prev_gate


def _free_dims(agent, states):
    """Each observation's stage mask [n, action_dim] (1: the dimension is free)."""
    obs = torch.as_tensor(np.asarray(states, dtype=np.float32),
                          device=agent.z.device)
    with torch.no_grad():
        mask = agent._stage_mask(obs)
    return (np.ones((len(states), agent.action_dim)) if mask is None
            else mask.cpu().numpy())


def _free_gap(a1, a2, free):
    """Mean |a1 - a2| over the free dimensions only."""
    n = float(free.sum())
    return float((np.abs(a1 - a2) * free).sum() / n) if n > 0 else float("nan")


def actor_z_sensitivity(agent, task, n_states=cfg.Z_INFORM_PROBE_STATES, seed=0):
    """d|a|/d|z|: how far the actor's action moves per unit change of z.

    Scores ``n_states`` observations of one undisturbed episode (on a fresh
    environment, so no evaluated arm's duals move) under two prior draws of
    z with the gate forced open. This catches an actor that ignores a
    perfectly good z.

    The gap is the actor's own action (before the mask and the APN) on the
    stage's free dimensions: the locked ones never move and would dilute it.
    """
    env = make_arm_env(ARMS["meta"])
    m = _z_rollout(env, agent, task, None, z_mode="mean", keep_states=True)
    states = _probe_states(m["states"], m["times"], -1, True, n_states)
    rng = np.random.default_rng(seed)
    sens = []
    for s in states:
        z1 = rng.standard_normal(agent._z_dim).astype(np.float32)
        z2 = rng.standard_normal(agent._z_dim).astype(np.float32)
        _, r1 = _actions_under_z(agent, [s], z1, gate=1.0)
        _, r2 = _actions_under_z(agent, [s], z2, gate=1.0)
        sens.append(_free_gap(r1, r2, _free_dims(agent, [s]))
                    / max(float(np.mean(np.abs(z1 - z2))), 1e-12))
    return float(np.nanmean(sens)) if sens else float("nan")


def _action_probes(agent, episodes, z_mus, swap, onset, after):
    """How far the actions move when z is replaced, at states of ``episodes``.

    Args:
        z_mus: Each episode's own final z.
        swap: For each episode, the one whose z it is given.
        after: Use states after the fault's onset (else before it).

    Returns:
        Dict of means over the episodes: ``safe`` / ``raw`` (executed / actor's
        action under another episode's z), ``zero`` (under z = 0), ``dz`` (how
        far apart the two z are) and ``prior_sens`` (action change per unit of
        z, gate open, free dimensions; ``prior_sens_executed``: all).
    """
    d_safe, d_raw, d_zero, dz, sens, sens_exec = [], [], [], [], [], []
    rng = np.random.default_rng(0)
    for i, m in enumerate(episodes):
        states = _probe_states(m["states"], m["times"], onset, after,
                               cfg.Z_INFORM_PROBE_STATES)
        z1 = rng.standard_normal(agent._z_dim).astype(np.float32)
        z2 = rng.standard_normal(agent._z_dim).astype(np.float32)
        if not states:
            continue
        own, other = z_mus[i], z_mus[swap[i]]
        a_own, r_own = _actions_under_z(agent, states, own)
        a_oth, r_oth = _actions_under_z(agent, states, other)
        a_zero, _ = _actions_under_z(agent, states, np.zeros_like(own))
        d_safe.append(float(np.mean(np.abs(a_own - a_oth))))
        d_raw.append(float(np.mean(np.abs(r_own - r_oth))))
        d_zero.append(float(np.mean(np.abs(a_own - a_zero))))
        dz.append(float(np.mean(np.abs(own - other))))
        a1, r1 = _actions_under_z(agent, states, z1, gate=1.0)
        a2, r2 = _actions_under_z(agent, states, z2, gate=1.0)
        dist = float(np.mean(np.abs(z1 - z2)))
        sens.append(_free_gap(r1, r2, _free_dims(agent, states)) / dist)
        sens_exec.append(float(np.mean(np.abs(a1 - a2))) / dist)

    def mean(xs):
        return float(np.mean(xs)) if xs else float("nan")
    return {"safe": mean(d_safe), "raw": mean(d_raw), "zero": mean(d_zero),
            "dz": mean(dz), "prior_sens": mean(sens),
            "prior_sens_executed": mean(sens_exec)}


def _verdict(snr, action_change, sensitivity, metric_varies, costs_something,
             gate_post, disturbed):
    """The scenario's result: the first requirement that fails, or PASS.

    Args:
        snr: How well z separates the tasks.
        action_change: Change of the action under another task's z.
        sensitivity: Change of the action per unit of z.
        metric_varies: Whether the results differ between tasks at all.
        costs_something: Whether the wrong z made the result worse.
        gate_post: Mean gate opening after the onset (None: no gate).
        disturbed: Whether the scenario has a fault.
    """
    enc_ok = snr > cfg.Z_INFORM_MIN_SNR
    act_ok = sensitivity > cfg.Z_INFORM_MIN_PRIOR_SENS
    if not enc_ok and not act_ok:
        verdict = "FAIL(encoder AND actor)"
    elif not enc_ok:
        verdict = "FAIL(encoder only)"
    elif not act_ok:
        verdict = "FAIL(actor ignores z)"
    elif not action_change > cfg.Z_INFORM_MIN_ACTION_DELTA:
        verdict = "FAIL(sensitivity)"
    elif not metric_varies:
        verdict = "INCONCLUSIVE(metric saturated)"
    elif not costs_something:
        verdict = "INCONCLUSIVE(no measurable consequence)"
    else:
        verdict = "PASS"
    if gate_post is None or gate_post >= 0.5:
        return verdict
    # The gate stayed (mostly) shut, so saferl acted.
    if not disturbed:
        return "BASE(gate shut: saferl acts, as designed undisturbed)"
    if verdict == "PASS":
        return f"PASS(partial detection: gate open {gate_post:.0%} after onset)"
    return (f"FAIL(gate: fault not detected, saferl acts; "
            f"the cascade read {verdict})")


def _real(delta):
    return delta["significant"] and not delta["negligible"]


def _test_scenario(env, agent, tasks, dist, onset):
    """Every measurement of the z test on one scenario (``dist``: its fault)."""
    n = len(tasks)
    swap = [(i + 1) % n for i in range(n)]
    own = [_z_rollout(env, agent, t, dist, z_mode="mean", keep_states=True,
                      index=i) for i, t in enumerate(tasks)]
    z_mus = np.stack([m["z_mu"] for m in own])
    sep = latent_separability(z_mus, [m["z_sigma_sq"] for m in own])

    # A fault that shows only through an alarm counts from that alarm on.
    hidden = dist is not None and dist["kind"] in CONSEQUENCE_ONLY_FAULTS
    gate_pre = _finite_mean([
        gate_opening(m["gate_traj"][m["gate_times"] <= onset]) for m in own])
    gate_post = _finite_mean([
        gate_opening(m["gate_traj"][m["gate_labels"] if hidden
                                    else m["gate_times"] > onset])
        for m in own])
    post = _action_probes(agent, own, z_mus, swap, onset, after=True)
    pre = _action_probes(agent, own, z_mus, swap, onset, after=False)

    # The same episodes with another task's z, and with z = 0.
    swapped = [_z_rollout(env, agent, t, dist, z_mode="fixed",
                          fixed_z=z_mus[swap[i]], index=i)
               for i, t in enumerate(tasks)]
    zeroed = [_z_rollout(env, agent, t, dist, z_mode="zero", index=i)
              for i, t in enumerate(tasks)]

    def col(rows, key):
        return np.array([m[key] for m in rows], dtype=float)
    v_own, v_swap, v_zero = (col(r, "violations") for r in (own, swapped, zeroed))
    e_own, e_swap, e_zero = (col(r, "on_spec_ethanol")
                             for r in (own, swapped, zeroed))
    swap_v, zero_v = _paired_delta(v_swap, v_own), _paired_delta(v_zero, v_own)
    swap_e, zero_e = _paired_delta(e_own, e_swap), _paired_delta(e_own, e_zero)
    v_spread = float(np.std(v_own))
    e_spread = float(np.std(e_own) / max(abs(np.mean(e_own)), 1e-12))

    verdict = _verdict(
        sep["snr"], post["safe"], post["prior_sens"],
        metric_varies=v_spread > 0.5 or e_spread > cfg.Z_INFORM_MIN_METRIC_SPREAD,
        costs_something=_real(swap_v) or _real(swap_e),
        gate_post=gate_post if agent.adapt_gate else None,
        disturbed=dist is not None)
    return {
        "n_tasks": n, "disturbance": dist,
        "z_snr": sep["snr"], "z_snr_per_dim": sep["snr_per_dim"],
        "z_snr_mean_ratio": sep["mean_ratio"],
        "z_spread": sep["spread"], "z_post_std": sep["post_std"],
        "z_abs_mean": float(np.mean(np.abs(z_mus))),
        "z_mu_per_task": z_mus.tolist(),
        "gate_open_pre_onset": gate_pre,
        "gate_open_post_onset": gate_post,
        "gate_post_from_first_alarm": bool(hidden),
        "probe_split_step": int(onset),
        "action_delta_swapped_safe": post["safe"],
        "action_delta_swapped_raw": post["raw"],
        "action_delta_zero_safe": post["zero"],
        "swap_latent_distance": post["dz"],
        "action_sens_prior_scale": post["prior_sens"],
        "action_sens_prior_scale_executed": post["prior_sens_executed"],
        "action_delta_swapped_safe_pre_onset": pre["safe"],
        "action_sens_prior_scale_pre_onset": pre["prior_sens"],
        "viol_sd_across_tasks": v_spread,
        "on_spec_ethanol_rel_sd_across_tasks": e_spread,
        "viol_matched": v_own.tolist(), "viol_swapped": v_swap.tolist(),
        "viol_zeroed": v_zero.tolist(),
        "on_spec_ethanol_matched": e_own.tolist(),
        "swap_cost_viol": swap_v, "zero_cost_viol": zero_v,
        "swap_cost_ethanol": swap_e, "zero_cost_ethanol": zero_e,
        "verdict": verdict,
    }


def z_informativeness(episodes=None):
    """Test on several faults whether meta infers z and acts on it.

    A scenario passes if z differs between tasks, the actions follow z, and
    giving the agent another task's z makes the result worse.

    Returns:
        Dict scenario -> measurements, also written to
        ``z_informativeness.json``.
    """
    seed_everything(cfg.SEED)
    n_ep = cfg.Z_INFORM_EPISODES if episodes is None else int(episodes)
    if n_ep < 2:
        raise SystemExit("z_informativeness needs at least 2 tasks")
    env = make_arm_env(ARMS["meta"])
    agent = _build_agent(env, "meta")
    _load_preferring_best(agent, BEST_META_PATH, META_PATH, "meta", strict=True)
    tasks = make_task_pool(n_ep, seed=EVAL_ID_SEED, ood=False)
    onset = env.max_steps // 2

    scenarios = {"undisturbed": None}
    for kind, mag, reactor in cfg.Z_INFORM_DISTURBANCES:
        scenarios[f"{kind}@{mag:g}"] = {"kind": kind, "onset": onset,
                                        "magnitude": mag, "reactor": reactor}
    out = {}
    print(f"z_informativeness: {n_ep} tasks x {len(scenarios)} scenarios")
    for name, dist in scenarios.items():
        r = out[name] = _test_scenario(env, agent, tasks, dist, onset)
        print(f"  {name:<26} SNR {r['z_snr']:>5.2f}  gate(pre/post) "
              f"{r['gate_open_pre_onset']:.2f}/{r['gate_open_post_onset']:.2f}"
              f"  d|a|/d|z| {r['action_sens_prior_scale']:.1e}  "
              f"wrong-z eth {_fmt_delta_sci(r['swap_cost_ethanol'])}"
              f"  -> {r['verdict']}")
    os.makedirs(cfg.LOG_DIR, exist_ok=True)
    path = os.path.join(cfg.LOG_DIR, "z_informativeness.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=_json_default)
    print(f"\nwrote {path}")
    print("If the verdict is not PASS (or BASE undisturbed), ADAPT cannot be "
          "attributed to task inference, and a null ADAPT must not be "
          "reported as a negative result for meta-RL.")
    return out
