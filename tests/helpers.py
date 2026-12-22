"""Scripted policies, constants and agent builders the checks share."""

import contextlib
import os
import sys

import numpy as np

from metarl.env.config import (N_REACTORS, nominal_task, sample_task, R_MASS,
                               R_STAGE, REACTOR_FLOW_SCALE)
from metarl.env.layout import (STATE_DIM, ACTION_DIM, STORAGE_CHANNEL,
                               apply_stage_mask_np,
                               reactor_channel)
from metarl.agent.pearl import PEARLAgent
from metarl.training import config as cfg
from metarl.training.rollouts import collect_rollout
from metarl.training.tasks import draw_faults

# The repository root, and Fermentation-PPO's checkout for the parity check.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PPO_ROOT = os.environ.get("FERMENTATION_PPO_ROOT",
                          os.path.join(os.path.dirname(_ROOT), "Fermentation-PPO"))
CTX = cfg.CONTEXT_SIZE
T1 = -0.34657359          # clock action of exactly 1.0x
# Fault kinds that cost the scripted policies nothing: killed yeast regrows
# within the batch.
TIE_EXPECTED_KINDS = ("cell_viability",)
# Files taken from Fermentation-PPO unchanged but for comments and imports
# (metarl/... -> its path).
SAME_CODE = {
    "env/kinetics.py": "envs/kinetics.py",
    "env/disturbances.py": "envs/disturbances.py",
    **{f"apn/{m}.py": f"safety/{m}.py" for m in (
        "constants", "kinetic", "apn", "adaptation", "plant_sim", "data",
        "train", "refiner", "validate")},
    "apn/validation_plots.py": "reporting/validation_plots.py",
}


def _clock(x):
    """Clock multiplier -> action value."""
    return 2.0 * (x - 0.5) / 1.5 - 1.0


def _stage(obs, i):
    return int(np.argmax(obs[reactor_channel(i, R_STAGE):
                             reactor_channel(i, R_STAGE) + 5]))


def _pol_idle(obs):
    """No feed, no discharge, unit clocks."""
    return np.tile([T1, -1.0, -1.0, -1.0], N_REACTORS)


def _pol_deliberate(obs, target=0.80, s_cap=0.85, clocks=(1.0, 0.8, 0.6)):
    """Staggered scheduler: clocks 1.0 / 0.8 / 0.6x through charge and
    co-feed, feed toward a mass target scaled by each pump's size, drain only
    while the tank has room."""
    a = []
    S = obs[STORAGE_CHANNEL]
    for i in range(N_REACTORS):
        m = obs[reactor_channel(i, R_MASS)]
        st = _stage(obs, i)
        hr = np.clip((target - m) / 0.15, 0.0, 1.0)
        frac = hr / REACTOR_FLOW_SCALE[i] if REACTOR_FLOW_SCALE[i] > 1 else hr
        f = 2.0 * frac - 1.0
        out = 1.0 if (st == 3 and S < s_cap) else -1.0
        c = _clock(clocks[i]) if st in (0, 1) else T1
        a += [c, f, f, out]
    return np.array(a)


def _pol_open_loop(obs, clocks=(1.0, 0.8, 0.6), s_cap=0.85):
    """The scheduler's recipe at FIXED feed rates, sized so each vessel
    reaches ~80% of Mmax on the nominal plant: blind to the level, so a pump
    fault reaches the inventory constraints. The plant's clean reference."""
    a = []
    S = obs[STORAGE_CHANNEL]
    for i in range(N_REACTORS):
        st = _stage(obs, i)
        u = min(1.0, 0.784 * clocks[i] / REACTOR_FLOW_SCALE[i])
        out = 1.0 if (st == 3 and S < s_cap) else -1.0
        c = _clock(clocks[i]) if st in (0, 1) else T1
        a += [c, 2.0 * u - 1.0, 2.0 * u - 1.0, out]
    return np.array(a)


def _pol_full_throttle(obs):
    """Every pump and valve fully open, unit clocks (the stage mask applies)."""
    return np.tile([T1, 1.0, 1.0, 1.0], N_REACTORS)


@contextlib.contextmanager
def _raises(exc, what):
    """Fail with ``what`` unless the block raises ``exc``."""
    try:
        yield
    except exc:
        return
    raise AssertionError(what)


def _run(env, policy, task=None, faults=(), record=None):
    """Roll out a scripted policy through the stage mask.

    Returns:
        Tuple (total_reward, violation_counts, last_info, extras) where extras
        sums prod / clawback, keeps the per-reactor events and any
        ``record(env, info)`` outputs.
    """
    env.clear_disturbances()
    for f in faults:
        env.schedule_disturbance(*f[:3], reactor=f[3] if len(f) > 3 else None)
    env.set_task(task if task is not None else nominal_task())
    obs = env.reset()
    total, counts, done, info = 0.0, {}, False, {}
    extras = {"prod": 0.0, "clawback": 0.0, "steps": 0, "rec": [],
              "reactor_events": np.zeros(N_REACTORS, dtype=np.int64)}
    while not done:
        obs, r, done, info = env.step(apply_stage_mask_np(obs, policy(obs)))
        total += r
        extras["prod"] += info["prod"]
        extras["clawback"] += info["clawback"]
        extras["steps"] += 1
        extras["reactor_events"] += info["reactor_violation_events"]
        for k, v in info["violation_counts"].items():
            counts[k] = counts.get(k, 0) + v
        if record is not None:
            extras["rec"].append(record(env, info))
    return total, counts, info, extras


def _ppo_modules():
    """Fermentation-PPO's environment modules, or None without its checkout."""
    if not os.path.isdir(os.path.join(PPO_ROOT, "envs")):
        return None
    if PPO_ROOT not in sys.path:
        sys.path.insert(0, PPO_ROOT)
    import importlib
    return {m: importlib.import_module(f"envs.{m}")
            for m in ("config", "safe", "disturbances")}


def _ctx_agent(**kw):
    """A context agent configured as the meta arm (gate optional)."""
    return PEARLAgent(STATE_DIM, ACTION_DIM,
                      aux_state_targets=cfg.META_AUX_STATE_TARGETS, **kw)


def _faulted_rollout(env, agent, replay, rng, patterns=None):
    """One training episode on a fresh task, with a fault drawn as in training."""
    task = sample_task(rng)
    _, faults = draw_faults(rng, env.max_steps, patterns=patterns)
    return collect_rollout(env, agent, replay, 0, task, schedule=faults)
