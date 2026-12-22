"""Environments, task pools and fault schedules."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import random

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import (sample_task, N_REACTORS, CTX_SOLIDS, CTX_GX,
                               CTX_GAIN)
from metarl.env.adapter import PlantFermentationEnv
from metarl.env.disturbances import PLANT_DISTURBANCES, pattern_schedule
from metarl.training import fault_config as fault_cfg
from metarl.training import config as cfg


def seed_everything(seed):
    """Seed Python, NumPy and Torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_env(lagrangian=True):
    """The plant, with the study's constraint prices.

    Args:
        lagrangian: Price violations with Lagrange multipliers; False: with
            fixed penalties.

    Returns:
        A ``PlantFermentationEnv``.
    """
    env = PlantFermentationEnv()
    env.reset_lambdas_per_episode = True
    env.lagrange_max = cfg.LAGRANGE_MAX
    env.use_lagrangian = lagrangian
    return env


def make_arm_env(spec):
    """The environment an ``ArmSpec`` trains and is evaluated on."""
    return make_env(lagrangian=spec.lagrangian)


def make_task_pool(n, seed=0, ood=False):
    """Draw a reproducible pool of tasks."""
    rng = np.random.default_rng(seed)
    return [sample_task(rng, ood=ood) for _ in range(n)]


def corner_risk(task):
    """Overflow-proneness of a task, as a scalar (higher is more prone).

    A rule of thumb: ``feed_solids * feed_gain / feed_gx``, for the pump that
    delivers the most.
    """
    ctx = np.asarray(task["context"], dtype=float)
    gains = ctx[CTX_GAIN:CTX_GAIN + N_REACTORS]
    return float(ctx[CTX_SOLIDS] * np.max(gains) / max(ctx[CTX_GX], 1e-9))


def make_corner_tasks(n=None, seed=None, candidates=None):
    """Draw the most overflow-prone tasks the prior produces (rejection sampling)."""
    n = cfg.HELDOUT_CORNER_TASKS if n is None else int(n)
    if n <= 0:
        return []
    seed = cfg.HELDOUT_CORNER_SEED if seed is None else seed
    candidates = (cfg.HELDOUT_CORNER_CANDIDATES if candidates is None
                  else int(candidates))
    rng = np.random.default_rng(seed)
    pool = [sample_task(rng) for _ in range(max(candidates, n))]
    pool.sort(key=corner_risk, reverse=True)
    return pool[:n]


def draw_mismatch(rng, prob=None):
    """A training plant's mismatch spec ({term: value}), or None.

    With probability ``prob`` (META_MISMATCH_PROB), one term of
    META_MISMATCH_RANGES, uniform over its range.
    """
    p = fault_cfg.META_MISMATCH_PROB if prob is None else prob
    if rng.random() >= p:
        return None
    terms = sorted(fault_cfg.META_MISMATCH_RANGES)
    term = terms[int(rng.integers(len(terms)))]
    lo, hi = fault_cfg.META_MISMATCH_RANGES[term]
    return {term: float(rng.uniform(lo, hi))}


def resolve_reactor(kind, reactor, index=0):
    """The reactor a fault spec acts on, for the ``index``-th episode.

    Args:
        kind: Fault kind.
        reactor: None (every reactor), an int, "rotate" (episode ``index``
            faults reactor ``index % N_REACTORS``) or "rotate+k" (reactor
            ``(index + k) % N_REACTORS``).
        index: Episode index within its scenario.

    Returns:
        None for plant-wide kinds and plant-wide specs, else an int.
    """
    if kind in PLANT_DISTURBANCES or reactor is None:
        return None
    if isinstance(reactor, str) and reactor.startswith("rotate"):
        shift = int(reactor[len("rotate"):] or 0)
        return (int(index) + shift) % N_REACTORS
    return int(reactor)


def as_fault_schedule(disturbance, index=0):
    """Normalise any accepted disturbance spec into a list of fault dicts.

    Accepted forms: None; one dict with kind / onset / magnitude [/ reactor
    / end]; a list of (kind, onset, magnitude[, reactor[, end]]) tuples or
    such dicts. "rotate" reactors are resolved for episode ``index``.

    Returns:
        List of dicts with keys kind / onset / magnitude / reactor / end.
    """
    if disturbance is None:
        return []
    items = [disturbance] if isinstance(disturbance, dict) else list(disturbance)
    out = []
    for d in items:
        if isinstance(d, dict):
            kind, onset, mag = d["kind"], d["onset"], d["magnitude"]
            reactor, end = d.get("reactor"), d.get("end")
        else:
            kind, onset, mag = d[0], d[1], d[2]
            reactor = d[3] if len(d) > 3 else None
            end = d[4] if len(d) > 4 else None
        out.append({"kind": str(kind), "onset": int(onset),
                    "magnitude": float(mag),
                    "reactor": resolve_reactor(kind, reactor, index),
                    "end": None if end is None else int(end)})
    return out


def apply_fault_schedule(env, disturbance, index=0):
    """Clear ``env``'s faults and schedule ``disturbance`` (any accepted form)."""
    env.clear_disturbances()
    for d in as_fault_schedule(disturbance, index):
        env.schedule_disturbance(d["kind"], d["onset"], d["magnitude"],
                                 reactor=d["reactor"], end_step=d["end"])


class MagnitudeStratifier:
    """Spreads the fault sizes drawn for one (bucket, kind) over their range.

    The range is cut into META_DISTURB_STRATA slices, used in turn in random
    order; the two end slices come up META_DISTURB_TAIL_WEIGHT times as often.
    """

    def __init__(self):
        self.n = fault_cfg.META_DISTURB_STRATA
        self._cycles = {}

    def _fresh_cycle(self, rng):
        ends = int(round(fault_cfg.META_DISTURB_TAIL_WEIGHT))
        idx = [s for s in range(self.n)
               for _ in range(ends if s in (0, self.n - 1) else 1)]
        return [idx[i] for i in rng.permutation(len(idx))]

    def draw(self, rng, key, lo, hi):
        """Draw one size for ``key``, advancing that key's cycle."""
        if not self._cycles.get(key):
            self._cycles[key] = self._fresh_cycle(rng)
        s = self._cycles[key].pop()
        width = (hi - lo) / self.n
        return float(min(hi, lo + width * (s + rng.random())))


def draw_faults(rng, horizon, task_id=None, strat=None, patterns=None, prob=None):
    """The faults of one training episode, drawn at random.

    Args:
        rng: NumPy generator.
        horizon: Episode length in hours.
        task_id, strat: Replay bucket and ``MagnitudeStratifier`` that spread
            the sizes over their range (None: uniform draws).
        patterns: Pattern -> weight (META_FAULT_PATTERNS); None: always a step.
        prob: Chance of a fault (None: META_DISTURB_PROB).

    Returns:
        Tuple (pattern, schedule): the schedule lists (kind, onset, size,
        reactor, end); (None, []) for an episode without a fault.
    """
    if rng.random() >= (fault_cfg.META_DISTURB_PROB if prob is None else prob):
        return None, []
    kinds = fault_cfg.META_DISTURB_KINDS

    def draw_size(kind):
        lo, hi = fault_cfg.META_DISTURB_MAG_RANGES[kind]
        if strat is None:
            return float(rng.uniform(lo, hi))
        return strat.draw(rng, (task_id, kind), lo, hi)

    def draw_reactor(kind):
        if kind in PLANT_DISTURBANCES or rng.random() < fault_cfg.META_PLANTWIDE_FRAC:
            return None
        return int(rng.integers(N_REACTORS))

    # The order of these draws is part of a run's seed: keep it.
    kind = str(rng.choice(kinds))
    size = draw_size(kind)
    onset = int(rng.uniform(*fault_cfg.META_DISTURB_ONSET_FRAC) * horizon)
    onset = max(1, min(horizon - 1, onset))
    reactor = draw_reactor(kind)
    pattern = "step"
    if patterns:
        names = list(patterns)
        weights = np.asarray([patterns[k] for k in names], dtype=float)
        pattern = names[int(rng.choice(len(names), p=weights / weights.sum()))]

    if pattern == "compound":
        pairs = fault_cfg.META_COMPOUND_PAIRS
        if rng.random() < fault_cfg.META_COMPOUND_PAIR_FRAC:
            k1, k2 = pairs[int(rng.integers(len(pairs)))]
            parts = [(k1, draw_size(k1), draw_reactor(k1)),
                     (k2, draw_size(k2), draw_reactor(k2))]
        else:
            kind2 = str(rng.choice([k for k in kinds if k != kind]))
            parts = [(kind, size, reactor),
                     (kind2, draw_size(kind2), draw_reactor(kind2))]
        entries = [e for k, m, r in parts
                   for e in pattern_schedule(k, m, "step", onset, r, horizon)]
    else:
        entries = pattern_schedule(
            kind, size, pattern, onset, reactor, horizon,
            spike_h=_draw_hours(rng, fault_cfg.META_SPIKE_H),
            gradual_h=int(fault_cfg.META_GRADUAL_FRAC * horizon),
            treads=fault_cfg.META_DRIFT_TREADS,
            windows=_draw_windows(rng, onset, horizon))
    return pattern, [
        (e["kind"], e["onset"], e["magnitude"],
         None if e["kind"] in PLANT_DISTURBANCES else e["reactor"], e["end"])
        for e in entries]


def _draw_hours(rng, bounds):
    """A whole number of hours, uniform from ``bounds`` (both included)."""
    return int(rng.integers(bounds[0], bounds[1] + 1))


def _draw_windows(rng, onset, horizon):
    """A recurrent fault's (start, end) windows from ``onset`` on."""
    out, t = [], onset
    while t < horizon - 1 and len(out) < fault_cfg.META_RECURRENT_MAX:
        on = _draw_hours(rng, fault_cfg.META_RECURRENT_ON_H)
        out.append((t, t + on))
        t += on + _draw_hours(rng, fault_cfg.META_RECURRENT_OFF_H)
    return out
