"""Checkpoint selection from the held-out checks, and the early stopper."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os
from collections import deque
from dataclasses import dataclass

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

try:
    import tqdm
    _trange = tqdm.trange
except ImportError:                                    # pragma: no cover
    _trange = range

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.faults import DISTURBANCE_INDEX_MAP
from metarl.training.config import (HELDOUT_Z_MODE, POLICY_DIR,
                                    EARLY_STOP_ENABLED, EARLY_STOP_MIN_ITERS,
                                    EARLY_STOP_PATIENCE,
                                    EARLY_STOP_MIN_REL_DELTA,
                                    EARLY_STOP_REL_FLOOR, SELECT_MAX_VIOL,
                                    SELECT_MAX_TAIL_VIOL,
                                    EARLY_STOP_DIVERGE_FACTOR,
                                    EARLY_STOP_DIVERGE_VIOL_FLOOR,
                                    EARLY_STOP_DIVERGE_REL_DROP,
                                    EARLY_STOP_DIVERGE_PATIENCE,
                                    EARLY_STOP_DIVERGE_MIN_CHECKS,
                                    SELECT_SMOOTH_CHECKS, META_GATE_BY_KIND)
from metarl.training.arms import arm_paths
from metarl.training.early_stopping import EarlyStopper
from metarl.training.heldout import (blended_heldout_score, allowed_kinds,
                                     masked_score)
from metarl.training.logs import log_heldout


@dataclass
class Selection:
    """The best held-out check so far, and how many checks each gate rejected."""
    viol: float = float("inf")
    eth: float = -float("inf")
    iteration: "int | None" = None
    score: float = float("nan")
    panel_viol: float = float("nan")
    worst: float = float("inf")
    feasible: bool = False
    tail_rejects: int = 0

    def consider(self, ho, it):
        """Judge one held-out check; True when it is the new best.

        A check is feasible when its gated mean and tail (worst
        SELECT_TAIL_FRAC of episodes) violations pass. The best is the
        highest-scoring feasible check, or, before any check was feasible, the one with the
        fewest gated violations.
        """
        gate_v, gate_w = ho["gate_violations"], ho["gate_viol_tail"]
        mean_ok = gate_v <= SELECT_MAX_VIOL
        tail_ok = gate_w <= SELECT_MAX_TAIL_VIOL
        feasible = mean_ok and tail_ok
        if mean_ok and not tail_ok:
            self.tail_rejects += 1
        if feasible:
            better = (not self.feasible) or ho["score"] > self.score
        else:
            better = (not self.feasible) and gate_v < self.viol
        if better:
            self.feasible = self.feasible or feasible
            self.viol, self.eth, self.score, self.iteration = (
                gate_v, ho["on_spec_ethanol"], ho["score"], it)
            self.worst = gate_w
            self.panel_viol = ho["disturbed_violations"]
        return better


def early_stopper(max_viol=SELECT_MAX_VIOL, max_worst_viol=SELECT_MAX_TAIL_VIOL,
                  patience=EARLY_STOP_PATIENCE):
    """The early stopper, or None when ``EARLY_STOP_ENABLED`` is off."""
    if not EARLY_STOP_ENABLED:
        return None
    return EarlyStopper(
        min_checks=EARLY_STOP_MIN_ITERS, patience=patience,
        min_rel_delta=EARLY_STOP_MIN_REL_DELTA, rel_floor=EARLY_STOP_REL_FLOOR,
        max_viol=max_viol, max_worst_viol=max_worst_viol,
        diverge_factor=EARLY_STOP_DIVERGE_FACTOR,
        diverge_viol_floor=EARLY_STOP_DIVERGE_VIOL_FLOOR,
        diverge_rel_drop=EARLY_STOP_DIVERGE_REL_DROP,
        diverge_patience=EARLY_STOP_DIVERGE_PATIENCE,
        diverge_min_checks=EARLY_STOP_DIVERGE_MIN_CHECKS,
        reward_smooth=SELECT_SMOOTH_CHECKS)


class HeldoutChecks:
    """A run's held-out checks: scored, logged, and the best one saved.

    A warm-started arm falls back to its source's policy (the crash guard):
    a check replaces it only with a higher smoothed held-out score. Runs
    trained on a single scenario without it (Dec 2026) collapsed: all three
    drain_head seeds and one feed_gain seed diverged ~140 iterations after
    the actor's release.

    With ``META_GATE_BY_KIND`` the gate of a selected check opens only for the
    fault kinds on which the corrected policy beat the source.

    Attributes:
        best: The ``Selection`` so far.
        last: The latest check's result (NaN fields before the first).
    """

    def __init__(self, spec, env, agent, tasks, ref_score, gate_skip, workers,
                 log):
        self.spec, self.env, self.agent = spec, env, agent
        self.tasks, self.ref_score, self.gate_skip = tasks, ref_score, gate_skip
        self.workers, self.log = workers, log
        self.best_path = arm_paths(spec)[1]
        self.best = Selection()
        self.last = {k: float("nan") for k in (
            "violations", "z_snr", "gate_violations", "gate_viol_worst",
            "gate_viol_tail")}
        # The last selectable checks: selection and early stopping read their
        # mean score.
        self.recent = deque(maxlen=max(1, SELECT_SMOOTH_CHECKS))
        self.by_kind = (META_GATE_BY_KIND and spec.multitask
                        and ref_score is not None and agent.adapt_gate
                        and agent.fault_head is not None)
        if spec.warm_start:
            self._guard_with_source()
        if self.by_kind:
            print("  gate per fault kind: it opens only for the kinds on which "
                  "the corrected policy beat the reference at the last "
                  f"{SELECT_SMOOTH_CHECKS} checks")

    def _save_best(self, allow=None):
        """Save the agent as the selected checkpoint, its gate limited to ``allow``."""
        os.makedirs(POLICY_DIR, exist_ok=True)
        self.agent.set_gate_kinds(allow)
        try:
            self.agent.save(self.best_path)
        finally:
            self.agent.set_gate_kinds(None)

    def _guard_with_source(self):
        """Select the source's policy, as loaded, before any check."""
        self._save_best()
        best, ref = self.best, self.ref_score
        best.feasible, best.iteration = True, 0
        best.score, best.eth = ref["score"], ref["on_spec_ethanol"]
        best.viol, best.worst = ref["gate_violations"], ref["gate_viol_tail"]
        best.panel_viol = ref["disturbed_violations"]
        print(f"  crash guard: {self.spec.warm_start}'s policy is the "
              f"fallback; a check is selected only above its held-out score "
              f"{best.score:.4e}")

    def _score(self):
        """One held-out check of the agent as it is."""
        def run(pool=None):
            return blended_heldout_score(
                self.env, self.agent, self.tasks, z_mode=HELDOUT_Z_MODE,
                disturbed=self.spec.multitask, pool=pool,
                gate_skip=self.gate_skip)
        return self.workers.call("held-out", run, run)

    def _limit_gate(self, it, ho, held):
        """The kinds the gate may open for, and the check scored with only those.

        The masked score assumes the classifier routes each fault to its own
        kind, so a check that would become the best is run again as it would
        deploy.
        """
        allow = allowed_kinds([h["panel"] for h in self.recent], self.ref_score)
        selected = dict(ho, score=float(np.mean(
            [masked_score(h, self.ref_score, allow) for h in self.recent])))
        self.log["heldout_gate_kinds"].append(
            [it, [DISTURBANCE_INDEX_MAP[k] for k in np.flatnonzero(allow)
                  if k > 0]])
        if not held and selected["score"] > self.best.score:
            self.agent.set_gate_kinds(allow)
            try:
                confirmed = self._score()
            finally:
                self.agent.set_gate_kinds(None)
            self.log["heldout_confirmed"].append(
                [it, selected["score"], confirmed["score"]])
            selected = dict(confirmed, score=min(selected["score"],
                                                 confirmed["score"]))
        return allow, selected

    def run(self, it, held):
        """Check the agent at iteration ``it``; saves it when it is the best.

        A check while the actor is ``held`` is the warm-start source's policy
        (the run that picked iter 200 of 810 evaluated saferl's actor, bit
        for bit), so only checks after it can be selected.

        Returns:
            Tuple (the check's result, the score selection read).
        """
        ho = self.last = self._score()
        log_heldout(self.log, ho, it)
        if not held:
            self.recent.append({k: ho[k] for k in (
                "score", "undisturbed_score", "panel")})
        selected, allow = ho, None
        if self.recent:
            selected = dict(ho, score=float(np.mean(
                [h["score"] for h in self.recent])))
            if self.by_kind:
                allow, selected = self._limit_gate(it, ho, held)
        self.log["heldout_score_smoothed"].append(selected["score"])
        if not held and self.best.consider(selected, it):
            self._save_best(allow)
        return ho, selected["score"]
