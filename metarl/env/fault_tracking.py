"""Fault labels, alarms and probes of the plant (``FaultTrackingMixin``)."""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import N_REACTORS, I_ETH, SPECIES_IDX, TASK_CONTEXT_DIM
from metarl.env.faults import DISTURBANCE_KIND_INDEX
from metarl.env.mismatch import FLOW_TERMS

# The constraint ids a step's alarm vector (``alarms``) reports, in order: a
# plant's operator sees an overflow or a heat-load exceedance as it happens.
ALARM_IDS = tuple(range(1, 10))
N_ALARMS = len(ALARM_IDS)

# Faults that change nothing observed (smoke test: a cooling cap at 5% gives
# the same observation) until a constraint they move is violated: each kind's
# constraint ids. Before that alarm no policy can tell them from the nominal
# plant, so ``fault_label`` reports them only from then on.
CONSEQUENCE_ONLY_FAULTS = {"storage_capacity": (3,), "cooling_capacity": (9,)}

# A mismatched plant (``task["mismatch"]``) is off-model from its first step.
# ``fault_label`` reports one from t = 0, as the fault kind it most resembles
# (the gate's target, and the fault classifier's, which has no mismatch class:
# a class of its own would change the networks' shapes), only for a flow term
# at least this far from its nominal value. Labelling every training mismatch
# (fair3/fair4, Dec 2026) taught the gate to open on plants that look nominal:
# 0.3-0.4 open on the undisturbed held-out tasks against 0.01-0.08 before,
# and meta's actor then acted there. The rate terms are not labelled: saferl
# lost nothing on tier 3's rate mismatches (fair4 Pi 6.9-7.2e7 against 6.6e7
# undisturbed), and only the flow ones hurt it (feed_curve 4.6e7, drain_head
# -3.0e8). feed_curve 0.85 delivers 1.27x the command at u = 0.2; drain_head
# 0.25 drains 1.19x the modelled flow from a full vessel.
MISMATCH_LABEL = {"feed_curve": ("feed_gain", 0.15),
                  "drain_head": ("downstream_rate", 0.25)}


class FaultTrackingMixin:
    """Which faults have acted on the plant, and what they moved.

    Privileged views for training (``get_effective_context``, ``fault_kind``,
    ``fault_label``), the step's alarms, and the probes the evaluation traces.
    """

    def _reset_fault_tracking(self):
        """No fault has acted yet (every episode start)."""
        self._feed_conc_mag = 1.0
        self._kinetic_activity = np.ones(N_REACTORS)
        self._fault_seen = False
        self._fault_kind = 0
        self._fault_evident = False
        self._hidden_kinds = set()
        self._alarms = np.zeros(N_ALARMS, dtype=np.float32)

    def _mark_fault(self, kind):
        """Record that a fault of ``kind`` acted on the plant this step."""
        if not self._fault_seen:
            self._fault_kind = DISTURBANCE_KIND_INDEX.get(kind, 0)
        self._fault_seen = True
        if kind in CONSEQUENCE_ONLY_FAULTS:
            self._hidden_kinds.add(kind)
        else:
            self._fault_evident = True

    def get_effective_context(self):
        """Return the task descriptor as it stands now, disturbances included.

        Returns:
            Length-``TASK_CONTEXT_DIM`` float64 array in
            ``config.TASK_CONTEXT_NAMES`` order.
        """
        ctx0 = np.asarray(self.current_task["context"], dtype=np.float64)
        out = np.concatenate([
            [float(ctx0[0]) * self._feed_conc_mag, float(ctx0[1])],
            self.feed_gain, self._current_leak_rate + self._task_leak,
            self._kinetic_activity, self._current_contam_rate,
            [self._downstream_mult, self._turnaround_mult,
             self._storage_cap_mult, self._cooling_cap_mult]])
        assert out.size == TASK_CONTEXT_DIM
        return out

    def _off_task(self):
        """Whether the effective descriptor differs from the task's prior one."""
        ctx0 = np.asarray(self.current_task["context"], dtype=np.float64)
        return bool(np.any(np.abs(self.get_effective_context() - ctx0)
                           > 1e-12 * (1.0 + np.abs(ctx0))))

    def fault_active(self):
        """Whether a scheduled fault holds the plant off its task's values now.

        Privileged (training only): True from the first inner step in which a
        disturbance changed something, while the effective descriptor differs
        from the task's own. A step fault therefore latches; a spike, or each
        off-window of a recurrent fault, clears it (a kill keeps it: the
        descriptor records the knock-down).
        """
        return self._fault_seen and self._off_task()

    def fault_kind(self):
        """The ``DISTURBANCE_INDEX_MAP`` code of the first fault, while active; else 0."""
        return self._fault_kind if self.fault_active() else 0

    def fault_label(self):
        """``fault_kind()`` once the fault could be seen; else 0 (training only).

        A ``CONSEQUENCE_ONLY_FAULTS`` kind counts from the first alarm of one
        of its constraints after it acted; any other kind from its onset. A
        plant with a flow term clearly off-model (``MISMATCH_LABEL``) reads
        as that term's fault kind whenever no fault is evident.
        """
        kind = self.fault_kind() if self._fault_evident else 0
        return kind or getattr(self, "_mismatch_code", 0)

    @staticmethod
    def _mismatch_label(spec):
        """The fault code a mismatch spec reads as (0: none clearly off-model)."""
        for term, (kind, min_gap) in sorted(MISMATCH_LABEL.items()):
            if (spec and term in spec
                    and abs(float(spec[term]) - FLOW_TERMS[term]) >= min_gap):
                return DISTURBANCE_KIND_INDEX[kind]
        return 0

    def alarms(self):
        """The last step's alarm vector [N_ALARMS]: 1.0 per ``ALARM_IDS`` violated."""
        return self._alarms.copy()

    def _record_alarms(self, counts):
        """Set the step's alarms and mark a hidden fault evident on its alarm."""
        self._alarms = np.array([1.0 if counts.get(c, 0) > 0 else 0.0
                                 for c in ALARM_IDS], dtype=np.float32)
        for kind in self._hidden_kinds:
            if any(counts.get(c, 0) > 0 for c in CONSEQUENCE_ONLY_FAULTS[kind]):
                self._fault_evident = True

    def disturbance_probe(self):
        """Current values of the quantities each disturbance kind acts on.

        Returns:
            Dict. Per-reactor arrays: ``mass`` (kg), ``feed_gain`` (x
            commanded), ``kinetic_activity`` (x nominal), broth ``inhibitors``
            (F + ACT + HMF), ``cells`` and ``ethanol`` (g/L). Plant scalars:
            ``feed_conc`` (x the task's feed), ``storage`` (kg),
            ``downstream_rate`` (x S_OUT_RATE), ``turnaround`` (x nominal),
            ``storage_capacity`` (usable volume, kg), ``heat_load`` (plant
            CO2 evolution, kg/h) and ``cooling_capacity`` (its cap, kg/h).
        """
        C = self.C
        return {
            "mass": self.M.astype(float).copy(),
            "feed_gain": self.feed_gain.astype(float).copy(),
            "kinetic_activity": self._kinetic_activity.astype(float).copy(),
            "inhibitors": (C[:, SPECIES_IDX['F']] + C[:, SPECIES_IDX['ACT']]
                           + C[:, SPECIES_IDX['HMF']]).astype(float),
            "cells": C[:, SPECIES_IDX['Cell']].astype(float).copy(),
            "ethanol": C[:, I_ETH].astype(float).copy(),
            "feed_conc": float(self._feed_conc_mag),
            "storage": float(self.S_mass),
            "downstream_rate": float(self._downstream_mult),
            "turnaround": float(self._turnaround_mult),
            "storage_capacity": float(self.S_max * self._storage_cap_mult),
            "heat_load": float(np.sum(self.heat_load())),
            "cooling_capacity": float(self.max_heat_load * self._cooling_cap_mult),
        }
