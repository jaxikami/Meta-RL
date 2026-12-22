"""What happens in one hour of the plant: violations and flows."""

# ─── Third-Party ───────────────────────────────────────────────────────────────
import numpy as np

# Limits that measure how far past them the plant is (metarl/env/safe.py
# lists all ids).
DEPTH_CONSTRAINTS = (1, 2, 3, 4, 7, 8, 9)

# A fixed violation penalty grows from 1x at the limit to at most
# (1 + DEPTH_GAIN)x far past it.
DEPTH_GAIN = 4.0


def saturate(depth):
    """Relative violation depth mapped to [0, 1): d / (1 + d), monotone in d."""
    d = np.maximum(depth, 0.0)
    return d / (1.0 + d)


def spike_scale(depth):
    """Spike multiplier of a violation ``depth`` past its limit, in [1, 1 + DEPTH_GAIN)."""
    return 1.0 + DEPTH_GAIN * saturate(depth)


def merge_events(into, counts, depth_sum, depth_max):
    """Add one step's event dicts to the running (counts, sum, max) dicts."""
    c, s, m = into
    for cid, k in counts.items():
        c[cid] = c.get(cid, 0) + k
    for cid, d in depth_sum.items():
        s[cid] = s.get(cid, 0.0) + d
    for cid, d in depth_max.items():
        m[cid] = max(m.get(cid, 0.0), d)


class StepEvents:
    """The violation events of one inner step.

    Attributes:
        counts: Constraint id -> events (one per instance past its limit).
        depth_sum, depth_max: Constraint id -> summed / worst relative depth
            past the limit (DEPTH_CONSTRAINTS only).
        ids: Every constraint id with an event this step.
        violated: Whether a constraint (anything but instability) was violated.
    """

    def __init__(self):
        self.counts, self.depth_sum, self.depth_max = {}, {}, {}
        self.ids = set()
        self.violated = False

    def record(self, cid, depths, violated=True):
        """Count one event of ``cid`` per entry of ``depths`` (relative depth past the limit)."""
        if violated:
            self.violated = True
        self.ids.add(cid)
        depths = np.atleast_1d(np.asarray(depths, dtype=np.float64))
        if depths.size == 0:
            return
        self.counts[cid] = self.counts.get(cid, 0) + int(depths.size)
        if cid in DEPTH_CONSTRAINTS:
            self.depth_sum[cid] = self.depth_sum.get(cid, 0.0) + float(depths.sum())
            self.depth_max[cid] = max(self.depth_max.get(cid, 0.0), float(depths.max()))

    @property
    def violation_id(self):
        """The highest id with an event (0: none)."""
        return max(self.ids) if self.ids else 0


class StepFlows:
    """What the hardware did in one inner step (``PlantFlowsMixin._execute_flows``).

    Attributes:
        F_in, F_out: Realized inflow and outflow per reactor (kg/s).
        C_in: Inlet concentrations per reactor [n, 15].
        titer_now: Ethanol titer at the start of the step (what the harvest draws).
        harvested_eth: Ethanol harvested per reactor (g).
        draining: Reactors discharging this step.
        total_outflow: Plant outflow (kg/s).
        total_harvested_eth: Plant harvest (g).
    """

    __slots__ = ("F_in", "F_out", "C_in", "titer_now", "harvested_eth", "draining",
                 "total_outflow", "total_harvested_eth")
