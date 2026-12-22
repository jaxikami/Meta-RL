"""Biorefinery POMDP sensor model for ``PlantFermentationEnv``.

Models realistic industrial biorefinery instrumentation on top of the exact
Fermentation-PPO plant without changing its physics, reward or constraints:

  * **Online sensors (every control step, noisy):** reactor mass ``M``,
    central storage level ``S``, feedstock pools ``LF`` / ``C5``, and
    per-reactor off-gas CO2 evolution rate (CER, placed in the CO2 slot);
  * **Exact PLC / hardware channels:** recipe stage one-hot, remaining stage
    credits, and nominal hardware capacities (Mmax, pump ratings);
  * **Offline lab assays (sparse, delayed, noisy, ZOH):** glucose ``G``,
    xylose ``X``, biomass ``Cell`` and ethanol ``Eth`` are sampled every
    ``ASSAY_INTERVAL`` control steps, arrive after ``ASSAY_DELAY`` control
    steps of lab turnaround with relative Gaussian noise, and are held until
    the next assay arrives (cleared on batch reset); channel 0 reports the
    normalized age of the latest assay;
  * **Unmeasured species (masked to 0):** solids (``XS``, ``LS``, ``C``),
    enzyme (``E``), acetate (``AC``), base (``Base``) and inhibitors
    (``F``, ``ACT``, ``HMF``).

Keeping the 28-channel per-reactor layout preserves every network, stage-mask
and index convention.  The sensor state lives on the environment and copies
cleanly under ``copy.deepcopy`` so branched rollouts stay bit-identical to
from-scratch ones.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
from collections import deque
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import (
    C_MAX_LIMITS, INIT_CELL_CONC, MAX_HEAT_LOAD, N_REACTORS, R_C5, R_LF,
    R_MASS, R_STORAGE, SPECIES_IDX,
)

# Activated globally via PLANT_POMDP=1 (default off: preserves exact MDP
# parity with Fermentation-PPO and all existing tests).
POMDP_MODE = os.environ.get("PLANT_POMDP", "0") == "1"

# Channel roles inside each 28-wide reactor observation row.
POMDP_AGE_CHANNEL = 0
POMDP_CER_CHANNEL = SPECIES_IDX["CO2"]                       # 11
POMDP_ASSAY_CHANNELS = (
    SPECIES_IDX["G"],                                        # 4
    SPECIES_IDX["X"],                                        # 5
    SPECIES_IDX["Cell"],                                     # 9
    SPECIES_IDX["Eth"],                                      # 10
)
POMDP_UNMEASURED_CHANNELS = tuple(
    i for i in range(15)
    if i not in POMDP_ASSAY_CHANNELS
    and i not in (POMDP_AGE_CHANNEL, POMDP_CER_CHANNEL)
)

# Sampling cadence and lab turnaround, in outer control steps (5 h each).
# Interval 4 = 20 h between samples; delay 2 = 10 h turnaround (assays are
# therefore 10-30 h stale between arrivals).
ASSAY_INTERVAL = 4
ASSAY_DELAY = 2
ASSAY_AGE_CAP = 8.0

# Relative Gaussian sensor noise stds and additive noise floors (in normalized
# channel units).
ASSAY_REL_STD = 0.04
ASSAY_ABS_FLOOR = 0.004
CER_REL_STD = 0.03
CER_ABS_FLOOR = 0.005
LEVEL_REL_STD = 0.015
LEVEL_ABS_FLOOR = 0.002
POOL_REL_STD = 0.010
POOL_ABS_FLOOR = 0.001

_INIT_CELL_NORM = float(INIT_CELL_CONC / C_MAX_LIMITS[SPECIES_IDX["Cell"]])


class BiorefinerySensorModel:
    """Stateful noisy / delayed / masked sensor wrapper on one plant instance."""

    def __init__(self, n_reactors=N_REACTORS, assay_interval=ASSAY_INTERVAL,
                 assay_delay=ASSAY_DELAY):
        self.n_reactors = int(n_reactors)
        self.assay_interval = max(1, int(assay_interval))
        self.assay_delay = max(0, int(assay_delay))
        self._rng = np.random.default_rng(0)
        self._step = 0
        self._prev_stage = np.zeros(self.n_reactors, dtype=np.int32)
        self._held = np.zeros((self.n_reactors, len(POMDP_ASSAY_CHANNELS)),
                              dtype=np.float32)
        self._age = np.zeros(self.n_reactors, dtype=np.int32)
        self._queues = [deque() for _ in range(self.n_reactors)]
        self._cached_obs = None

    def _fresh_charge_assays(self):
        """Normalized assay vector for a newly charged reactor."""
        v = np.zeros(len(POMDP_ASSAY_CHANNELS), dtype=np.float32)
        v[POMDP_ASSAY_CHANNELS.index(SPECIES_IDX["Cell"])] = _INIT_CELL_NORM
        return v

    def _noisy(self, val, rel_std, floor, hi=None):
        """Multiplicative + floor Gaussian noise, clipped non-negative."""
        val = np.asarray(val, dtype=np.float64)
        sigma = np.maximum(np.abs(val) * rel_std, floor)
        out = val + self._rng.normal(0.0, sigma)
        out = np.maximum(out, 0.0)
        if hi is not None:
            out = np.minimum(out, hi)
        return out.astype(np.float32)

    def _sample_assay(self, true_rows, i):
        """Draw one noisy offline HPLC / cell-count reading for reactor i."""
        raw = true_rows[i, list(POMDP_ASSAY_CHANNELS)]
        return self._noisy(raw, ASSAY_REL_STD, ASSAY_ABS_FLOOR, hi=5.0)

    def _build_obs(self, env):
        """Assemble the flat (N * 28,) POMDP observation from cached assays."""
        true_rows = np.asarray(env.get_state_norm(), dtype=np.float32)
        out = true_rows.copy()
        # 1. Zero unmeasured chemical species.
        out[:, list(POMDP_UNMEASURED_CHANNELS)] = 0.0
        # 2. Assay age in channel 0, ZOH delayed assays in G/X/Cell/Eth.
        out[:, POMDP_AGE_CHANNEL] = np.clip(
            self._age.astype(np.float32) / ASSAY_AGE_CAP, 0.0, 1.0)
        for k, ch in enumerate(POMDP_ASSAY_CHANNELS):
            out[:, ch] = self._held[:, k]
        # 3. Online off-gas CO2 evolution rate (per-reactor share of cap).
        cer_scale = float(MAX_HEAT_LOAD) / max(1, self.n_reactors)
        cer = np.asarray(env.heat_load(), dtype=np.float64) / cer_scale
        out[:, POMDP_CER_CHANNEL] = self._noisy(
            cer, CER_REL_STD, CER_ABS_FLOOR, hi=5.0)
        # 4. Online noisy reactor mass, storage level and feedstock pools.
        out[:, R_MASS] = self._noisy(
            true_rows[:, R_MASS], LEVEL_REL_STD, LEVEL_ABS_FLOOR, hi=3.0)
        s_noisy = float(self._noisy(
            true_rows[0, R_STORAGE], LEVEL_REL_STD, LEVEL_ABS_FLOOR, hi=3.0))
        lf_noisy = float(self._noisy(
            true_rows[0, R_LF], POOL_REL_STD, POOL_ABS_FLOOR, hi=2.0))
        c5_noisy = float(self._noisy(
            true_rows[0, R_C5], POOL_REL_STD, POOL_ABS_FLOOR, hi=2.0))
        out[:, R_STORAGE] = s_noisy
        out[:, R_LF] = lf_noisy
        out[:, R_C5] = c5_noisy
        # 5. Stage one-hot, credits and capacities stay exact.
        return out.reshape(-1)

    def on_reset(self, env, seed=None):
        """Reset sensor buffers and RNG at the start of an episode."""
        if seed is None:
            seed = int(np.random.randint(0, 2 ** 31 - 1))
        self._rng = np.random.default_rng(int(seed))
        self._step = 0
        self._prev_stage = np.asarray(env.current_stage, dtype=np.int32).copy()
        fresh = self._fresh_charge_assays()
        for i in range(self.n_reactors):
            self._held[i] = fresh
            self._age[i] = 0
            self._queues[i].clear()
        self._cached_obs = self._build_obs(env)
        return self._cached_obs.copy()

    def on_step(self, env):
        """Advance assays and noise by one outer control step."""
        self._step += 1
        true_rows = np.asarray(env.get_state_norm(), dtype=np.float32)
        stage = np.asarray(env.current_stage, dtype=np.int32)
        fresh = self._fresh_charge_assays()
        for i in range(self.n_reactors):
            # A completed cleanup resets the vessel to a fresh charge.
            if self._prev_stage[i] == 4 and stage[i] == 0:
                self._held[i] = fresh
                self._age[i] = 0
                self._queues[i].clear()
            else:
                self._age[i] += 1
            if self._step % self.assay_interval == 0:
                reading = self._sample_assay(true_rows, i)
                if self.assay_delay == 0:
                    self._held[i] = reading
                    self._age[i] = 0
                else:
                    self._queues[i].append(
                        (self._step + self.assay_delay, reading))
            while self._queues[i] and self._queues[i][0][0] <= self._step:
                _, reading = self._queues[i].popleft()
                self._held[i] = reading
                self._age[i] = 0
        self._prev_stage = stage.copy()
        self._cached_obs = self._build_obs(env)
        return self._cached_obs.copy()

    def observe(self):
        """Return a copy of the latest cached POMDP observation."""
        return self._cached_obs.copy()
