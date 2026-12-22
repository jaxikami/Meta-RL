"""Nominal open-loop biorefinery soft-sensor for the APN under POMDP.

When ``PLANT_POMDP=1``, the plant observation hides 10 chemical species and
delays/noises the remaining 4 lab assays.  Safe PPO's ported ``MultiHeadAPN``
and ``KineticNet`` expect a full 28-channel normalized reactor state.  This
observer maintains an unprivileged nominal state estimate from the known
nominal kinetics, the agent's own executed actions, exact PLC stage/credits,
and the noisy online level sensors (never reading any privileged state or
disturbance).

On the nominal plant it tracks the true concentrations closely so both arms
stay safe; under disturbances or plant-model mismatch its nominal model
drifts, leaving the policy (and meta-RL's inferred latent ``z``) responsible
for recognizing and compensating for the hidden regime.
"""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import (BASE_CREDITS, CONTROL_ACTION_INTERVAL,
                               DRY_FLOOR_KG, FC5_NORM, FLF_NORM,
                               INIT_CELL_CONC, M_NORM, N_REACTORS, SPECIES_IDX)
from metarl.apn.plant_sim import Plant

_I_CELL = SPECIES_IDX["Cell"]


class NominalSoftSensor:
    """Unprivileged nominal kinetic observer for ``ShieldMixin`` in POMDP mode."""

    def __init__(self, n_reactors=N_REACTORS):
        self.n_reactors = int(n_reactors)
        self._plant = None
        self._prev_stage = None

    def reset(self):
        """Clear the internal kinetic state (call at every episode start)."""
        self._plant = None
        self._prev_stage = None

    @staticmethod
    def _masked_u(stage, action):
        """Map executed action in [-1, 1] [N, 4] to masked commands in [0, 1]."""
        u = (np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0) + 1.0) * 0.5
        mask = np.stack([
            (stage != 4).astype(np.float64),
            ((stage == 0) | (stage == 1)).astype(np.float64),
            (stage == 1).astype(np.float64),
            (stage == 3).astype(np.float64),
        ], axis=1)
        out = u * mask
        # Locked clock defaults to 1.0x (u = 1/3); locked flows are 0.
        out[stage == 4, 0] = 1.0 / 3.0
        return out

    def estimate(self, obs_rows, last_action=None):
        """Advance the nominal model and return estimated full rows [N, 28].

        Args:
            obs_rows: Current POMDP observation reshaped to ``[N, 28]``.
            last_action: Executed action ``[N, 4]`` from the previous control
                step, or ``None`` at step 0.

        Returns:
            Float32 array ``[N, 28]`` of estimated normalized reactor states
            suitable for ``MultiHeadAPN`` and ``APNRefiner``.
        """
        obs = np.asarray(obs_rows, dtype=np.float64)
        stage = obs[:, 16:21].argmax(1).astype(np.int64)
        mmax = np.maximum(obs[:, 22] * M_NORM, 1.0)
        flf = obs[:, 23] * FLF_NORM
        fc5 = obs[:, 24] * FC5_NORM
        credits = np.maximum(obs[:, 21], 0.0) * BASE_CREDITS[stage]
        m_meas = np.maximum(obs[:, 15] * mmax, DRY_FLOOR_KG)

        if self._plant is None:
            self._plant = Plant.fresh(mmax, flf, fc5)
            self._plant.stage = stage.copy()
            self._plant.credits = credits.copy()
            self._plant.M = m_meas.copy()
            self._prev_stage = stage.copy()
        else:
            if last_action is not None:
                u = self._masked_u(self._prev_stage, last_action)
                for _ in range(CONTROL_ACTION_INTERVAL):
                    self._plant.step(u)
            # Sync exact PLC stage/credits and detect cleanup -> charge resets.
            for i in range(self.n_reactors):
                if stage[i] == 0 and (self._prev_stage[i] == 4
                                      or self._plant.stage[i] != 0):
                    self._plant.C[i] = 0.0
                    self._plant.C[i, _I_CELL] = INIT_CELL_CONC
            self._plant.stage = stage.copy()
            self._plant.credits = credits.copy()
            self._plant.M = m_meas.copy()
            self._prev_stage = stage.copy()

        est = np.empty_like(obs, dtype=np.float32)
        p_obs = np.nan_to_num(self._plant.obs(), nan=0.0, posinf=5.0, neginf=0.0)
        p_obs[:, :15] = np.clip(p_obs[:, :15], 0.0, 5.0)
        est[:, :25] = p_obs
        est[:, 25:28] = obs[:, 25:28].astype(np.float32)
        return est
