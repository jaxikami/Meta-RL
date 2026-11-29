"""KineticNet: the per-reactor network behind the APN's learned heads."""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.apn.constants import (
    ACTION_DIM, BASE_CREDITS, DISCHARGE_FLOOR_KG, DRAIN_HORIZON_H, F_OUT_KGH, HEAT_HORIZON_H,
    HEAT_REF, I_CREDIT, I_M, I_MMAX, I_STAGE, M_NORM, MAX_CREDIT_RATE, REACTOR_FEATURES, TITER_REF
)

class KineticNet(nn.Module):
    """Per-reactor surrogate of the kinetics the learned heads need.

    Given one reactor's features and its action, predicts what happens if the
    action is held (re-masked at every 5 h decision, feeds capped at 95% Mmax,
    as the safety layer would):

        heat   its CO2 evolution rate (kg/h) at each of the next
               HEAT_HORIZON_H hours.
        titer  its titer (g/L) when unload begins (meaningful in stages 0-2).
        drain  the mass it discharges into storage (kg) in each of the next
               DRAIN_HORIZON_H hours.

    It sees no other reactor: the plant heat load and the storage inflow are
    sums of the reactors' profiles, so the same weights serve any number of
    reactors.
    """

    def __init__(self, hidden=256, heat_steps=HEAT_HORIZON_H, drain_steps=DRAIN_HORIZON_H):
        super().__init__()
        self.heat_steps = heat_steps
        self.drain_steps = drain_steps
        self.trunk = nn.Sequential(
            nn.Linear(REACTOR_FEATURES + ACTION_DIM, hidden), nn.LayerNorm(hidden), nn.Mish(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Mish(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Mish(),
        )
        self.heat_head = nn.Linear(hidden, heat_steps)
        self.titer_head = nn.Linear(hidden, 1)
        self.drain_head = nn.Linear(hidden, drain_steps)

    def forward(self, features, action):
        """Predict the held-action heat profile, harvest titer and discharge profile.

        Args:
            features: Tensor [..., REACTOR_FEATURES] (state[..., :25]).
            action: Tensor [..., 4] in [-1, 1], stage-masked.

        Returns:
            A tuple of heat [..., heat_steps] (kg/h), titer [...] (g/L) and
            drain [..., drain_steps] (kg per hour, at most the valve's F_OUT_KGH).
        """
        # A turnaround_delay fault stretches the charge and cleanup past their
        # base credits (normalised credits > 1), a range the training data
        # never visits.  Clamp to it: a stage with more than its base time
        # left behaves alike over the heat horizon.
        credit = features[..., I_CREDIT:I_CREDIT + 1].clamp(max=1.0)
        features = torch.cat([features[..., :I_CREDIT], credit, features[..., I_CREDIT + 1:]], -1)
        h = self.trunk(torch.cat([features, action], dim=-1))
        heat = F.softplus(self.heat_head(h)) * HEAT_REF
        titer = F.softplus(self.titer_head(h)).squeeze(-1) * TITER_REF
        # The plant's hard limits on the discharge, so the run-out head is
        # never optimistic about them.  Only a reactor unloading, or one close
        # enough to the end of fermentation to start unloading on the fastest
        # schedule, discharges within the horizon (unmasked, a scratch fit
        # gave heavy stage-1 reactors 50-65 t), and no more than its mass
        # above the discharge floor (no feed is live in stages 2-3).
        stage = features[..., I_STAGE:I_STAGE + 5]
        near = (features[..., I_CREDIT] * BASE_CREDITS[2] <= MAX_CREDIT_RATE * self.drain_steps)
        can = stage[..., 3] + stage[..., 2] * near.to(h.dtype)
        avail = (features[..., I_M] * features[..., I_MMAX] * M_NORM - DISCHARGE_FLOOR_KG).clamp(min=0.0)
        cum = (torch.sigmoid(self.drain_head(h)) * F_OUT_KGH).cumsum(-1)
        cum = torch.minimum(cum, avail.unsqueeze(-1)) * can.unsqueeze(-1)
        drain = torch.diff(cum, dim=-1, prepend=torch.zeros_like(cum[..., :1]))
        return heat, titer, drain
