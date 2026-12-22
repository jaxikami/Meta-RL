"""Task inference: the GRU context encoder and the heads that read z."""

# ─── Standard Library ─────────────────────────────────────────────────────────

# ─── Third-Party ──────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.agent.common import LATENT_DIM, MU_CLAMP


def _encoder_inputs(context, obs_dim, obs_norm, delta_norm):
    """Normalise flattened transitions the way the context encoder reads them.

    With ``delta_norm`` each transition is read as (obs, action, reward,
    next_obs - obs), the change standardised on its own scale: the flow
    latents live in those changes (a 0.15%/h leak moves a reactor's mass
    channel by ~1/50 of its spread per control step).
    """
    d = obs_dim
    if delta_norm is not None:
        obs, obs2 = context[:, :d], context[:, -d:]
        return torch.cat([obs_norm(obs) if obs_norm is not None else obs,
                          context[:, d:-d], delta_norm(obs2 - obs)], dim=-1)
    if obs_norm is not None:
        return torch.cat([obs_norm(context[:, :d]), context[:, d:-d],
                          obs_norm(context[:, -d:])], dim=-1)
    return context


class RecurrentContextEncoder(nn.Module):
    """GRU posterior over z from the whole episode so far (VariBAD-style).

    Each transition is normalised, embedded and folded into a GRU state; a
    head maps the state to a diagonal Gaussian over z. With an empty context
    the posterior is the N(0, I) prior.
    """

    def __init__(self, transition_dim, latent_dim=LATENT_DIM, hidden=256,
                 obs_dim=None, obs_norm=None, layer_norm=False,
                 delta_norm=None):
        super().__init__()
        if (obs_norm is not None or delta_norm is not None) and obs_dim is None:
            raise ValueError("obs_norm / delta_norm need obs_dim to find the "
                             "observations")
        self.latent_dim = latent_dim
        self.hidden = int(hidden)
        self.obs_dim = obs_dim
        self.obs_norm = obs_norm
        self.delta_norm = delta_norm
        layers = [nn.Linear(transition_dim, self.hidden)]
        if layer_norm:
            layers.append(nn.LayerNorm(self.hidden))
        layers.append(nn.ReLU())
        self.embed = nn.Sequential(*layers)
        self.cell = nn.GRUCell(self.hidden, self.hidden)
        self.head = nn.Linear(self.hidden, 2 * latent_dim)

    def embed_inputs(self, context):
        """Normalised, embedded transitions, shape [N, hidden]."""
        return self.embed(_encoder_inputs(context, self.obs_dim,
                                          self.obs_norm, self.delta_norm))

    def step(self, context, h):
        """Fold transitions [B, transition_dim] into GRU states [B, hidden]."""
        return self.cell(self.embed_inputs(context), h)

    def posterior(self, h):
        """The Gaussian over z a state stands for: (mu, sigma_sq), each [B, D]."""
        out = self.head(h)
        mu = torch.clamp(out[:, :self.latent_dim], -MU_CLAMP, MU_CLAMP)
        sigma_sq = F.softplus(out[:, self.latent_dim:]) + 1e-6
        return mu, sigma_sq


class AuxHead(nn.Module):
    """A prediction from z alone, giving the encoder an independent gradient.

    Regresses the standardized task descriptor (and any privileged state
    targets), or classifies the acting fault kind.
    """

    def __init__(self, latent_dim, out_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z):
        return self.net(z)


class AdaptGate(nn.Module):
    """Detector of a changed plant, read from the latent z alone.

    Outputs the logit of P(a fault has acted | z). The last layer starts at
    zero weight and a negative bias, so the gate is shut for every z until it
    learns.
    """

    def __init__(self, latent_dim, hidden=128, init_bias=-4.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, float(init_bias))

    def forward(self, z):
        return self.net(z).squeeze(-1)
