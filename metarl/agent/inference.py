"""Task inference: the GRU context encoder and the heads that read z."""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.agent.common import MU_CLAMP


class RecurrentContextEncoder(nn.Module):
    """GRU posterior over z from the whole episode so far (VariBAD-style).

    Each transition is normalised, embedded and folded into a GRU state; a
    head maps the state to a diagonal Gaussian over z. With an empty context
    the posterior is the N(0, I) prior.
    """

    def __init__(self, transition_dim, latent_dim, hidden, obs_dim, obs_norm,
                 delta_norm):
        """``delta_norm`` is None for an agent that never runs its encoder."""
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden = int(hidden)
        self.obs_dim = obs_dim
        self.obs_norm = obs_norm
        self.delta_norm = delta_norm
        self.embed = nn.Sequential(nn.Linear(transition_dim, self.hidden),
                                   nn.LayerNorm(self.hidden), nn.ReLU())
        self.cell = nn.GRUCell(self.hidden, self.hidden)
        self.head = nn.Linear(self.hidden, 2 * latent_dim)

    def embed_inputs(self, context):
        """Embedded transitions [N, hidden].

        A transition (obs, action, reward, alarms, next obs) is read with the
        next observation replaced by the change, on a scale of its own: leaks
        and pump errors show in small changes.
        """
        d = self.obs_dim
        obs, next_obs = context[:, :d], context[:, -d:]
        return self.embed(torch.cat(
            [self.obs_norm(obs), context[:, d:-d],
             self.delta_norm(next_obs - obs)], dim=-1))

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
