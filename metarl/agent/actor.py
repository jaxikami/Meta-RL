"""The recurrent squashed-Gaussian plant policy."""

# ─── Standard Library ─────────────────────────────────────────────────────────

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import N_REACTORS
from metarl.agent.common import LOG_STD_MAX, LOG_STD_MIN, PRE_TANH_CLIP
from metarl.agent.history import ReactorHistory
from metarl.agent.trunk import MLPTrunk


class TanhGaussianActor(nn.Module):
    """Squashed-Gaussian plant policy over per-reactor history features.

    Each reactor's history (``ReactorHistory``: its GRU, then attention across
    the reactors) runs the SAME FiLM-conditioned trunk and emits its
    reactor's four actions. z modulates every trunk layer of every reactor.
    The policy is recurrent: ``forward`` / ``sample`` read history features
    [B, N, feature_dim] made by ``history_step`` (acting) or
    ``history_window`` (the update).

    Attributes:
        latent_dim: Width of the latent conditioning variable.
        use_film: Whether z modulates hidden features or is concatenated.
        n_reactors: Number of reactor tokens.
        history: The per-reactor history module.
    """

    def __init__(self, obs_dim, action_dim, latent_dim, hidden=256, depth=3,
                 use_film=True, layer_norm=True, residual=False,
                 obs_norm=None, history_hidden=256, history_layers=2,
                 attn_dim=64, attn_heads=4, skip_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.use_film = use_film
        self.obs_norm = obs_norm
        self.obs_dim = int(obs_dim)
        self.n_reactors = N_REACTORS
        self.per = int(action_dim) // N_REACTORS
        if self.per * N_REACTORS != int(action_dim):
            raise ValueError(f"action_dim {action_dim} is not a whole number "
                             f"of actions per reactor")
        if obs_norm is None:
            self.in_norm = nn.LayerNorm(obs_dim)
        self.history = ReactorHistory(history_hidden, history_layers,
                                      attn_dim, attn_heads, skip_dim)
        self.trunk = MLPTrunk(self.history.out_dim, hidden, depth, latent_dim,
                              use_film=use_film, layer_norm=layer_norm,
                              residual=residual)
        self.mean_head = nn.Linear(hidden, self.per)
        self.log_std_head = nn.Linear(hidden, self.per)

    def _norm(self, obs):
        return self.in_norm(obs) if self.obs_norm is None else self.obs_norm(obs)

    def initial_state(self, batch, device=None):
        """The history state at an episode start."""
        return self.history.initial_state(batch, device)

    def history_step(self, obs, h):
        """Fold observations [B, obs_dim]; returns (features, new state)."""
        return self.history.step(self.history.tokens(self._norm(obs)), h)

    def history_window(self, obs_rows, reset, hi, empty, obs, next_obs):
        """``ReactorHistory.window`` over observation rows [K, R, obs_dim]."""
        tok = lambda o: self.history.tokens(self._norm(o))   # noqa: E731
        return self.history.window(tok(obs_rows), reset, hi, empty, tok(obs),
                                   tok(next_obs))

    def single_step_features(self, obs):
        """Features of observations read with no history (a fresh episode)."""
        return self.history_step(
            obs, self.initial_state(obs.shape[0], obs.device))[0]

    def _features(self, feat, z):
        """Per-token conditioned features, shape [B * N, hidden]."""
        B = feat.shape[0]
        zt = z.unsqueeze(1).expand(B, self.n_reactors, z.shape[-1])
        return self.trunk(feat.reshape(B * self.n_reactors, -1),
                          zt.reshape(B * self.n_reactors, -1))

    def forward(self, feat, z):
        """Pre-squash Gaussian parameters (mean, log_std), each [B, action_dim].

        ``feat`` are history features [B, N, feature_dim].
        """
        B = feat.shape[0]
        h = self._features(feat, z)
        mean = self.mean_head(h).reshape(B, -1)
        log_std = torch.clamp(self.log_std_head(h).reshape(B, -1),
                              LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, feat, z, deterministic=False, with_logprob=True, mask=None,
               noise=None):
        """Sample a squashed action and its log-probability.

        Args:
            feat: History features, shape [B, N, feature_dim].
            z: Latent, shape [B, latent_dim].
            deterministic: Return the distribution mean instead of a sample.
            with_logprob: Whether to compute the log-probability.
            mask: Optional structural action mask, shape [B, action_dim];
                locked dimensions contribute zero to the log-probability.
            noise: Optional standard-normal draw used in place of a fresh one
                (colored exploration). Ignored when deterministic.

        Returns:
            Tuple (action, logp); action [B, action_dim] in [-1, 1], logp [B]
            or None.
        """
        mean, log_std = self.forward(feat, z)
        std = log_std.exp()
        if deterministic:
            u = mean
        else:
            eps = torch.randn_like(std) if noise is None else noise
            u = mean + std * eps
        u = torch.clamp(u, -PRE_TANH_CLIP, PRE_TANH_CLIP)
        a = torch.tanh(u)
        if not with_logprob:
            return a, None
        # Argument validation would sync the GPU on every update.
        dist = Normal(mean, std, validate_args=False)
        log_one_minus_a_sq = 2.0 * (np.log(2.0) - u - F.softplus(-2.0 * u))
        logp = dist.log_prob(u) - log_one_minus_a_sq
        if mask is not None:
            logp = logp * mask
        return a, logp.sum(dim=-1)
