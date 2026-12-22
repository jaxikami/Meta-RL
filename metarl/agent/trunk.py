"""The z-conditioned (FiLM) trunk the actor and the critics share."""

# ─── Standard Library ─────────────────────────────────────────────────────────

# ─── Third-Party ──────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── Local ────────────────────────────────────────────────────────────────────


class FiLM(nn.Module):
    """Feature-wise linear modulation ``h * (1 + gamma) + beta`` by z.

    Zero-initialised: identity at start, yet z gets gradient from step one.
    """

    def __init__(self, latent_dim, feature_dim):
        super().__init__()
        self.proj = nn.Linear(latent_dim, 2 * feature_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.feature_dim = feature_dim

    def forward(self, h, z):
        gamma, beta = self.proj(z).chunk(2, dim=-1)
        return h * (1.0 + gamma) + beta


class MLPTrunk(nn.Module):
    """Hidden layers conditioned on the latent z (the lean agent's trunk).

    Plain: Linear -> LayerNorm -> FiLM(z) -> ReLU per layer. Residual (pre-LN,
    SimBa / BRO): the first Linear embeds the input into a residual stream,
    each further layer adds ``Linear(ReLU(FiLM(LayerNorm(h))))``, and a final
    LayerNorm -> FiLM -> ReLU feeds the heads.
    """

    def __init__(self, in_dim, hidden, depth, latent_dim, use_film=True,
                 layer_norm=True, residual=False):
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.use_film = use_film
        self.residual = bool(residual)
        dims = [in_dim + (0 if use_film else latent_dim)] + [hidden] * depth
        self.fcs = nn.ModuleList(nn.Linear(a, b)
                                 for a, b in zip(dims[:-1], dims[1:]))
        self.norms = nn.ModuleList(
            nn.LayerNorm(hidden) if layer_norm else nn.Identity()
            for _ in range(depth))
        self.films = (nn.ModuleList(FiLM(latent_dim, hidden)
                                    for _ in range(depth))
                      if use_film else None)

    def forward(self, x, z):
        if not self.use_film:
            x = torch.cat([x, z], dim=-1)
        if self.residual:
            h = self.fcs[0](x)
            for i in range(1, len(self.fcs)):
                y = self.norms[i - 1](h)
                if self.use_film:
                    y = self.films[i - 1](y, z)
                h = h + self.fcs[i](F.relu(y))
            y = self.norms[-1](h)
            if self.use_film:
                y = self.films[-1](y, z)
            return F.relu(y)
        for i, fc in enumerate(self.fcs):
            h = self.norms[i](fc(x))
            if self.use_film:
                h = self.films[i](h, z)
            x = F.relu(h)
        return x
