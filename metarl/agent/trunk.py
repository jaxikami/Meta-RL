"""The z-conditioned (FiLM) trunk the actor and the critics share."""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import torch.nn as nn
import torch.nn.functional as F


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
    """Residual hidden layers, each modulated by z through FiLM.

    The first Linear embeds the input; each further layer adds
    ``Linear(ReLU(FiLM(LayerNorm(h))))``; a last LayerNorm -> FiLM -> ReLU
    feeds the heads.
    """

    def __init__(self, in_dim, hidden, depth, latent_dim):
        super().__init__()
        dims = [in_dim] + [hidden] * depth
        self.fcs = nn.ModuleList(nn.Linear(a, b)
                                 for a, b in zip(dims[:-1], dims[1:]))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(depth))
        self.films = nn.ModuleList(FiLM(latent_dim, hidden)
                                   for _ in range(depth))

    def forward(self, x, z):
        """Features [B, hidden] of inputs x [B, in_dim] under z [B, latent_dim]."""
        h = self.fcs[0](x)
        for i in range(1, len(self.fcs)):
            y = self.films[i - 1](self.norms[i - 1](h), z)
            h = h + self.fcs[i](F.relu(y))
        return F.relu(self.films[-1](self.norms[-1](h), z))
