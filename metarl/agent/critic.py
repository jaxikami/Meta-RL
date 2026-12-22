"""The twin token Q networks."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import math

# ─── Third-Party ──────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import N_REACTORS
from metarl.agent.trunk import MLPTrunk


class _MixerBlock(nn.Module):
    """One pre-LN transformer block over the reactor tokens.

    Both residual branches end in zero-initialised projections, so the block
    starts as the identity and learns how far the reactors should inform each
    other.
    """

    def __init__(self, dim, n_heads, ffn_mult=2):
        super().__init__()
        if dim % n_heads:
            raise ValueError(f"token width {dim} is not divisible by "
                             f"{n_heads} heads")
        self.n_heads = int(n_heads)
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ff1 = nn.Linear(dim, ffn_mult * dim)
        self.ff2 = nn.Linear(ffn_mult * dim, dim)
        for lin in (self.out, self.ff2):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, h):
        """Mix tokens ``h`` of shape [B, T, D]."""
        B, T, D = h.shape
        H = self.n_heads
        q, k, v = self.qkv(self.ln1(h)).view(B, T, 3, H, D // H).permute(
            2, 0, 3, 1, 4)
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(D // H), dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, T, D)
        h = h + self.out(o)
        return h + self.ff2(F.relu(self.ff1(self.ln2(h))))


class TokenMixer(nn.Module):
    """A stack of ``_MixerBlock``s with a final LayerNorm."""

    def __init__(self, dim, n_layers=2, n_heads=4):
        super().__init__()
        self.blocks = nn.ModuleList(_MixerBlock(dim, n_heads)
                                    for _ in range(int(n_layers)))
        self.norm = nn.LayerNorm(dim)

    def forward(self, h):
        for b in self.blocks:
            h = b(h)
        return self.norm(h)


class _TokenQ(nn.Module):
    """One Q network: (history feature, action) reactor tokens into a wide trunk."""

    def __init__(self, action_dim, cond_dim, hidden, depth, use_film,
                 layer_norm, residual, token_hidden, mixer_layers, mixer_heads,
                 feature_dim):
        super().__init__()
        self.n_reactors = N_REACTORS
        self.per = int(action_dim) // N_REACTORS
        self.embed = nn.Linear(int(feature_dim) + self.per, token_hidden)
        self.slot = nn.Parameter(0.02 * torch.randn(N_REACTORS, token_hidden))
        self.mixer = TokenMixer(token_hidden, mixer_layers, mixer_heads)
        self.trunk = MLPTrunk(N_REACTORS * token_hidden, hidden, depth,
                              cond_dim, use_film=use_film,
                              layer_norm=layer_norm, residual=residual)
        self.head = nn.Linear(hidden, 1)

    def forward(self, feat, action, cond):
        B = feat.shape[0]
        tok = torch.cat([feat, action.reshape(B, self.n_reactors, self.per)],
                        dim=-1)
        h = self.mixer(self.embed(tok) + self.slot)
        return self.head(self.trunk(h.reshape(B, -1), cond)).squeeze(-1)


class Critic(nn.Module):
    """Twin token Q networks over the actor's history features.

    Each reactor's token is its history feature (``ReactorHistory``, already
    attended across the reactors) and its action; the tokens are mixed (the
    joint action couples the reactors through the tank) and flattened into a
    FiLM trunk conditioned on z, with the task descriptor and then the plant's
    privileged state appended when the agent's critics see them
    (``PEARLAgent._critic_cond``).
    """

    def __init__(self, obs_dim, action_dim, latent_dim, hidden=1024, depth=3,
                 use_film=True, layer_norm=True, residual=False,
                 token_hidden=256, mixer_layers=2, mixer_heads=4,
                 feature_dim=384):
        super().__init__()
        self.use_film = use_film
        make = lambda: _TokenQ(action_dim, latent_dim, hidden, depth,  # noqa: E731
                               use_film, layer_norm, residual, token_hidden,
                               mixer_layers, mixer_heads, feature_dim)
        self.q1 = make()
        self.q2 = make()

    def forward(self, feat, action, z):
        """Evaluate both Q functions on history features; each output is [B]."""
        return self.q1(feat, action, z), self.q2(feat, action, z)
