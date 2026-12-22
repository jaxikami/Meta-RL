"""The per-reactor history: a GRU per reactor, then cross-reactor attention."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import math

# ─── Third-Party ──────────────────────────────────────────────────────────────
import torch
import torch.nn as nn

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import N_REACTORS, REACTOR_OBS_DIM


def token_index():
    """Observation channels of each reactor's token, shape (N_REACTORS, 28).

    A reactor's token is its row of the environment's observation: its own
    25 channels and the three plant-wide ones, the per-reactor input of the
    Fermentation-PPO policy.
    """
    rows = [list(range(i * REACTOR_OBS_DIM, (i + 1) * REACTOR_OBS_DIM))
            for i in range(N_REACTORS)]
    return torch.tensor(rows, dtype=torch.long)


TOKEN_DIM = REACTOR_OBS_DIM


class CrossReactorAttention(nn.Module):
    """Scaled dot-product self-attention across the reactors (Fermentation-PPO).

    Each reactor attends to every reactor's history features, so it sees where
    its siblings are heading, not just their instantaneous readings. Q/K/V
    are projected down to ``attn_dim`` (three tokens need few dimensions); the
    output projection starts at zero, so the residual block starts as the
    identity. ``last_attn_weights`` keeps the latest [B, heads, N, N] weights.
    """

    def __init__(self, feature_dim, n_heads=4, attn_dim=64):
        super().__init__()
        if attn_dim % n_heads:
            raise ValueError(f"attn_dim {attn_dim} is not divisible by "
                             f"{n_heads} heads")
        self.n_heads = int(n_heads)
        self.attn_dim = int(attn_dim)
        self.head_dim = self.attn_dim // self.n_heads
        self.q_proj = nn.Linear(feature_dim, attn_dim)
        self.k_proj = nn.Linear(feature_dim, attn_dim)
        self.v_proj = nn.Linear(feature_dim, attn_dim)
        self.out_proj = nn.Linear(attn_dim, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.last_attn_weights = None

    def forward(self, x):
        """Mix reactor features ``x`` [B, N, D]; returns [B, N, D]."""
        B, N, _ = x.shape
        H, d = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, N, H, d).transpose(1, 2)
        k = self.k_proj(x).view(B, N, H, d).transpose(1, 2)
        v = self.v_proj(x).view(B, N, H, d).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d), dim=-1)
        self.last_attn_weights = att.detach()
        o = (att @ v).transpose(1, 2).reshape(B, N, self.attn_dim)
        return self.norm(x + self.out_proj(o))


class ReactorHistory(nn.Module):
    """Each reactor's history, then cross-reactor attention over it.

    The Fermentation-PPO policy's encoder: a reactor's token (``token_index``)
    is embedded (Linear -> LayerNorm -> ELU, plus a learned slot for the
    vessel's identity, which its capacity channels also carry) and folded
    into a GRU whose
    weights every reactor shares and whose state each keeps on its own; the
    GRU output is layer-normalised and the reactors attend to each other's
    (``CrossReactorAttention``). A skip embedding of the current token is
    appended, so each reactor's feature is [history (``hidden``), now
    (``skip``)].

    ``step`` folds one token per reactor into the state [layers, B * N,
    hidden]; ``window`` runs causal windows of replay rows for the update.
    """

    def __init__(self, hidden=256, layers=2, attn_dim=64, heads=4, skip=128):
        super().__init__()
        self.hidden = int(hidden)
        self.layers = int(layers)
        self.n_reactors = N_REACTORS
        self.out_dim = self.hidden + int(skip)
        self.register_buffer("tok_index", token_index(), persistent=False)
        self.embed = nn.Sequential(nn.Linear(TOKEN_DIM, self.hidden),
                                   nn.LayerNorm(self.hidden), nn.ELU())
        self.slot = nn.Parameter(0.02 * torch.randn(N_REACTORS, self.hidden))
        self.cells = nn.ModuleList(nn.GRUCell(self.hidden, self.hidden)
                                   for _ in range(self.layers))
        for cell in self.cells:
            nn.init.orthogonal_(cell.weight_hh)
            nn.init.xavier_uniform_(cell.weight_ih)
            nn.init.zeros_(cell.bias_hh)
            nn.init.zeros_(cell.bias_ih)
        self.gru_ln = nn.LayerNorm(self.hidden)
        self.attn = CrossReactorAttention(self.hidden, heads, attn_dim)
        self.skip = nn.Sequential(nn.Linear(TOKEN_DIM, int(skip)),
                                  nn.LayerNorm(int(skip)), nn.ELU())

    def initial_state(self, batch, device=None):
        """The zero state for ``batch`` episodes, [layers, batch * N, hidden]."""
        return torch.zeros(self.layers, batch * self.n_reactors, self.hidden,
                           device=device)

    def tokens(self, obs_n):
        """Reactor tokens of normalised observations [..., obs_dim] -> [..., N, T]."""
        return obs_n[..., self.tok_index]

    def _fold(self, x, h):
        """One GRU step of embedded inputs x [M, hidden] from h [layers, M, H]."""
        out = []
        for layer, cell in enumerate(self.cells):
            x = cell(x, h[layer])
            out.append(x)
        return torch.stack(out)

    def _read(self, top, tok):
        """Features of top-layer states [B, N, H] and tokens [B, N, T]."""
        return torch.cat([self.attn(self.gru_ln(top)), self.skip(tok)], dim=-1)

    def step(self, tok, h):
        """Fold tokens [B, N, T] into h; returns (features [B, N, out_dim], h)."""
        B = tok.shape[0]
        x = (self.embed(tok) + self.slot).reshape(B * self.n_reactors, -1)
        h = self._fold(x, h)
        return self._read(h[-1].reshape(B, self.n_reactors, -1), tok), h

    def window(self, tok, reset, hi, empty, tok_now, tok_next):
        """Features of replay transitions from their causal windows.

        Each transition's state is the GRU's after the previous transition of
        its episode (row ``hi - 1`` of its window, or zero for an episode's
        first step); its own observation and then the next one are folded
        from there, so both reads are exact at any episode boundary.

        Args:
            tok: Tokens [K, R, N, T] of K windows of R consecutive rows.
            reset: Bool [K, R]: the state is zeroed before folding that row
                (an episode's first row in the window).
            hi: Long [K, L]: each transition's row (its context is the rows
                before it).
            empty: Bool [K, L]: the transition starts its episode.
            tok_now: Tokens [K * L, N, T] of each transition's observation.
            tok_next: Tokens [K * L, N, T] of each transition's next one.

        Returns:
            Tuple (features at the observation, at the next one), each
            [K * L, N, out_dim].
        """
        K, R, N, _ = tok.shape
        x = (self.embed(tok) + self.slot).reshape(K, R, N * self.hidden)
        h = self.initial_state(K, tok.device)
        # One [K * N, 1] multiplier per row, built before the loop: the loop
        # is launch-bound, so every kernel per row counts.
        keep = (~reset).to(h.dtype).t().repeat_interleave(N, dim=1).unsqueeze(-1)
        states = []
        for q in range(R):
            h = h * keep[q]
            h = self._fold(x[:, q].reshape(K * N, self.hidden), h)
            states.append(h.view(self.layers, K, N, self.hidden))
        states = torch.stack(states)                  # [R, layers, K, N, H]
        L = hi.shape[1]
        rows_k = torch.arange(K, device=tok.device).repeat_interleave(L)
        prev = states[(hi - 1).clamp(min=0).reshape(-1), :, rows_k]
        prev = prev * (~empty).reshape(-1, 1, 1, 1).to(prev.dtype)
        h0 = prev.permute(1, 0, 2, 3).reshape(self.layers, K * L * N,
                                              self.hidden)
        feat_now, h1 = self.step(tok_now, h0)
        feat_next, _ = self.step(tok_next, h1)
        return feat_now, feat_next
