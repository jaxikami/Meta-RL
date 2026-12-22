"""The update's sample (``WindowMixin``): causal windows, z and history features."""

# ─── Standard Library ─────────────────────────────────────────────────────────
from dataclasses import dataclass

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.agent.common import device
from metarl.agent.replay import WINDOW_CHUNK_LEN, _to_device, _as_long


def window_resets(lo, hi, rows):
    """Rows at which a windowed batch's GRUs restart, from host-side indices.

    Built in NumPy before the upload: on the device, the boolean indexing
    and the window check each synchronise.

    Args:
        lo, hi: Int arrays [K, L] from ``sample_windows_np``.
        rows: R, the rows per window.

    Returns:
        Bool array [K, R]: True at every row some transition's context
        starts at.

    Raises:
        ValueError: If a context fills the whole window.
    """
    lo, hi = np.asarray(lo), np.asarray(hi)
    W = rows - lo.shape[1] + 1
    if np.any(hi - lo >= W):
        raise ValueError(
            f"a context filled the whole {W}-transition window, so it may "
            f"not reach its episode start; the recurrent encoder needs a "
            f"context_size longer than any episode")
    reset = np.zeros((lo.shape[0], rows), dtype=bool)
    k, p = np.nonzero(lo < rows)
    reset[k, lo[k, p]] = True
    return reset


@dataclass
class _Batch:
    """One update's sample on the training device, with z and history features."""
    o: torch.Tensor
    a: torch.Tensor
    r: torch.Tensor           # scaled by ret_rms and reward_scale
    o2: torch.Tensor
    d: torch.Tensor
    ctx: torch.Tensor         # the true task descriptor
    fault_code: torch.Tensor
    fault: torch.Tensor       # 1.0 where a fault acts
    priv: torch.Tensor
    priv2: torch.Tensor
    z: torch.Tensor
    mu: torch.Tensor
    kl: torch.Tensor
    feat: torch.Tensor        # with a graph unless the history is frozen
    feat2: torch.Tensor
    feat_d: torch.Tensor


class WindowMixin:
    """Turns replay windows into one training batch of ``PEARLAgent``."""

    @staticmethod
    def _resets_of(rows, lo, hi):
        """``window_resets`` for device-side ``lo`` / ``hi`` (tests only)."""
        reset = window_resets(lo.cpu().numpy(), hi.cpu().numpy(),
                              rows[2].shape[1])
        return torch.as_tensor(reset, device=lo.device)

    def _window_posterior(self, rows, lo, hi, reset=None):
        """Posterior over z for every transition of a windowed batch.

        Runs the GRU along each chunk's rows, zeroing the state at every row
        some transition's context starts at (``reset``, from
        ``window_resets``), and reads transition ``p``'s posterior from the
        state after row ``hi - 1`` -- the state the online GRU held when the
        action was taken, provided each context reaches its episode start.

        Raises:
            ValueError: If ``reset`` is not given and a context fills the
                whole window.
        """
        if reset is None:
            reset = self._resets_of(rows, lo, hi)
        o, a, r, o2, al = rows
        K, R = r.shape
        L = lo.shape[1]
        r = r.reshape(K, R, 1).float()
        if self.ret_rms is not None:
            r = r / self.ret_rms.std
        trans = torch.cat([o.float(), a.float(), r, al.float(), o2.float()],
                          dim=-1)
        enc = self.encoder
        x = enc.embed_inputs(trans.reshape(K * R, -1)).reshape(K, R, -1)
        keep = (~reset).to(x.dtype).t().unsqueeze(-1)        # [R, K, 1]
        h = torch.zeros(K, enc.hidden, device=x.device)
        states = []
        for q in range(R):
            h = enc.cell(x[:, q], h * keep[q])
            states.append(h)
        states = torch.stack(states, dim=1)
        last = (hi - 1).clamp(min=0)
        h_sel = states.gather(
            1, last.unsqueeze(-1).expand(-1, -1, enc.hidden))
        mu, sigma_sq = enc.posterior(h_sel.reshape(K * L, enc.hidden))
        empty = (hi <= lo).reshape(-1, 1)
        mu = torch.where(empty, torch.zeros_like(mu), mu)
        sigma_sq = torch.where(empty, torch.ones_like(sigma_sq), sigma_sq)
        return mu, sigma_sq

    def _history_features(self, rows, lo, hi, o, o2, reset=None):
        """The actor's history features at each transition and its successor.

        Rows of the sampled windows give each transition's GRU state after
        the previous transition of its episode; its observation and the next
        one are folded from there (``ReactorHistory.window``). With a graph
        unless the history module is frozen.

        Returns:
            Tuple (features at o, features at o2), each [B, N, feature_dim].
        """
        if reset is None:
            reset = self._resets_of(rows, lo, hi)
        obs_rows = rows[0].float()
        with torch.set_grad_enabled(not self.history_frozen):
            return self.actor.history_window(obs_rows, reset, hi, hi <= lo,
                                             o, o2)

    def _sample_batch(self, replay, tasks, batch_size, context_size,
                      step_encoder):
        """Sample causal windows of every task, then z and the history features."""
        # Causal windows for every arm: the policy is recurrent.
        chunk = max(1, min([WINDOW_CHUNK_LEN]
                           + [replay.size(t) for t in tasks]))
        parts = [replay.sample_windows_np(t, batch_size, context_size,
                                          chunk_len=chunk)
                 for t in tasks]
        batch = _to_device(np.concatenate([p[0][i] for p in parts])
                           for i in range(len(parts[0][0])))
        rows = _to_device(np.concatenate([p[1][i] for p in parts])
                          for i in range(len(parts[0][1])))
        lo_np = np.concatenate([p[2] for p in parts])
        hi_np = np.concatenate([p[3] for p in parts])
        reset = torch.as_tensor(window_resets(lo_np, hi_np, rows[2].shape[1]),
                                device=device)
        lo, hi = _as_long(lo_np), _as_long(hi_np)
        if self.use_context:
            # The encoder steps on one update in ``encoder_update_every``;
            # between, its posterior is read without a graph (the heads still
            # train on it).
            with torch.set_grad_enabled(step_encoder):
                mu, sigma_sq = self._window_posterior(rows, lo, hi, reset)
            std = torch.sqrt(torch.clamp(sigma_sq, min=1e-8))
            z = mu + std * torch.randn_like(std)
            kl = 0.5 * torch.sum(
                sigma_sq + mu.pow(2) - 1.0 - torch.log(sigma_sq + 1e-8),
                dim=-1).mean()
        else:
            z = mu = torch.zeros(batch[0].shape[0], self._z_dim, device=device)
            kl = torch.zeros((), device=device)
        o, a, r, o2, d, ctx_true, fault_code, priv, priv2, _ = batch
        o, a, o2, d = o.float(), a.float(), o2.float(), d.float()
        if self.adapt_gate and not self.history_frozen:
            raise ValueError("the gate's base policy reads the actor's history "
                             "features: freeze the history module (a warm "
                             "start does)")
        feat, feat2 = self._history_features(rows, lo, hi, o, o2, reset)
        fault_code = fault_code.float()
        r = r.float()
        if self.ret_rms is not None:
            r = r / self.ret_rms.std
        r = r * self.reward_scale
        return _Batch(o=o, a=a, r=r, o2=o2, d=d, ctx=ctx_true.float(),
                      fault_code=fault_code, fault=(fault_code > 0).float(),
                      priv=priv.float(), priv2=priv2.float(), z=z, mu=mu,
                      kl=kl, feat=feat, feat2=feat2.detach(),
                      feat_d=feat.detach())
