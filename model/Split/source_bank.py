"""Source bank: K waves shared by all channels of a patch position, each channel only scaling every wave (one signed gain a per channel and slot, no phase pair).

x_c(t) ~ sum_k amp_ck * w_k(t),  w_k = unit-norm wave from M = patch_len smooth cosine-basis coefficients: coef_k = prior_k + f(pooled z)_k.
The pooled z (mean over the real channels of the position) carries what the channels have in common, so the waves adapt to the window; the slot's prior (coef0) gives each
slot an identity. The per-channel amplitude reads that channel's normalised z together with the pooled z; the raw patch rms is not multiplied in. M = patch_len spans every
waveform of a patch (docs/notes/reports/2026-10-31-source-decomposition-report.md). amp is the gain a, [G, C, K].
Since 2026-11-04 this is the only bank: the tune dictionary (TuneBank), the rms factor / amp_raw / rms_in variants (docs/notes/cards/2026-11-02-source-design-variants.md; variant C kept)
and the earlier setups' options (fixed waves, no prior, mean + std pooling, partial adaptation) were removed; those backbones can no longer be rebuilt."""
from types import SimpleNamespace

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SourceBank(nn.Module):
    """The wave spans 'spectrum' / 'hilbert' and the noise tunes (cards 2026-12-03-spectral-tunes, 2026-12-04-noise-tunes) were removed
    2026-12-14; the Split backbones use this bank frozen, only for the feature cache's amp path."""
    def __init__(self, dim, patch_len, n_tunes=24, hidden_width=16, wave_hidden=None):
        super().__init__()
        self.n_tunes, self.n_basis, self.patch_len = n_tunes, patch_len, patch_len
        self.input_norm = nn.LayerNorm(dim)
        t = (torch.arange(patch_len) + 0.5) / patch_len
        B = torch.cos(math.pi * t[None, :] * torch.arange(self.n_basis)[:, None])      # [M, L] DCT-II: index m = m Hz at L = 100, fs = 200
        self.register_buffer('B', F.normalize(B, dim=-1))
        self.coef0 = nn.Parameter(torch.randn(n_tunes, self.n_basis) * 0.3)            # the slot's own wave (canonical identity)
        wh = wave_hidden or 2 * dim                                                       # wave network width (card 2026-12-05-wave-hidden); default 2 x dim as before
        self.wave_mlp = nn.Sequential(nn.Linear(dim, wh), nn.GELU(), nn.Linear(wh, n_tunes * self.n_basis))
        nn.init.zeros_(self.wave_mlp[-1].weight); nn.init.zeros_(self.wave_mlp[-1].bias)   # starts as the static bank
        self.amp_mlp = nn.Sequential(nn.Linear(2 * dim, hidden_width * 4), nn.GELU(), nn.Linear(hidden_width * 4, n_tunes))

    def _pool(self, zn, valid_channels):
        vc = zn.new_ones(zn.shape[:2] + (1,)) if valid_channels is None else valid_channels.unsqueeze(-1).to(zn.dtype)
        n = vc.sum(1).clamp(min=1.0)
        return (zn * vc).sum(1) / n

    def waves(self, p):
        """p: pooled z [G, D] -> unit waves [G, K, L]."""
        coef = self.coef0[None].expand(len(p), -1, -1) + self.wave_mlp(p).view(len(p), self.n_tunes, self.n_basis)
        return F.normalize(coef @ self.B, dim=-1)

    def _amp(self, zn, m):
        return self.amp_mlp(torch.cat([zn, m[:, None].expand_as(zn)], -1))             # [G, C, K]

    def templates(self):
        return F.normalize(self.coef0 @ self.B, dim=-1)

    def decode(self, amp, waves):
        """amp [G, C, K] and the patch's waves [G, K, L] (forward()'s out.waves) -> each slot's contribution [G, C, K, L]; the waves depend on the patch."""
        return amp[..., None] * waves[:, None]

    @torch.no_grad()
    def dense_amp(self, z, valid_channels=None, return_waves=False):
        zn = self.input_norm(z)
        m = self._pool(zn, valid_channels)
        a = self._amp(zn, m)
        return (a, self.waves(m)) if return_waves else a

    def forward(self, z, valid_channels=None, rank=False, bn=None):
        zn = self.input_norm(z)
        m = self._pool(zn, valid_channels)
        a = self._amp(zn, m)                                                           # [G, C, K]
        w = self.waves(m)                                                              # [G, K, L]
        energy = a.pow(2)
        if valid_channels is not None:
            vc = valid_channels.unsqueeze(-1).to(energy.dtype)
            h = ((energy * vc).sum(1) / vc.sum(1).clamp(min=1.0)).clamp(min=0).sqrt()
        else:
            h = energy.mean(1).clamp(min=0).sqrt()
        recon = torch.einsum('gck,gkl->gcl', a, w)
        ranked = None
        if rank:
            contrib = a.unsqueeze(-1) * w.unsqueeze(1)                                 # [G, C, K, L]
            order = h.argsort(-1, descending=True)
            ranked = contrib.gather(2, order[:, None, :, None].expand_as(contrib))
        return SimpleNamespace(recon=recon, amp=a, h=h, ranked=ranked, waves=w)
