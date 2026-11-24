"""Source bank: K waves shared by all channels of a patch position, each channel only scaling every wave (one signed gain a per channel and slot, no phase pair).

x_c(t) ~ sum_k amp_ck * w_k(t),  w_k = unit-norm wave from M = patch_len smooth cosine-basis coefficients: coef_k = prior_k + f(pooled z)_k.
The pooled z (mean over the real channels of the position) carries what the channels have in common, so the waves adapt to the window; the slot's prior (coef0) gives each
slot an identity. The per-channel amplitude reads that channel's normalised z together with the pooled z; the raw patch rms is not multiplied in. M = patch_len spans every
waveform of a patch (docs/notes/reports/2026-10-31-source-decomposition-report.md). amp is the gain a, [G, C, K].
Since 2026-11-04 this is the only bank: the qlet dictionary (AtomBank), the rms factor / amp_raw / rms_in variants (docs/notes/cards/2026-11-02-source-design-variants.md; variant C kept)
and the earlier setups' options (fixed waves, no prior, mean + std pooling, partial adaptation) were removed; those backbones can no longer be rebuilt."""
from types import SimpleNamespace

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SourceBank(nn.Module):
    def __init__(self, dim, patch_len, n_atoms=24, hidden_width=16, class_slots=None):
        super().__init__()
        self.n_atoms, self.n_basis, self.patch_len = n_atoms, patch_len, patch_len
        self.input_norm = nn.LayerNorm(dim)
        t = (torch.arange(patch_len) + 0.5) / patch_len
        B = torch.cos(math.pi * t[None, :] * torch.arange(self.n_basis)[:, None])      # [M, L] DCT-II: index m = m Hz at L = 100, fs = 200
        self.register_buffer('B', F.normalize(B, dim=-1))
        self.coef0 = nn.Parameter(torch.randn(n_atoms, self.n_basis) * 0.3)            # the slot's own wave (canonical identity)
        self.wave_mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, n_atoms * self.n_basis))
        nn.init.zeros_(self.wave_mlp[-1].weight); nn.init.zeros_(self.wave_mlp[-1].bias)   # starts as the static bank
        self.amp_mlp = nn.Sequential(nn.Linear(2 * dim, hidden_width * 4), nn.GELU(), nn.Linear(hidden_width * 4, n_atoms))
        # Class slots (card 2026-11-24-class-slots-iclabel-critic): the last slots are reserved for noise classes, and the window-map
        # slots (the class slots, or every slot with brain_window_map) get one channel map per window times a per-patch scalar
        # instead of per-patch gains. Absent / None = the bank above, unchanged (no extra modules, same parameters and outputs).
        self.slot_class = None
        if class_slots:
            names = [c for c, n in class_slots['classes'].items() for _ in range(int(n))]
            assert len(names) < n_atoms, 'class slots must leave brain slots'
            self.slot_class = ['brain'] * (n_atoms - len(names)) + names              # class of every slot index
            win = range(n_atoms) if class_slots.get('brain_window_map', False) else range(n_atoms - len(names), n_atoms)
            self.register_buffer('win_idx', torch.tensor(list(win)), persistent=False)
            nw = len(self.win_idx)
            self.map_score = nn.Linear(dim, nw)                                        # attention over patches, per slot
            self.map_mlp = nn.Sequential(nn.Linear(2 * dim, hidden_width * 4), nn.GELU(), nn.Linear(hidden_width * 4, nw))
            self.s_mlp = nn.Sequential(nn.Linear(dim, hidden_width * 4), nn.GELU(), nn.Linear(hidden_width * 4, nw))

    def window_maps(self, zn, valid_channels, n_patches):
        """zn [G, C, D] (G = B*N, rows b*N + n) -> unit-norm maps [B, C, nw] over the real channels. Per slot, an attention pool of each
        channel's z over the window's patches, read with the channel-pooled context (as amp_mlp)."""
        G, C, D = zn.shape
        B = G // n_patches
        zw = zn.reshape(B, n_patches, C, D)                                            # G rows are b*N + n: adjacent split
        att = torch.softmax(self.map_score(zw), 1)                                     # [B, N, C, nw] over patches
        zc = torch.einsum('bncw,bncd->bcwd', att, zw)                                  # [B, C, nw, D]
        vc = zn.new_ones(B, C) if valid_channels is None else valid_channels.reshape(B, n_patches, C)[:, 0].to(zn.dtype)
        ctx = (zc * vc[:, :, None, None]).sum(1) / vc.sum(1).clamp(min=1.0)[:, None, None]    # [B, nw, D]
        idx = torch.arange(zc.shape[2], device=zn.device)
        raw = self.map_mlp(torch.cat([zc, ctx[:, None].expand_as(zc)], -1))[..., idx, idx]   # slot w's head on slot w's pool [B, C, nw]
        raw = raw * vc[..., None]
        return raw / raw.pow(2).sum(1, keepdim=True).clamp(min=1e-12).sqrt()

    def _pool(self, zn, valid_channels):
        vc = zn.new_ones(zn.shape[:2] + (1,)) if valid_channels is None else valid_channels.unsqueeze(-1).to(zn.dtype)
        n = vc.sum(1).clamp(min=1.0)
        return (zn * vc).sum(1) / n

    def waves(self, p):
        """p: pooled z [G, D] -> unit waves [G, K, L]."""
        coef = self.coef0[None].expand(len(p), -1, -1) + self.wave_mlp(p).view(len(p), self.n_atoms, self.n_basis)
        return F.normalize(coef @ self.B, dim=-1)

    def _amp(self, zn, m):
        return self.amp_mlp(torch.cat([zn, m[:, None].expand_as(zn)], -1))             # [G, C, K]

    def templates(self):
        return F.normalize(self.coef0 @ self.B, dim=-1)

    def decode(self, amp, waves):
        """amp [G, C, K] and the patch's waves [G, K, L] (forward()'s out.waves) -> each slot's contribution [G, C, K, L]; the waves depend on the patch."""
        return amp[..., None] * waves[:, None]

    def _gains(self, zn, m, valid_channels, n_patches):
        """[G, C, K] gains; window-map slots: map [B, C, nw] (repeated over the window's patches) x per-patch scalar s [G, nw]."""
        a = self._amp(zn, m)
        if self.slot_class is None:
            return a, None
        assert n_patches, 'class slots need the window length in patches'
        maps = self.window_maps(zn, valid_channels, n_patches)
        s = self.s_mlp(m)                                                              # [G, nw]
        mp = maps.repeat_interleave(n_patches, 0)                                     # [G, C, nw]: row b*N + n takes map b
        return a.index_copy(-1, self.win_idx, (mp * s[:, None]).to(a.dtype)), (maps, s)

    @torch.no_grad()
    def dense_amp(self, z, valid_channels=None, return_waves=False, n_patches=None):
        zn = self.input_norm(z)
        m = self._pool(zn, valid_channels)
        a, _ = self._gains(zn, m, valid_channels, n_patches)
        return (a, self.waves(m)) if return_waves else a

    def forward(self, z, valid_channels=None, rank=False, n_patches=None):
        zn = self.input_norm(z)
        m = self._pool(zn, valid_channels)
        a, win = self._gains(zn, m, valid_channels, n_patches)                         # [G, C, K]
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
        out = SimpleNamespace(recon=recon, amp=a, h=h, ranked=ranked, waves=w)
        if win is not None:
            out.maps, out.s = win
        return out
