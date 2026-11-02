"""Source bank (branch source-decomp): K waves shared by all channels of a patch position, each channel only scaling every wave (fixed phase, no a / b quadrature).

x_c(t) ~ rms_c * sum_k amp_ck * w_k(t),  w_k = unit-norm wave from M smooth cosine-basis coefficients: coef_k = prior_k + f(pooled z)_k.
The pooled z (mean over the real channels of the position) carries what the channels have in common, so the waves adapt to the window; the slot's prior (coef0) gives each
slot an identity. The per-channel amplitude reads that channel's z together with the pooled z. M = 100 spans every waveform of a 100-sample patch (the setups kept:
K = 24 / 48 / 64, docs/notes/reports/2026-10-31-source-decomposition-report.md). Same interface as AtomBank (forward / dense_amp / templates); amp is [G, C, K, 2] with b = 0 so the
finetune extractor and the heads read it unchanged. Options of the screened setups (fixed waves, no prior, mean + std pooling, adaptation of only some slots, a basis below 100) were removed
2026-11-01; those backbones are archived and can no longer be rebuilt."""
from types import SimpleNamespace

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_REMOVED = {'adapt': True, 'prior': True, 'pool': 'mean', 'n_adapt': None}       # keys of the earlier setups; only their default values still load


def source_kwargs(source):
    """model_params.Qlet.pretrain.source -> SourceBank keyword arguments; a removed option set to a non-default value raises."""
    kw = dict(source)
    for k, default in _REMOVED.items():
        if kw.pop(k, default) != default:
            raise ValueError(f"source.{k} was removed 2026-11-01 (only the adaptive, prior, mean-pooled bank is kept); backbones trained with it are in output/Qlet/archive/2026-11-01_source_setups")
    return kw


class SourceBank(nn.Module):
    def __init__(self, dim, patch_len, n_atoms=24, hidden_width=16, n_basis=100, amp_raw=False, use_rms=True, rms_in=False):
        """amp_raw: the per-channel amplitude reads the channel's z before the LayerNorm (keeps its scale), next to the channel-pooled normalised vector (the waves still read that normalised vector);
        rms_in: the amplitude network also reads log(patch rms) of each channel (masked channels carry rms 1 -> 0, no leak); needs use_rms False to be a pure input, not a factor;
        use_rms: False = amplitude from z alone, no raw patch rms factor (2026-11-02 variants, docs/notes/cards/2026-11-02-source-design-variants.md)."""
        super().__init__()
        self.n_atoms, self.n_basis, self.patch_len = n_atoms, n_basis, patch_len
        self.amp_raw, self.use_rms, self.rms_in = amp_raw, use_rms, rms_in
        self.input_norm = nn.LayerNorm(dim)
        t = (torch.arange(patch_len) + 0.5) / patch_len
        B = torch.cos(math.pi * t[None, :] * torch.arange(n_basis)[:, None])          # [M, L] DCT-II: index m = m Hz at L = 100, fs = 200
        self.register_buffer('B', F.normalize(B, dim=-1))
        self.coef0 = nn.Parameter(torch.randn(n_atoms, n_basis) * 0.3)                 # the slot's own wave (canonical identity)
        self.wave_mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, n_atoms * n_basis))
        nn.init.zeros_(self.wave_mlp[-1].weight); nn.init.zeros_(self.wave_mlp[-1].bias)   # starts as the static bank
        self.amp_mlp = nn.Sequential(nn.Linear(2 * dim + int(rms_in), hidden_width * 4), nn.GELU(), nn.Linear(hidden_width * 4, n_atoms))

    def _pool(self, zn, valid_channels):
        vc = zn.new_ones(zn.shape[:2] + (1,)) if valid_channels is None else valid_channels.unsqueeze(-1).to(zn.dtype)
        n = vc.sum(1).clamp(min=1.0)
        return (zn * vc).sum(1) / n

    def waves(self, p):
        """p: pooled z [G, D] -> unit waves [G, K, L]."""
        coef = self.coef0[None].expand(len(p), -1, -1) + self.wave_mlp(p).view(len(p), self.n_atoms, self.n_basis)
        return F.normalize(coef @ self.B, dim=-1)

    def _amp(self, zn, m, rms=None):
        x = [zn, m[:, None].expand_as(zn)]
        if self.rms_in:
            x.append(torch.zeros_like(zn[..., :1]) if rms is None else rms.clamp(min=1e-6).log())
        return self.amp_mlp(torch.cat(x, -1))                                          # [G, C, K]

    def templates(self):
        w = F.normalize(self.coef0 @ self.B, dim=-1)
        return w, torch.zeros_like(w)

    def decode(self, amp, waves):
        """amp [G, C, K, 2] (b = 0) and the patch's waves [G, K, L] (forward()'s out.waves) -> each slot's contribution [G, C, K, L]; unlike the qlet's templates the waves depend on the patch."""
        return amp[..., 0, None] * waves[:, None]

    @torch.no_grad()
    def dense_amp(self, z, rms=None, valid_channels=None):
        zn = self.input_norm(z); m = self._pool(zn, valid_channels)
        a = self._amp(z if self.amp_raw else zn, m, rms)
        amp = torch.stack([a, torch.zeros_like(a)], -1)
        return amp if rms is None or not self.use_rms else amp * rms.unsqueeze(-1)

    def forward(self, z, rms=None, valid_channels=None, rank=False):
        zn = self.input_norm(z)
        m = self._pool(zn, valid_channels)
        a = self._amp(z if self.amp_raw else zn, m, rms)                                    # [G, C, K]
        if rms is not None and self.use_rms:
            a = a * rms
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
        return SimpleNamespace(recon=recon, amp=torch.stack([a, torch.zeros_like(a)], -1), h=h, ranked=ranked, waves=w)
