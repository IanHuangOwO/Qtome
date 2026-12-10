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
    def __init__(self, dim, patch_len, n_tunes=24, hidden_width=16, wave_span='patch', patch_stride=None, window_len=None, n_noise=0, noise_attend=False, wave_hidden=None):
        super().__init__()
        if wave_span not in ('patch', 'spectrum', 'hilbert'):
            raise ValueError(f"tune_bank.wave_span must be 'patch', 'spectrum' or 'hilbert', got {wave_span!r}")
        self.wave_span = wave_span
        self.n_noise = n_noise                                                         # the first n_noise tunes are the noise tunes (card 2026-12-04-noise-tunes): never ranked, always in front
        if noise_attend and not (n_noise and wave_span == 'hilbert'):
            raise ValueError("tune_bank.noise_attend needs noise_tunes and wave_span 'hilbert'")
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
        if wave_span == 'hilbert':
            # Hilbert pairs (2026-12-03, user: like the old free-phase AtomBank, but the template from the wave network): each tune's
            # per-patch wave w (as the patch bank) plus its derived quadrature partner H(w); each channel writes a w + b H(w), amplitude
            # sqrt(a^2 + b^2) and phase atan2(b, a) of the wave's analytic signal, no shape freedom. Timed per patch (phase restarts).
            self.amp2_mlp = nn.Sequential(nn.Linear(2 * dim, hidden_width * 4), nn.GELU(), nn.Linear(hidden_width * 4, 2 * n_tunes))
        self.noise_query = None
        if noise_attend:                                                               # each noise tune's wave reads its own weighted channel average of z (muscle sits on few channels); zero start = the plain average
            self.noise_query = nn.Linear(dim, n_noise)
            nn.init.zeros_(self.noise_query.weight); nn.init.zeros_(self.noise_query.bias)
        if wave_span == 'spectrum':
            # Spectral tunes (card 2026-12-03-spectral-tunes, the `specmag` design, brought back 2026-12-03 for the MP-loss test): per window,
            # each tune is one frequency mix whose magnitudes sum to 1 over the F = L/2 + 1 Fourier frequencies of a patch (0..fs/2 in
            # fs/L steps), from the window's pooled patch tokens through per-tune low-rank heads. Each channel writes a tune with (a, b) per
            # patch on its cosine / sine waves timed from the WINDOW start (amplitude and phase); the (a, b) network also reads the patch's
            # phase advance at every frequency, so it can rotate (a, b) to continue a rhythm. Strength = sqrt(mean_c a^2 + b^2) x |S_k|.
            assert patch_stride and window_len, 'wave_span spectrum needs patch_stride and window_len'
            self.max_patches = (window_len - patch_len) // patch_stride + 1
            F_ = patch_len // 2 + 1
            t = torch.arange(self.max_patches)[:, None] * patch_stride + torch.arange(patch_len)[None]        # [Nmax, L] window samples
            ang = 2 * math.pi * torch.arange(F_)[None, :, None] / patch_len * t[:, None, :]
            self.register_buffer('cos_b', torch.cos(ang) * (2.0 / patch_len) ** 0.5)                          # [Nmax, F, L]
            self.register_buffer('sin_b', torch.sin(ang) * (2.0 / patch_len) ** 0.5)
            adv = 2 * math.pi * torch.arange(F_)[None, :] / patch_len * (torch.arange(self.max_patches)[:, None] * patch_stride)
            self.register_buffer('pos_feat', torch.cat([torch.cos(adv), torch.sin(adv)], -1))                 # [Nmax, 2F]
            self.seq_proj = nn.Linear(dim, 32)
            self.win_mlp = nn.Sequential(nn.Linear(32 * self.max_patches, 256), nn.GELU(), nn.Linear(256, 32))
            self.spec_prior = nn.Parameter(torch.randn(n_tunes, F_) * 3.0)                                    # each tune its own peaky start
            self.spec_heads = nn.Parameter(torch.zeros(n_tunes, 32, F_))                                      # per-tune heads, zero: starts at the prior
            self.amp2_mlp = nn.Sequential(nn.Linear(2 * dim + 2 * F_, hidden_width * 4), nn.GELU(), nn.Linear(hidden_width * 4, 2 * n_tunes))

    def _order(self, h):
        """h [G, K] strengths -> tune order per patch: the noise tunes in their own order, then the others, strongest first."""
        if not self.n_noise:
            return h.argsort(-1, descending=True)
        fixed = torch.arange(self.n_noise, device=h.device).expand(len(h), -1)
        return torch.cat([fixed, self.n_noise + h[:, self.n_noise:].argsort(-1, descending=True)], -1)

    def _pool(self, zn, valid_channels):
        vc = zn.new_ones(zn.shape[:2] + (1,)) if valid_channels is None else valid_channels.unsqueeze(-1).to(zn.dtype)
        n = vc.sum(1).clamp(min=1.0)
        return (zn * vc).sum(1) / n

    def waves(self, p):
        """p: pooled z [G, D] -> unit waves [G, K, L]."""
        coef = self.coef0[None].expand(len(p), -1, -1) + self.wave_mlp(p).view(len(p), self.n_tunes, self.n_basis)
        return F.normalize(coef @ self.B, dim=-1)

    def _noise_waves(self, zn, valid_channels):
        """zn [G, C, D] -> unit waves of the noise tunes [G, n_noise, L]: the same wave network, each tune on its own channel average."""
        n, s = self.n_noise, self.noise_query(zn).float()                               # [G, C, n]
        if valid_channels is not None:
            s = s.masked_fill(~valid_channels[..., None], torch.finfo(s.dtype).min)
        p = torch.einsum('gck,gcd->gkd', s.softmax(1).to(zn.dtype), zn)
        last = self.wave_mlp[2]
        W, b = last.weight.view(self.n_tunes, self.n_basis, -1)[:n], last.bias.view(self.n_tunes, self.n_basis)[:n]   # output axis split as in waves(): (tune, basis)
        coef = self.coef0[:n] + torch.einsum('gkh,kmh->gkm', self.wave_mlp[1](self.wave_mlp[0](p)), W) + b
        return F.normalize(coef @ self.B, dim=-1)

    def _amp(self, zn, m):
        return self.amp_mlp(torch.cat([zn, m[:, None].expand_as(zn)], -1))             # [G, C, K]

    def templates(self):
        if self.wave_span == 'spectrum':
            S = F.softplus(self.spec_prior)
            return S / S.sum(-1, keepdim=True)
        return F.normalize(self.coef0 @ self.B, dim=-1)

    def spectra(self, m, bn):
        """pooled z [G, D] (G = b * N + n), bn = (B, N) -> frequency mixes [B, K, F], magnitudes summing to 1, one per tune and window."""
        B, N = bn
        assert N <= self.max_patches, f'{N} patches > the {self.max_patches} the bank was built for'
        seq = F.pad(self.seq_proj(m).reshape(B, N, -1), (0, 0, 0, self.max_patches - N))   # G = b*N + n: split into adjacent (B, N)
        u = self.win_mlp(seq.flatten(1))                                                     # [B, 32]
        S = F.softplus(self.spec_prior[None] + torch.einsum('br,krf->bkf', u, self.spec_heads))
        return S / S.sum(-1, keepdim=True)

    def _spectral(self, zn, m, valid_channels, rank, bn):
        B, N = bn
        G, C, _ = zn.shape; K = self.n_tunes
        feats = [zn, m[:, None].expand_as(zn), self.pos_feat[:N].repeat(B, 1)[:, None].expand(G, C, -1)]   # G = b*N + n
        ab = self.amp2_mlp(torch.cat(feats, -1)).view(G, C, K, 2)                                # last axis split: (a, b) per tune
        S = self.spectra(m, bn)                                                                  # [B, K, F]
        wc = torch.einsum('bkf,nfl->bnkl', S, self.cos_b[:N]).reshape(G, K, -1)                  # [G, K, L] cosine waves, window time
        ws = torch.einsum('bkf,nfl->bnkl', S, self.sin_b[:N]).reshape(G, K, -1)
        energy = ab.pow(2).sum(-1)                                                               # [G, C, K] a^2 + b^2
        if valid_channels is not None:
            vc = valid_channels.unsqueeze(-1).to(energy.dtype)
            h = ((energy * vc).sum(1) / vc.sum(1).clamp(min=1.0)).clamp(min=0).sqrt()
        else:
            h = energy.mean(1).clamp(min=0).sqrt()
        h = h * S.norm(dim=-1).repeat_interleave(N, 0)                                           # the wave's own size: [B, K] -> [G, K]
        contrib = ab[..., 0, None] * wc[:, None] + ab[..., 1, None] * ws[:, None]               # [G, C, K, L]
        ranked = None
        if rank:
            order = self._order(h)
            ranked = contrib.gather(2, order[:, None, :, None].expand_as(contrib))
        return SimpleNamespace(recon=contrib.sum(2), amp=ab[..., 0], amp_b=ab[..., 1], h=h, ranked=ranked, waves=wc, waves_sin=ws, spectra=S)

    def decode(self, amp, waves):
        """amp [G, C, K] and the patch's waves [G, K, L] (forward()'s out.waves) -> each slot's contribution [G, C, K, L]; the waves depend on the patch."""
        return amp[..., None] * waves[:, None]

    @staticmethod
    def quadrature(w):
        """w [..., L] unit waves -> Hilbert partners [..., L], unit-normalised: rFFT, every positive-frequency bin rotated by -90 degrees,
        DC / Nyquist zeroed (no quadrature), irFFT (the old AtomBank._quadrature). <w, H(w)> = 0."""
        Fd = torch.fft.rfft(w.float(), dim=-1) * (-1j)
        Fd[..., 0] = 0
        if w.shape[-1] % 2 == 0:
            Fd[..., -1] = 0
        return F.normalize(torch.fft.irfft(Fd, n=w.shape[-1], dim=-1), dim=-1).to(w.dtype)

    @torch.no_grad()
    def dense_amp(self, z, valid_channels=None, return_waves=False):
        if self.wave_span in ('spectrum', 'hilbert'):
            raise NotImplementedError("wave_span 'spectrum' has two gains per tune (amplitude, phase): heads / panels not adapted")
        zn = self.input_norm(z)
        m = self._pool(zn, valid_channels)
        a = self._amp(zn, m)
        return (a, self.waves(m)) if return_waves else a

    @torch.no_grad()
    def dense_ab(self, z, valid_channels=None):
        """Gains and waves with the Hilbert partners as extra tunes (card 2026-12-07-detector-hilbert): 'hilbert' -> amp [G, C, 2K] = [a, b],
        waves [G, 2K, L] = [w, H(w)], their sum = forward's recon; other banks: dense_amp's (amp, waves)."""
        if self.wave_span != 'hilbert':
            return self.dense_amp(z, valid_channels, return_waves=True)
        o = self.forward(z, valid_channels)
        return torch.cat([o.amp, o.amp_b], -1), torch.cat([o.waves, o.waves_sin], 1)

    def forward(self, z, valid_channels=None, rank=False, bn=None):
        zn = self.input_norm(z)
        m = self._pool(zn, valid_channels)
        if self.wave_span == 'spectrum':
            if bn is None:
                raise ValueError("wave_span 'spectrum': the caller must pass bn=(B, N)")
            return self._spectral(zn, m, valid_channels, rank, bn)
        if self.wave_span == 'hilbert':
            G, C, _ = zn.shape
            ab = self.amp2_mlp(torch.cat([zn, m[:, None].expand_as(zn)], -1)).view(G, C, self.n_tunes, 2)   # last axis split: (a, b)
            w = self.waves(m)
            if self.noise_query is not None:
                w = torch.cat([self._noise_waves(zn, valid_channels).to(w.dtype), w[:, self.n_noise:]], 1)
            hw = self.quadrature(w)                                                      # [G, K, L] each
            energy = ab.pow(2).sum(-1)
            if valid_channels is not None:
                vc = valid_channels.unsqueeze(-1).to(energy.dtype)
                h = ((energy * vc).sum(1) / vc.sum(1).clamp(min=1.0)).clamp(min=0).sqrt()
            else:
                h = energy.mean(1).clamp(min=0).sqrt()
            contrib = ab[..., 0, None] * w[:, None] + ab[..., 1, None] * hw[:, None]                       # [G, C, K, L]
            ranked = None
            if rank:
                order = self._order(h)
                ranked = contrib.gather(2, order[:, None, :, None].expand_as(contrib))
            return SimpleNamespace(recon=contrib.sum(2), amp=ab[..., 0], amp_b=ab[..., 1], h=h, ranked=ranked, waves=w, waves_sin=hw)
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
            order = self._order(h)
            ranked = contrib.gather(2, order[:, None, :, None].expand_as(contrib))
        return SimpleNamespace(recon=recon, amp=a, h=h, ranked=ranked, waves=w)
