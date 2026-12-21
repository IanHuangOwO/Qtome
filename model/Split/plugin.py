"""Split (working name): v2 of docs/notes/cards/2026-12-10-style-encoder-v2.md (fork B of 2026-12-10-style-content-decoder). The dataset
(preprocess_params.normalization trial_easpec2raw) gives the content input (whitened, each channel's spectral shape to the reference), the raw
target and the recording's style (per channel 11 features, the channel correlation). The model is Choir (TSA encoder -> z, the content read
downstream; SourceBank; nested loss) plus a style encoder (style -> s per channel and global), a style mixer between the encoder and the bank
(per patch, [z, s] attend over channels, added to z: the re-mixing the raw target needs) and a style gain on the bank's amplitudes. Without the
style inputs it runs with s = the style of all-zero features (train_pretrain's first forward). The fork A design (bottleneck + MLP decoder) of
2026-12-10 was replaced here the same day."""

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

import numpy as np

from model.Split.backbone import MaskedBackbone
from model.Split.embeddings import FOURIER_DIM, RelativeSpatialBias, fourier_features
from model.Split.backbone import MaskedTrainer, _check_removed
from model.Split.source_bank import SourceBank
from model.base_plugin import BasePlugin

N_STYLE = 11   # IO/dataset.py style_features: relative level, 8-band shape, 1/f slope, relative offset



class _Block(nn.Module):
    """Pre-norm attention over channels with an additive bias [B', H, C, C] (-inf on padded keys), then an MLP."""
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, bias):                                              # x [B', C, d]
        Bp, C, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(Bp, C, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.o(a.transpose(1, 2).reshape(Bp, C, d))
        return x + self.mlp(self.n2(x))


def _key_mask(valid):                                                         # [B, C] -> additive [B, 1, 1, C]
    return torch.zeros(valid.shape, device=valid.device).masked_fill(~valid, float('-inf'))[:, None, None]


class StyleEncoder(nn.Module):
    """Per-channel tokens (style features + coordinate embedding) -> spatial attention blocks with the relative spatial bias plus a learned
    per-head weight on the recording's channel correlation -> s_ch [B, C, d_s], s_glob [B, d_s] (mean over real channels). No time axis."""
    def __init__(self, d=64, d_s=32, heads=4, depth=2, n_style=N_STYLE):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_style, d), nn.LayerNorm(d))
        self.coord = nn.Sequential(nn.Linear(FOURIER_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.bias = RelativeSpatialBias(depth, heads)
        self.corr_w = nn.Parameter(torch.zeros(depth, heads))
        self.blocks = nn.ModuleList([_Block(d, heads) for _ in range(depth)])
        self.out = nn.Linear(d, d_s)

    def forward(self, f, corr, coords, valid):
        h = self.inp(f) + self.coord(fourier_features(coords.float()))
        bias = self.bias(coords) + self.corr_w[None, :, :, None, None] * corr[:, None, None] + _key_mask(valid)[:, None]   # [B, depth, H, C, C]
        for i, blk in enumerate(self.blocks):
            h = blk(h, bias[:, i])
        s = self.out(h) * valid[..., None]
        return s, s.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


class RawStyle(nn.Module):
    """v11 (card 2026-12-13-split-v11-raw-style): no style network. s_ch = LayerNorm(Linear(style features)) per channel, s_glob = their mean
    over real channels; the correlation is not read here (the StyleMixer takes it as an attention bias). Same call and outputs as StyleEncoder."""
    def __init__(self, d_s=32, n_style=N_STYLE):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_style, d_s), nn.LayerNorm(d_s))

    def forward(self, f, corr, coords, valid):
        s = self.inp(f) * valid[..., None]
        return s, s.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


class RefStyle(nn.Module):
    """S-raw (card 2026-12-15-split-raw-soft-in): the style from raw reference windows of the recording, never the window decoded. refs
    [B, K, C, N, L] (window z-scored, as the FM's input) -> per patch token Linear(L -> d) + the electrode's coordinate embedding -> depth x
    (temporal attention over the patches of one channel, then spatial attention over channels with the relative spatial bias) -> mean over
    real patches and valid references -> LayerNorm -> Linear(d -> d_s) = s_ch, s_glob its mean over real channels. A channel not in keep (hidden
    at every patch of the decoded window) has its data zeroed and is masked as a key: its s_ch comes from its position and its neighbours."""
    def __init__(self, patch_len, d=64, d_s=32, heads=4, depth=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(patch_len, d), nn.LayerNorm(d))
        self.coord = nn.Sequential(nn.Linear(FOURIER_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.bias = RelativeSpatialBias(depth, heads)
        self.tblocks = nn.ModuleList([_Block(d, heads) for _ in range(depth)])
        self.sblocks = nn.ModuleList([_Block(d, heads) for _ in range(depth)])
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, d_s)

    def forward(self, refs, ref_valid, keep, coords, valid):
        B, K, C, N, L = refs.shape
        use = valid & keep
        rp = refs.abs().amax((2, 4)) > 0                                         # [B, K, N] real patches
        rp_attn = rp | ~rp.any(-1, keepdim=True)                                 # an empty reference attends to all (dropped by the pooling weights)
        h = self.inp(refs * use[:, None, :, None, None]) + self.coord(fourier_features(coords.float()))[:, None, :, None]   # [B, K, C, N, d]
        d = h.shape[-1]
        tmask = _key_mask(rp_attn.reshape(B * K, N)).repeat_interleave(C, 0)     # [B*K*C, 1, 1, N]
        sbias = self.bias(coords)                                                # [B, depth, H, C, C]
        for i, (tb, sb) in enumerate(zip(self.tblocks, self.sblocks)):
            h = tb(h.reshape(B * K * C, N, d), tmask).view(B, K, C, N, d)
            hs = h.permute(0, 1, 3, 2, 4).reshape(B * K * N, C, d)              # (B, K, N) adjacent after the permute: one row per patch
            bias = (sbias[:, i] + _key_mask(use)).repeat_interleave(K * N, 0)    # [B*K*N, H, C, C], b outer
            h = sb(hs, bias).view(B, K, N, C, d).permute(0, 1, 3, 2, 4)
        w = (rp & ref_valid[:, :, None]).to(h.dtype)[:, :, None, :, None]       # [B, K, 1, N, 1]
        pooled = (h * w).sum((1, 3)) / w.sum((1, 3)).clamp_min(1)              # [B, C, d]
        s = self.out(self.norm(pooled)) * valid[..., None]
        return s, s.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


class XSpecStyle(nn.Module):
    """v15 (card 2026-12-15-split-v15-predicted-norm): the style network on the recording's cross-spectrum. One token per channel:
    MLP(log power, 96 bins) + the electrode's coordinate embedding; depth spatial attention blocks with the relative spatial bias plus a learned
    per-head weight on the band coherence (8 bands); s_ch = Linear(d -> d_s), s_glob its mean over real channels. From s_ch it predicts, for
    each FM block l, the recording's per-feature first and second moments (A_l, B_l) and the channel coupling Sigma_l = G G^T + diag(softplus g)
    (G = P_l s, rank r). Initialised so that mu = 0, log variance 0, Sigma ~ I (P small, so the Gram can learn; the normalisation starts near a no-op). A channel not in keep (dead, or
    hidden at every patch of the window) has a zero input and is masked as a key: its s_ch comes from its position and its neighbours."""
    def __init__(self, D, n_blocks, d=64, d_s=32, heads=4, depth=3, rank=8, n_bins=96, n_bands=8, stats=True):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_bins, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.coord = nn.Sequential(nn.Linear(FOURIER_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.bias = RelativeSpatialBias(depth, heads)
        self.coh_w = nn.Parameter(torch.zeros(depth, heads, n_bands))
        self.blocks = nn.ModuleList([_Block(d, heads) for _ in range(depth)])
        self.out = nn.Linear(d, d_s)
        if not stats:                                                   # option 1 (xspec_film): s only, no predicted statistics
            return
        self.A = nn.ModuleList([nn.Linear(d_s, D) for _ in range(n_blocks)])
        self.B = nn.ModuleList([nn.Linear(d_s, D) for _ in range(n_blocks)])
        self.P = nn.ModuleList([nn.Linear(d_s, rank, bias=False) for _ in range(n_blocks)])
        self.g = nn.ModuleList([nn.Linear(d_s, 1) for _ in range(n_blocks)])
        for i in range(n_blocks):
            for m in (self.A[i], self.B[i], self.g[i]):
                nn.init.zeros_(m.weight)
            nn.init.zeros_(self.A[i].bias); nn.init.zeros_(self.B[i].bias)
            nn.init.normal_(self.P[i].weight, std=0.01)   # not zero: the Gram G G^T has no gradient at G = 0 (Sigma stayed I, 2026-12-15)
            nn.init.constant_(self.g[i].bias, math.log(math.e - 1))                # softplus -> 1

    def forward(self, logp, coh, keep, coords, valid):
        use = valid & keep
        h = self.inp(logp * use[..., None]) + self.coord(fourier_features(coords.float()))
        bias = self.bias(coords) + torch.einsum('lhb,Bbij->Blhij', self.coh_w, coh) + _key_mask(use)[:, None]
        for i, blk in enumerate(self.blocks):
            h = blk(h, bias[:, i])
        s = self.out(h) * valid[..., None]
        return s, s.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)

    def stats(self, i, s):
        """-> (mu [B, C, D], log variance [B, C, D], Sigma [B, C, C]) predicted for FM block i, float32 outside autocast (an fp16 Gram overflowed,
        2026-12-15). Sigma is a correlation (unit diagonal): the moment step sets the scale, so the coupling target is bounded."""
        with torch.autocast(device_type='cuda', enabled=False):
            s = s.float(); G = self.P[i](s)
            Sig = G @ G.transpose(1, 2) + torch.diag_embed(F.softplus(self.g[i](s)[..., 0]))
            d = torch.diagonal(Sig, dim1=1, dim2=2).rsqrt()
            return self.A[i](s), self.B[i](s), Sig * d[:, :, None] * d[:, None, :]


class AlignNet(nn.Module):
    """Option 1b (card 2026-12-16-split-content-style-rethink): a learned per-recording alignment of the raw window from the recording's
    cross-spectrum S [B, 96, C, C] alone (never the window's own statistics). Spatial: R = sum of S over 1-95 Hz on the live channels (trace
    normalised, shrunk 5%), R = V diag(lam) V^T, W = V diag(exp g(log lam - mean)) V^T, g a scalar MLP (Euclidean alignment is g = -x / 2).
    Spectral: each channel's log power after W on 0-95 Hz, its shape (1-95 Hz, mean taken out) -> log gain by a linear map, plus beta x its
    level against the channels' mean (CMN is one such map). Both start at identity (g = 0, the map and beta 0). Hidden samples (covered only by
    masked patches) are zeroed before and after, so no masked data reaches a visible token; then the window is z-scored over its visible real
    samples and cut into patches again."""
    G_MAX, H_MAX = 4.0, 3.0   # bounds on the log gains (W's conditioning, the filter)
    DEAD = 1e-6               # a dead slot's eigenvalue: below every live one, so the live ones can be told apart

    def __init__(self, patch_len, patch_stride, fs=200, n_bins=96, d=16):
        super().__init__()
        self.L, self.s, self.fs, self.nb = patch_len, patch_stride, fs, n_bins
        self.g = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, 1))
        self.spec = nn.Linear(n_bins - 1, n_bins)
        self.beta = nn.Parameter(torch.zeros(()))
        for m in (self.g[-1], self.spec):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.spec_target = None   # option 1d: a reference log-power shape [n_bins - 1] the output spectrum is pulled toward (SplitTrainer sets it)
        from IO.dataset import CMN_L
        n = n_bins - 1; k = torch.arange(n, dtype=torch.float64)
        D = math.sqrt(2 / n) * torch.cos(math.pi * (k[None] + 0.5) * k[:, None] / n); D[0] /= math.sqrt(2)   # orthonormal DCT-II [n, n]
        self.register_buffer('lifter', (D[:CMN_L].T @ D[:CMN_L]).float(), persistent=False)   # CMN's lifter: the first CMN_L coefficients

    def window(self, x, mp):
        """patches [B, C, N, L] -> (window [B, C, T], visible samples [B, C, T]) (a sample is visible if any patch covering it is)."""
        B, C, N, L = x.shape; T = (N - 1) * self.s + L
        w = x.new_zeros(B, C, T); vis = torch.zeros(B, C, T, dtype=torch.bool, device=x.device)
        for n in range(N):
            w[..., n * self.s:n * self.s + L] = x[:, :, n]
            v = torch.ones(B, C, 1, dtype=torch.bool, device=x.device) if mp is None else ~mp[:, :, n, None]
            vis[..., n * self.s:n * self.s + L] |= v
        return w, vis

    def transform(self, S, live):
        """S [B, F, C, C], live [B, C] -> (W [B, C, C], log gain [B, C, F], logs); float32."""
        B, F_, C, _ = S.shape; k = live.sum(1).clamp_min(1).float()
        lm = (live[:, :, None] & live[:, None, :]).float()
        R = S[:, 1:].sum(1) * lm
        if not torch.isfinite(R).all():
            raise ValueError(f'AlignNet: non-finite recording covariance (max abs S {S.abs().nan_to_num(0, 0, 0).max().item():.3g})')
        R = R / (torch.diagonal(R, dim1=1, dim2=2).sum(-1) / k).clamp_min(1e-12)[:, None, None]
        eye = torch.eye(C, device=S.device).expand(B, C, C)
        R = 0.95 * R + 0.05 * eye * live[:, :, None].float() + self.DEAD * eye * (~live)[:, :, None].float()   # dead slots decoupled, eigenvalue DEAD
        lam, V = torch.linalg.eigh(R.double())                                # float64: float32 cusolver failed on repeated eigenvalues (2026-12-16)
        lam, V = lam.float(), V.float()
        ll = lam.clamp_min(1e-12).log()
        el = lam > 10 * self.DEAD                                           # the live eigenvalues (shrinkage keeps them >= 0.05 x their mean)
        ln = ll - (ll * el).sum(1, keepdim=True) / el.sum(1, keepdim=True).clamp_min(1)   # centred on the live ones: dead slots (impute64) do not shift g
        g = self.g(ln[..., None])[..., 0].clamp(-self.G_MAX, self.G_MAX)
        W = (V * g.exp()[:, None, :]) @ V.transpose(1, 2)
        P = torch.einsum('bij,bfjk,bik->bif', W, S, W).clamp_min(1e-12)        # [B, C, F] power of W x
        lp = P.log(); shape = lp[..., 1:] - lp[..., 1:].mean(-1, keepdim=True)
        lvl = lp[..., 1:].mean(-1); lvl = lvl - (lvl * live).sum(1, keepdim=True) / k[:, None]
        lh = (self.spec(shape) + self.beta * lvl[..., None]).clamp(-self.H_MAX, self.H_MAX) * live[..., None]
        err = None
        if self.spec_target is not None:   # option 1d: the lifter-smoothed output log power (common level out) against the reference, per window
            lo = lp[..., 1:] + 2 * lh[..., 1:]                                  # the filter is an amplitude gain: power x exp(2 lh)
            lo = lo - ((lo.mean(-1) * live).sum(1) / k)[:, None, None]
            d = (lo - self.spec_target.to(lo)) @ self.lifter
            err = ((d ** 2).mean(-1) * live).sum(1) / k                          # [B]
        with torch.no_grad():
            A = ln * el; slope = (g * A).sum() / (A * A).sum().clamp_min(1e-12)   # g against log lam over the live eigenvalues (EA: -0.5)
            M = W @ (R * lm) @ W.transpose(1, 2); off = M - torch.diag_embed(torch.diagonal(M, dim1=1, dim2=2))
            logs = {'align_g_slope': float(slope), 'align_offdiag': float((off ** 2).sum() / (M ** 2).sum().clamp_min(1e-12)),
                    'align_h_std': float(lh[live].std()) if live.any() else 0.0}
        if err is not None:
            logs['spec_err'] = err
        return W, lh, logs

    def forward(self, x, S, valid, mp=None, identity=False):
        """x [B, C, N, L] raw patches, S [B, F, C, C], valid [B, C], mp [B, C, N] or None -> (aligned patches [B, C, N, L], logs).
        identity: W = I and no filter whatever the weights (the rank hinge's reference; S unused)."""
        B, C, N, L = x.shape
        with torch.autocast(device_type='cuda', enabled=False):
            x = x.float(); w, vis = self.window(x, mp)
            live = valid & (x.abs().amax(dim=(2, 3)) > 0)
            if identity:
                W = torch.eye(C, device=x.device).expand(B, C, C); lh = x.new_zeros(B, C, self.nb); logs = {}
            else:
                W, lh, logs = self.transform(S.float(), live)
            real = w.abs().amax(1, keepdim=True) > 0                            # [B, 1, T] the window's real samples
            vis = vis & real & live[..., None]
            y = W @ (w * vis)
            T = y.shape[-1]; Y = torch.fft.rfft(y, n=2 * T)
            f = torch.fft.rfftfreq(2 * T, 1 / self.fs, device=x.device).clamp(max=self.nb - 1)
            i0 = f.floor().long().clamp(max=self.nb - 2); t = (f - i0)                 # linear interpolation on the whole-Hz bins, flat beyond 95
            gain = (lh[..., i0] * (1 - t) + lh[..., i0 + 1] * t).exp()
            y = torch.fft.irfft(Y * gain, n=2 * T)[..., :T] * vis
            n = vis.sum((1, 2)).clamp_min(1)[:, None, None]
            mu = y.sum((1, 2), keepdim=True) / n; sd = (((y - mu) * vis) ** 2).sum((1, 2), keepdim=True).div(n).sqrt()
            y = (y - mu) / (sd + 1e-8) * vis
            out = y.unfold(-1, L, self.s)                                         # [B, C, N, L]
        return out, logs


class StyleMixer(nn.Module):
    """Per patch, tokens [z_ch, s_ch, s_glob] -> D -> one spatial attention block over channels (relative spatial bias) -> zero-initialised
    output added to z (training starts as run D's bank input)."""
    def __init__(self, D, d_s, heads, corr_bias=False):
        super().__init__()
        self.inp = nn.Linear(D + 2 * d_s, D)
        self.bias = RelativeSpatialBias(1, heads)
        self.corr_w = nn.Parameter(torch.zeros(heads)) if corr_bias else None   # v11: the channel correlation as a per-head attention bias
        self.blk = _Block(D, heads)
        self.out = nn.Linear(D, D)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, z, s_ch, s_glob, coords, valid, corr=None):            # z [B, C, N, D]
        B, C, N, D = z.shape
        t = self.inp(torch.cat([z, s_ch[:, :, None].expand(B, C, N, -1), s_glob[:, None, None].expand(B, C, N, -1)], -1))
        t = t.permute(0, 2, 1, 3).reshape(B * N, C, D)                       # (B, N) adjacent after the permute: one row per patch, b outer
        bias = self.bias(coords)[:, 0] + _key_mask(valid)
        if self.corr_w is not None:
            bias = bias + self.corr_w[None, :, None, None] * corr.float()[:, None]
        bias = bias.repeat_interleave(N, 0)                                                                     # [B*N, H, C, C], b outer
        h = self.blk(t, bias).reshape(B, N, C, D).permute(0, 2, 1, 3)
        return z + self.out(h)


class SourcePool(nn.Module):
    """Channel-axis bottleneck (card 2026-12-21-split-source-bottleneck), per patch: K learned queries attend over the channel tokens
    (z + the electrode's coordinate embedding; padded channels masked as keys), then an MLP -> K source tokens [B*N, K, D], b outer."""
    def __init__(self, D, K, heads):
        super().__init__()
        self.q = nn.Parameter(torch.randn(K, D) * 0.02)
        self.coord = nn.Sequential(nn.Linear(FOURIER_DIM, D), nn.GELU(), nn.Linear(D, D))
        self.nk, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = nn.MultiheadAttention(D, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))

    def forward(self, z, coords, valid):                                     # z [B, C, N, D], valid [B, C]
        B, C, N, D = z.shape
        kv = self.nk(z) + self.coord(fourier_features(coords.float()))[:, :, None].to(z.dtype)
        kv = kv.permute(0, 2, 1, 3).reshape(B * N, C, D)                     # (B, N) adjacent after the permute: one row per patch, b outer
        q = self.q[None].expand(B * N, -1, -1).to(kv.dtype)
        u = q + self.attn(q, kv, kv, key_padding_mask=(~valid).repeat_interleave(N, 0), need_weights=False)[0]
        return u + self.mlp(self.n2(u))


class SourceExpand(nn.Module):
    """Back to one token per channel from the K sources only: the queries are the electrode's coordinate embedding (no s, no encoder token),
    one single-head cross-attention (linear in the values; several heads would mix the sources differently and give rank up to heads x K),
    so per patch z_ch - q_c lies in the span of K vectors. The readers (feature cache, panels)
    and the style decoder both get this tensor."""
    def __init__(self, D):
        super().__init__()
        self.coord = nn.Sequential(nn.Linear(FOURIER_DIM, D), nn.GELU(), nn.Linear(D, D))
        self.nk = nn.LayerNorm(D)
        self.attn = nn.MultiheadAttention(D, 1, batch_first=True)

    def queries(self, coords):                                               # [B, C, D]
        return self.coord(fourier_features(coords.float()))

    def forward(self, u, coords, B, N):                                      # u [B*N, K, D] -> [B, C, N, D]
        qc = self.queries(coords).to(u.dtype); C, D = qc.shape[1], qc.shape[2]
        q = qc.repeat_interleave(N, 0)                                       # [B*N, C, D], b outer
        k = self.nk(u)
        h = q + self.attn(q, k, k, need_weights=False)[0]
        return h.reshape(B, N, C, D).permute(0, 2, 1, 3)


class SplitPretrain(MaskedBackbone):
    accepts_style = True                                                    # model/pretrain_loop.py model_inputs

    def __init__(self, d_style=64, d_s=32, style_heads=4, style_depth=2, decoder='linear', n_style=N_STYLE, style_encoder='network', norm_warmup=0, norm_ramp=0, bottleneck_sources=0, **choir_kw):
        super().__init__(**choir_kw)
        if decoder != 'linear':                                             # the bank decoder (v2 / v3) was removed 2026-12-14
            raise ValueError(f"style.decoder {decoder!r}: only 'linear' (the bank decoder of v2 / v3 was removed 2026-12-14)")
        self.decoder = decoder
        assert style_encoder in ('network', 'raw', 'refs', 'xspec', 'xspec_film', 'xspec_dec', 'xspec_align'), \
            f'style.encoder {style_encoder!r}: network, raw, refs, xspec, xspec_film, xspec_dec or xspec_align'
        raw = style_encoder == 'raw'
        self.style_encoder = style_encoder
        self.norm_warmup, self.norm_ramp, self.norm_alpha = norm_warmup, norm_ramp, 1.0   # v15: off for norm_warmup epochs, then ramped in (set_progress); full when loaded
        self.style_enc = XSpecStyle(self.head_dim, len(self.encoder.blocks), d_style, d_s, style_heads, style_depth, stats=style_encoder == 'xspec') \
            if style_encoder in ('xspec', 'xspec_film', 'xspec_dec', 'xspec_align') else \
            RefStyle(self.patch_len, d_style, d_s, style_heads, style_depth) if style_encoder == 'refs' else \
            RawStyle(d_s, n_style) if raw else StyleEncoder(d_style, d_s, style_heads, style_depth, n_style)
        self.mixer = StyleMixer(self.head_dim, d_s, choir_kw.get('spatial_heads', 8), corr_bias=raw)
        # card 2026-12-11-simple-decoder: FiLM of s_ch on the mixed z, then one Linear per token; plain MSE (SplitTrainer)
        self.film = nn.Linear(d_s, 2 * self.head_dim)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.head = nn.Linear(self.head_dim, self.patch_len)
        if style_encoder == 'xspec_film':   # option 1 (card 2026-12-16-split-style-perturbation): a FiLM of s_ch after every FM block, zero at the start
            self.block_film = nn.ModuleList([nn.Linear(d_s, 2 * self.head_dim) for _ in self.encoder.blocks])
            for f in self.block_film:
                nn.init.zeros_(f.weight); nn.init.zeros_(f.bias)
            self.register_buffer('block_film_var', torch.zeros(self.head_dim))   # the invariance's per-feature z variance, frozen after
            self.register_buffer('block_film_n', torch.zeros(()))                # INV_STAT_BATCHES training batches (the loaded FM's z at the start)
        if style_encoder == 'xspec_align':   # option 1b (card 2026-12-16-split-content-style-rethink): the learned alignment before the FM
            self.align = AlignNet(self.patch_len, self.patch_stride)
        if style_encoder in ('xspec_dec', 'xspec_align'):   # D2 (card 2026-12-16-split-content-style-rethink; training-time only, not saved): the variance hinge's per-feature std target, frozen from
            self.register_buffer('inv_std_ref', torch.zeros(self.head_dim), persistent=False)      # the first INV_STAT_BATCHES training batches (the loaded FM's z)
            self.register_buffer('inv_std_n', torch.zeros(()), persistent=False)
            self.register_buffer('inv_std_corr_ref', torch.zeros(()), persistent=False)           # D2b: the mean squared off-diagonal correlation of z at the start
        self.bottleneck_sources = int(bottleneck_sources)
        if self.bottleneck_sources:   # card 2026-12-21-split-source-bottleneck: built last, so K = 0 draws the same initial weights as before
            assert style_encoder == 'xspec_dec', 'style.bottleneck_sources needs style.encoder xspec_dec (s outside the FM)'
            self.src_pool = SourcePool(self.head_dim, self.bottleneck_sources, choir_kw.get('spatial_heads', 8))
            self.src_expand = SourceExpand(self.head_dim)
        for p in self.tunes.parameters():   # shortcut: bank kept, frozen and unused in training, only so TuneExtractor's amp path runs (the zfilter head reads z); drop it if a z-only extractor is added
            p.requires_grad_(False)

    def stage_features(self, x, coords, time_idx=None, bool_masked_pos=None, valid_channels=None, block_hook=None):
        """The encoder's z; with style.bottleneck_sources K, z through the K-source pool and back to channels from the sources and the
        coordinates only (card 2026-12-21-split-source-bottleneck), so every reader and the decoder see the bottlenecked z."""
        z, lb = super().stage_features(x, coords, time_idx=time_idx, bool_masked_pos=bool_masked_pos, valid_channels=valid_channels, block_hook=block_hook)
        if not self.bottleneck_sources:
            return z, lb
        B, C, N, _ = z.shape
        vc = valid_channels if valid_channels is not None else torch.ones(B, C, dtype=torch.bool, device=z.device)
        return self.src_expand(self.src_pool(z, coords, vc), coords, B, N), lb

    frozen_prefixes = ()   # option 1b: set by train_pretrain (training_params.pretrain.freeze); those modules stay in eval mode

    def train(self, mode=True):
        super().train(mode)
        for name, m in self.named_children():
            if name.startswith(tuple(p.rstrip('.') for p in self.frozen_prefixes)):
                m.eval()
        return self

    def _decode(self, z, s_ch, s_glob, coords, vc, valid_channels, corr=None):
        B, C, N, _ = z.shape
        zs = self.mixer(z, s_ch, s_glob, coords, vc, corr)
        g, b = self.film(s_ch)[:, :, None].chunk(2, -1)                       # [B, C, 1, D] each, zero at the start
        recon = self.head(zs * (1 + g) + b)                                   # [B, C, N, L]
        return SimpleNamespace(h=None, amp=None), recon, recon.unsqueeze(3)   # ranked [B, C, N, 1, L]: nested sizes [1] = plain MSE

    def set_progress(self, p):
        """v15 ramp (card 2026-12-15-split-v15-predicted-norm): p = epochs done (float; the loop sets it per batch, and to the epoch's end
        before validation). The FM gets h + alpha (norm(h) - h), alpha = (p - norm_warmup) / norm_ramp clipped to [0, 1]: off during the
        warm-up, then rising linearly per step (user 2026-12-15: from the start, over 10 epochs)."""
        self.norm_alpha = float(min(max((p - self.norm_warmup) / max(self.norm_ramp, 1e-9), 0.0), 1.0))

    V15_LOG = ('norm_m2', 'norm_pre', 'norm_post', 'removed', 'match_mu_num', 'match_mu_den', 'match_m2_num', 'match_m2_den', 'match_cov_num',
               'match_cov_den', 'sigma_floor', 'eig_floor', 'blocks')

    def _forward_xspec(self, x, coords, time_idx, mp, vc, valid_channels, xs_logp, xs_coh, xs_keep):
        """v15 (card 2026-12-15-split-v15-predicted-norm): s from the recording's cross-spectrum, then the FM with _predicted_norm after every
        block, then the decoder. Without style inputs (train_pretrain's first forward) an all-zero spectrum."""
        B, C, N, L = x.shape
        has_style = xs_logp is not None
        if not has_style:
            xs_logp, xs_coh, xs_keep = x.new_zeros(B, C, 96), x.new_zeros(B, 8, C, C), vc
        s_ch, s_glob = self.style_enc(xs_logp.float(), xs_coh.float(), xs_keep, coords, vc)
        vis = vc[:, :, None] & (x.abs().amax(dim=(1, 3)) > 0)[:, None, :]
        if mp is not None:
            vis = vis & ~mp
        log = dict.fromkeys(self.V15_LOG, 0.0); match = []

        def hook(i, h):
            h2, l = _predicted_norm(self.style_enc, s_ch, h, vis, vc, i, log, self.norm_alpha)
            match.append(l)
            return h2
        z, lb = self.stage_features(x, coords, time_idx=time_idx, bool_masked_pos=mp, valid_channels=valid_channels, block_hook=hook)
        out, recon, ranked = self._decode(z, s_ch, s_glob, coords, vc, valid_channels, None)
        res = SimpleNamespace(recon=recon, h=out.h, amp=out.amp, ranked=ranked, ffn_lb_loss=lb,
                              ffn_router_entropy=self.encoder.last_ffn_router_entropy, ffn_router_load_std=self.encoder.last_ffn_router_load_std,
                              ffn_gate_entropy=self.encoder.last_ffn_gate_entropy, valid_channels=valid_channels, s_glob=s_glob,
                              match_loss=torch.stack(match).mean(), v15_log=log)
        if not self.training and has_style and B > 1:                       # swap test: each window decoded with the next window's style
            perm = torch.roll(torch.arange(B, device=x.device), 1)
            res.swap_ok = (s_glob - s_glob[perm]).abs().amax(1) > 1e-6
            with torch.no_grad():
                res.recon_swap = self._decode(z, s_ch[perm], s_glob[perm], coords, vc, valid_channels, None)[1]
        return res

    INV_STAT_BATCHES = 20
    MIN_STAT_TOKENS = 200   # D2: a batch with fewer visible real tokens adds no invariance / hinge terms and no start statistics

    def film_features(self, x, coords, time_idx, mp, valid_channels, xs_logp, xs_coh, xs_keep):
        """Option 1: (z [B, C, N, D] of the s-conditioned FM, ffn_lb_loss, s_ch, s_glob). The readers of an xspec_film backbone call this,
        never plain stage_features (which skips the FiLMs). Without style inputs an all-zero spectrum."""
        B, C, N, L = x.shape
        vc = valid_channels if valid_channels is not None else torch.ones(B, C, dtype=torch.bool, device=x.device)
        if xs_logp is None:
            xs_logp, xs_coh, xs_keep = x.new_zeros(B, C, 96), x.new_zeros(B, 8, C, C), vc
        s_ch, s_glob = self.style_enc(xs_logp.float(), xs_coh.float(), xs_keep, coords, vc)
        hook = None
        if hasattr(self, 'block_film'):                                     # xspec_dec (D3): s never enters the FM
            vf = vc[:, :, None, None].to(x.dtype)
            gb = [f(s_ch)[:, :, None].chunk(2, -1) for f in self.block_film]   # [B, C, 1, D] each

            def hook(i, h):
                g, b = gb[i]
                return h + (h * g.to(h.dtype) + b.to(h.dtype)) * vf.to(h.dtype)   # padded channels untouched
        z, lb = self.stage_features(x, coords, time_idx=time_idx, bool_masked_pos=mp, valid_channels=valid_channels, block_hook=hook)
        return z, lb, s_ch, s_glob

    def _pair_terms(self, z, z2, vt, res, log):
        """D2b (card 2026-12-16-split-content-style-rethink): inv, var_hinge, cov_hinge of two views' z on the visible real tokens vt, into res
        and log. Also option 1b's pressure."""
        with torch.autocast(device_type='cuda', enabled=False):
            a, b = z.float()[vt], z2.float()[vt]
            both = torch.cat([a, b]); vd = both.detach().var(0) if len(both) > 1 else torch.ones_like(both[0] if len(both) else z[0, 0, 0]).float()
            ok = len(a) >= self.MIN_STAT_TOKENS                               # small batches (few channels, few windows): no loss, no statistics
            zero = z.new_zeros(()).float()
            # inv: per-feature squared difference over the live batch variance (detached): value scale-free, a shared offset cancels
            res.inv = (((a - b) ** 2) / (vd + 1e-6 * vd.mean().clamp_min(1e-12))).mean() if ok else zero
            std = both.std(0) if ok else vd.sqrt()
            bc = (both - both.mean(0)) / std.clamp_min(1e-8)                 # the features' correlation over the batch (with gradient)
            corr = bc.T @ bc / max(len(bc) - 1, 1); D_ = corr.shape[0]
            r2 = ((corr - torch.diag(torch.diagonal(corr))) ** 2).sum() / (D_ * (D_ - 1)) if ok else zero
            if self.training and ok and float(self.inv_std_n) < self.INV_STAT_BATCHES:
                with torch.no_grad():
                    n = self.inv_std_n; self.inv_std_ref.mul_(n / (n + 1)).add_(std.detach() / (n + 1)); self.inv_std_n.add_(1)
                    self._r2_start = getattr(self, '_r2_start', []) + [float(r2)]
                    if float(self.inv_std_n) >= self.INV_STAT_BATCHES:        # the cov reference: the 90th percentile of the start's batches
                        self.inv_std_corr_ref.fill_(float(np.quantile(self._r2_start, 0.9)))
            warm = float(self.inv_std_n) >= self.INV_STAT_BATCHES
            # VICReg-style hinge: a feature's std may not fall below its starting value (the detached variance alone still rewards shrinking)
            res.var_hinge = F.relu(1 - std / self.inv_std_ref.clamp_min(1e-8)).mean() if ok and warm else zero
            # VICReg's covariance term as a hinge: the features may not become more correlated than the start's 90th percentile (the std hinge
            # alone let z collapse, D2 2026-12-16); never pushed lower, so z is not whitened
            res.cov_hinge = F.relu(r2 - self.inv_std_corr_ref) if ok and warm else zero
        with torch.no_grad():
            log['inv'] = float(res.inv); log['var_hinge'] = float(res.var_hinge); log['cov_hinge'] = float(res.cov_hinge); log['corr_r2'] = float(r2)
            log['inv_cos'] = float(F.cosine_similarity(a, b, dim=-1).mean()) if ok else 0.0
            log['zstd_ratio_med'] = float((std / self.inv_std_ref.clamp_min(1e-8)).median()) if warm else 1.0
        if ok:
            with torch.autocast(device_type="cuda", enabled=False):   # eigh has no half kernel; float64 eigenvalues, with gradient (option 1b's rank hinge)
                ev = torch.linalg.eigvalsh(torch.cov(a.double().T)).clamp_min(0); p = ev / ev.sum().clamp_min(1e-12)
                res.z_erank = torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).float()
            log['z_erank'] = float(res.z_erank)

    def _forward_film(self, x, coords, time_idx, mp, vc, valid_channels, xs_logp, xs_coh, xs_keep, x2, xs2_logp, xs2_coh, xs_S=None, xs2_S=None):
        """Option 1 (card 2026-12-16-split-style-perturbation): the view (x, S) and, when given, the perturbed view (x2, S2) with the same mask;
        each decoded with its own s. inv = the mean over real tokens of the per-feature standardised squared distance between the two views' z
        (variance frozen from the first INV_STAT_BATCHES training batches), float32."""
        B, C, N, L = x.shape
        align = hasattr(self, 'align')          # option 1b: the FM reads the aligned window; targets stay raw
        eyeS = lambda: torch.eye(C, device=x.device).expand(B, 96, C, C)   # no S (train_pretrain's first forward): identity, W = I
        xa, alog = self.align(x, eyeS() if xs_S is None else xs_S, vc, mp) if align else (x, {})
        spec_err = alog.pop('spec_err', None)
        if spec_err is not None:
            alog['spec_err'] = float(spec_err.mean())
        z, lb, s_ch, s_glob = self.film_features(xa, coords, time_idx, mp, valid_channels, xs_logp, xs_coh, xs_keep)
        out, recon, ranked = self._decode(z, s_ch, s_glob, coords, vc, valid_channels, None)
        res = SimpleNamespace(recon=recon, h=out.h, amp=out.amp, ranked=ranked, ffn_lb_loss=lb,
                              ffn_router_entropy=self.encoder.last_ffn_router_entropy, ffn_router_load_std=self.encoder.last_ffn_router_load_std,
                              ffn_gate_entropy=self.encoder.last_ffn_gate_entropy, valid_channels=valid_channels, s_glob=s_glob)
        res.spec_err = None if spec_err is None else spec_err.mean()
        tok = vc[:, :, None] & (x.abs().amax(dim=(1, 3)) > 0)[:, None, :]   # real tokens [B, C, N]
        with torch.no_grad():
            zf = z.float()[tok]
            log = {'zvar_med': float(zf.var(0).median()) if len(zf) > 1 else 0.0,
                   'film_norm': float(sum(f.weight.float().norm() for f in self.block_film)) if hasattr(self, 'block_film') else 0.0, **alog}
        if x2 is not None and align:                                        # option 1b: each view aligned from its own S, decoded with its own s
            xa2, a2 = self.align(x2, xs2_S, vc, mp)
            if a2.get('spec_err') is not None:   # option 1d: both views pulled toward the reference
                res.spec_err = (res.spec_err + a2['spec_err'].mean()) / 2
            z2, lb2, s2_ch, s2_glob = self.film_features(xa2, coords, time_idx, mp, valid_channels, xs2_logp, xs2_coh, xs_keep)
            res.recon2 = self._decode(z2, s2_ch, s2_glob, coords, vc, valid_channels, None)[1]
            res.x2, res.ffn_lb_loss2 = x2, lb2
            # the pair terms on an UNMASKED pass of both views: under the training mask (hidden channels zeroed before W) the views differ by
            # more than a rotation and a partial alignment beat the known-good one on inv (0.304 vs 0.379, card 2026-12-16-split-content-style-rethink)
            zu = self.stage_features(self.align(x, eyeS() if xs_S is None else xs_S, vc, None)[0], coords, time_idx=time_idx, valid_channels=valid_channels)[0]
            zu2 = self.stage_features(self.align(x2, xs2_S, vc, None)[0], coords, time_idx=time_idx, valid_channels=valid_channels)[0]
            self._pair_terms(zu, zu2, tok, res, log)
            if getattr(res, 'z_erank', None) is not None:   # the rank hinge's reference: the same batch through the frozen FM with no alignment
                with torch.no_grad(), torch.autocast(device_type='cuda', enabled=False):
                    z0 = self.stage_features(self.align(x, None, vc, None, identity=True)[0], coords, time_idx=time_idx, valid_channels=valid_channels)[0]
                    ev = torch.linalg.eigvalsh(torch.cov(z0.double()[tok].T)).clamp_min(0); p = ev / ev.sum().clamp_min(1e-12)
                    res.z_erank_ref = torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).float()
                log['z_erank_ref'] = float(res.z_erank_ref)
        elif x2 is not None and xs2_logp is None:                             # D2 (pair_same): view 2 decoded with the original s, to the original x
            assert not hasattr(self, 'block_film'), 'pair_same needs s outside the FM (style.encoder xspec_dec)'
            z2, lb2 = self.stage_features(x2, coords, time_idx=time_idx, bool_masked_pos=mp, valid_channels=valid_channels)
            res.recon2 = self._decode(z2, s_ch, s_glob, coords, vc, valid_channels, None)[1]
            res.x2, res.ffn_lb_loss2, res.pair_same = x2, lb2, True
            # every statistic on the VISIBLE real tokens: with masked tokens in, the hinges were met by inflating the masked-vs-visible offset,
            # which the swap cannot change (one mask for both views), while content variance shrank 4x (D2 2026-12-16, d2_masked.py)
            vt = tok if mp is None else tok & ~mp
            self._pair_terms(z, z2, vt, res, log)
        elif x2 is not None:
            z2, lb2, s2_ch, s2_glob = self.film_features(x2, coords, time_idx, mp, valid_channels, xs2_logp, xs_coh if xs2_coh is None else xs2_coh, xs_keep)
            res.recon2 = self._decode(z2, s2_ch, s2_glob, coords, vc, valid_channels, None)[1]
            res.x2, res.ffn_lb_loss2 = x2, lb2
            with torch.autocast(device_type='cuda', enabled=False):
                a, b = z.float()[tok], z2.float()[tok]
                if self.training and float(self.block_film_n) < self.INV_STAT_BATCHES and len(a) > 1:
                    with torch.no_grad():
                        n = self.block_film_n
                        self.block_film_var.mul_(n / (n + 1)).add_(a.var(0) / (n + 1)); self.block_film_n.add_(1)
                var = self.block_film_var.clamp_min(1e-8) if float(self.block_film_n) > 0 else a.detach().var(0).clamp_min(1e-8)
                res.inv = (((a - b) ** 2) / var).mean() if len(a) else z.new_zeros(()).float()
            with torch.no_grad():
                log['inv'] = float(res.inv)
                log['inv_cos'] = float(F.cosine_similarity(a, b, dim=-1).mean()) if len(a) else 0.0
                log['pair_s_dist'] = float((s_glob - s2_glob).float().norm(dim=-1).mean())
        res.film_log = log
        if not self.training and xs_logp is not None and B > 1:             # swap test: each window decoded with the next window's style
            perm = torch.roll(torch.arange(B, device=x.device), 1)
            res.swap_ok = (s_glob - s_glob[perm]).abs().amax(1) > 1e-6
            with torch.no_grad():
                res.recon_swap = self._decode(z, s_ch[perm], s_glob[perm], coords, vc, valid_channels, None)[1]
        return res

    def forward(self, x, coords, time_idx=None, bool_masked_pos=None, valid_channels=None, style=None, style_corr=None,
                refs=None, ref_valid=None, ref_keep=None, xs_logp=None, xs_coh=None, xs_keep=None, x2=None, xs2_logp=None, xs2_coh=None,
                xs_S=None, xs2_S=None):
        B, C, N, L = x.shape
        vc = valid_channels if valid_channels is not None else torch.ones(B, C, dtype=torch.bool, device=x.device)
        if self.style_encoder in ('xspec_film', 'xspec_dec', 'xspec_align'):   # xspec_dec (D3, card 2026-12-16-split-content-style-rethink): the same path without FiLMs in the FM
            return self._forward_film(x, coords, time_idx, bool_masked_pos, vc, valid_channels, xs_logp, xs_coh, xs_keep, x2, xs2_logp, xs2_coh,
                                      xs_S, xs2_S)
        if self.style_encoder == 'xspec':                                   # v15: style first, its predicted statistics normalise the FM's blocks
            return self._forward_xspec(x, coords, time_idx, bool_masked_pos, vc, valid_channels, xs_logp, xs_coh, xs_keep)
        z, lb = self.stage_features(x, coords, time_idx=time_idx, bool_masked_pos=bool_masked_pos, valid_channels=valid_channels)
        if self.style_encoder == 'refs':                                    # S-raw: style from reference windows of the recording
            has_style = refs is not None
            if not has_style:                                               # no references (train_pretrain's first forward): one empty one
                refs, ref_valid = x.new_zeros(B, 1, C, N, L), torch.zeros(B, 1, dtype=torch.bool, device=x.device)
            if ref_keep is None:
                ref_keep = torch.ones(B, C, dtype=torch.bool, device=x.device)
            s_ch, s_glob = self.style_enc(refs.float(), ref_valid, ref_keep, coords, vc)
            style, style_corr = s_glob[:, None], None                       # the swap test's "different recording" check reads s_glob
        else:
            has_style = style is not None
            if not has_style:
                style, style_corr = x.new_zeros(B, C, self.style_enc.inp[0].in_features), x.new_zeros(B, C, C)   # inp[0]: the Linear in both encoders
            s_ch, s_glob = self.style_enc(style.float(), style_corr.float(), coords, vc)
        out, recon, ranked = self._decode(z, s_ch, s_glob, coords, vc, valid_channels, style_corr)
        res = SimpleNamespace(recon=recon, h=out.h, amp=out.amp, ranked=ranked, ffn_lb_loss=lb,
                              ffn_router_entropy=self.encoder.last_ffn_router_entropy, ffn_router_load_std=self.encoder.last_ffn_router_load_std,
                              ffn_gate_entropy=self.encoder.last_ffn_gate_entropy, valid_channels=valid_channels, s_glob=s_glob)
        if not self.training and has_style and B > 1:                       # swap test: each window decoded with the next window's style
            perm = torch.roll(torch.arange(B, device=x.device), 1)
            res.swap_ok = (style - style[perm]).abs().amax((1, 2)) > 1e-6   # a different recording (its style differs)
            with torch.no_grad():
                res.recon_swap = self._decode(z, s_ch[perm], s_glob[perm], coords, vc, valid_channels, None if style_corr is None else style_corr[perm])[1]
        return res


def _predicted_norm(se, s, x, vis, valid, i, log, alpha=1.0):
    """v15 (card 2026-12-15-split-v15-predicted-norm): after FM block i, x [B, C, N, D] normalised by the statistics the style network predicts
    from s, detached (reconstruction cannot bend them): per (channel, feature) (x - mu) / sigma, then across channels W = R^-1/2, R = Sigma shrunk
    5% towards its mean eigenvalue (as EA). Returns (x, matching loss): the predictions against the window's own statistics over its visible
    real tokens vis [B, C, N] (stop-gradient): first and second moment before the moment step, the channel covariance (pooled over patches and
    features) after it. Every window of a recording shares s, so the MSE optimum is the recording's average. log: running sums for the history."""
    B, C, N, D = x.shape
    mu, lv, Sig = (t.float() for t in se.stats(i, s))
    xf = x.float(); v = vis.float()[..., None]                                   # [B, C, N, 1]
    cnt = v.sum(2)                                                               # [B, C, 1]
    ok = (cnt[..., 0] > 0) & valid                                               # channels with visible tokens
    with torch.no_grad():
        t_mu = (xf * v).sum(2) / cnt.clamp_min(1)
        # log second moment around the *predicted* recording mean (advisor, 2026-12-15): one positive quantity, so nothing cancels, and it holds
        # the window's offset from mu_hat. The window's variance around its own mean (fourth launch) gave features constant inside a window but
        # different between windows a tiny sigma_hat, and their offsets were amplified (normalised second moment 2-20 instead of 1).
        t_lv = ((((xf - mu.detach()[:, :, None]) ** 2) * v).sum(2) / cnt.clamp_min(1)).clamp_min(1e-6).log()
    okf = ok.float()[..., None]; n_ok = okf.sum().clamp_min(1) * D
    l_mu = (((mu - t_mu) ** 2) * okf).sum() / n_ok
    l_m2 = (((lv - t_lv) ** 2) * okf).sum() / n_ok
    sig = (lv.detach().exp() + 1e-5).sqrt()   # IN's epsilon
    vf = valid.float()[..., None, None]
    x1 = ((xf - mu.detach()[:, :, None]) / sig[:, :, None]) * vf + xf * (1 - vf)
    with torch.no_grad():   # coupling target: the channel correlation of what the whitening acts on (x1, the moment step's output), visible tokens
        xv = x1 * v
        num = torch.einsum('bind,bjnd->bij', xv, xv); den = D * torch.einsum('bin,bjn->bij', v[..., 0], v[..., 0])
        T = num / den.clamp_min(1); pm = ((den > 0) & ok[:, :, None] & ok[:, None, :]).float()
        dT = torch.diagonal(T, dim1=1, dim2=2).clamp_min(1e-6).rsqrt(); T = T * dT[:, :, None] * dT[:, None, :]
    l_cov = (((Sig - T) ** 2) * pm).sum() / pm.sum().clamp_min(1)
    with torch.no_grad(), torch.autocast(device_type='cuda', enabled=False):
        eye = torch.eye(C, device=x.device)
        pv = (valid[:, :, None] & valid[:, None, :]).float()
        R = Sig.detach().float() * pv + eye * (1 - pv)                           # padded channels: identity, uncoupled
        tr = (torch.diagonal(R, dim1=1, dim2=2) * valid).sum(1) / valid.sum(1).clamp_min(1)
        R = 0.95 * R + 0.05 * tr[:, None, None] * eye
        ev, V = torch.linalg.eigh(R)
        floor = 1e-4 * tr[:, None]
        Wm = V @ torch.diag_embed(ev.clamp_min(floor).rsqrt()) @ V.transpose(1, 2)
        Wm = Wm * pv + eye * (1 - pv)
    x2 = torch.einsum('bij,bjnd->bind', Wm, x1)
    if log is not None:
        with torch.no_grad():
            vt = valid.float()[:, :, None, None].expand(B, C, N, 1)
            nx = (xf.pow(2).sum(-1, keepdim=True) * vt).sum().sqrt()
            log['norm_pre'] += float((xf.norm(dim=-1, keepdim=True) * vt).sum() / vt.sum().clamp_min(1))
            log['norm_post'] += float((x2.norm(dim=-1, keepdim=True) * vt).sum() / vt.sum().clamp_min(1))
            log['removed'] += float((((x2 - xf) ** 2).sum(-1, keepdim=True) * vt).sum().sqrt() / nx.clamp_min(1e-12))
            okm = ok[..., None].expand_as(t_mu)
            def base(t, m):   # baseline: each feature's (entry's) mean over the batch, so a per-feature bias alone explains nothing (advisor)
                mf = m.float(); mean = (t * mf).sum(0, keepdim=True) / mf.sum(0, keepdim=True).clamp_min(1)
                if t.dim() == 3 and t.shape[1] == t.shape[2]:
                    return float((((t - mean) ** 2) * mf).sum() / mf.sum().clamp_min(1))
                mean = (mean * mf.sum(0, keepdim=True)).sum(1, keepdim=True) / mf.sum((0, 1), keepdim=True).clamp_min(1)   # per feature d
                return float((((t - mean) ** 2) * mf).sum() / mf.sum().clamp_min(1))
            log['match_mu_num'] += float(l_mu.detach()); log['match_mu_den'] += base(t_mu, okm)
            log['match_m2_num'] += float(l_m2.detach()); log['match_m2_den'] += base(t_lv, okm)
            log['match_cov_num'] += float(l_cov.detach()); log['match_cov_den'] += base(T, pm > 0)
            vv = v * okf[:, :, None]
            log['norm_m2'] += float(((x1 ** 2) * vv).sum() / (vv.sum() * D).clamp_min(1))   # the moment step's output second moment: ~1 when it works
            log['sigma_floor'] += float((lv[okm] < 2 * math.log(0.05)).float().mean()) if okm.any() else 0.0
            log['eig_floor'] += float((ev < floor).float().mean())
            log['blocks'] += 1
    out = x2 if alpha >= 1 else xf + alpha * (x2 - xf)   # alpha < 1: the warm-up ramp (SplitPretrain.set_progress)
    return (out.to(x.dtype) if alpha > 0 else x), l_mu + l_m2 + l_cov


def build_model(bp, num_channels):
    """bp: config['model_params']['Split']['pretrain'] = Choir's pretrain keys + a `style` block (d, d_s, heads, depth)."""
    _check_removed(bp)
    moe, sb, st = bp.get('moe_ffn', {}), bp.get('tune_bank', {}), bp.get('style', {})
    return SplitPretrain(
        d_style=st.get('d', 64), d_s=st.get('d_s', 32), style_heads=st.get('heads', 4), style_depth=st.get('depth', 2), decoder=st.get('decoder', 'linear'), n_style=st.get('n_style', N_STYLE), style_encoder=st.get('encoder', 'network'), bottleneck_sources=st.get('bottleneck_sources', 0), norm_warmup=st.get('norm_warmup_epochs', 0), norm_ramp=st.get('norm_ramp_epochs', 0),   # 46 for v8 (preprocess_params.style_cmn)
        embed_dim=bp.get('embed_dim', 100), enc_depth=bp.get('enc_depth', 12), mlp_ratio=moe.get('mlp_ratio', 4.0), patch_len=bp.get('patch_len', 20),
        spatial_heads=bp.get('spatial_heads', 8), dropout=bp.get('dropout', 0.0), num_channels=num_channels,
        spatial_embedding=bp.get('spatial_embedding', True), n_tunes=sb.get('n_tunes', 16), tune_hidden_width=sb.get('hidden_width', 16),
        n_routed_ffn_experts=moe.get('n_routed_experts', 4), n_shared_ffn_experts=moe.get('n_shared_experts', 1), ffn_top_k=moe.get('top_k', 2),
        patch_stride=bp.get('patch_stride'), fope_train_len=bp.get('fope_train_len'), temporal_position=bp.get('temporal_position', 'fope'))


class SplitTrainer(MaskedTrainer):
    """Choir's loss; in validation also the swap test's masked MSE (own style vs another recording's), summed over the epoch and reported as
    swap_ratio by epoch_metrics."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._swap = [0.0, 0.0]

    @staticmethod
    def _rank_hinge(out, hparams, terms):
        """Option 1b (card 2026-12-16-split-content-style-rethink): relu(1 - erank / ref), the effective rank of view 1's z on the unmasked
        pass held at or above ref. loss.rank_ref a number (fixed), or 'identity': the same batch's rank with no alignment (a fixed 30 penalised
        every state on few-channel batches, whose rank is low by construction)."""
        er = getattr(out, 'z_erank', None)
        if er is None or not hparams.get('rank_ref'):
            return 0.0
        ref = getattr(out, 'z_erank_ref', None) if hparams['rank_ref'] == 'identity' else float(hparams['rank_ref'])
        if ref is None:
            return 0.0
        h = F.relu(1 - er / ref); terms['rank_hinge'] = float(h); return h

    def compute_loss(self, model, x, out, mp, **hparams):
        assert not hparams.get('band_weight'), 'the linear decoder: set loss.band_weight false (plain MSE)'
        if hparams.get('spec_target') and getattr(model, 'align', None) is not None and model.align.spec_target is None:
            # shortcut: set on the first loss, so the first training batch has no spectral term; move to build time if it ever matters
            model.align.spec_target = torch.as_tensor(np.load(hparams['spec_target'])['shape'], dtype=torch.float32)
        hparams = dict(hparams, nested_sizes=[1], nested_weights=[1.0])         # plain MSE: one 'tune' (the whole patch)
        pair = getattr(out, 'recon2', None) is not None
        if pair:   # option 1 (card 2026-12-16-split-style-perturbation): the perturbed view's loss first, so the logged terms are the first view's
            o2 = SimpleNamespace(**{**vars(out), 'recon': out.recon2, 'ranked': out.recon2.unsqueeze(3), 'ffn_lb_loss': out.ffn_lb_loss2})
            l2 = super().compute_loss(model, x if getattr(out, 'pair_same', False) else out.x2, o2, mp, **hparams)   # D2: both views to x
        res = super().compute_loss(model, x, out, mp, **hparams)
        if getattr(out, 'film_log', None) is not None:
            terms = dict(out.film_log)
            if pair:
                res = ((res[0] + l2[0]) / 2 + float(hparams.get('inv_weight', 0.0)) * out.inv
                       + float(hparams.get('var_weight', 0.0)) * getattr(out, 'var_hinge', 0.0)
                       + float(hparams.get('cov_weight', 0.0)) * getattr(out, 'cov_hinge', 0.0)
                       + float(hparams.get('rank_weight', 0.0)) * self._rank_hinge(out, hparams, terms)
                       + float(hparams.get('spec_weight', 0.0)) * (out.spec_err if getattr(out, 'spec_err', None) is not None else 0.0),) + tuple(res[1:])
                terms['pair_masked'] = float(l2[1]); terms['pair_unmasked'] = float(l2[2])
            model._last_loss_terms = {**(getattr(model, '_last_loss_terms', None) or {}), **terms}
        if getattr(out, 'match_loss', None) is not None:                    # v15: the style network's matching loss, and its monitors
            lam = float(hparams.get('match_weight', 1.0))
            res = (res[0] + lam * out.match_loss,) + tuple(res[1:])
            lg = out.v15_log; nb = max(lg['blocks'], 1)
            terms = {k: v / nb for k, v in lg.items() if k != 'blocks'}
            terms['match_loss'] = float(out.match_loss.detach())
            model._last_loss_terms = {**(getattr(model, '_last_loss_terms', None) or {}), **terms}
        if getattr(out, 'recon_swap', None) is not None and mp is not None:
            with torch.no_grad():
                w = (mp[..., None].float() * out.swap_ok[:, None, None, None].float())
                if out.valid_channels is not None:
                    w = w * out.valid_channels[:, :, None, None].float()
                self._swap[0] += float(((out.recon.float() - x.float()) ** 2 * w).sum())
                self._swap[1] += float(((out.recon_swap.float() - x.float()) ** 2 * w).sum())
        return res

    def epoch_metrics(self, model, out):
        m = super().epoch_metrics(model, out)
        if self._swap[0] > 0:
            m['swap_ratio'] = self._swap[1] / self._swap[0]
        self._swap = [0.0, 0.0]
        return m


def _selfcheck():
    torch.manual_seed(0)
    bp = {'embed_dim': 32, 'enc_depth': 2, 'patch_len': 20, 'patch_stride': 10, 'spatial_heads': 4, 'tune_bank': {'n_tunes': 6, 'hidden_width': 4},
          'style': {'d': 16, 'd_s': 8, 'heads': 2, 'depth': 2}}
    B, C, N = 3, 6, 5
    x = torch.randn(B, C, N, 20); coords = torch.randn(B, C, 3) * 0.05; valid = torch.ones(B, C, dtype=torch.bool); valid[1, 5] = False; x[1, 5] = 0
    st, sc = torch.randn(B, C, N_STYLE), torch.rand(B, C, C); mp = torch.zeros(B, C, N, dtype=torch.bool); mp[:, 0, 1:3] = True
    try:
        build_model({**bp, 'style': {**bp['style'], 'decoder': 'bank'}}, 6); raise AssertionError('bank decoder should raise')
    except ValueError:
        pass
    torch.manual_seed(0); m = build_model(bp, 6); m.enter_masked_phase(freeze_tunes=False)
    from model.Split.head.extractor import TuneExtractor
    amp, z = TuneExtractor(m, list(range(C))).eval()(x, coords, valid_channels=valid, return_z=True)
    assert z.shape == (B, N, C, 32) and amp.shape[-1] == 6
    # linear decoder: plain MSE equals the masked / visible weighted patch MSE, FiLM starts neutral, swap test runs
    out = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=st, style_corr=sc)
    tr = SplitTrainer(); tot, _, _ = tr.compute_loss(m, x, out, mp, unmasked_weight=0.1, ffn_lb_weight=0.0)
    _, w, _ = m._position_weights(x, mp, valid, 0.1)                       # Choir's sample-level masked / visible weights
    ref = (w * (out.recon - x) ** 2).sum() / w.sum()
    assert torch.allclose(tot, ref, rtol=1e-5), (tot, ref)
    # v14 hidden_overlap_weight 0: a masked patch's samples shared with a visible neighbour drop out, the truly hidden ones and visible patches keep theirs
    _, w0, hid = m._position_weights(x, mp, valid, 1.0, 0.0)              # mp: channel 0, patches 1-2 (stride 10, L 20)
    assert (w0[0, 0, 1, :10] == 0).all() and (w0[0, 0, 1, 10:] == 1).all() and (w0[0, 0, 2, :10] == 1).all() and (w0[0, 0, 2, 10:] == 0).all()
    assert (w0[0, 0, 0] == 1).all() and (w0[0, 1] == 1).all()
    assert torch.equal(m._position_weights(x, mp, valid, 1.0, None)[1], m._position_weights(x, mp, valid, 1.0)[1])
    tot.backward(); assert m.film.weight.grad is not None and m.head.weight.grad is not None
    assert not any(p.requires_grad for p in m.tunes.parameters())
    with torch.no_grad():
        o2 = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=torch.randn(B, C, N_STYLE), style_corr=sc)
    assert torch.allclose(out.recon, o2.recon, atol=1e-5)
    m.eval(); ev = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=st, style_corr=sc); assert ev.recon_swap.shape == x.shape
    # v11 raw style: no style network, the correlation reaches the mixer's attention; gradients reach both, a padded channel gets s 0
    bp['style']['encoder'] = 'raw'; torch.manual_seed(0); m = build_model(bp, 6); m.enter_masked_phase(freeze_tunes=False)
    assert isinstance(m.style_enc, RawStyle) and m.mixer.corr_w is not None
    with torch.no_grad():
        m.mixer.out.weight.normal_(0, 0.1)
    out = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=st, style_corr=sc)
    tot, _, _ = SplitTrainer().compute_loss(m, x, out, mp, unmasked_weight=1.0, ffn_lb_weight=0.0); tot.backward()
    assert m.style_enc.inp[0].weight.grad.abs().sum() > 0 and m.mixer.corr_w.grad is not None
    assert m.style_enc(st, sc, coords, valid)[0][1, 5].abs().max() == 0
    with torch.no_grad():
        m.mixer.corr_w.fill_(1.0); o1 = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=st, style_corr=sc)
        o2 = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=st, style_corr=sc * 0)
    assert not torch.allclose(o1.recon, o2.recon, atol=1e-6)               # the correlation changes the output once its weight is not 0
    # option 1 xspec_film: zero FiLM = the plain FM; non-zero FiLM changes z only through film_features, padded channels untouched;
    # the pair's loss reaches the FiLMs and the style network; the invariance variance is frozen after INV_STAT_BATCHES training batches
    bp['style']['encoder'] = 'xspec_film'; torch.manual_seed(0); m = build_model(bp, 6); m.enter_masked_phase(freeze_tunes=False)
    lp, coh = torch.randn(B, C, 96), torch.rand(B, 8, C, C); keep = valid.clone(); m.eval()   # eval: no dropout in the comparisons
    z0, _ = m.stage_features(x, coords, bool_masked_pos=mp, valid_channels=valid)
    z1 = m.film_features(x, coords, None, mp, valid, lp, coh, keep)[0]
    assert torch.allclose(z0, z1, atol=1e-6)
    with torch.no_grad():
        for f in m.block_film:
            f.weight.normal_(0, 0.1); f.bias.normal_(0, 0.1)
    z2 = m.film_features(x, coords, None, mp, valid, lp, coh, keep)[0]
    assert not torch.allclose(z0[0], z2[0], atol=1e-4)
    x2 = x + 0.1 * torch.randn_like(x); x2[1, 5] = 0; m.train()
    out = m(x, coords, bool_masked_pos=mp, valid_channels=valid, xs_logp=lp, xs_coh=coh, xs_keep=keep, x2=x2, xs2_logp=lp + 0.1, xs2_coh=coh)
    assert out.recon2.shape == x.shape and float(m.block_film_n) == 1 and out.inv > 0
    tot, _, _ = SplitTrainer().compute_loss(m, x, out, mp, unmasked_weight=1.0, ffn_lb_weight=0.0, inv_weight=1.0); tot.backward()
    assert m.block_film[0].weight.grad.abs().sum() > 0 and m.style_enc.inp[0].weight.grad.abs().sum() > 0
    assert not hasattr(m.style_enc, 'A')
    m.block_film_n.fill_(m.INV_STAT_BATCHES); v = m.block_film_var.clone()
    m(x, coords, bool_masked_pos=mp, valid_channels=valid, xs_logp=lp, xs_coh=coh, xs_keep=keep, x2=x2, xs2_logp=lp, xs2_coh=coh)
    assert torch.equal(v, m.block_film_var)
    # D3 xspec_dec: no FiLM in the FM (z = stage_features), s reaches the decoder, the style network gets gradients
    bp['style']['encoder'] = 'xspec_dec'; torch.manual_seed(0); m = build_model(bp, 6); m.enter_masked_phase(freeze_tunes=False)
    assert not hasattr(m, 'block_film'); m.eval()
    assert torch.allclose(m.stage_features(x, coords, bool_masked_pos=mp, valid_channels=valid)[0], m.film_features(x, coords, None, mp, valid, lp, coh, keep)[0])
    m.train(); out = m(x, coords, bool_masked_pos=mp, valid_channels=valid, xs_logp=lp, xs_coh=coh, xs_keep=keep)
    with torch.no_grad():
        m.mixer.out.weight.normal_(0, 0.1)
    out = m(x, coords, bool_masked_pos=mp, valid_channels=valid, xs_logp=lp, xs_coh=coh, xs_keep=keep)
    tot, _, _ = SplitTrainer().compute_loss(m, x, out, mp, unmasked_weight=1.0, ffn_lb_weight=0.0); tot.backward()
    assert m.style_enc.inp[0].weight.grad.abs().sum() > 0
    # D2 pair_same: view 2 decoded with the original s (one style call), both targets x; inv scale-free in value; the hinge stops shrinking
    m.zero_grad(); x2 = x * 1.3 + 0.05 * torch.randn_like(x); x2[1, 5] = 0
    out = m(x, coords, bool_masked_pos=mp, valid_channels=valid, xs_logp=lp, xs_coh=coh, xs_keep=keep, x2=x2)
    m.MIN_STAT_TOKENS = 10; m.INV_STAT_BATCHES = 1                                    # the toy batch is small
    out = m(x, coords, bool_masked_pos=mp, valid_channels=valid, xs_logp=lp, xs_coh=coh, xs_keep=keep, x2=x2)
    assert out.pair_same and out.recon2.shape == x.shape and float(m.inv_std_n) == 1 and float(out.var_hinge.detach()) < 1e-6
    tot, _, _ = SplitTrainer().compute_loss(m, x, out, mp, unmasked_weight=1.0, ffn_lb_weight=0.0, inv_weight=0.25, var_weight=1.0); tot.backward()
    assert torch.isfinite(tot) and m.style_enc.inp[0].weight.grad.abs().sum() > 0
    m.inv_std_ref.mul_(4.0); m.inv_std_n.fill_(m.INV_STAT_BATCHES)                   # a shrunken z (std below the reference) pays the hinge
    out = m(x, coords, bool_masked_pos=mp, valid_channels=valid, xs_logp=lp, xs_coh=coh, xs_keep=keep, x2=x2)
    assert float(out.var_hinge) > 0.5
    m.inv_std_corr_ref.fill_(0.0)                                                        # features more correlated than the reference pay the cov hinge
    out = m(x, coords, bool_masked_pos=mp, valid_channels=valid, xs_logp=lp, xs_coh=coh, xs_keep=keep, x2=x2)
    assert float(out.cov_hinge) > 0 and out.cov_hinge.requires_grad
    with torch.no_grad():                                                              # inv's value does not change when z is rescaled
        a = torch.randn(50, 8); b = a + 0.1 * torch.randn(50, 8)
        f = lambda a, b: (((a - b) ** 2) / torch.cat([a, b]).var(0)).mean()
        assert torch.allclose(f(a, b), f(3 * a, 3 * b))
    # card 2026-12-21-split-source-bottleneck: K = 0 is the plain xspec_dec model; adding K keeps every existing initial weight; the readers'
    # z minus the coordinate queries has rank <= K per patch; padded channels do not reach the sources; the new modules get gradients
    bp = {**bp, 'style': {**bp['style'], 'encoder': 'xspec_dec'}}
    torch.manual_seed(0); m0 = build_model(bp, 6)
    torch.manual_seed(0); m1 = build_model({**bp, 'style': {**bp['style'], 'bottleneck_sources': 0}}, 6)
    assert list(m0.state_dict()) == list(m1.state_dict()) and all(torch.equal(a, b) for a, b in zip(m0.state_dict().values(), m1.state_dict().values()))
    K = 3; torch.manual_seed(0); mk = build_model({**bp, 'style': {**bp['style'], 'bottleneck_sources': K}}, 6)
    assert all(torch.equal(a, mk.state_dict()[k]) for k, a in m0.state_dict().items())
    mk.enter_masked_phase(freeze_tunes=False); mk.eval()
    with torch.no_grad():
        zk = mk.stage_features(x, coords, bool_masked_pos=mp, valid_channels=valid)[0]
        r = zk - mk.src_expand.queries(coords)[:, :, None]
        assert zk.shape == (B, C, N, bp['embed_dim'])
        assert max(int(torch.linalg.matrix_rank(r[b, :, n].double(), rtol=1e-6)) for b in range(B) for n in range(N)) <= K
        zz = torch.randn(B, C, N, bp['embed_dim']); u1 = mk.src_pool(zz, coords, valid); zz[1, 5] += 5.0
        assert torch.allclose(u1, mk.src_pool(zz, coords, valid), atol=1e-5)
    mk.train(); out = mk(x, coords, bool_masked_pos=mp, valid_channels=valid, xs_logp=lp, xs_coh=coh, xs_keep=keep)
    tot, _, _ = SplitTrainer().compute_loss(mk, x, out, mp, unmasked_weight=1.0, ffn_lb_weight=0.0); tot.backward()
    assert torch.isfinite(tot) and mk.src_pool.q.grad.abs().sum() > 0 and mk.src_expand.coord[0].weight.grad.abs().sum() > 0
    assert mk.encoder.blocks[0].parameters().__next__().grad is not None



PLUGIN = BasePlugin(build=build_model, trainer_cls=SplitTrainer)

def _selfcheck_align():
    """AlignNet: identity at init (the window z-scored again); with g = -x / 2 the aligned window is white on the live channels; masked data
    never reaches a visible token; padding and dead channels stay 0."""
    torch.manual_seed(0); B, C, N, L, s = 2, 6, 9, 100, 50; T = (N - 1) * s + L
    mix = torch.randn(C, C); w = mix @ torch.randn(B, C, T)
    w[:, 5] = 0                                                          # a dead channel
    x = w.unfold(-1, L, s).contiguous(); valid = torch.ones(B, C, dtype=torch.bool)
    X = torch.fft.rfft(w.double() * torch.hann_window(T, dtype=torch.float64), dim=-1)
    k = torch.round(torch.fft.rfftfreq(T, 1 / 200)).long(); S = torch.zeros(B, 96, C, C, dtype=torch.float64)
    for f in range(96):
        Xf = X[..., k == f]; S[:, f] = torch.einsum('bcf,bdf->bcd', Xf, Xf.conj()).real
    a = AlignNet(L, s).eval()
    y, _ = a(x, S.float(), valid)
    with torch.no_grad():
        a.spec.bias.fill_(0.7); yi, _ = a(x, None, valid, identity=True); a.spec.bias.zero_()   # identity ignores the weights
    assert torch.allclose(y, yi, atol=1e-4)   # at init W = V V^T = I up to float error
    w0 = w[:, :5]; z0 = (w0 - w0.mean((1, 2), keepdim=True)) / w0.std((1, 2), unbiased=False, keepdim=True)
    assert torch.allclose(y[:, :5], z0.unfold(-1, L, s), atol=1e-4) and y[:, 5].abs().max() == 0
    class Half(nn.Module):                                               # Euclidean alignment's g
        def forward(self, t):
            return -t / 2
    a.g = Half()
    y, logs = a(x, S.float(), valid)
    yw = torch.cat([y[:, :5, 0], y[:, :5, 1:, s:].reshape(B, 5, -1)], -1)   # the window again from its patches
    off = lambda M: (M - torch.diag_embed(torch.diagonal(M, dim1=1, dim2=2))).abs().mean() / torch.diagonal(M, dim1=1, dim2=2).mean()
    cov = lambda v: torch.einsum('bct,bdt->bcd', v, v)
    assert off(cov(yw)) < 0.2 * off(cov(w[:, :5])) and abs(logs['align_g_slope'] + 0.5) < 1e-3
    mp = torch.zeros(B, C, N, dtype=torch.bool); mp[:, 2, 3:6] = True    # channel 2 hidden at patches 3-5: samples 200-300 covered by masked patches only
    w2 = w.clone(); w2[:, 2, 4 * s:6 * s] += 100.0
    y1, _ = a(x, S.float(), valid, mp); y2, _ = a(w2.unfold(-1, L, s).contiguous(), S.float(), valid, mp)
    assert torch.allclose(y1, y2, atol=1e-5)
    tgt = torch.linspace(1, -1, 95); a.spec_target = tgt - tgt.mean()   # option 1d: hand-set CMN to the target zeroes the error
    e0 = a.transform(S.float(), valid & (x.abs().amax(dim=(2, 3)) > 0))[2]['spec_err']
    with torch.no_grad():
        a.spec.weight.zero_(); a.spec.weight[1:] = -0.5 * a.lifter; a.spec.weight[0] = a.spec.weight[1]
        a.spec.bias.zero_(); a.spec.bias[1:] = 0.5 * a.lifter @ a.spec_target; a.spec.bias[0] = a.spec.bias[1]; a.beta.fill_(-0.5)
    e1 = a.transform(S.float(), valid & (x.abs().amax(dim=(2, 3)) > 0))[2]['spec_err']
    assert (e1 < 1e-3 * e0).all(), (e0, e1)
    a.spec_target = None


if __name__ == '__main__':
    _selfcheck(); _selfcheck_align(); print('Split selfcheck ok')
