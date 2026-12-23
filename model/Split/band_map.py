"""v17 (card 2026-12-22-split-v17-style-swap-training): a learned per-band linear map of a window, computed from a recording's complex
cross-spectrum. Used twice with separate weights: the removal step in front of the encoder (the input's statistics) and the decoder D(s)
behind the linear head (the original recording's). The map never reads the signal it is applied to, so the output is linear in it."""
import torch
import torch.nn as nn

from IO.style_swap import BAND_BINS, N_BINS


class BandMap(nn.Module):
    """S [B, 96, C, C] complex, live [B, C]. Per band b: R_b = the sum of S over its bins on the live channels (mean power 1, shrunk by `shrink`) = V lam V^H,
    W_b = V exp(g(log lam - mean, b)) V^H with g a small MLP; then per electrode a gain on 0-95 Hz, a linear map of its log-power shape plus beta x
    its level. Every part starts at the identity and no whitening or colouring formula is built in (as AlignNet, which this extends to bands and lags)."""
    G_MAX, H_MAX, DEAD = 4.0, 3.0, 1e-6

    def __init__(self, fs=200, d=32, power_after=True, shrink=0.05):
        super().__init__(); self.shrink = float(shrink)                        # card 2026-12-23-split-v20-shrinkage: directions weaker than this are barely whitened
        nb = len(BAND_BINS); self.fs, self.power_after = fs, power_after       # power_after: the gain reads the power after W_b (removal), else S's own (decoder)
        self.g = nn.Sequential(nn.Linear(1 + nb, d), nn.GELU(), nn.Linear(d, 1))
        self.spec = nn.Linear(N_BINS - 1, N_BINS); self.beta = nn.Parameter(torch.zeros(()))
        for m in (self.g[-1], self.spec):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        band = torch.zeros(N_BINS, dtype=torch.long)
        for i, b in enumerate(BAND_BINS):
            band[b] = i
        band[N_BINS - 1] = nb - 1
        self.register_buffer('band', band, persistent=False)                   # bin 0 goes with the first band, bin 95 with the last

    def maps(self, S, live):
        """-> (W [B, bands, C, C] complex64, log gain [B, C, 96], logs)."""
        B, _, C, _ = S.shape; nb = len(BAND_BINS); lf = live.float(); k = lf.sum(1).clamp_min(1)
        with torch.no_grad():
            S = S * (lf[:, None, :, None] * lf[:, None, None, :])
            R = torch.stack([S[:, b].sum(1) for b in BAND_BINS], 1).to(torch.complex128)          # [B, nb, C, C]
            if not torch.isfinite(R.real).all():
                raise ValueError('BandMap: non-finite cross-spectrum')
            R = R / (torch.diagonal(R, dim1=2, dim2=3).real.sum(-1) / k[:, None]).clamp_min(1e-30)[..., None, None]
            eye = torch.eye(C, device=S.device, dtype=torch.float64)
            R = (1 - self.shrink) * R + self.shrink * eye * live[:, None, :, None] + self.DEAD * eye * ~live[:, None, :, None]   # dead slots decoupled
            R = (R + R.mH) / 2; lam, V = torch.linalg.eigh(R)
            ll = lam.clamp_min(1e-12).log().float(); V = V.to(torch.complex64); el = lam > 10 * self.DEAD
            ln = ll - (ll * el).sum(-1, keepdim=True) / el.sum(-1, keepdim=True).clamp_min(1)       # centred on the live eigenvalues
        hot = torch.eye(nb, device=S.device)[None, :, None].expand(B, nb, C, nb)
        g = self.g(torch.cat([ln[..., None], hot], -1))[..., 0].clamp(-self.G_MAX, self.G_MAX)
        W = (V * g.exp()[:, :, None, :]) @ V.mH
        if self.power_after:
            Wf = W[:, self.band]; P = ((Wf @ S.to(torch.complex64)) * Wf.conj()).sum(-1).real
        else:
            P = torch.diagonal(S, dim1=2, dim2=3).real
        lp = P.transpose(1, 2).clamp_min(1e-12).log()                                                # [B, C, 96]
        lvl = lp[..., 1:].mean(-1); shape = lp[..., 1:] - lvl[..., None]
        lvl = lvl - (lvl * lf).sum(1, keepdim=True) / k[:, None]
        lh = (self.spec(shape) + self.beta * lvl[..., None]).clamp(-self.H_MAX, self.H_MAX) * lf[..., None]
        with torch.no_grad():
            A = ln * el; logs = {'g_slope': float((g * A).sum() / (A * A).sum().clamp_min(1e-12)), 'h_std': float(lh[live].std()) if live.any() else 0.0}
        return W, lh, logs

    def apply(self, w, W, lh):
        """w [B, C, T] real -> the mapped window [B, C, T] (zero-padded to 2T, so the filter does not wrap)."""
        T = w.shape[-1]; Y = torch.fft.rfft(w, n=2 * T); f = torch.fft.rfftfreq(2 * T, 1 / self.fs, device=w.device).clamp(max=N_BINS - 1)
        bi = self.band[f.round().long()]; i0 = f.floor().long().clamp(max=N_BINS - 2); t = f - i0
        Y = torch.cat([W[:, b] @ Y[..., bi == b] for b in range(W.shape[1])], -1)                      # bands are in frequency order
        return torch.fft.irfft(Y * (lh[..., i0] * (1 - t) + lh[..., i0 + 1] * t).exp(), n=2 * T)[..., :T]


def visible_window(x, mp, stride):
    """patches x [B, C, N, L], mp [B, C, N] or None -> (window [B, C, T], visible samples [B, C, T]: covered by a patch that is not masked)."""
    B, C, N, L = x.shape; w = x.new_zeros(B, C, (N - 1) * stride + L); vis = torch.zeros_like(w, dtype=torch.bool)
    for n in range(N):
        w[..., n * stride:n * stride + L] = x[:, :, n]
        vis[..., n * stride:n * stride + L] |= torch.ones(B, C, 1, dtype=torch.bool, device=x.device) if mp is None else ~mp[:, :, n, None]
    return w, vis


class RemovalStep(BandMap):
    """The input patches through a BandMap of the input's own statistics: hidden samples zeroed before and after, z-scored over the visible real
    samples, patches again. A channel with no visible sample is not live, so it enters no map."""
    def forward(self, x, S, valid, mp, stride):
        with torch.autocast(device_type='cuda', enabled=False):
            w, vis = visible_window(x.float(), mp, stride); vis = vis & (w.abs().amax(1, keepdim=True) > 0)
            live = valid & (w * vis).abs().amax(-1).gt(0); vis = vis & live[..., None]
            W, lh, logs = self.maps(S, live); y = self.apply(w * vis, W, lh) * vis
            n = vis.sum((1, 2)).clamp_min(1)[:, None, None]; mu = y.sum((1, 2), keepdim=True) / n
            y = (y - mu) / ((((y - mu) * vis) ** 2).sum((1, 2), keepdim=True).div(n).sqrt() + 1e-8) * vis
            return y.unfold(-1, x.shape[-1], stride), logs


def _selfcheck():
    torch.manual_seed(0); B, C, T = 2, 5, 400; A = torch.randn(B, 96, C, C + 2, dtype=torch.complex64); S = A @ A.mH; live = torch.ones(B, C, dtype=torch.bool); live[1, 4] = False
    m = BandMap(); w = torch.randn(B, C, T) * live[..., None]; W, lh, _ = m.maps(S, live)
    assert torch.allclose(m.apply(w, W, lh), w, atol=1e-4)                                             # starts at the identity
    for p in m.parameters(): nn.init.normal_(p, std=0.1)
    W, lh, _ = m.maps(S, live); a, b = torch.randn(B, C, T), torch.randn(B, C, T); f = lambda v: m.apply(v, W, lh)
    assert torch.allclose(f(2 * a - 3 * b), 2 * f(a) - 3 * f(b), atol=1e-3)                            # linear in the signal
    m.g.forward = lambda q: -0.5 * q[..., :1]; W, _, _ = m.maps(S, live)                                      # the slope -1/2 whitens every band
    R = S[0, BAND_BINS[2]].sum(0); R = R / torch.diagonal(R).real.mean(); R = 0.95 * R + 0.05 * torch.eye(C); O = W[0, 2] @ R @ W[0, 2].mH; d = torch.diagonal(O).real.mean()
    assert (O / d - torch.eye(C)).abs().max() < 1e-3
    r = RemovalStep(); x = w.unfold(-1, 100, 50); mp = torch.zeros(B, C, x.shape[2], dtype=torch.bool); mp[0, 2] = True; mp[1, 1, 3:5] = True
    for p in r.parameters(): nn.init.normal_(p, std=0.1)
    x2 = x.clone(); wv, vis = visible_window(x, mp, 50); w2 = torch.where(vis, wv, torch.randn_like(wv)); x2 = w2.unfold(-1, 100, 50)
    assert torch.allclose(r(x, S, live, mp, 50)[0], r(x2, S, live, mp, 50)[0], atol=1e-5)              # hidden samples do not matter


if __name__ == '__main__':
    _selfcheck(); print('band map OK')
