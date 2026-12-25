"""v17 (card 2026-12-22-split-v17-style-swap-training): a learned per-band linear map of a window, computed from a recording's complex
cross-spectrum. Used twice with separate weights: the removal step in front of the encoder (the input's statistics) and the decoder D(s)
behind the linear head (the original recording's). The map never reads the signal it is applied to, so the output is linear in it."""
import functools
import math

import numpy as np
import torch
import torch.nn as nn

from IO.style_swap import BAND_BINS, N_BINS, ROT_BANDS


class BandMap(nn.Module):
    """S [B, 96, C, C] complex, live [B, C]. Per band b: R_b = the sum of S over its bins on the live channels (mean power 1, shrunk by `shrink`) = V lam V^H,
    W_b = V exp(g(log lam - mean, b)) V^H with g a small MLP; then per electrode a gain on 0-95 Hz, a linear map of its log-power shape plus beta x
    its level. Every part starts at the identity and no whitening or colouring formula is built in (as AlignNet, which this extends to bands and lags)."""
    G_MAX, H_MAX, DEAD = 4.0, 3.0, 1e-6; fixed = False                          # fixed (RemovalStep, v21c): full band whitening by formula, no learned gain
    blend = None                                                               # a number (RemovalStep, v21e): one W per 1 Hz bin, its covariance blended this much with its band's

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
        """-> (W [B, bands, C, C] complex64 ([B, 96, C, C] with blend), log gain [B, C, 96], logs)."""
        B, _, C, _ = S.shape; nb = len(BAND_BINS); to_bin, code = self.band, torch.arange(nb, device=S.device); lf = live.float(); k = lf.sum(1).clamp_min(1)
        with torch.no_grad():
            S = S * (lf[:, None, :, None] * lf[:, None, None, :])
            R = torch.stack([S[:, b].sum(1) for b in BAND_BINS], 1).to(torch.complex128)          # [B, nb, C, C]
            if not torch.isfinite(R.real).all():
                raise ValueError('BandMap: non-finite cross-spectrum')
            R = R / (torch.diagonal(R, dim1=2, dim2=3).real.sum(-1) / k[:, None]).clamp_min(1e-30)[..., None, None]
            eye = torch.eye(C, device=S.device, dtype=torch.float64)
            if self.blend is not None:                                         # bins 0 and 95 as their neighbours; the same g reads every bin, told its band
                code = self.band; to_bin = torch.arange(N_BINS, device=S.device); F = S[:, to_bin.clamp(1, N_BINS - 2)].to(torch.complex128)
                F = F / (torch.diagonal(F, dim1=2, dim2=3).real.sum(-1) / k[:, None]).clamp_min(1e-30)[..., None, None]; R = (1 - self.blend) * F + self.blend * R[:, self.band]
            R = (1 - self.shrink) * R + self.shrink * eye * live[:, None, :, None] + self.DEAD * eye * ~live[:, None, :, None]   # dead slots decoupled
            R = (R + R.mH) / 2; lam, V = torch.linalg.eigh(R) if self.blend is None else map(torch.cat, zip(*map(torch.linalg.eigh, R.flatten(0, 1).split(256)))); lam, V = lam.reshape(R.shape[:-1]), V.reshape(R.shape)
            ll = lam.clamp_min(1e-12).log().float(); V = V.to(torch.complex64); el = lam > 10 * self.DEAD
            ln = ll - (ll * el).sum(-1, keepdim=True) / el.sum(-1, keepdim=True).clamp_min(1)       # centred on the live eigenvalues
        hot = torch.eye(nb, device=S.device)[code][None, :, None].expand(B, len(code), C, nb)
        g = (-0.5 * ln if self.fixed else self.g(torch.cat([ln[..., None], hot], -1))[..., 0]).clamp(-self.G_MAX, self.G_MAX)
        W = (V * g.exp()[:, :, None, :]) @ V.mH
        if self.power_after:
            Wf = W[:, to_bin]; P = ((Wf @ S.to(torch.complex64)) * Wf.conj()).sum(-1).real
        else:
            P = torch.diagonal(S, dim1=2, dim2=3).real
        lp = P.transpose(1, 2).clamp_min(1e-12).log()                                                # [B, C, 96]
        lvl = lp[..., 1:].mean(-1); shape = lp[..., 1:] - lvl[..., None]
        lvl = lvl - (lvl * lf).sum(1, keepdim=True) / k[:, None]
        lh = torch.zeros_like(lp) if self.fixed else (self.spec(shape) + self.beta * lvl[..., None]).clamp(-self.H_MAX, self.H_MAX) * lf[..., None]
        with torch.no_grad():
            A = ln * el; logs = {'g_slope': float((g * A).sum() / (A * A).sum().clamp_min(1e-12)), 'h_std': float(lh[live].std()) if live.any() else 0.0}
        return W, lh, logs

    def apply(self, w, W, lh):
        """w [B, C, T] real -> the mapped window [B, C, T] (zero-padded to 2T, so the filter does not wrap)."""
        T = w.shape[-1]; Y = torch.fft.rfft(w, n=2 * T); f = torch.fft.rfftfreq(2 * T, 1 / self.fs, device=w.device).clamp(max=N_BINS - 1)
        bi = self.band[f.round().long()]; i0 = f.floor().long().clamp(max=N_BINS - 2); t = f - i0
        Y = torch.cat([W[:, b] @ Y[..., bi == b] for b in range(W.shape[1])], -1)                      # bands are in frequency order
        return torch.fft.irfft(Y * (lh[..., i0] * (1 - t) + lh[..., i0 + 1] * t).exp(), n=2 * T)[..., :T]


class StyleMix(nn.Module):
    """v22 (card 2026-12-24-split-v22-style-only-decoder): the decoder's maps from the style vectors s [B, C, d_s] alone; no S(f), no formula, linear in the signal. Per band
    W_b[i, j] = 1(i = j) + [1, s_i] A_b [1, s_j]^T / (live electrodes), complex; per electrode a log gain on 0-95 Hz, linear in s. Starts at the identity."""
    apply = BandMap.apply

    def __init__(self, d_s, fs=200):
        super().__init__(); self.fs = fs; self.A = nn.Parameter(torch.zeros(len(BAND_BINS), 2, d_s + 1, d_s + 1)); self.gain = nn.Linear(d_s, N_BINS); nn.init.zeros_(self.gain.weight); nn.init.zeros_(self.gain.bias)
        band = torch.zeros(N_BINS, dtype=torch.long)
        for i, b in enumerate(BAND_BINS): band[b] = i
        band[N_BINS - 1] = len(BAND_BINS) - 1; self.register_buffer('band', band, persistent=False)

    def maps(self, s, live):
        l = live.float(); q = torch.cat([torch.ones_like(s[..., :1]), s], -1) * l[..., None]
        M = torch.einsum('bid,ncde,bje->bncij', q, self.A, q) / l.sum(1).clamp_min(1)[:, None, None, None, None]; M = M.clamp(-3, 3); lh = self.gain(s).clamp(-BandMap.H_MAX, BandMap.H_MAX) * l[..., None]
        return torch.complex(M[:, :, 0] + torch.eye(s.shape[1], device=s.device), M[:, :, 1]), lh, {'h_std': float(lh.detach()[live].std()) if live.any() else 0.0, 'mix': float(M.detach().pow(2).sum((-1, -2)).mean().sqrt())}


def visible_window(x, mp, stride):
    """patches x [B, C, N, L], mp [B, C, N] or None -> (window [B, C, T], visible samples [B, C, T]: covered by a patch that is not masked)."""
    B, C, N, L = x.shape; w = x.new_zeros(B, C, (N - 1) * stride + L); vis = torch.zeros_like(w, dtype=torch.bool)
    for n in range(N):
        w[..., n * stride:n * stride + L] = x[:, :, n]
        vis[..., n * stride:n * stride + L] |= torch.ones(B, C, 1, dtype=torch.bool, device=x.device) if mp is None else ~mp[:, :, n, None]
    return w, vis


def full_precision(f):
    """The training and finetune scripts set float32 matmul precision 'high' (TF32 on the GPU, about 1e-3 relative error). A recording's cross-spectrum spans 1e4 in power, so
    1 Hz whitening in TF32 came out up to 1e5 x too large on 5 of 18 sessions (card 2026-12-24-split-v21-1hz-rotation). shortcut: forward pass only, a learned step behind it gets TF32 gradients."""
    @functools.wraps(f)
    def g(*a, **k):
        p = torch.get_float32_matmul_precision(); torch.set_float32_matmul_precision('highest')
        try:
            return f(*a, **k)
        finally:
            torch.set_float32_matmul_precision(p)
    return g


def _eigh(A, n=256):
    """eigh of [..., C, C], n matrices at a time (a whole batch of 1 Hz bins needs 1.5 GB of workspace). The GPU's single precision solver now and then does not converge:
    that chunk, or one with a residual over 1e-4, again in double precision."""
    def one(a):
        try:
            e, V = torch.linalg.eigh(a)
            if ((V * e[..., None, :]) @ V.mH - a).abs().amax() < 1e-4 * a.abs().amax():      # False for non-finite values too
                return e, V
        except torch.linalg.LinAlgError:
            pass
        e, V = torch.linalg.eigh(a.to(torch.complex128 if a.is_complex() else torch.float64)); return e.to(a.real.dtype), V.to(a.dtype)
    e, V = (torch.cat(q) for q in zip(*(one(a) for a in A.flatten(0, -3).split(n)))); return e.reshape(A.shape[:-1]), V.reshape(A.shape)


class _InvRoot(torch.autograd.Function):
    """Hermitian P > 0 -> P^-1/2. The backward pass uses the divided differences of x^-1/2, finite when eigenvalues meet (eigh's own gradient is not)."""
    @staticmethod
    def forward(ctx, P):
        e, V = _eigh(P); r = e.clamp_min(1e-12).sqrt(); ctx.save_for_backward(r, V); return (V * (1 / r)[..., None, :]) @ V.mH

    @staticmethod
    def backward(ctx, G):
        r, V = ctx.saved_tensors; a, b = r[..., :, None], r[..., None, :]; G = (G + G.mH) / 2
        return V @ (-(V.mH @ G @ V) / (a * b * (a + b))) @ V.mH


def turn_onto(D, ref, live, steps=20, w=None, stay=0.0):
    """D [B, 3, C, C] symmetric, ref [3, C, C], live [B, C] -> R [B, C, C] orthogonal, near the best of sum_b tr(ref_b R D_b R^T) going up from the identity; the
    identity on slots that are not live. The diagonal shifts leave the best R unchanged and make every step go up; the polar factor by Newton's iteration.
    w [3], stay (v21g, learned): band weights and the weight of an extra stay x tr(R), which holds R at the identity. Gradients reach ref, w and stay."""
    C = D.shape[-1]; eye = torch.eye(C, device=D.device, dtype=D.dtype); l = live.to(D.dtype)[:, None]; k = l.sum(-1).clamp_min(1)[..., None, None]; ll = l[..., :, None] * l[..., None, :]

    def unit(A):                                                               # live block, traceless, norm 1, shifted to be positive
        A = A * ll; A = (A + A.mT) / 2; A = A - torch.diagonal(A, dim1=2, dim2=3).sum(-1)[..., None, None] / k * torch.diag_embed(l.expand(A.shape[:3]))
        A = A / torch.linalg.matrix_norm(A).clamp_min(1e-12)[..., None, None]; return A + (1e-3 - _eigh(A.detach())[0][..., :1, None]) * eye
    D, ref = unit(D), unit(ref[None].expand_as(D)); R = eye.expand(len(D), C, C)
    for _ in range(steps):
        X = ref @ R[:, None] @ D; X = X.sum(1) if w is None else (w[:, None, None] * X).sum(1) + stay * eye; X = X / (X.abs().sum(-1).amax(-1) * X.abs().sum(-2).amax(-1)).sqrt()[:, None, None]
        for _ in range(20):
            X = 1.5 * X - 0.5 * X @ (X.mT @ X)
        R = X
    return R


class RemovalStep(BandMap):
    """The input patches through a BandMap of the input's own statistics: hidden samples zeroed before and after, z-scored over the visible real
    samples, patches again. A channel with no visible sample is not live, so it enters no map.
    v21 (card 2026-12-24-split-v21-1hz-rotation): finish, a file with a fixed spectrum and burst covariance: what the map leaves in every 1 Hz bin is whitened and given that
    spectrum; rotate: then one rotation per recording, from its burst covariance D (IO/dataset.py burst_xspec), onto the fixed one.
    rotate 'learned' (v21g): the target, the bands' weights and how strongly to turn are learned; it starts at finish's target, barely turning (rot_stay).
    blend (v21e / f): instead of the finish, the learned map itself has one matrix per 1 Hz bin; no whitening formula, finish then only names the file with the rotation's target."""
    ROT_BANDS, ROT_LR, STAY = ROT_BANDS, 10.0, 0.3                             # ROT_LR: the learned rotation's log weights move this much faster than the learning rate; STAY: rot_stay's start

    def __init__(self, fs=200, shrink=0.05, finish=None, rotate=False, finish_shrink=0.001, fixed=False, blend=None):
        super().__init__(fs, shrink=shrink); self.finish, self.rotate, self.finish_shrink = bool(finish), bool(rotate), float(finish_shrink)   # finish_shrink: towards the band step's result, for short recordings
        self.fixed = bool(fixed); assert self.finish or not self.fixed, 'style.removal_fixed needs style.finish'   # v21a's learned step whitened less and less, and the person passed through the shrinkage
        self.blend = None if blend is None else float(blend); assert self.blend is None or not self.fixed, 'style.removal_blend is the learned 1 Hz step, removal_fixed the formula: one of them'
        assert self.finish or not self.rotate, 'style.rotate needs style.finish: only a white signal is fixed up to a rotation'
        if finish:
            with np.load(finish) as z:
                self.register_buffer('to_spec', torch.as_tensor(z['spec'], dtype=torch.float32), persistent=False); self.register_buffer('to_burst', torch.as_tensor(z['burst'], dtype=torch.float32), persistent=False)
        self.rot_learned = rotate == 'learned'; assert rotate in (False, True, 'learned'), f"style.rotate {rotate!r}: true, false or 'learned'"
        if self.rot_learned:
            b = self.to_burst; self.rot_ref = nn.Parameter(16 * b / torch.linalg.matrix_norm(b).clamp_min(1e-12)[:, None, None])      # only its direction counts (turn_onto); entries about 0.25, so one step moves it little
            self.rot_w = nn.Parameter(torch.zeros(3)); self.rot_stay = nn.Parameter(torch.tensor(math.log(self.STAY) / self.ROT_LR))

    @full_precision
    def frame(self, S, live, D=None, slots=None):
        """-> (T [B, 96, C, C] complex: the whole cleaning per 1 Hz bin, R [B, C, C] or None: the rotation inside T, logs). slots: the canonical slots of the C channels (None: all of them)."""
        W, lh, logs = self.maps(S, live); C = S.shape[-1]; l = live.float(); k = l.sum(1).clamp_min(1); eye = torch.eye(C, device=S.device)
        W = lh.exp().transpose(1, 2)[..., None] * (W[:, self.band] if self.blend is None else W); T = W; S = S.to(torch.complex64) * (l[:, None, :, None] * l[:, None, None, :])
        if self.fixed:                                                         # every electrode to the fixed spectrum first (well estimated, so not shrunk), then the electrode correlations
            d = torch.diagonal(W @ S @ W.mH, dim1=2, dim2=3).real; d = d / (d[:, 1:].sum((1, 2)) / (95 * k)).clamp_min(1e-30)[:, None, None]
            W = (self.to_spec[None, :, None] / d.clamp_min(1e-30)).clamp(max=math.exp(2 * self.H_MAX)).sqrt()[..., None] * W
        if self.blend is None:
            P = W @ S @ W.mH; m = torch.diagonal(P, dim1=2, dim2=3).real.sum(-1) / k[:, None]                   # [B, 96] mean power left per bin
            P = (1 - self.finish_shrink) * P / m.clamp_min(1e-30)[..., None, None] + eye * (self.finish_shrink * l + 1 - l)[:, None, :, None]
            g = torch.ones_like(m) if self.fixed else (self.to_spec / (m / m[:, 1:].mean(1, keepdim=True).clamp_min(1e-30)).clamp_min(1e-30)).clamp(max=math.exp(2 * self.H_MAX)).sqrt()
            T = g[..., None, None] * (_InvRoot.apply((P + P.mH) / 2) @ W)
        T = torch.cat([T[:, 1:2], T[:, 1:95], T[:, 94:95]], 1); R = None      # bins 0 and 95 as their neighbours
        if self.rotate:
            if D is None:
                raise ValueError('style.rotate needs the burst covariance (preprocess_params.style_burst)')
            with torch.no_grad():
                A = T[:, :45] @ D.to(torch.complex64) @ T[:, :45].mH; A = torch.stack([A[:, a:b].sum(1).real for a, b in self.ROT_BANDS], 1)
            ref = self.rot_ref if self.rot_learned else self.to_burst; ref = ref if slots is None else ref[:, slots][:, :, slots]
            if self.rot_learned:                                               # the burst covariance is a constant input, the gradient goes to rot_*
                stay = (self.ROT_LR * self.rot_stay).exp(); R = turn_onto(A, ref, live, w=(self.ROT_LR * self.rot_w).exp(), stay=stay)
                logs = {**logs, 'turn': float((l * (1 - torch.diagonal(R.detach(), dim1=1, dim2=2))).sum() / l.sum()), 'stay': float(stay.detach())}   # turn: 0 = none
            else:
                with torch.no_grad():
                    R = turn_onto(A, ref, live)
            T = R[:, None].to(torch.complex64) @ T
        return T, R, logs

    @full_precision
    def apply_bins(self, w, T):
        """Circular on the window, as the donor swap: zero-padding smears a 1 Hz map over the edges, and slow waves then leak into the weak high bins."""
        n = w.shape[-1]; Y = torch.fft.rfft(w); bi = torch.fft.rfftfreq(n, 1 / self.fs, device=w.device).round().long().clamp(max=N_BINS - 1)
        return torch.fft.irfft(torch.cat([T[:, b] @ Y[..., bi == b] for b in range(N_BINS)], -1), n=n)
    def live(self, x, valid, mp, stride):
        w, vis = visible_window(x.float(), mp, stride); vis = vis & (w.abs().amax(1, keepdim=True) > 0); return valid & (w * vis).abs().amax(-1).gt(0)

    def forward(self, x, S, valid, mp, stride, D=None, slots=None):
        with torch.autocast(device_type='cuda', enabled=False):
            w, vis = visible_window(x.float(), mp, stride); vis = vis & (w.abs().amax(1, keepdim=True) > 0)
            live = valid & (w * vis).abs().amax(-1).gt(0); vis = vis & live[..., None]
            if self.finish or self.blend is not None:
                T, _, logs = self.frame(S, live, D, slots); y = self.apply_bins(w * vis, T) * vis
            else:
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
    q = StyleMix(8); s_ = torch.randn(B, C, 8); W, lh, _ = q.maps(s_, live); assert torch.allclose(q.apply(w, W, lh), w, atol=1e-4)       # v22: starts at the identity, linear, a dead electrode stays out
    for p in q.parameters(): nn.init.normal_(p, std=0.3)
    W, lh, _ = q.maps(s_, live); f = lambda v: q.apply(v, W, lh); assert torch.allclose(f(2 * a - 3 * b), 2 * f(a) - 3 * f(b), atol=1e-3) and W[1, :, 4, :4].abs().max() == 0 and W[1, :, :4, 4].abs().max() == 0 and W[0, 0, 0, 1].abs() > 0
    m.g.forward = lambda q: -0.5 * q[..., :1]; W, _, _ = m.maps(S, live)                                      # the slope -1/2 whitens every band
    R = S[0, BAND_BINS[2]].sum(0); R = R / torch.diagonal(R).real.mean(); R = 0.95 * R + 0.05 * torch.eye(C); O = W[0, 2] @ R @ W[0, 2].mH; d = torch.diagonal(O).real.mean()
    assert (O / d - torch.eye(C)).abs().max() < 1e-3
    r = RemovalStep(); x = w.unfold(-1, 100, 50); mp = torch.zeros(B, C, x.shape[2], dtype=torch.bool); mp[0, 2] = True; mp[1, 1, 3:5] = True
    for p in r.parameters(): nn.init.normal_(p, std=0.1)
    x2 = x.clone(); wv, vis = visible_window(x, mp, 50); w2 = torch.where(vis, wv, torch.randn_like(wv)); x2 = w2.unfold(-1, 100, 50)
    assert torch.allclose(r(x, S, live, mp, 50)[0], r(x2, S, live, mp, 50)[0], atol=1e-5)              # hidden samples do not matter

    # v21: the finish leaves every bin white at the fixed spectrum, its gradient is right; the rotation undoes a turn of the recording
    import os, tempfile
    ref = torch.randn(3, C, C); ref = ref + ref.mT; spec = torch.linspace(2, .5, 96); d_ = tempfile.mkdtemp(); f_ = os.path.join(d_, 'r.npz'); np.savez(f_, spec=spec.numpy(), burst=ref.numpy())
    r = RemovalStep(shrink=1e-6, finish=f_, finish_shrink=1e-6); os.remove(f_); os.rmdir(d_); [nn.init.normal_(p, std=0.1) for p in r.parameters()]; T, _, _ = r.frame(S, live); O = (T @ S @ T.mH)[0, 1:95]
    q = O / torch.diagonal(O, dim1=1, dim2=2).real.mean(); q = q / (spec[1:95] / spec[1:95].mean())[:, None, None]; assert (q - torch.eye(C)).abs().max() < 0.02 and T[1, 5, 4, :4].abs().max() < 1e-3
    r.fixed = True; T, _, _ = r.frame(S, live); O = (T @ S @ T.mH)[0, 1:95]; q = O / torch.diagonal(O, dim1=1, dim2=2).real.mean() / (spec[1:95] / spec[1:95].mean())[:, None, None]; assert (q - torch.eye(C)).abs().max() < 0.02
    r.finish_shrink = 0.3; a = r.frame(S, live)[0]; [nn.init.normal_(p, std=1.0) for p in r.parameters()]; assert torch.equal(a, r.frame(S, live)[0]); r.fixed = False   # v21c: training cannot weaken the cleaning, also with shrinkage
    A = torch.randn(2, 4, 4, dtype=torch.complex128); P_ = (A @ A.mH + 0.1 * torch.eye(4)).requires_grad_(); assert torch.autograd.gradcheck(lambda p: _InvRoot.apply((p + p.mH) / 2), P_)
    assert torch.allclose(r(x, S, live, mp, 50)[0], r(x2, S, live, mp, 50)[0], atol=1e-4)
    K = torch.randn(B, C, C) * 0.15; K = K * live[:, :, None] * live[:, None]; K = torch.matrix_exp(K - K.mT); D = K.mT[:, None] @ (ref * (live[:, None, :, None] & live[:, None, None, :])) @ K[:, None]
    R = turn_onto(D, ref, live, 300); assert (R @ R.mT - torch.eye(C)).abs().max() < 1e-4 and (R - K).abs().max() < 0.05 and R[1, 4, :4].abs().max() < 1e-6, (R - K).abs().max()
    assert torch.allclose(turn_onto(D * 0, ref, live), torch.eye(C).expand(B, C, C), atol=1e-3)          # no direction known: no turn
    w3, s0 = torch.ones(3, requires_grad=True), torch.tensor(0.3, requires_grad=True); rp = ref.clone().requires_grad_(); assert torch.allclose(turn_onto(D, ref, live), turn_onto(D, rp, live, w=w3, stay=0.0), atol=1e-5)   # v21g: without the hold it is the formula
    assert (turn_onto(D, ref, live, w=w3, stay=1e4) - torch.eye(C)).abs().max() < 1e-3; u = turn_onto(D, rp, live, w=w3, stay=s0); (u * torch.randn_like(u)).sum().backward(); assert min(rp.grad.abs().sum(), w3.grad.abs().sum(), s0.grad.abs()) > 0 and torch.isfinite(rp.grad).all()
    f64 = lambda s: (turn_onto(D.double()[:1], ref.double(), live[:1], w=torch.ones(3).double(), stay=s) * torch.arange(C * C).view(C, C)).sum(); s_ = torch.tensor(0.3, dtype=torch.float64, requires_grad=True); g_, = torch.autograd.grad(f64(s_), s_); assert (g_ - (f64(s_ + 1e-4) - f64(s_ - 1e-4)) / 2e-4).abs() < 1e-3 * g_.abs()
    q = RemovalStep(shrink=1e-6, blend=0.0); W, lh, _ = q.maps(S, live); assert W.shape[1] == 96 and torch.allclose(q(x, S, live, mp, 50)[0], RemovalStep()(x, S, live, mp, 50)[0], atol=1e-4)   # v21e: starts at the identity
    q.g.forward = lambda u: -0.5 * u[..., :1]; T, _, _ = q.frame(S, live); O = (T @ S @ T.mH)[0, 1:95]; O = O / (torch.diagonal(O, dim1=1, dim2=2).real.mean(1))[:, None, None]
    assert (O - torch.eye(C)).abs().max() < 0.02 and T[1, 5, 4, :4].abs().max() < 1e-6                  # slope -1/2 whitens every 1 Hz bin
    q = RemovalStep(shrink=1e-3, blend=0.3); [nn.init.normal_(p, std=0.1) for p in q.parameters()]; q.frame(S, live)[0].abs().sum().backward(); assert all(p.grad.abs().sum() > 0 for p in q.g.parameters()) and q.spec.weight.grad.abs().sum() > 0
    assert torch.allclose(q(x, S, live, mp, 50)[0], q(x2, S, live, mp, 50)[0], atol=1e-4)
    if torch.cuda.is_available():                                                                        # the caller's TF32 setting does not reach the cleaning, and is given back
        A = torch.randn(4, 96, C, 40, dtype=torch.complex64) * torch.logspace(0, -2.5, C)[:, None]; Q = torch.linalg.qr(torch.randn(C, C))[0].to(torch.complex64); S = Q @ (A @ A.mH) @ Q.mT; l_ = torch.ones(4, C, dtype=torch.bool)
        r.fixed, r.shrink = True, 1e-3; a = r.frame(S, l_)[0]; p_ = torch.get_float32_matmul_precision(); torch.set_float32_matmul_precision('high'); b = r.cuda().frame(S.cuda(), l_.cuda())[0].cpu()
        assert torch.get_float32_matmul_precision() == 'high' and (a - b).norm() < 1e-3 * a.norm(), float((a - b).norm() / a.norm()); torch.set_float32_matmul_precision(p_)


if __name__ == '__main__':
    _selfcheck(); print('band map OK')
