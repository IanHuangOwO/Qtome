"""AdaSN, adaptive spatial normalisation (working name; card 2026-12-25-split-v23-shared-style): takes a recording's style out of the projected patches by mixing electrodes, driven by the style branch.
Run the self-check with python -m model.Split.adasn."""
import math

import torch
import torch.nn as nn

from IO.style_swap import BAND_BINS, BANDS
from model.Split.band_map import N_BINS, full_precision
from model.Split.embeddings import FOURIER_DIM, fourier_features
from model.Split.patches import fold_sum


def band_projection(patch_len, dim, fs):
    """A start for the patch projection: Hann-tapered cosines and sines in order of frequency -> (weight [dim, patch_len], the size of each band's feature group). Every group then picks up one band, so
    one electrode mixing per group is exact for it. Needs dim = patch_len."""
    assert dim == patch_len and patch_len % 2 == 0, 'AdaSN: embed_dim must equal patch_len (even)'
    k = (torch.arange(dim) + 1) // 2; t = torch.arange(patch_len) / patch_len; w = torch.where((torch.arange(dim) % 2 == 1)[:, None], torch.cos(2 * math.pi * k[:, None] * t), torch.sin(2 * math.pi * k[:, None] * t)); w[0] = 1.
    w = w * torch.hann_window(patch_len); f = k * fs / patch_len; g = sum((f >= lo).long() for lo, _ in BANDS[1:])
    return w / w.norm(dim=1, keepdim=True), torch.bincount(g, minlength=len(BANDS)).tolist()


def band_synthesis(patch_len, dim, fs):
    """The way back from band_projection's features to the Hann-tapered patch: features @ this [dim, patch_len]; the tapered patches of a half-overlapping window add up to the signal."""
    k = (torch.arange(dim, dtype=torch.float64) + 1) // 2; t = torch.arange(patch_len, dtype=torch.float64) / patch_len; w = torch.where((torch.arange(dim) % 2 == 1)[:, None], torch.cos(2 * math.pi * k[:, None] * t), torch.sin(2 * math.pi * k[:, None] * t)); w[0] = 1.
    return torch.linalg.inv(w / (w * torch.hann_window(patch_len, dtype=torch.float64)).norm(dim=1, keepdim=True)).T.float()


def small(M, size=.1):
    """The norm on a pass's free part (user's idea, 2026-12-25): the whole matrix stays below size, smoothly, so it always has a gradient. A limit per entry let it grow with the number of electrodes (0.01 ->
    15 in one epoch), and the passes multiply it. With the pair part's 0.9 a pass cannot turn a pattern over either."""
    return M / (1 + M.pow(2).sum((-2, -1), keepdim=True) / size ** 2).sqrt()


class AdaSN(nn.Module):
    """The projected patches' electrodes mixed by one real matrix per feature group. A group's electrode covariance follows from the recording's S(f) and the projection's weights (the projection is linear).
    Every pass: the style branch reads the covariances as they are now -> s; T = I + [1, s] A [1, s]^T / electrodes + U(s_i, s_j) x the pair's own entry; the passes multiply into W. No eigendecomposition and
    no fixed strength; a group's mean power is set to 1 per pass. The branch belongs to the model (it also gives target_s) and is handed in."""
    SHRINK, LIMIT, TWIST = 1e-3, 1.0, 1.0   # LIMIT: the style vectors have a fixed size and a pass's free correction stays within it; without them one step ran away through the 8 passes (v23's first run, epoch 6)

    def __init__(self, sizes, d_s, passes=8, no_flip=False):
        super().__init__(); n = len(sizes); self.no_flip = bool(no_flip)   # no_flip (v24): a pass takes at most 90% of a pattern away; with v23's limit of 3x the strongest pattern came out with its sign turned in half of the recordings
        self.sizes, self.passes = list(sizes), int(passes)
        self.A, self.U, self.b, self.level = (nn.Parameter(torch.zeros(*s)) for s in ((n, d_s + 1, d_s + 1), (n, d_s + 1, d_s + 1), (n,), (n,)))   # level: a learned log size per group, for the blocks
        self.g_own = nn.Parameter(torch.zeros(sum(sizes))); self.last = self.cross = None      # how strongly each feature (a few Hz) is evened out by its own power left: 0 not at all, -0.5 fully

    @staticmethod
    def _power(R, live): return (torch.diagonal(R, dim1=2, dim2=3).sum(-1) / live.sum(1)[:, None].clamp_min(1)).clamp_min(1e-12)

    @staticmethod
    def _ready(S, live):
        """S [B, 96, C, C] complex -> its real part on the live electrodes, total mean power 1; bins 0 and 95 as their neighbours."""
        S = S.real.float() * (live[:, None, :, None] & live[:, None, None]); S = torch.cat([S[:, 1:2], S[:, 1:N_BINS - 1], S[:, N_BINS - 2:N_BINS - 1]], 1)
        return S / (torch.diagonal(S[:, 1:N_BINS - 1], dim1=2, dim2=3).sum((1, 2)) / live.sum(1).clamp_min(1)).clamp_min(1e-30)[:, None, None, None]

    @staticmethod
    def _log_power(P, live): l = P.clamp_min(1e-12).log() * live[..., None]; return (l - l[..., 1:].sum((1, 2), keepdim=True) / ((N_BINS - 1) * live.sum(1).clamp_min(1))[:, None, None]) * live[..., None]

    @staticmethod
    def _read(branch, logp, R, live, coords):
        d = torch.diagonal(R, dim1=2, dim2=3).clamp_min(1e-12).sqrt(); s = branch(logp, (R / (d[..., None] * d[..., None, :])).clamp(-1, 1) * (live[:, None, :, None] & live[:, None, None]), live, coords.float(), live)[0]; return s if AdaSN.LIMIT is None else torch.nn.functional.layer_norm(s, s.shape[-1:]) * live[..., None]

    @full_precision
    def style(self, branch, S, live, coords):
        """A recording's style vector [B, C, d_s] from its S(f): target_s for the decoder."""
        with torch.autocast(device_type='cuda', enabled=False):
            S = self._ready(S, live); return self._read(branch, self._log_power(torch.diagonal(S, dim1=2, dim2=3).transpose(1, 2), live), torch.stack([S[:, b].mean(1) for b in BAND_BINS], 1), live, coords)

    @full_precision
    def maps(self, branch, S, live, coords, weight, fs, passes=None):
        """-> (W [B, groups, C, C], the cleaned covariances [B, groups, C, C] of mean power 1, log gain [B, D], each feature's power after it [B, D])."""
        with torch.autocast(device_type='cuda', enabled=False):
            S = self._ready(S, live); C = live.shape[1]; eye = torch.eye(C, device=S.device); mm = live[:, None, :, None] & live[:, None, None]; keep = mm | eye.bool()
            q, bins, G = self._picks(weight, fs)
            R = torch.einsum('gf,bfij->bgij', G, S); R = R + self.SHRINK * self._power(R, live)[..., None, None] * eye * live[:, None, :, None]; k = self._power(R, live); R = R / k[..., None, None]; W = eye / k.sqrt()[..., None, None]; R0 = R
            p0 = torch.diagonal(R, dim1=2, dim2=3).clamp_min(1e-6); to = G / G.sum(0).clamp_min(1e-12); P = torch.diagonal(S, dim1=2, dim2=3).transpose(1, 2).clamp_min(1e-12).log()
            for _ in range(self.passes if passes is None else passes):
                now = (torch.diagonal(R, dim1=2, dim2=3).clamp_min(1e-6) / p0).log(); s = self._read(branch, self._log_power((P + torch.einsum('bgc,gf->bcf', now, to)).exp(), live), R, live, coords); u = torch.cat([torch.ones_like(s[..., :1]), s], -1) * live[..., None]
                U = torch.einsum('bid,nde,bje->bnij', u, self.U, u) / s.shape[-1] ** .5 + self.b[None, :, None, None]
                free = torch.einsum('bid,nde,bje->bnij', u, self.A, u) / live.sum(1).clamp_min(1)[:, None, None, None]; free = small(free) if self.no_flip else free if self.LIMIT is None else free.clamp(-self.LIMIT, self.LIMIT)
                U = torch.where(U < 0, .9 * torch.tanh(U / .9), U.clamp(max=3)) if self.no_flip else U.clamp(-3, 3)
                T = (eye + free + U * R / R.pow(2).sum((2, 3), keepdim=True).sqrt().clamp_min(1e-6)) * keep
                R = T @ R @ T.mT; k = self._power(R, live); R = R / k[..., None, None]; W = T @ W / k.sqrt()[..., None, None]
            self.cross = W @ R0                                             # cleaned x raw electrodes, for the goal's no-twist part
            Wd = W.detach(); E = torch.einsum('bgij,bfij->bgf', Wd.mT @ Wd, S) / live.sum(1).clamp_min(1)[:, None, None]; sizes = torch.tensor(self.sizes, device=S.device)                # the electrodes' mean power left per group and Hz; detached: learning the gain does not disturb the mixing
            F1 = torch.zeros(q.shape[0], N_BINS, device=S.device).index_add_(1, bins, q); p = torch.einsum('df,bdf->bd', F1, E.repeat_interleave(sizes, 1)).clamp_min(1e-6)
            g = (self.g_own * p.log()).clamp(-3, 3); return W, R, g, p * (2 * g).exp()

    @staticmethod
    def white_loss(R, live, p=None, cross=None):
        """The cleaning's own goal: the Gaussian KL of the cleaned covariances from white, per group and electrode, and of each feature's power p from 1; 0 = every recording looks the same.
        cross (v24): also no twist. White alone leaves the electrodes free to be rotated, differently per recording, and no decoder can undo that from target_s; so cleaned electrode i holds as much of
        raw j as cleaned j of raw i. 0 can be reached together with white."""
        with torch.autocast(device_type='cuda', enabled=False):
            C = live.shape[1]; K = R.double() + torch.eye(C, device=R.device, dtype=torch.float64) * (1e-6 + (~live)[:, None, :, None]); K = (K + K.mT) / 2
            l = ((torch.diagonal(K, dim1=2, dim2=3).sum(-1) - torch.linalg.slogdet(K).logabsdet - C) / live.sum(1)[:, None].clamp_min(1)).clamp(max=20).mean().float(); l = l if p is None else l + (p - p.log() - 1).clamp(max=20).mean()
            return l if cross is None else l + AdaSN.TWIST * ((cross - cross.mT).pow(2).sum((2, 3)) / cross.pow(2).sum((2, 3)).clamp_min(1e-12)).mean()

    def _ready_groups(self, S, live, weight, fs): return torch.einsum('gf,bfij->bgij', self._picks(weight, fs)[2], self._ready(S, live))

    def _picks(self, weight, fs):
        """-> (each feature's power response, the 1 Hz bin of every frequency, what each group picks up per 1 Hz [groups, 96])."""
        q = torch.fft.rfft(weight.detach().float(), n=fs).abs().pow(2); bins = torch.arange(q.shape[1], device=q.device).clamp(max=N_BINS - 1)
        return q, bins, torch.stack([torch.zeros(N_BINS, device=q.device).index_add_(0, bins, p.sum(0)) for p in q.split(self.sizes)])

    def apply_to(self, z, W, hidden=None, gain=None):
        """z [B, C, N, D] projected patches (without the projection's bias), hidden [B, C, N]: those enter no mix."""
        with torch.autocast(device_type='cuda', enabled=False):
            z = z.float(); z = z if hidden is None else z.masked_fill(hidden[..., None], 0.)
            return torch.cat([torch.einsum('bij,bjnd->bind', W[:, g] * self.level[g].exp(), p) for g, p in enumerate(z.split(self.sizes, -1))], -1) * (1. if gain is None else gain[:, None, None].exp())


def _exp(L): return torch.linalg.matrix_exp(((L + L.mT) / 2).contiguous())


def _bumps(coords, places, live): return torch.exp(-torch.cdist(coords.float(), places[None].expand(len(coords), -1, -1)).pow(2) / (2 * .02 ** 2)) * live[..., None]


def _back(coords, places, live):
    """From rows read at the places back to the electrodes, [B, C, places]: least squares on the electrode positions alone, the same for every recording with this cap."""
    f = _bumps(coords, places, live).double(); return torch.linalg.solve(f @ f.mT + torch.diag_embed(1e-6 + (~live).double()), f).float()


def _power_left(W, S, live, q, bins, sizes):
    """Each feature's mean power after the mixing W, [B, D], from the recording's S(f)."""
    E = torch.einsum('bgij,bfij->bgf', W.mT @ W, S) / live.sum(1).clamp_min(1)[:, None, None]; F1 = torch.zeros(q.shape[0], N_BINS, device=S.device).index_add_(1, bins, q)
    return torch.einsum('df,bdf->bd', F1, E.repeat_interleave(torch.tensor(sizes, device=S.device), 1)).clamp_min(1e-9)


class TableStyle(nn.Module):
    """v25's style network (card 2026-12-25-split-v25-vector-only): reads a recording's S(f) once -> one vector per electrode, which every AdaSN of the model works from. The table X of links per feature group goes through `layers` layers
    with weights of their own; a layer multiplies it with itself, X <- T X T, T = exp(b X' + c X'^2), X' = X over its strongest pattern's size, b and c from a small network that reads how spread the patterns' strengths are; the exponents
    add up to the log links L. No eigendecomposition and no inversion of S(f); the start values (b = -0.7) already clean, what is learned is the strength of every step. Vector of an electrode: per group its row of L read at fixed
    places on the head; ATT numbers from attention over the electrodes (net: XSpecStyle); and, the same for all electrodes, every feature's log power before and after the cleaning."""
    ATT = 32

    def __init__(self, net, sizes, layers, places):
        super().__init__(); self.sizes = list(sizes); n = len(sizes); self.f = net; self.register_buffer('places', torch.as_tensor(places, dtype=torch.float32)); self.layers = nn.ModuleList([nn.Sequential(nn.Linear(4 + n, 32), nn.GELU(), nn.Linear(32, 2)) for _ in range(layers)])
        for q in self.layers: nn.init.zeros_(q[2].weight); q[2].bias.data.copy_(torch.tensor([-.7, 0.]))

    @staticmethod
    def size(sizes, places): return len(sizes) * places + TableStyle.ATT + 2 * sum(sizes)

    def table(self, R, live, one=None):
        eye = torch.eye(live.shape[1], device=R.device) * live[:, None, :, None]; n = live.sum(1).clamp_min(1)[:, None]; one = torch.eye(R.shape[1], device=R.device).expand(len(R), -1, -1) if one is None else one; X, L = R, torch.zeros_like(R)      # one: which group a table belongs to; the hidden layers' tables (v26) belong to none
        for q in self.layers:
            r = AdaSN._power(X, live); X = X / r[..., None, None]; L = L + r.log()[..., None, None] * eye; X2 = X @ X; t2, t3, t4 = torch.diagonal(X2, dim1=2, dim2=3).sum(-1) / n, (X2 * X).sum((2, 3)) / n, X2.pow(2).sum((2, 3)) / n; top = (t4 / t2.clamp_min(1e-9)).sqrt()[..., None, None]      # t: mean powers of the patterns' strengths
            b, c = q(torch.cat([torch.stack([t2.log(), t3.log(), t4.log(), n.expand_as(t2).float().log()], -1), one], -1))[..., None, None].unbind(2); e = b * X / top + c * X2 / top ** 2; L = L - 2 * e; T = _exp(e); X = T @ X @ T; X = (X + X.mT) / 2
        return L + AdaSN._power(X, live).log()[..., None, None] * eye

    def forward(self, S, live, coords, weight, fs):
        S = AdaSN._ready(S, live); q, bins, G = AdaSN._picks(self, weight, fs); B, C = live.shape; pair = live[:, None, :, None] & live[:, None, None]; eye = torch.eye(C, device=S.device) * live[:, None, :, None]
        R = torch.einsum('gf,bfij->bgij', G, S); R = R + AdaSN.SHRINK * AdaSN._power(R, live)[..., None, None] * eye; L = self.table(R, live); W = _exp(-L.detach() / 2) * pair
        shared = torch.cat([_power_left(M, S, live, q, bins, self.sizes).log().clamp(-12, 12) for M in (eye.expand_as(W), W)], 1)[:, None].expand(-1, C, -1)
        f = self.f; e = torch.diagonal(R, dim1=2, dim2=3).clamp_min(1e-9); Q = R / (e[..., None] * e[..., None, :]).sqrt() * pair; bias = f.bias(coords) + torch.einsum('lhb,Bbij->Blhij', f.coh_w, Q) + torch.where(live, 0., -1e9)[:, None, None, None]
        h = f.inp(AdaSN._log_power(torch.diagonal(S, dim1=2, dim2=3).transpose(1, 2), live) * live[..., None]) + f.coord(fourier_features(coords.float()))
        for i, blk in enumerate(f.blocks): h = blk(h, bias[:, i])
        rows = torch.einsum('bgij,bjk->bigk', L, _bumps(coords, self.places, live)).flatten(2); return torch.cat([rows, nn.functional.layer_norm(f.out(h), (self.ATT,)), shared], -1) * live[..., None]


class VectorMix(nn.Module):
    """(style vectors, positions) -> one mixing per group, exp(-L / 2) (cleaning) or exp(L / 2) (painting), and a log gain per feature. Never sees S(f). Weights of its own: the use of the powers.
    (A learned pair form of the attention part, added to L, was dropped: the donor stayed readable after the cleaning, 0.60-0.66 against 0.27-0.36 over three seeds, and the painting did not gain.)"""
    def __init__(self, sizes, places, clean):
        super().__init__(); D = sum(sizes); self.sizes, self.clean = list(sizes), clean; self.register_buffer('places', torch.as_tensor(places, dtype=torch.float32))
        self.use = nn.Parameter(torch.full((D,), -.5 if clean else .5)); self.gain = nn.Linear(2 * D, D); nn.init.zeros_(self.gain.weight); nn.init.zeros_(self.gain.bias)

    def forward(self, s, coords, live):
        s = s.float() * live[..., None]; n = live.sum(1).clamp_min(1); k, D = len(self.places) * len(self.sizes), sum(self.sizes); rows, _, pw = s.split([k, TableStyle.ATT, 2 * D], -1); pw = pw.sum(1) / n[:, None]
        L = torch.einsum('bigk,bjk->bgij', rows.unflatten(-1, (len(self.sizes), -1)), _back(coords, self.places, live))
        raw, left = pw.chunk(2, 1); rel = left if self.clean else raw - torch.stack([y.exp().mean(1).log() for y in raw.split(self.sizes, 1)], 1).repeat_interleave(torch.tensor(self.sizes, device=s.device), 1)
        return _exp((-L if self.clean else L) / 2) * (live[:, None, :, None] & live[:, None, None]), (self.use * rel + self.gain(pw) / 10).clamp(-3, 3)


class AdaSNVector(AdaSN):
    """v25 (card 2026-12-25-split-v25-vector-only): the cleaning from donor_s alone, one mixing, no passes. S(f) goes to the style network, and to the training goal (white_loss) that scores the result; it never reaches the mixing."""
    def __init__(self, sizes, places, weight, fs):
        nn.Module.__init__(self); self.sizes, self.fs = list(sizes), fs; self.mix = VectorMix(sizes, places, True); self.level = nn.Parameter(torch.zeros(len(sizes))); self.register_buffer('split', weight.clone(), persistent=False); self.last = self.cross = self.s = None

    @full_precision
    def style(self, branch, S, live, coords):
        with torch.autocast(device_type='cuda', enabled=False): return branch(S, live & (torch.diagonal(S[:, 1:-1], dim1=2, dim2=3).real.sum(1) > 0), coords, self.split, self.fs)

    @full_precision
    def maps(self, branch, S, live, coords, weight, fs, passes=None):
        """As AdaSN.maps; passes is not used. self.s: the donor_s it worked from."""
        with torch.autocast(device_type='cuda', enabled=False):
            self.s = self.style(branch, S, live, coords); W, g = self.mix(self.s, coords, live)
            S = self._ready(S, live); q, bins, G = self._picks(weight, fs); R = torch.einsum('gf,bfij->bgij', G, S); R = R + self.SHRINK * self._power(R, live)[..., None, None] * torch.eye(live.shape[1], device=S.device) * live[:, None, :, None]; self.cross = W @ R      # from here on for the goal only
            return W, W @ R @ W.mT, g, _power_left(W, S, live, q, bins, self.sizes) * (2 * g).exp()


class BlockAdaSN(nn.Module):
    """v25 (user's idea): an AdaSN inside the encoder, all from the same donor_s, each with weights of its own; it does nothing at the start. Place 0: after the learned projection, before the first block; place i: after block i.
    donor_s comes as (s, W), W the mixing of every frequency group its table part stands for. A feature d of the block mixes frequencies, so a place learns per feature how much of every group's cleaning it takes: h_d + sum_g use[g, d] (W_g h_d - h_d).
    Next to it a light mixing per head group, |M| below SIZE, and a gain of 0.5-1.5 per feature, both from READ numbers the place picks out of all of s. h [B, C, N, D]."""
    SIZE, READ = .5, 32

    def __init__(self, depth, dim, d_s, heads, groups):
        super().__init__(); self.heads = heads; k, n = self.READ, depth + 1; self.use = nn.Parameter(torch.zeros(n, groups, dim)); self.pick = nn.Parameter(torch.randn(n, d_s, k) / d_s ** .5); self.A = nn.Parameter(torch.zeros(n, heads, k + 1, k + 1)); self.gain = nn.Parameter(torch.zeros(n, k + 1, dim))

    def forward(self, i, h, donor_s, valid):
        with torch.autocast(device_type='cuda', enabled=False):
            s, W = donor_s; x = h.float(); eye = torch.eye(valid.shape[1], device=x.device); W = W.float() + torch.diag_embed((torch.diagonal(W, dim1=2, dim2=3).abs().amax(1) == 0).float())[:, None]      # an electrode the table leaves out (dead, or hidden in the whole window) stays as it is
            y = x + torch.einsum('bdij,bjnd->bind', torch.einsum('gd,bgij->bdij', self.use[i], W - eye), x)
            s = nn.functional.layer_norm(s.float(), s.shape[-1:]) @ self.pick[i]; u = torch.cat([torch.ones_like(s[..., :1]), s], -1) * valid[..., None]; M = small(torch.einsum('bid,nde,bje->bnij', u, self.A[i], u) / valid.sum(1).clamp_min(1)[:, None, None, None], self.SIZE)
            y = y + torch.einsum('bnij,bjtnd->bitnd', M, x.unflatten(-1, (self.heads, -1))).flatten(-2); return (y * (1 + .5 * torch.tanh(u @ self.gain[i]))[:, :, None]).to(h.dtype)


class CapLinks(nn.Module):
    """Electrode positions -> n tables of log links [B, n, C, C], zero at the start: what is typical for a cap (v26)."""
    def __init__(self, n, d=128, r=32):
        super().__init__(); self.inp = nn.Linear(FOURIER_DIM, d); self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0., 'gelu', batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        self.out = nn.Linear(d, r); self.own = nn.Linear(d, n); self.A = nn.Parameter(torch.zeros(n, r, r)); nn.init.zeros_(self.own.weight); nn.init.zeros_(self.own.bias)

    def forward(self, coords, live):
        h = self.net(self.inp(fourier_features(coords.float())), src_key_padding_mask=~live).masked_fill(~live[..., None], 0.); f = self.out(h) * live[..., None]
        L = torch.einsum('bid,nde,bje->bnij', f, self.A, f) / live.sum(1).clamp_min(1)[:, None, None, None] + torch.diag_embed((self.own(h) * live[..., None]).transpose(1, 2)); return (L + L.mT) / 2


def limited(M, most):
    """The symmetric M [..., C, C], scaled down smoothly so that exp(M / 2) and exp(-M / 2) change no pattern by more than a factor `most` (the user's norm idea). Its strongest pattern is read from tr(M^8)^(1/8), never too small and at
    most C^(1/8) too large. Without it a jump of the typical links to 23 in the log became 10^25 in the features (stress.py)."""
    s = M.detach().pow(2).sum((-2, -1), keepdim=True).sqrt().clamp_min(1e-9); Q = M.detach() / s; Q = Q @ Q; r = s * (Q @ Q).pow(2).sum((-2, -1), keepdim=True).pow(.125); return M / (1 + (r / (2 * math.log(most))).clamp(max=1e4) ** 4) ** .25


class HiddenAdaSN(nn.Module):
    """v26 (user's idea; card 2026-12-25-hidden-adasn): an AdaSN after every encoder block that works from what is left at its own layer. Over the windows of one recording (rec) it measures the features' average, the links between
    features [D, D] and, per head group, the links between electrodes [C, C]. The style network's own layers (TableStyle.table) turn a table into log links; measured minus typical is what is left, and one symmetric mixing takes it out,
    exp(-(L - L0) / 2): nothing left, nothing changes. (Going through the typical table's inverse root instead, exact in the covariance, turned the features differently per recording and cost task information.) Typical: running means for the
    features, a network on the electrode positions for the electrodes (its goal: the mean log table). How much of the correction a layer applies is learned (take, 1 at the start, between 0 and 1: never more than what is left). No eigendecomposition; the statistics carry no gradient. Only
    visible real tokens are measured, every token is corrected."""
    MOMENTUM, SHRINK, MOST, FEW = .02, (1e-3, 1e-2), 30., 100             # shrink: features, electrodes; MOST: see limited; a recording with fewer than FEW visible tokens is left as it is

    def __init__(self, depth, dim, heads):
        super().__init__(); self.depth, self.heads = depth, heads; self.take = nn.Parameter(torch.ones(2 * depth)); self.cap = CapLinks(depth * heads); self.last = {}      # take: one axis, no weight decay
        self.register_buffer('mean', torch.zeros(depth, dim)); self.register_buffer('links', torch.zeros(depth, dim, dim)); self.register_buffer('seen', torch.zeros(depth))      # links: log links

    def start(self, rec, coords, live):
        """Once per forward: the recordings of the batch and the typical electrode links of their caps. rec [B] or None (all windows are one recording); live [B, C] electrodes that show something."""
        self.take.data.clamp_(0, 1)                                         # the stored value, not the one used: torch's clamp gives no gradient at its edge, and take starts there
        ids = torch.zeros(len(live), dtype=torch.long, device=live.device) if rec is None else torch.unique(rec, return_inverse=True)[1]; one = nn.functional.one_hot(ids, int(ids.max()) + 1).float()      # [B, R]
        first = one.argmax(0); lv = (one.T @ live.float()) > 0; return ids, one, lv, self.cap(coords[first], lv).unflatten(1, (self.depth, self.heads)), []

    @staticmethod
    def _log(net, K, live, shrink):
        """Log links of the tables K [R, n, C, C] by the style network's layers; electrodes that are not live stay out."""
        eye = torch.eye(K.shape[-1], device=K.device) * live[:, None, :, None]; K = K + shrink * AdaSN._power(K, live)[..., None, None] * eye
        return net.table(K, live, torch.full((K.shape[0], K.shape[1], len(net.sizes)), 1. / len(net.sizes), device=K.device)) * (live[:, None, :, None] & live[:, None, None])

    def forward(self, i, h, t, state, net):
        """h [B, C, N, D]; t [B, C, N] visible real tokens; net: the style network."""
        ids, one, lv, L0e, goal = state
        with torch.autocast(device_type='cuda', enabled=False):
            x = h.float(); w = t.float(); R, D = one.shape[1], x.shape[-1]; sel = lambda q: torch.einsum('br,b...->r...', one, q)
            with torch.no_grad():                                          # 1. the features: average and links
                n = sel(w.sum((1, 2))).clamp_min(1); m = sel(torch.einsum('bcnd,bcn->bd', x, w)) / n[:, None]; c = (x - m[ids][:, None, None]) * w[..., None]; L = self._log(net, (sel(torch.einsum('bcnd,bcne->bde', c, c)) / n[:, None, None])[:, None], torch.ones(R, D, dtype=torch.bool, device=x.device), self.SHRINK[0])[:, 0]
                if self.training and bool(torch.isfinite(L).all() & torch.isfinite(m).all()): k = 1. if self.seen[i] == 0 else self.MOMENTUM; self.mean[i].lerp_(m.mean(0), k); self.links[i].lerp_(L.mean(0), k); self.seen[i] += 1
                en = (n >= self.FEW).float(); L = torch.where(en[:, None, None] > 0, L, self.links[i]); m0, left = m + en[:, None] * (self.mean[i] - m), en[:, None, None] * limited(L - self.links[i], self.MOST)
            a = self.take[2 * i]; y = torch.einsum('bde,bcne->bcnd', _exp(-a * left / 2)[ids], x - m[ids][:, None, None]) + (m + a * (m0 - m))[ids][:, None, None]
            with torch.no_grad():                                          # 2. the electrodes, per head group, around every electrode's own average
                C = lv.shape[1]; ne = sel(w.sum(2)).clamp_min(1); me = sel(torch.einsum('bcnd,bcn->bcd', y, w)) / ne[..., None]; c = ((y - me[ids][:, :, None]) * w[..., None]).unflatten(-1, (self.heads, -1)); part = ne.rsqrt()      # divided by each electrode's own count, so the table stays one (divided by the pairs' counts it got negative patterns when windows hide different electrodes)
                ok = lv & (ne > 1); mm = ok[:, None, :, None] & ok[:, None, None]; L = self._log(net, sel(torch.einsum('bcnhd,benhd->bhce', c, c)) * (part[:, :, None] * part[:, None])[:, None] / c.shape[-1] * mm, ok, self.SHRINK[1]); L = torch.where(en[:, None, None, None] > 0, L, L0e[:, i].detach() * mm)      # nothing to measure: nothing left
            L0 = L0e[:, i] * mm
            if self.training: goal.append(((L0 - L).pow(2).sum((2, 3)) / ok.sum(1)[:, None].clamp_min(1)).mean())      # the typical table: the mean of the measured ones, in the log
            left = en[:, None, None, None] * limited(L - L0.detach(), self.MOST); e = me[ids][:, :, None]; z = torch.einsum('bhij,bjnhd->binhd', _exp(-self.take[2 * i + 1] * left / 2)[ids], (y - e).unflatten(-1, (self.heads, -1))).flatten(-2) + e
            if not self.training: self.last[i] = (float(left.pow(2).mean().sqrt()), float((x - z).norm() / x.norm().clamp_min(1e-9)))
            return z.to(h.dtype)


class AdaSNPaint(nn.Module):
    """v24 (card 2026-12-25-split-v24-adasn-decoder): the decoder's AdaSN, with weights of its own; only the style branch is shared with the cleaning AdaSN. A clean signal's frequency features are mixed
    into the target's style: every pass T = I + [1, s] A [1, s]^T / electrodes + U(s_i, s_j) x what the pair still misses of the target's S(f), s = target_s (the cleaning's mirror: that one sees what is left); the result gets
    the group's power, and each feature a learned share of its own. Runs forward, nothing is inverted. Linear in the signal; the weights never see it."""
    def __init__(self, sizes, d_s, passes=8):
        super().__init__(); n = len(sizes); self.sizes, self.passes = list(sizes), int(passes)
        self.A, self.U = (nn.Parameter(torch.zeros(n, d_s + 1, d_s + 1)) for _ in range(2)); self.b = nn.Parameter(torch.zeros(n)); self.own = nn.Parameter(torch.full((sum(sizes),), .5))   # own: .5 = the target's power per feature in full

    @full_precision
    def maps(self, clean, s, S, live, weight, fs, coords=None):
        """clean: the cleaning AdaSN, for its reading of S(f) into groups (no weights of it). -> (P [B, groups, C, C], log gain [B, D])."""
        with torch.autocast(device_type='cuda', enabled=False):
            C = live.shape[1]; eye = torch.eye(C, device=s.device); keep = (live[:, None, :, None] & live[:, None, None]) | eye.bool(); S = clean._ready(S, live); q, bins, G = clean._picks(weight, fs)
            R = torch.einsum('gf,bfij->bgij', G, S); k = clean._power(R, live); R = R / k.clamp_min(1e-12)[..., None, None]; size = R.pow(2).sum((2, 3), keepdim=True).sqrt().clamp_min(1e-6); u = torch.cat([torch.ones_like(s[..., :1]), s], -1).float() * live[..., None]; P = eye.expand(len(s), len(self.sizes), C, C)
            m = lambda M: torch.einsum('bid,nde,bje->bnij', u, M, u); free = small(m(self.A) / live.sum(1).clamp_min(1)[:, None, None, None]); U = (m(self.U) / s.shape[-1] ** .5 + self.b[None, :, None, None]).clamp(-.9, 3)
            P = P * live[:, None, :, None]
            for _ in range(self.passes):
                P = ((eye + free + U * (R - P @ P.mT) / size) * keep) @ P
                P = P / (P.pow(2).sum((2, 3)) / live.sum(1)[:, None].clamp_min(1)).clamp_min(1e-12).sqrt()[..., None, None]
            F1 = torch.zeros(q.shape[0], N_BINS, device=s.device).index_add_(1, bins, q); p = torch.einsum('df,bfii->bd', F1, S) / live.sum(1)[:, None].clamp_min(1)
            p = p / torch.stack([x.mean(1) for x in p.split(self.sizes, 1)], 1).repeat_interleave(torch.tensor(self.sizes, device=s.device), 1).clamp_min(1e-12); n = torch.tensor(self.sizes, device=s.device)
            return P * (k / n)[..., None, None].sqrt(), (self.own * p.clamp_min(1e-6).log()).clamp(-3, 3)

    def apply_to(self, y, P, gain, synth, stride):
        """y [B, C, N, D] a clean signal's features -> its patches in the target's style, consistent where they overlap."""
        with torch.autocast(device_type='cuda', enabled=False):
            y = y.float() * gain[:, None, None].exp(); y = torch.cat([torch.einsum('bij,bjnd->bind', P[:, g], p) for g, p in enumerate(y.split(self.sizes, -1))], -1) @ synth
            L = y.shape[-1]; h = torch.hann_window(L, device=y.device).expand(y.shape[-2], L); return (fold_sum(y, stride) / fold_sum(h, stride).clamp_min(.1)).unfold(-1, L, stride)


class AdaSNPaintVector(AdaSNPaint):
    """v25: the painting from target_s alone, one mixing with weights of its own."""
    def __init__(self, sizes, places): nn.Module.__init__(self); self.sizes = list(sizes); self.mix = VectorMix(sizes, places, False)

    @full_precision
    def maps(self, clean, s, S, live, weight, fs, coords=None):
        with torch.autocast(device_type='cuda', enabled=False): return self.mix(s, coords, live)


def cycle_loss(W, g, P, gp, clean, S, live, weight, fs):
    """The painting's own goal: a recording cleaned and painted with its own target_s is itself again. Error over the raw power, per group; W and g (the cleaning) get no gradient."""
    with torch.autocast(device_type='cuda', enabled=False):
        R = clean._ready_groups(S, live, weight, fs); M = P @ W.detach(); gd = torch.stack([(a + b).exp().mean(1) for a, b in zip(g.detach().split(clean.sizes, 1), gp.split(clean.sizes, 1))], 1)
        E = M * gd[..., None, None] - torch.eye(live.shape[1], device=W.device) * live[:, None, :, None]
        return (torch.einsum('bgij,bgjk,bgik->bg', E, R, E) / torch.diagonal(R, dim1=2, dim2=3).sum(-1).clamp_min(1e-12)).clamp(max=20).mean()


def _selfcheck():
    from model.Split.plugin import XSpecStyle
    torch.manual_seed(0); B, C, D, fs = 3, 12, 100, 200; w, sizes = band_projection(100, D, fs); assert sum(sizes) == D and sizes == [3, 4, 6, 6, 10, 16, 55] and torch.linalg.matrix_rank(w[:, 1:]) >= 98
    br = XSpecStyle(D, 1, 32, 16, 4, 1, n_bands=7, stats=False); a = AdaSN(sizes, 16, 4); X = torch.randn(B, 96, C, C + 4, dtype=torch.complex64) * torch.logspace(0, -2, 96)[None, :, None, None]; S = X @ X.mH; live = torch.ones(B, C, dtype=torch.bool); live[1, 9:] = False; co = torch.randn(B, C, 3) * .05
    W, R, g_, p_ = a.maps(br, S, live, co, w, fs); k = W[0, 2, 0, 0]; assert torch.allclose(W[0, 2], k * torch.eye(C), atol=1e-5)                          # starts as a size per group, no mixing
    for q in (a.A, a.U, a.b, a.g_own): nn.init.normal_(q, std=.1)
    W, R, g_, p_ = a.maps(br, S, live, co, w, fs); assert W[1, :, :9, 9:].abs().max() == 0 and torch.allclose(a._power(R, live), torch.ones(B, 7), atol=1e-4)
    # the covariance that follows from S(f) is the one of the projected signal: a stationary signal with a flat S per band mixture, its patches projected, mixed by W
    M = torch.randn(C, C); T = 400000; f = torch.fft.rfftfreq(T, 1 / fs); x = M @ torch.randn(C, T); Sx = (M @ M.T)[None, None].expand(1, 96, -1, -1).to(torch.complex64); l1 = torch.ones(1, C, dtype=torch.bool); W, R, g_, p_ = a.maps(br, Sx, l1, co[:1], w, fs)
    z = a.apply_to((x.unfold(-1, 100, 50) @ w.T)[None], W)[0]; K = torch.stack([torch.einsum('ind,jnd->ij', p, p) for p in z.split(sizes, -1)]); K = K / torch.diagonal(K, dim1=1, dim2=2).mean(1)[:, None, None]; assert (K - R[0]).abs().max() < .1, float((K - R[0]).abs().max())
    y = a.apply_to((x.unfold(-1, 100, 50) @ w.T)[None], W, gain=g_)[0].pow(2).mean((0, 1)); v = (y / y.mean()) / (p_[0] / p_[0].mean()); assert (v[3:97] / v[3:97].mean() - 1).abs().max() < .15, v   # each feature's power left, too
    y = torch.randn(B, C, 5, D); h = torch.zeros(B, C, 5, dtype=torch.bool); h[0, 2, 3] = True; y2 = y.clone(); y2[0, 2, 3] = 9; W, R, g_, p_ = a.maps(br, S, live, co, w, fs); assert torch.equal(a.apply_to(y, W, h), a.apply_to(y2, W, h))   # a hidden patch reaches no other electrode
    l = a.white_loss(R, live, p_); l.backward(); assert float(l) > 0 and all(q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0 for q in (a.A, a.U, a.b, a.g_own)) and br.out.weight.grad.abs().sum() > 0
    assert float(a.white_loss(torch.eye(C).expand(B, 7, C, C) * live[:, None, :, None], live)) < 1e-4; print('AdaSN OK')


if __name__ == '__main__':
    _selfcheck()
