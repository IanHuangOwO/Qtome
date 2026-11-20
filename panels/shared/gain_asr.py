"""Gain-ASR (card docs/notes/cards/2026-11-18-gain-asr-detector.md): artifact subspace reconstruction's outlier test inside each qlet. A qlet
is a band filter, so its gain vector over the 64 slots in a patch is that band's topography; a spread-out artifact (a blink in the slow
qlets) is one direction of unusual variance there. Calibration, global per backbone: per qlet the 64 x 64 second moment of its gain
vectors on held-out pretraining windows (64 slots, missing ones imputed) -> eigenvectors V, eigenvalues lam; the cutoff is the 99th
percentile of the token score on the same windows. Cached in <backbone>/pretrain/analysis/gain_asr.npz."""
import os

import numpy as np
import torch

from model.Qlet.head.extractor import AtomExtractor

Q, CAL_WINDOWS, SMOOTH = 99.0, 256, 3


def direction_power(g, V, lam):
    """g [B, N, 64, S] gains -> q [B, S, N, I]: power along each calibrated direction over its calibrated variance, averaged over SMOOTH patches
    (1 = as in calibration; ASR's rule cuts a direction when sqrt(q) > K)."""
    a = torch.as_tensor(g, dtype=torch.float64).permute(0, 3, 1, 2)                        # [B, S, N, C]
    B, S, N, C = a.shape
    p2 = torch.einsum('bsnc,sci->bsni', a, V).pow(2)                                          # [B, S, N, I]: power along each calibrated direction
    p2 = torch.nn.functional.avg_pool1d(p2.permute(0, 1, 3, 2).reshape(-1, 1, N), SMOOTH, 1, SMOOTH // 2,
                                        count_include_pad=False).reshape(B, S, -1, N).permute(0, 1, 3, 2)
    return p2 / lam[None, :, None]


def token_score(g, V, lam):
    """g [B, N, 64, S] gains (per-window z-scored input) -> [B, 64, N]: per token the largest over qlets of the excess variance at the channel
    (components whose variance, averaged over SMOOTH patches, exceeds calibration) over the channel's calibrated variance."""
    exc = (direction_power(g, V, lam) - 1).clamp(min=0) * lam[None, :, None]                 # excess variance per direction
    num = torch.einsum('bsni,sci->bsnc', exc, V.pow(2)); den = torch.einsum('si,sci->sc', lam, V.pow(2))
    return (num / den[None, :, None]).amax(1).permute(0, 2, 1)                              # [B, C, N]


def rec_scale(w):
    """w [B, C, T] one recording's windows -> [B] s_window / s_rec, s_rec = the 25th percentile of the window stds (card
    2026-11-18-refill-then-gain-asr: the panels over-sample artifact windows, so the median would sit on them). Gains of the
    per-window z-scored input times this are in recording-relative units."""
    s = np.asarray(w).std((1, 2))
    return s / np.percentile(s, 25)


def gains64(model, x, coords, t, valid):
    """The 64-slot gains of a batch of model inputs (missing slots imputed), [B, N, 64, S]."""
    ext = AtomExtractor(model, list(range(x.shape[1]))).eval(); dev = next(model.parameters()).device
    with torch.no_grad():
        return ext(x.to(dev), coords.to(dev), t.to(dev), valid.to(dev), impute_missing=True).double().cpu()


def calibration(model, config, numbers_dir, clean=False):
    """-> (V [S, 64, 64], lam [S, 64], cutoff), cached. clean: only the half of the held-out windows with the lowest mean surprise (card
    2026-11-18-refill-then-gain-asr; clean windows have s_window / s_rec near 1, so their z-scored gains stand for recording-relative ones)."""
    path = os.path.join(numbers_dir, 'gain_asr_clean.npz' if clean else 'gain_asr.npz')
    if os.path.exists(path):
        z = np.load(path)
        if int(z['windows']) == CAL_WINDOWS and float(z['q']) == Q and int(z['smooth']) == SMOOTH and (not clean or 'mu' in z):
            return torch.from_numpy(z['V']), torch.from_numpy(z['lam']), float(z['cutoff'])
    from panels.shared.eval_windows import batches, eval_windows
    from panels.shared.surprise import token_surprise
    ds, idx = eval_windows(config, CAL_WINDOWS)
    G, S_ = [], []
    for _, x, coords, t, valid in batches(ds, idx):
        G.append(gains64(model, x, coords, t, valid))
        if clean:
            S_.append(token_surprise(model, x, coords, valid).flatten(1).nanmean(1))
    if clean:
        keep = torch.cat(S_) <= torch.cat(S_).median(); i = 0; G_ = []
        for g in G:
            G_.append(g[keep[i:i + len(g)]]); i += len(g)
        G = [g for g in G_ if len(g)]
    M = sum(torch.einsum('bncs,bnds->scd', g, g) for g in G) / sum(g.shape[0] * g.shape[1] for g in G)
    lam, V = torch.linalg.eigh(M); lam = lam.clamp(min=lam.amax(1, keepdim=True) * 1e-6)
    s = torch.cat([token_score(g, V, lam).flatten() for g in G]).numpy()
    cut = float(np.percentile(s, Q)); extra = {}
    if clean:                                                    # ASR's rule: per qlet direction, the mean and SD of its smoothed RMS ratio sqrt(q) on the clean patches
        r = torch.cat([direction_power(g, V, lam).sqrt().permute(0, 2, 1, 3).flatten(0, 1) for g in G])     # [patches, S, I]
        extra = dict(mu=r.mean(0).numpy(), sd=r.std(0).numpy())
    np.savez(path, V=V.numpy(), lam=lam.numpy(), cutoff=cut, windows=CAL_WINDOWS, q=Q, smooth=SMOOTH, median=float(np.median(s)), **extra)
    return V, lam, cut


def asr_limits(model, config, numbers_dir, K):
    """ASR's cut threshold per qlet direction on the clean calibration, [S, I]: a direction is cut where sqrt(q) > mu + K x sd
    (card 2026-11-18-refill-then-gain-asr; a plain sqrt(q) > K fired on 98% of clean patches through the low-variance directions)."""
    calibration(model, config, numbers_dir, clean=True)
    z = np.load(os.path.join(numbers_dir, 'gain_asr_clean.npz'))
    return torch.from_numpy(z['mu'] + K * z['sd'])


if __name__ == '__main__':                                       # self-check: calibration-like data scores ~0; a spike along one direction is caught there
    torch.manual_seed(0); S, C = 3, 8
    A = torch.randn(4000, S, C).double(); M = torch.einsum('nsc,nsd->scd', A, A) / len(A); lam, V = torch.linalg.eigh(M)
    g = torch.randn(2, 9, C, S).double()
    base = token_score(g, V, lam)
    g[0, 4, :, 1] += 20 * V[1, :, -1]                             # strong extra variance along qlet 1's top direction at patch 4
    hit = token_score(g, V, lam)
    assert base.shape == (2, C, 9) and hit[0, :, 4].max() > 3 * base.max() and torch.allclose(hit[1], base[1])
    print('gain_asr self-check OK')
