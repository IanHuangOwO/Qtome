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


def token_score(g, V, lam):
    """g [B, N, 64, S] gains (per-window z-scored input) -> [B, 64, N]: per token the largest over qlets of the excess variance at the channel
    (components whose variance, averaged over SMOOTH patches, exceeds calibration) over the channel's calibrated variance."""
    a = torch.as_tensor(g, dtype=torch.float64).permute(0, 3, 1, 2)                        # [B, S, N, C]
    B, S, N, C = a.shape
    p2 = torch.einsum('bsnc,sci->bsni', a, V).pow(2)                                          # [B, S, N, I]: power along each calibrated direction
    p2 = torch.nn.functional.avg_pool1d(p2.permute(0, 1, 3, 2).reshape(-1, 1, N), SMOOTH, 1, SMOOTH // 2,
                                        count_include_pad=False).reshape(B, S, -1, N).permute(0, 1, 3, 2)
    exc = (p2 / lam[None, :, None] - 1).clamp(min=0) * lam[None, :, None]                     # excess variance per direction
    num = torch.einsum('bsni,sci->bsnc', exc, V.pow(2)); den = torch.einsum('si,sci->sc', lam, V.pow(2))
    return (num / den[None, :, None]).amax(1).permute(0, 2, 1)                              # [B, C, N]


def gains64(model, x, coords, t, valid):
    """The 64-slot gains of a batch of model inputs (missing slots imputed), [B, N, 64, S]."""
    ext = AtomExtractor(model, list(range(x.shape[1]))).eval(); dev = next(model.parameters()).device
    with torch.no_grad():
        return ext(x.to(dev), coords.to(dev), t.to(dev), valid.to(dev), impute_missing=True).double().cpu()


def calibration(model, config, numbers_dir):
    """-> (V [S, 64, 64], lam [S, 64], cutoff), cached."""
    path = os.path.join(numbers_dir, 'gain_asr.npz')
    if os.path.exists(path):
        z = np.load(path)
        if int(z['windows']) == CAL_WINDOWS and float(z['q']) == Q and int(z['smooth']) == SMOOTH:
            return torch.from_numpy(z['V']), torch.from_numpy(z['lam']), float(z['cutoff'])
    from panels.shared.eval_windows import batches, eval_windows
    ds, idx = eval_windows(config, CAL_WINDOWS)
    G = [gains64(model, x, coords, t, valid) for _, x, coords, t, valid in batches(ds, idx)]
    M = sum(torch.einsum('bncs,bnds->scd', g, g) for g in G) / sum(g.shape[0] * g.shape[1] for g in G)
    lam, V = torch.linalg.eigh(M); lam = lam.clamp(min=lam.amax(1, keepdim=True) * 1e-6)
    s = torch.cat([token_score(g, V, lam).flatten() for g in G]).numpy()
    cut = float(np.percentile(s, Q))
    np.savez(path, V=V.numpy(), lam=lam.numpy(), cutoff=cut, windows=CAL_WINDOWS, q=Q, smooth=SMOOTH, median=float(np.median(s)))
    return V, lam, cut


if __name__ == '__main__':                                       # self-check: calibration-like data scores ~0; a spike along one direction is caught there
    torch.manual_seed(0); S, C = 3, 8
    A = torch.randn(4000, S, C).double(); M = torch.einsum('nsc,nsd->scd', A, A) / len(A); lam, V = torch.linalg.eigh(M)
    g = torch.randn(2, 9, C, S).double()
    base = token_score(g, V, lam)
    g[0, 4, :, 1] += 20 * V[1, :, -1]                             # strong extra variance along qlet 1's top direction at patch 4
    hit = token_score(g, V, lam)
    assert base.shape == (2, C, 9) and hit[0, :, 4].max() > 3 * base.max() and torch.allclose(hit[1], base[1])
    print('gain_asr self-check OK')
