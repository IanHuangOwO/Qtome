"""Fixed eye pattern for card docs/notes/cards/2026-11-19-refill-eye-projection.md, built once per backbone from ICLabel eye components on
recordings in no test panel (Siena, Lee2019_ERP; the ica_def window sample, whose ICA fits are cached).

Gain space: each recording's eye-only signal (what ICLabel's eye components put into the channels) is encoded with the 64 slots imputed;
per qlet the uncentred 64 x 64 second moment of those gains -> the qlets holding SHARE of the eye gain energy, and per chosen qlet its top
RANK eigenvectors V. Channel space (the SSP control): the eye-only signal's 64 x 64 slot covariance (each pair over the recordings that have
both slots) -> its top RANK maps U."""
import os

import numpy as np
import torch

DATASETS = ('Siena', 'Lee2019_ERP')
THR, SHARE, RANK, WINDOWS = 0.8, 0.9, 2, 120


def build(tf, path, log=print):
    from panels.shared import ica_def as D
    from panels.shared.task_filter.tests import _setup, iclabel_clean
    M = torch.zeros(0, dtype=torch.float64); C = np.zeros((64, 64)); N = np.zeros((64, 64)); spec = 0; n_rec = n_eye = 0
    for ds in DATASETS:
        _, chans, sel, encode, _ = _setup(tf, ds); _, idx = D.channels(ds); assert chans == D.channels(ds)[0]
        for f in D.recordings(ds):
            s = D.sample(ds, f, idx, WINDOWS)
            if s is None:
                continue
            x = s[0]; n_rec += 1
            clean, k = iclabel_clean(x.astype(np.float32) * 1e-5, chans, THR, None, None, f'datas/finetune/{ds}/ica_cache', remove=('eye',))
            if k == 0:
                continue
            n_eye += 1; e = x - clean.astype(np.float64) * 1e5                                         # the eye-only signal, x's units
            for i in range(0, len(e), 96):
                g = encode(e[i:i + 96], True); a = g.as_subclass(torch.Tensor).double()          # [b, N, 64, S]
                m = torch.einsum('bncs,bnds->scd', a, a); M = m if M.numel() == 0 else M + m
                spec = spec + (torch.fft.rfft(g.waves.double(), dim=-1).abs() ** 2 * (a ** 2).sum(2)[..., None]).sum((0, 1))   # [S, F]: each qlet's wave spectrum, weighted by its eye energy
            cov = np.einsum('bct,bdt->cd', e, e) / (e.shape[0] * e.shape[2]); ix = np.ix_(sel, sel)
            C[ix] += cov; N[ix] += 1
            log(f'  {ds} {os.path.basename(f).split("_")[0]}: {k} eye components')
    E = torch.diagonal(M, dim1=1, dim2=2).sum(1)                                                  # [S] eye gain energy per qlet
    order = torch.argsort(E, descending=True); cum = torch.cumsum(E[order], 0) / E.sum()
    chosen = order[:int((cum < SHARE).sum()) + 1]
    lam, V = torch.linalg.eigh(M[chosen]); V = V[..., -RANK:]                                    # [K, 64, RANK]
    held = lam[:, -RANK:].sum(1) / lam.sum(1)
    lamc, U = np.linalg.eigh(np.where(N > 0, C / np.maximum(N, 1), 0.0)); U = U[:, -RANK:]
    L = spec.shape[-1] * 2 - 2; peak = np.fft.rfftfreq(L, 1 / 200)[spec.argmax(-1).numpy()]
    np.savez(path, chosen=chosen.numpy(), V=V.numpy(), held=held.numpy(), energy=E.numpy(), peak_hz=peak, U=U, U_held=lamc[-RANK:].sum() / lamc.sum(),
             slots_covered=(np.diag(N) > 0), recordings=n_rec, with_eye=n_eye, thr=THR, share=SHARE, rank=RANK)
    return np.load(path)


def load(tf, path):
    if not os.path.exists(path):
        build(tf, path)
    return np.load(path)


def project_out(a, V, chosen):
    """a [B, N, 64, S] gains -> the part removed: on each chosen qlet, the gains' projection on its V [K, 64, RANK]."""
    out = torch.zeros_like(a); Vt = torch.as_tensor(V, dtype=a.dtype)
    for j, k in enumerate(chosen):
        out[..., k] = torch.einsum('bnc,cr,dr->bnd', a[..., k], Vt[j], Vt[j])
    return out


if __name__ == '__main__':                                       # self-check: a gain vector along V is removed whole, an orthogonal one is untouched
    torch.manual_seed(0); V = torch.linalg.qr(torch.randn(1, 64, 2).double())[0]
    a = torch.zeros(1, 1, 64, 3).double(); a[0, 0, :, 1] = V[0, :, 0] * 3; a[0, 0, :, 2] = V[0, :, 1]
    w = torch.randn(64).double(); w -= V[0] @ (V[0].T @ w); a[0, 0, :, 0] = w
    r = project_out(a, V, [1])
    assert torch.allclose(r[..., 1], a[..., 1]) and r[..., 0].abs().max() == 0 and r[..., 2].abs().max() == 0
    r = project_out(a + 0 * a, torch.cat([V, V]), [0, 2]); assert r[..., 0].abs().max() < 1e-12 and torch.allclose(r[..., 2], a[..., 2])
    print('eye_template self-check ok')
