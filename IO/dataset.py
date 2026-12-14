import os
import json
import random
import re
import zlib
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Optional, Tuple, Callable, Any

from IO.channels import NON_EEG_CHANNELS, channel_xyz, get_standard_coords, idw_matrix, resolve_target_channels
from IO.preprocessing import build_normalizer_from_config, cache_suffix, n_windows, window_continuous_signal
from IO.checks import sanity_check_base, sanity_check_wrapper
from IO.masking import build_masking_strategy_from_config
from IO.wrappers import FinetuneDataset, PretrainDataset

# --- Base Dataset ---

# pretrain: a channel with std below this x the subject's median channel std is treated as padding. 0.10 catches
# dead electrodes and the recording reference (e.g. Cz in the Tsinghua SSVEP sets, mastoids): 309 subject-channels
# over the corpus on 2026-09-26, versus 88 at 0.05 (only the near-zero ones).
FLAT_RATIO = 0.10


def channel_stats(cache_path, data):
    """Per native channel (n, sum, sum of squares) over every trial and sample of a compiled subject file, float64, stored once in
    <dataset>/cache_stats/<file>.npz (recomputed when the file's size or mtime changes; written atomically, so parallel jobs are safe). The
    per-recording z-score combines them over whichever channels it uses, without reading the data again."""
    d_cache, name = os.path.split(cache_path)                                  # beside the cache folder, not in it: code globs cache/*_fs200*.npz
    folder = os.path.join(os.path.dirname(d_cache), 'cache_stats'); os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name); st = os.stat(cache_path); key = np.array([st.st_size, st.st_mtime_ns], np.int64)
    if os.path.exists(path):
        try:
            with np.load(path) as z:
                if np.array_equal(z['key'], key):
                    return z['n'], z['s'], z['ss']
        except Exception:
            pass
    d = np.asarray(data, np.float64)
    n = np.full(d.shape[1], d.shape[0] * d.shape[2], np.float64); s = d.sum((0, 2)); ss = np.square(d).sum((0, 2))
    tmp = f'{path}.{os.getpid()}.tmp.npz'; np.savez(tmp, key=key, n=n, s=s, ss=ss); os.replace(tmp, path)
    return n, s, ss


EA_SHRINK = 0.05   # card 2026-12-09-recording-ea: R -> (1 - a) R + a mean-eigenvalue I, so rank-deficient (average-referenced, bridged,
                   # interpolated) recordings are amplified at most 1 / sqrt(a) ~ 4.5x in their null direction


def channel_cov(cache_path, data):
    """Per native channel (n, sum [C], cross-products [C, C]) over every trial and sample of a compiled subject file, float64, stored once in
    <dataset>/cache_stats/<file>.cov.npz (same key and atomic write as channel_stats)."""
    d_cache, name = os.path.split(cache_path)
    folder = os.path.join(os.path.dirname(d_cache), 'cache_stats'); os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name[:-4] + '.cov.npz'); st = os.stat(cache_path); key = np.array([st.st_size, st.st_mtime_ns], np.int64)
    if os.path.exists(path):
        try:
            with np.load(path) as z:
                if np.array_equal(z['key'], key):
                    return float(z['n']), z['s'], z['xx']
        except Exception:
            pass
    d = np.asarray(data, np.float64); n = float(d.shape[0] * d.shape[2])
    s = d.sum((0, 2)); xx = np.einsum('nct,ndt->cd', d, d)
    tmp = f'{path}.{os.getpid()}.tmp.npz'; np.savez(tmp, key=key, n=n, s=s, xx=xx); os.replace(tmp, path)
    return n, s, xx


def euclidean_whitener(n, s, xx, A):
    """Euclidean alignment (He and Wu 2019) for one recording: A [k, C] maps the native channels to the k channels the dataset keeps (a
    selection, or the > 64-channel interpolation). Returns (mu [k], W [k, k]) with W = R_shrunk^(-1/2), R the covariance of A x."""
    mu = s / n; C = xx / n - np.outer(mu, mu)
    R = A @ C @ A.T; R = (1 - EA_SHRINK) * R + EA_SHRINK * np.trace(R) / len(R) * np.eye(len(R))
    ev, V = np.linalg.eigh(R); ev = np.clip(ev, 1e-12 * ev.max(), None)
    return A @ mu, (V / np.sqrt(ev)) @ V.T


REF_LAMBDA_M = 0.153   # card 2026-12-09-recolour: the corpus mean channel correlation against template distance fits exp(-d / 15.3 cm)
                       # (46 notched datasets, within 0.03 up to 15 cm; docs/files/2026-12-09-recolour/fit_lambda.py)


def reference_colour(coords):
    """R_ref^(1/2) for channels at coords [k, 3] (m), R_ref = exp(-distance / REF_LAMBDA_M): trial_rc maps every recording to this one
    covariance (x' = R_ref^(1/2) R^(-1/2) x), so subjects share the corpus' average scalp geometry instead of their own."""
    D = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    ev, V = np.linalg.eigh(np.exp(-D / REF_LAMBDA_M)); ev = np.clip(ev, 0, None)
    return (V * np.sqrt(ev)) @ V.T


SPEC_EDGES = (1, 2, 4, 6, 8, 10, 13, 20, 45)   # card 2026-12-10-style-content-decoder: 8 bands of the spectral style
SPEC_REF = (0.247, 0.237, 0.082, 0.05, 0.046, 0.066, 0.066, 0.085)   # corpus median 8-band power shape (276 notched pretrain files, raw
                                                                     # channels; docs/files/2026-12-10-style-content-decoder/prep_checks.md)
SPEC_CLAMP = 4.0   # gains limited to [1/4, 4]: 0.9% of channel-band gains of the corpus fall outside


def spectral_gain(x, fs):
    """Spectral style of one recording / subject: x [n, C, T] (real channels and samples only) -> per-channel gain g [C, 8] that takes the
    channel's mean 8-band power shape (each band's power over the 1-45 Hz total) to SPEC_REF, sqrt(ref / own), clamped."""
    x = torch.as_tensor(x, dtype=torch.float64)
    f = torch.fft.rfftfreq(x.shape[-1], 1 / fs); P = torch.fft.rfft(x * torch.hann_window(x.shape[-1], dtype=x.dtype), dim=-1).abs().pow(2).mean(0)
    bp = torch.stack([P[:, (f >= lo) & (f < hi)].sum(-1) for lo, hi in zip(SPEC_EDGES[:-1], SPEC_EDGES[1:])], -1)        # [C, 8]
    shape = bp / bp.sum(-1, keepdim=True).clamp_min(1e-30)
    return (torch.tensor(SPEC_REF, dtype=x.dtype) / shape.clamp_min(1e-30)).sqrt().clamp(1 / SPEC_CLAMP, SPEC_CLAMP)


def sandwich(M, S):
    """M [k, k'], S [..., k', k'] -> M S M^T [..., k, k] (matmul: a three-operand np.einsum runs as one naive loop, ~k^4 per slice; it was
    98% of the dataset build, docs/files/2026-12-12-load-profile/profile.txt)."""
    return M @ S @ M.T


def diag_sandwich(M, S):
    """M [k, k'], S [F, k', k'] -> diag(M S_f M^T) per f, as [k, F] (einsum 'cd,fde,ce->cf' by matmul)."""
    return ((M @ S) * M).sum(-1).T


def channel_band_cov(cache_path, data, fs):
    """Per band of SPEC_EDGES the channels' cross-spectrum [8, C, C] (Hann-windowed rfft of every row, summed over the band's bins and the rows),
    float64, over every row of a compiled subject file; stored once in <dataset>/cache_stats/<file>.bandcov.npz (key and atomic write as
    channel_cov). diag(M S_b M^T) is band b's power of the mixed channels M x: the spectral style of any spatial transform of the recording."""
    d_cache, name = os.path.split(cache_path)
    folder = os.path.join(os.path.dirname(d_cache), 'cache_stats'); os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name[:-4] + '.bandcov.npz'); st = os.stat(cache_path); key = np.array([st.st_size, st.st_mtime_ns], np.int64)
    if os.path.exists(path):
        try:
            with np.load(path) as z:
                if np.array_equal(z['key'], key):
                    return z['S']
        except Exception:
            pass
    T = data.shape[-1]; f = np.fft.rfftfreq(T, 1 / fs); S = np.zeros((len(SPEC_EDGES) - 1, data.shape[1], data.shape[1]))
    for i in range(0, len(data), 64):
        X = np.fft.rfft(np.asarray(data[i:i + 64], np.float64) * np.hanning(T), axis=-1)
        for b, (lo, hi) in enumerate(zip(SPEC_EDGES[:-1], SPEC_EDGES[1:])):
            Xb = X[..., (f >= lo) & (f < hi)]; S[b] += np.einsum('ncf,ndf->cd', Xb, Xb.conj()).real
    tmp = f'{path}.{os.getpid()}.tmp.npz'; np.savez(tmp, key=key, S=S); os.replace(tmp, path)
    return S


def gain_from_bandpower(bp):
    """bp [C, 8] band powers -> per-channel gain [C, 8] to SPEC_REF's shape, sqrt(ref / own shape), clamped (spectral_gain's rule)."""
    bp = np.asarray(bp, np.float64); shape = bp / np.clip(bp.sum(-1, keepdims=True), 1e-30, None)
    return np.clip(np.sqrt(np.asarray(SPEC_REF) / np.clip(shape, 1e-30, None)), 1 / SPEC_CLAMP, SPEC_CLAMP)


CMN_L, CMN_CAP, CMN_HI = 34, 4.0, 95   # card 2026-12-12-split-v6-cmn (option A of 2026-12-11-cepstral-norm): lifter 34 DCT coefficients over
CMN_FREQS = np.arange(CMN_HI + 1, dtype=np.float64)   # 1-95 Hz, the shape gain clipped to [1/4, 4], the level gain unbounded; 1 Hz bins 0-95


def channel_xspec(cache_path, data, fs):
    """Cepstral mean normalisation's spectrum: the channels' cross-spectrum on 1 Hz bins 0-95 Hz [96, C, C] (real part; Hann rfft of every row,
    bins summed to the nearest whole Hz), each row weighted by 1 / its total 1-95 Hz power over the channels and the sum divided by the weights:
    diag(M S M^T) is the weighted mean power of the mixed channels M x, for any M. Stored once in <dataset>/cache_stats/<file>.xspec.npz
    (key and atomic write as channel_cov). shortcut: the weights come from the raw rows, not the whitened ones (cmn_v6.py's test)."""
    d_cache, name = os.path.split(cache_path)
    folder = os.path.join(os.path.dirname(d_cache), 'cache_stats'); os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name[:-4] + '.xspec.npz'); st = os.stat(cache_path); key = np.array([st.st_size, st.st_mtime_ns], np.int64)
    if os.path.exists(path):
        try:
            with np.load(path) as z:
                if np.array_equal(z['key'], key):
                    return z['S'].astype(np.float64)
        except Exception:
            pass
    T = data.shape[-1]; k = np.round(np.fft.rfftfreq(T, 1 / fs)).astype(int); band = (k >= 1) & (k <= CMN_HI)
    S = np.zeros((CMN_HI + 1, data.shape[1], data.shape[1])); wsum = 0.0
    for i in range(0, len(data), 64):
        X = np.fft.rfft(np.asarray(data[i:i + 64], np.float64) * np.hanning(T), axis=-1)
        tot = (np.abs(X[..., band]) ** 2).sum((1, 2)); w = np.where(tot > 0, 1 / np.where(tot > 0, tot, 1), 0.0); wsum += w.sum()
        for b in range(CMN_HI + 1):
            Xb = X[..., k == b]; S[b] += np.einsum('ncf,ndf->cd', Xb * w[:, None, None], Xb.conj()).real
    S /= max(wsum, 1e-300)
    tmp = f'{path}.{os.getpid()}.tmp.npz'; np.savez(tmp, key=key, S=S.astype(np.float32)); os.replace(tmp, path)
    return S.astype(np.float32).astype(np.float64)   # the value a later load returns


def cmn_gain(logp, ref):
    """logp [C, 96] log power of whitened channels on CMN_FREQS, ref [96] the dataset's reference -> zero-phase gain [C, 96] on CMN_FREQS:
    d = logp - ref, its level (mean over 1-95 Hz) taken out unbounded, the shape kept to its first CMN_L DCT coefficients and clipped."""
    from scipy.fft import dct, idct
    d = logp[:, 1:] - ref[1:]; lvl = d.mean(-1, keepdims=True)
    c = dct(d - lvl, type=2, norm='ortho', axis=-1); c[:, CMN_L:] = 0
    g = np.empty_like(logp, dtype=np.float64)
    g[:, 1:] = np.clip(np.exp(-idct(c, type=2, norm='ortho', axis=-1) / 2), 1 / CMN_CAP, CMN_CAP) * np.exp(-lvl / 2)
    g[:, 0] = g[:, 1]   # held flat below 1 Hz (apply_spectral holds it beyond 95)
    return g


def whitened_logpower(W, S):
    """W [k, k'] a whitener, S [96, k', k'] a cross-spectrum -> log power [k, 96] of W x."""
    return np.log(np.clip(diag_sandwich(W, S), 1e-30, None))


def cmn_style(C, S, ref, ok):
    """v8 style (card 2026-12-12-split-v8-cmn-style): what the CMN input step removes, per channel. C [k, k] covariance, S [96, k, k] CMN
    cross-spectrum (target channels), ref [96] the dataset's reference, ok [k] live channels -> [k, 1 + CMN_L]: the CMN deviation's level and
    its first CMN_L DCT shape coefficients (unclipped) for the live channels whitened among themselves (R^-1/2, as visible_input); dead rows 0."""
    from scipy.fft import dct
    out = np.zeros((len(ok), 1 + CMN_L))
    _, W = euclidean_whitener(1.0, np.zeros(int(ok.sum())), C[np.ix_(ok, ok)], np.eye(int(ok.sum())))
    d = whitened_logpower(W, S[:, ok][:, :, ok])[:, 1:] - ref[1:]; lvl = d.mean(-1, keepdims=True)
    out[ok, 0] = lvl[:, 0]; out[ok, 1:] = dct(d - lvl, type=2, norm='ortho', axis=-1)[:, :CMN_L]
    return out


_CMN_REF = {}


def cmn_reference(cache_path, suffix, fs):
    """The dataset's CMN reference [96]: the median over every compiled file of the dataset with this cache suffix and over their live channels
    (std >= 0.1 x the file's median channel std) of the log power of the channels whitened among themselves. Built from the files, not from a
    run's subjects, so train / val / test use one curve; stored in <dataset>/cache_stats/cmnref_<suffix>.npz, keyed by the files' sizes and
    times. shortcut: a dataset with > 64 channels gets the reference of its native channels, not of the 64 interpolated sites."""
    d_cache = os.path.dirname(cache_path)
    path = os.path.join(os.path.dirname(d_cache), 'cache_stats', f'cmnref_{suffix}.npz')
    if path in _CMN_REF:   # checked once per process: the key below stats every file of the dataset
        return _CMN_REF[path]
    files = sorted(f for f in os.listdir(d_cache) if f.endswith('_' + suffix + '.npz'))
    key = np.array([v for f in files for v in (os.stat(os.path.join(d_cache, f)).st_size, os.stat(os.path.join(d_cache, f)).st_mtime_ns)], np.int64)
    if os.path.exists(path):
        with np.load(path) as z:
            if np.array_equal(z['key'], key):
                _CMN_REF[path] = z['ref']; return z['ref']
    rows = []
    for f in files:
        fp = os.path.join(d_cache, f); data = np.load(fp)['data']
        n, s, xx = channel_cov(fp, data); sd = np.sqrt(np.clip(np.diag(xx / n) - (s / n) ** 2, 0, None))
        live = np.flatnonzero(sd >= 0.1 * np.median(sd[sd > 0])) if (sd > 0).any() else np.array([], int)
        if len(live) < 2:
            continue
        _, W = euclidean_whitener(n, s[live], xx[np.ix_(live, live)], np.eye(len(live)))
        rows.append(whitened_logpower(W, channel_xspec(fp, data, fs)[:, live][:, :, live]))
    ref = np.median(np.concatenate(rows), 0)
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = f'{path}.{os.getpid()}.tmp.npz'; np.savez(tmp, key=key, ref=ref); os.replace(tmp, path)
    _CMN_REF[path] = ref
    return ref


def style_features(C, S, ok):
    """The recording's style per channel (card 2026-12-10-style-encoder-v2): C [k, k] covariance and S [8, k, k] band cross-spectra of the
    target's channels, ok [k] the non-dead ones -> (features [k, 11], correlation [k, k]). Features: log level relative to the recording's mean
    channel, the 8-band log shape (log band power minus its log sum), the 1/f slope and relative offset of log band power against log band centre."""
    d = np.clip(np.diag(C), 1e-30, None); lev = np.log(d); lev = lev - lev[ok].mean()
    bp = np.log(np.clip(np.einsum('bcc->cb', S), 1e-30, None)); shape = bp - np.log(np.exp(bp).sum(-1, keepdims=True))
    lc = np.log([(a + b) / 2 for a, b in zip(SPEC_EDGES[:-1], SPEC_EDGES[1:])]); A = np.stack([lc, np.ones_like(lc)], 1)
    slope, off = np.linalg.lstsq(A, bp.T, rcond=None)[0]; off = off - off[ok].mean()
    corr = C / np.sqrt(np.outer(d, d))
    return np.concatenate([lev[:, None], shape, slope[:, None], off[:, None]], 1), corr


def apply_spectral(x, g, fs, inverse=False, freqs=None):
    """x [n, C, T] times each channel's zero-phase gain curve (g [C, 8] at the band centres, or [C, len(freqs)] at freqs, linear in between,
    flat beyond the end points), 1 / curve with inverse; FFT over the trial zero-padded to 2T, so the filter's tail spills into the padding instead of wrapping round."""
    x = torch.as_tensor(x); T = x.shape[-1]; f = torch.fft.rfftfreq(2 * T, 1 / fs, dtype=torch.float64)
    mid = torch.tensor([(a + b) / 2 for a, b in zip(SPEC_EDGES[:-1], SPEC_EDGES[1:])] if freqs is None else freqs, dtype=torch.float64)
    G = torch.stack([torch.from_numpy(np.interp(f.numpy(), mid.numpy(), gc.numpy())) for gc in torch.as_tensor(g, dtype=torch.float64)])
    G = 1 / G if inverse else G
    X = torch.fft.rfft(torch.cat([x.double(), torch.zeros_like(x, dtype=torch.float64)], -1), dim=-1) * G
    return torch.fft.irfft(X, 2 * T, dim=-1)[..., :T].to(x.dtype)


def visible_input(raw, hid, vis, patch_len, patch_stride, span=None):
    """Card 2026-12-10-remix-decoder: the model input of trial_visspec2raw. raw [Nc, T] the window on the slots (raw, unnormalised); hid [Nc, N]
    bool the hidden tokens (None = none: then equal to the trial_easpec input); vis = (live slots [k], R [k, k], S [8, k, k], fs) of the
    recording (trial_viscmn2raw: S [96, k, k] the CMN cross-spectrum, and a fifth item, the dataset's CMN reference [96]); span = (start, end) of the window's real samples (EEGDataset.row_valid_start / _end): as in trial_easpec the whole window,
    zero padding included, is whitened, filtered and z-scored, then the padding is set back to 0 (window_continuous_signal). Per patch, its visible live channels are whitened among themselves over the whole window (R_VV^-1/2, 5% shrinkage), get the
    spectral step (gains from W S_VV W) and the per-trial z-score over them; that patch's tokens are taken from it. Hidden and padded tokens 0.
    -> x [Nc, N, L]. Every caller (PretrainDataset, the eval scripts) passes the mask it actually applies."""
    from IO.preprocessing import slice_patches
    slots, R, S, fs = vis[:4]; ref = vis[4] if len(vis) > 4 else None; Nc, T = raw.shape; a, b = (0, T) if span is None else (int(span[0]), int(span[1]))
    N = (T - patch_len) // patch_stride + 1
    x = torch.zeros(Nc, N, patch_len)
    h = torch.zeros(len(slots), N, dtype=torch.bool) if hid is None else hid[slots].bool()
    for pat in torch.unique(h.T, dim=0):                                     # one distinct hidden set per group of patches
        cols = (h.T == pat).all(1); vi = (~pat).nonzero().flatten()
        if len(vi) == 0:
            continue
        Rv = R[vi][:, vi].double().numpy(); _, W = euclidean_whitener(1.0, np.zeros(len(vi)), Rv, np.eye(len(vi)))
        xw = torch.einsum('cd,dt->ct', torch.from_numpy(W), raw[slots[vi]].double())
        Sv = S[:, vi][:, :, vi].double().numpy()
        if ref is None:
            xw = apply_spectral(xw[None], gain_from_bandpower(diag_sandwich(W, Sv)), fs)[0].numpy()
        else:   # card 2026-12-12-split-v6-cmn
            xw = apply_spectral(xw[None], cmn_gain(whitened_logpower(W, Sv), ref), fs, freqs=CMN_FREQS)[0].numpy()
        full = torch.zeros(len(vi), T); full[:, a:b] = torch.from_numpy((xw - xw.mean()) / (xw.std() + 1e-8))[:, a:b].float()   # Normalizer._normalize
        p = slice_patches(full, patch_len, patch_stride)[0]                  # [kv, N, L]
        x[slots[vi][:, None], cols.nonzero().flatten()[None]] = p[:, cols]
    return x


def _selfcheck_spectral():
    g0 = torch.Generator().manual_seed(0); t = torch.arange(1000) / 200
    x = torch.randn(30, 3, 1000, generator=g0, dtype=torch.float64) + 3 * torch.sin(2 * np.pi * 10 * t)       # strong alpha on every channel
    g = spectral_gain(x, 200); y = apply_spectral(x, g, 200)
    off = lambda s: (spectral_gain(s, 200).log().abs().mean())                                                  # 0 = SPEC_REF's shape
    assert off(y) < 0.5 * off(x), (off(x), off(y))
    assert torch.allclose(apply_spectral(x, torch.ones(3, 8), 200), x, atol=1e-10)                             # unit gain = identity
    back = apply_spectral(y, g, 200, inverse=True)                                                              # edges: tails cut at T
    err = (back - x).pow(2).mean() / x.pow(2).mean(); mid = (back - x)[..., 200:800].pow(2).mean() / x.pow(2).mean()
    assert err < 0.02 and mid < 1e-3, (float(err), float(mid))


def _selfcheck_cmn():
    rng = np.random.default_rng(0); f = CMN_FREQS
    ref = -np.log1p(f / 10); logp = np.stack([ref, ref + 0.5, ref - 0.3 * np.log1p(f)])          # same / level only / tilted
    g = cmn_gain(logp, ref)
    assert np.allclose(g[0], 1) and np.allclose(g[1], np.exp(-0.25)), g[:2, :3]                  # level only: one unbounded factor
    res = logp[2, 1:] + 2 * np.log(g[2, 1:]) - ref[1:]; assert res.std() < 0.05, res.std()                 # tilt flattened
    x = rng.normal(size=(40, 3, 1000)); x[:, 1] *= 3
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, 'cache')); fp = os.path.join(d, 'cache', 's1_fs200_x.npz'); np.savez(fp, data=x)
        S = channel_xspec(fp, x, 200); assert np.allclose(S, channel_xspec(fp, x, 200))           # stored == computed
        P = np.einsum('fcc->cf', S); assert 7 < P[1, 1:].mean() / P[0, 1:].mean() < 11              # channel 1 has 9x the power
        r = cmn_reference(fp, 'fs200_x', 200); assert r.shape == (96,) and np.isfinite(r).all()


def _selfcheck_whitener():
    rng = np.random.default_rng(0); x = rng.normal(size=(30, 6, 400)); x[:, 0] *= 5; x[:, 1] += x[:, 0]; x -= x.mean(1, keepdims=True)  # avg ref
    n, s, xx = float(30 * 400), x.sum((0, 2)), np.einsum('nct,ndt->cd', x, x)
    mu, W = euclidean_whitener(n, s, xx, np.eye(6)); y = np.einsum('cd,ndt->nct', W, x - mu[:, None])
    R = np.einsum('nct,ndt->cd', y, y) / n
    assert np.isfinite(y).all() and np.abs(y).max() < 50 and np.abs(np.diag(R)[:6] - 1).max() < 0.8, np.diag(R)
    x = np.einsum('cd,ndt->nct', np.eye(6) + 0.3 * rng.normal(size=(6, 6)), rng.normal(size=(30, 6, 400)))   # mixed, well conditioned (shrinkage ~ exact)
    n, s, xx = float(30 * 400), x.sum((0, 2)), np.einsum('nct,ndt->cd', x, x)
    coords = rng.normal(size=(6, 3)) * 0.05; Rr = reference_colour(coords)
    mu, W = euclidean_whitener(n, s, xx, np.eye(6)); y = np.einsum('cd,ndt->nct', Rr @ W, x - mu[:, None])
    R = np.einsum('nct,ndt->cd', y, y) / n; Rref = Rr @ Rr
    assert np.allclose(Rref, np.exp(-np.linalg.norm(coords[:, None] - coords[None], axis=-1) / REF_LAMBDA_M), atol=1e-6)
    assert np.abs(R - Rref).max() < 0.1, np.abs(R - Rref).max()   # re-coloured covariance = the reference (up to the 5% shrinkage)


class _MappedNpz:
    """A compiled subject file with its 'data' array memory-mapped when the .npz stores it uncompressed (cache_dataset.py's np.savez): indexing
    the rows a run keeps reads only those rows (tiny keeps 5%), the per-file stats come from cache_stats. Other arrays load normally; a
    compressed member falls back to np.load."""
    def __init__(self, path):
        import zipfile
        self._z = np.load(path); self.data = None
        with zipfile.ZipFile(path) as zf:
            info = zf.getinfo('data.npy')
            if info.compress_type == zipfile.ZIP_STORED:
                with open(path, 'rb') as f:
                    f.seek(info.header_offset); h = f.read(30)
                    start = info.header_offset + 30 + int.from_bytes(h[26:28], 'little') + int.from_bytes(h[28:30], 'little')
                    f.seek(start); version = np.lib.format.read_magic(f)
                    shape, fortran, dtype = np.lib.format._read_array_header(f, version)
                    if not fortran:
                        self.data = np.memmap(path, dtype=dtype, mode='r', offset=f.tell(), shape=shape)

    def __getitem__(self, k):
        return self.data if k == 'data' and self.data is not None else self._z[k]

    def __contains__(self, k):
        return k in self._z.files


class EEGDataset(Dataset):
    """
    Loads EEG data from multiple subjects/datasets into one tensor on the canonical channel slots. When assemble_trials=True
    (pretrain), each trial's real content is cut into non-overlapping windows of assembly_params['window_length']
    (window_continuous_signal), never splicing two trials.
    """
    def __init__(
        self,
        config: Dict,
        loading_tasks: List[Dict[str, Any]],
        desired_channels: List[str],
        assemble_trials: bool = False,
        assembly_params: Optional[Dict] = None
    ):
        self.config = config
        self.channel_names = desired_channels
        self.Nc = len(desired_channels)
        # Channel layout (docs/notes/decisions/0023-real-channel-coordinates.md): every EEG channel of the dataset is kept, canonical-name channels on their
        # slot, the others in free slots; > Nc channels are reduced to the canonical sites. Coordinates: MNE's template
        # position for each channel name (channel_xyz).
        self._plans = {}
        self.assemble_trials = assemble_trials
        self.assembly_params = assembly_params or {}

        all_data_chunks: List[torch.Tensor] = []
        all_target_chunks: List[Optional[torch.Tensor]] = []   # trial_ea2raw / trial_raw2rc only: the reconstruction target, else None
        self.all_vis: List[Optional[tuple]] = []               # trial_visspec2raw only: per task (live slots [k], R [k, k], S [8, k, k], fs) in the raw channel space
        self.all_style: List[Optional[tuple]] = []             # trial_easpec2raw only: per task (features [Nc, 11], correlation [Nc, Nc]) of the recording
        all_label_chunks: List[torch.Tensor] = []
        all_subject_chunks: List[torch.Tensor] = []
        all_dataset_names: List[str] = []
        all_coords: List[torch.Tensor] = []
        all_valid_channels: List[torch.Tensor] = []  # per-task [Nc] bool, True = real (not zero-padded) channel
        all_named_slots: List[torch.Tensor] = []     # per-task [Nc] bool, True = the slot holds its canonical-name channel
        all_valid_length: List[int] = []             # per-task original T, before cross-subject max_T padding
        all_row_valid_start: List[torch.Tensor] = []  # per-task [N_rows] real-content start, per row
        all_row_valid_end: List[torch.Tensor] = []    # per-task [N_rows] real-content end, per row

        print(f"Loading {len(loading_tasks)} subject-dataset tasks... (assembly={'on' if assemble_trials else 'off'})")
        for task in loading_tasks:
            try:
                result = self._load_task(task, desired_channels)
            except Exception as e:
                print(f"Failed to load Subject {task.get('subject_id')} ({task.get('dataset_name')}): {e}")
                continue
            if result is None:
                continue

            all_data_chunks.append(result['data'])
            all_target_chunks.append(result.get('target'))
            self.all_style.append(result.get('style'))
            self.all_vis.append(result.get('vis'))
            all_label_chunks.append(result['labels'])
            all_subject_chunks.append(torch.full((len(result['data']),), int(result['subject_id']), dtype=torch.long))
            all_dataset_names.extend([result['dataset_name']] * len(result['data']))
            all_coords.append(result['coords'])
            all_valid_channels.append(result['valid_channels'])
            all_named_slots.append(result['named_slots'])
            all_valid_length.append(result['valid_length'])
            all_row_valid_start.append(result['row_valid_start'])
            all_row_valid_end.append(result['row_valid_end'])

        if not all_data_chunks:
            raise RuntimeError("No datasets were loaded successfully.")

        # Standardize temporal length across all subjects
        max_T = max(d.shape[-1] for d in all_data_chunks)
        standardized = []
        for d in all_data_chunks:
            if d.shape[-1] < max_T:
                pad = torch.zeros((d.shape[0], d.shape[1], max_T - d.shape[-1]), dtype=d.dtype)
                d = torch.cat([d, pad], dim=-1)
            standardized.append(d)

        self.data = torch.cat(standardized)
        # trial_ea2raw / trial_raw2rc: the signal the pretrain loss reconstructs (raw / re-coloured, per-trial z-scored), row for row with self.data; None otherwise
        self.target = (torch.cat([torch.nn.functional.pad(d, (0, max_T - d.shape[-1])) for d in all_target_chunks])
                       if all_target_chunks and all_target_chunks[0] is not None else None)
        self.labels = torch.cat(all_label_chunks)
        self.subject_data = torch.cat(all_subject_chunks)
        self.dataset_names = all_dataset_names
        self.all_coords = all_coords
        self.all_valid_channels = all_valid_channels
        # Which valid slots hold the channel their canonical name says (a non-canonical channel sits in a free slot). Name-based logic (channel subsampler, backbone_eval's motor-3 ->
        # bci-22 test) reads only these.
        self.all_named_slots = all_named_slots
        self.all_valid_length = all_valid_length
        # Per-ROW (not per-task, unlike all_valid_length above): indexed the same way
        # self.labels/self.data rows are, since real-content bounds vary WITHIN a task
        # (an assembled window's tail pad, or an event-anchored trial's own pre/post pad
        # near a recording edge). data[:, :, row_valid_start[i]:row_valid_end[i]] is real
        # content for row i; everything outside is zero pad. Used by PretrainDataset to
        # keep masking from picking patches out of padded content.
        self.row_valid_start = torch.cat(all_row_valid_start)
        self.row_valid_end = torch.cat(all_row_valid_end)

        self.trial_to_coords_idx = []
        for i, d in enumerate(standardized):
            self.trial_to_coords_idx.extend([i] * d.shape[0])

        print(f"Loaded {len(self.data)} trials, standardized to length {max_T}. Shape: {tuple(self.data.shape)}")

    def _load_task(self, task: Dict[str, Any], desired_channels: List[str]) -> Optional[Dict[str, Any]]:
        """One subject-dataset task -> its rows on the self.Nc canonical slots (None if it has no data). Steps, in order:
        read the compiled cache; pick the rows to keep (pretrain: windows, picked before any processing; analysis panels:
        trial_fraction); find dead electrodes; interpolate > Nc channels onto the canonical sites; normalise; place on the
        slots; cut windows (pretrain) or keep trials (finetune); mark valid / named slots and coordinates."""
        ds_name, subject_id, transform, ds_config = task['dataset_name'], task['subject_id'], task['transform'], task['dataset_config']
        if ds_name not in self._plans:
            self._plans[ds_name] = self._channel_plan(desired_channels, ds_config)
        plan = self._plans[ds_name]
        ds_indices, target_pos, named, coords_np = plan['src'], plan['slots'], plan['named'], plan['coords']

        cache_path, npz = self._read_cache(ds_config, subject_id, task['cache_suffix'])
        data_np = file_data = npz['data']   # every npz['data'] access re-reads the whole file: the stats below reuse this one
        recording = getattr(transform, 'mode', 'trial') == 'recording'
        mode = getattr(transform, 'mode', 'trial')
        if mode == 'trial_visspec2raw' and not self.assemble_trials:   # finetune / per-trial use: no mask, so the trial_easpec input (card 2026-12-10-remix-decoder)
            mode = 'trial_easpec'
        if mode == 'trial_viscmn2raw' and not self.assemble_trials and not self.assembly_params.get('vis_trials'):   # the same for v6's CMN input (card 2026-12-12-split-v6-cmn);
            # preprocess_params.vis_trials (analysis only, card 2026-12-12-split-diffusion): per-trial rows keep the raw target, the style and the vis tuple
            mode = 'trial_eacmn'
        cmn = mode in ('trial_eacmn', 'trial_viscmn2raw')
        vis = mode in ('trial_visspec2raw', 'trial_viscmn2raw')   # pretrain: the raw window kept, whitened per visible set after masking (PretrainDataset, visible_input)
        ea = mode in ('trial_ea', 'trial_rc', 'trial_ea2raw', 'trial_raw2rc', 'trial_easpec', 'trial_rcspec', 'trial_easpec2raw', 'trial_eacmn')
        rc = mode in ('trial_rc', 'trial_raw2rc', 'trial_rcspec')
        spec = mode in ('trial_easpec', 'trial_rcspec', 'trial_easpec2raw')   # card 2026-12-10-style-content-decoder fork A: then each channel's spectral shape to SPEC_REF
        two = mode in ('trial_ea2raw', 'trial_raw2rc', 'trial_easpec2raw', 'trial_visspec2raw', 'trial_viscmn2raw')   # separate pretrain target: whitened in -> raw out, or raw in -> re-coloured out (card 2026-12-09-raw-to-recolour)
        file_cov = channel_cov(cache_path, data_np) if ea or vis else None   # whole file, before any row subset
        file_stats = channel_stats(cache_path, data_np) if recording or self.assemble_trials else None   # whole file, before any row subset
        n_all, T_all = data_np.shape[0], data_np.shape[-1]
        valid_start = npz['valid_start'] if 'valid_start' in npz else np.zeros(n_all, np.int64)   # older caches: every trial fully real
        valid_end = npz['valid_end'] if 'valid_end' in npz else np.full(n_all, T_all, np.int64)
        min_s = self.assembly_params.get('min_recording_seconds', 0) if self.assemble_trials else 0   # pretrain only (user 2026-12-12: 60 s;
        if min_s and (valid_end - valid_start).sum() < min_s * self.assembly_params['sample_freq']:   # the file's covariance / spectrum too noisy)
            return None

        rows, sel_windows = self._pick_rows(ds_name, subject_id, ds_config, valid_start, valid_end, T_all)
        if rows is not None:
            data_np, valid_start, valid_end = data_np[rows], valid_start[rows], valid_end[rows]
        data_np = data_np[:, ds_indices, :]
        if data_np.shape[0] == 0:
            return None
        raw_data = torch.from_numpy(data_np.astype(np.float32))  # (N, C, T)
        N = raw_data.shape[0]

        flat = self._dead_channels(file_stats, ds_indices, plan['labels'], ds_name, subject_id)
        flat_native = flat.clone()                                   # over ds_indices; the interpolation below resets flat
        if plan['interp']:
            # > Nc channels: every canonical site, copied where the recording has it (and it is not flat),
            # IDW-interpolated from its good electrodes where not. Dead electrodes are left out of the interpolation.
            W, coords_np = self._interp_matrix(plan, ~flat.numpy(), desired_channels)
            raw_data = torch.einsum('sc,nct->nst', torch.from_numpy(W).float(), raw_data)
            target_pos, named = list(range(self.Nc)), [True] * self.Nc
            flat = torch.zeros(self.Nc, dtype=torch.bool)

        target = raw_data.clone() if two else None
        style = None
        if mode in ('trial_easpec2raw', 'trial_visspec2raw', 'trial_viscmn2raw'):   # card 2026-12-10-style-encoder-v2: the recording's style, in the target's (raw) channel space
            fs_ = int(re.search(r'_fs(\d+)_', os.path.basename(cache_path)).group(1)); n_, s_, xx_ = file_cov; idx_ = np.asarray(ds_indices)
            Wr = W if plan['interp'] else np.eye(len(idx_))                    # native ds_indices -> the target's channels
            mu_ = s_[idx_] / n_; Cr = Wr @ (xx_[np.ix_(idx_, idx_)] / n_ - np.outer(mu_, mu_)) @ Wr.T
            Sr = sandwich(Wr, channel_band_cov(cache_path, file_data, fs_)[:, idx_][:, :, idx_])
            style = style_features(Cr, Sr, (~flat).numpy())
            if vis:
                ok_ = (~flat).numpy()
                if cmn:   # the CMN cross-spectrum in the target's channels, and the dataset's reference
                    Sr = sandwich(Wr, channel_xspec(cache_path, file_data, fs_)[:, idx_][:, :, idx_])
                vis = (torch.as_tensor(np.asarray(target_pos)[ok_]), torch.from_numpy(Cr[np.ix_(ok_, ok_)]).float(),
                       torch.from_numpy(Sr[:, ok_][:, :, ok_]).float(), fs_) + ((cmn_reference(cache_path, task['cache_suffix'], fs_),) if cmn else ())
                if cmn and self.assembly_params.get('style_cmn'):   # v8: the 11 raw features + what CMN removes (card 2026-12-12-split-v8-cmn-style)
                    style = (np.concatenate([style[0], cmn_style(Cr, Sr, vis[4].numpy() if torch.is_tensor(vis[4]) else vis[4], ok_)], 1), style[1])
        if ea:   # whiten the kept channels by the recording's covariance (the dead ones are left out, and become padding below)
            n_, s_, xx_ = file_cov; idx = np.asarray(ds_indices)
            if plan['interp']:
                keep = np.ones(len(W), bool)   # W [Nc, len(ds_indices)]: the interpolation above
                _, Wh = euclidean_whitener(n_, s_[idx], xx_[np.ix_(idx, idx)], W)
            else:
                keep = ~flat.numpy(); sel = idx[keep]
                _, Wh = euclidean_whitener(n_, s_[sel], xx_[np.ix_(sel, sel)], np.eye(len(sel)))
            if rc:   # card 2026-12-09-recolour: then to the shared reference covariance at the kept channels' template positions
                Wh = reference_colour(np.asarray(coords_np, np.float64)[keep]) @ Wh
            xk = raw_data[:, torch.from_numpy(keep)].double()   # no mean removed (bandpassed, ~0): zero padding inside a trial stays zero
            xk = torch.einsum('cd,ndt->nct', torch.from_numpy(Wh), xk)
            if spec or cmn:   # gains from the whole file's band cross-spectra through the same Wh; shortcut: applied per row (zero-padded FFT), the
                       # filter's tail is cut at each row's ends (1% of the power in the self-check), upgrade to whole-run rows when those exist
                fs = int(re.search(r'_fs(\d+)_', os.path.basename(cache_path)).group(1)); src = idx if plan['interp'] else sel
                M = Wh @ W if plan['interp'] else Wh                      # native kept channels -> output (> 64 channels: through the interpolation W)
                if cmn:   # card 2026-12-12-split-v6-cmn
                    S = channel_xspec(cache_path, file_data, fs)[:, src][:, :, src]
                    xk = apply_spectral(xk, cmn_gain(whitened_logpower(M, S), cmn_reference(cache_path, task['cache_suffix'], fs)), fs, freqs=CMN_FREQS)
                else:
                    S = channel_band_cov(cache_path, file_data, fs)[:, src][:, :, src]
                    xk = apply_spectral(xk, gain_from_bandpower(diag_sandwich(M, S)), fs)
            raw_data[:, torch.from_numpy(keep)] = xk.float()
        if mode == 'trial_raw2rc':   # the model reads the raw signal and reconstructs the re-coloured one
            raw_data, target = target, raw_data

        # Normalise the REAL channels before padding: zero-filled missing slots would otherwise enter a trial's mean / std,
        # which would skew scale by how many channels a dataset lacks (BNCI2014001 is ~2/3 padding).
        raw_keep = raw_data.clone() if vis else None   # trial_visspec2raw: the input stays raw (volts) until a mask is drawn; only the target is z-scored
        if transform is not None:
            if recording:   # one mean / std for the recording: the stored sums over its real (non-flat) channels, every trial
                sel = np.asarray(ds_indices)[~flat_native.numpy()]; n, s, ss = (v[sel].sum() for v in file_stats)
                mu = s / n; raw_data = transform(raw_data, stats=(mu, np.sqrt(max(ss / n - mu * mu, 0.0))))
            elif not flat.any():
                raw_data = transform(raw_data)
                target = transform(target) if target is not None else None
            else:   # dead electrodes (zeroed below) stay out of the trial's mean / std (card 2026-12-10-style-encoder-v2: LSE_IndiaTanzania, 46 of 60 dead)
                live = ~flat; raw_data[:, live] = transform(raw_data[:, live])
                if target is not None:
                    target[:, live] = transform(target[:, live])
        if vis:
            raw_data = raw_keep
        valid_length = raw_data.shape[-1]  # real (non-padded) length for finetune's per-trial mask

        padded = torch.zeros((N, self.Nc, valid_length), dtype=torch.float32)
        padded[:, target_pos, :] = raw_data
        if target is not None:
            target_padded = torch.zeros_like(padded); target_padded[:, target_pos, :] = target
        if self.assemble_trials:
            cut = lambda sig: window_continuous_signal(
                sig, self.assembly_params.get('window_length', sig.shape[-1]), ds_name, subject_id,
                valid_ranges=list(zip(valid_start.tolist(), valid_end.tolist())),
                min_real_fraction=self.assembly_params.get('window_min_real', 0.5))
            padded, labels, row_valid_start, row_valid_end = cut(padded)
            if target is not None:
                target_padded = cut(target_padded)[0]                 # the same windows: the cut depends on the shape and bounds only
            if sel_windows is not None:                       # the windows picked in _pick_rows, among those of the cut trials
                padded, labels = padded[sel_windows], labels[sel_windows]
                if target is not None:
                    target_padded = target_padded[sel_windows]
                row_valid_start, row_valid_end = row_valid_start[sel_windows], row_valid_end[sel_windows]
        else:   # one row per trial, the cache's own bounds (cross-subject max_T padding comes later, via all_valid_length)
            labels = torch.from_numpy((npz['labels'] if rows is None else npz['labels'][rows]).astype(np.int64))
            row_valid_start = torch.tensor(valid_start.tolist(), dtype=torch.long)
            row_valid_end = torch.tensor(valid_end.tolist(), dtype=torch.long)

        task_coords, valid_channels, named_slots = self._slot_layout(target_pos, named, coords_np, flat)
        padded[:, [target_pos[i] for i in flat.nonzero().flatten().tolist()]] = 0          # dead electrodes become padding
        if target is not None:
            target_padded[:, [target_pos[i] for i in flat.nonzero().flatten().tolist()]] = 0
        if style is not None:                                                  # on the slots; dead electrodes and padding stay 0
            f_, r_ = style; ok = ~flat.numpy(); pos = np.asarray(target_pos)
            sf = torch.zeros(self.Nc, f_.shape[1]); sf[pos[ok]] = torch.from_numpy(f_[ok]).float()
            sc = torch.zeros(self.Nc, self.Nc); sc[np.ix_(pos[ok], pos[ok])] = torch.from_numpy(r_[np.ix_(ok, ok)]).float()
            style = (sf, sc)
        return {'vis': vis or None, 'style': style, 'target': target_padded if target is not None else None, 'data': padded, 'labels': labels, 'dataset_name': ds_name, 'subject_id': subject_id, 'coords': task_coords,
                'valid_channels': valid_channels, 'named_slots': named_slots, 'valid_length': valid_length,
                'row_valid_start': row_valid_start, 'row_valid_end': row_valid_end}

    @staticmethod
    def _read_cache(ds_config, subject_id, suffix):
        """The compiled subject file (cache_dataset.py): every native channel in metadata.json's order, so the plan's src
        indexes it directly. Dataset-specific loading code never runs at train time."""
        cache_path = os.path.join(ds_config['dataset_params']['dataset_path'], 'cache', f"{subject_id}_{suffix}.npz")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"No compiled cache at {cache_path}. Run `python cache_dataset.py --config configs/compile.json` first "
                                    f"(and make sure compile.json's sample_freq/bandpass_filter match this config's preprocess_params).")
        return cache_path, _MappedNpz(cache_path)

    def _pick_rows(self, ds_name, subject_id, ds_config, valid_start, valid_end, T):
        """-> (trial rows to keep or None = all, window selection or None). Pretrain: the windows to keep, picked BEFORE any processing
        (which would otherwise run on every window and then drop most: tiny keeps 5%); the window count per trial follows from its
        real length alone (n_windows). preprocess_params.window_fraction keeps the first n_keep of one fixed permutation seeded by
        (window_fraction_seed, dataset, subject), so every subject stays and a smaller fraction is a subset of a larger one (tiny 5% <
        small 20% < medium 50% < large 100%); a dataset's own dataset_params.pretrain.<ds>.window_fraction multiplies in, and
        max_windows_per_subject (the corpus builder's per-subject cap) first keeps the first that many of the same permutation. The
        selection indexes the windows that cutting only the kept trials produces. Otherwise dataset_params.<ds>.trial_fraction
        (analysis panels, whole trials): a fixed random share of the trials."""
        dp, n_all = ds_config['dataset_params'], len(valid_start)
        if not n_all:
            return None, None
        if not self.assemble_trials:
            frac = dp.get('trial_fraction', 1.0)
            if frac >= 1.0:
                return None, None
            return np.sort(np.random.default_rng(zlib.crc32(f"{ds_name}/{subject_id}".encode()))
                           .permutation(n_all)[:max(1, int(round(frac * n_all)))]), None
        frac = self.assembly_params.get('window_fraction', 1.0) * dp.get('window_fraction', 1.0)
        max_windows = dp.get('max_windows_per_subject')
        if not (frac < 1.0 or max_windows):
            return None, None
        win = self.assembly_params.get('window_length', T)
        counts = np.array([n_windows(int(e) - int(s), win, self.assembly_params.get('window_min_real', 0.5))
                           for s, e in zip(valid_start, valid_end)], dtype=np.int64)
        if not counts.sum():
            return None, None
        order = np.random.default_rng(zlib.crc32(f"{self.assembly_params.get('window_fraction_seed', 0)}/{ds_name}/{subject_id}".encode())
                                      ).permutation(int(counts.sum()))
        if max_windows:
            order = order[:max_windows]
        kept = np.sort(order[:max(1, int(round(frac * len(order))))])
        trial_of = np.repeat(np.arange(n_all), counts); first = np.concatenate([[0], np.cumsum(counts)[:-1]])
        rows = np.unique(trial_of[kept])                                                    # the trials the kept windows come from
        offset = dict(zip(rows.tolist(), np.concatenate([[0], np.cumsum(counts[rows])[:-1]]).tolist()))   # their windows' start after cutting only them
        return rows, torch.from_numpy(np.array([offset[t] + g - first[t] for g, t in zip(kept, trial_of[kept])], dtype=np.int64))

    def _dead_channels(self, file_stats, ds_indices, labels, ds_name, subject_id):
        """Pretrain only: a channel far flatter than the subject's others (std over every trial of the file, from the stored sums,
        < FLAT_RATIO x the median channel's) is a dead electrode or the reference, treated as padding. [len(ds_indices)] bool."""
        flat = torch.zeros(len(ds_indices), dtype=torch.bool)
        if self.assemble_trials:
            n_, s_, ss_ = (torch.from_numpy(v[np.asarray(ds_indices)]) for v in file_stats)
            ch_std = (((ss_ - s_ * s_ / n_) / (n_ - 1)).clamp(min=0) ** 0.5).float()                 # unbiased, as torch.std over (trials, samples)
            flat = (ch_std == 0) | (ch_std < FLAT_RATIO * ch_std.median())   # == 0: an all-zero channel when most are (LSE_IndiaTanzania: 46 of 60, median 0), card 2026-12-10-style-encoder-v2
            if flat.any():
                print(f"  [{ds_name} S{subject_id}] flat channels -> padding: {[labels[i] for i in flat.nonzero().flatten().tolist()]}")
        return flat

    def _slot_layout(self, target_pos, named, coords_np, flat):
        """-> (coords [Nc, 3], valid_channels [Nc] bool: real and not dead, named_slots [Nc] bool: valid slots that hold the channel
        their canonical name says; name-based logic, the channel subsampler and backbone_eval's motor-3 -> bci-22, reads only these)."""
        coords = torch.zeros((self.Nc, 3), dtype=torch.float32)
        coords[target_pos] = torch.from_numpy(coords_np.astype(np.float32))
        valid = torch.zeros(self.Nc, dtype=torch.bool)
        valid[target_pos] = True
        if flat.any():
            dead = [target_pos[i] for i in flat.nonzero().flatten().tolist()]
            valid[dead] = False
            coords[dead] = 0
        named_slots = torch.zeros(self.Nc, dtype=torch.bool)
        named_slots[[p for p, n in zip(target_pos, named) if n]] = True
        return coords, valid, named_slots & valid

    # Old → canonical label aliases (covers both 10-20 naming conventions)
    _LABEL_ALIASES = {
        'T3': 'T7', 'T4': 'T8',
        'T5': 'P7', 'T6': 'P8',
        'A1': 'TP9', 'A2': 'TP10',
        # BCICIV_1-style intermediate-ring labels -> nearest canonical 10-10 site
        'CFC1': 'FC1', 'CFC2': 'FC2', 'CFC3': 'FC3', 'CFC4': 'FC4',
        'CFC5': 'FC5', 'CFC6': 'FC6', 'CFC7': 'FT7', 'CFC8': 'FT8',
        'CCP1': 'CP1', 'CCP2': 'CP2', 'CCP3': 'CP3', 'CCP4': 'CP4',
        'CCP5': 'CP5', 'CCP6': 'CP6', 'CCP7': 'TP7', 'CCP8': 'TP8',
        'PO1': 'PO3', 'PO2': 'PO4',
    }

    def _normalize_label(self, label: str) -> str:
        up = label.strip().upper()
        return self._LABEL_ALIASES.get(up, up)

    def _channel_plan(self, desired_channels: List[str], ds_config: Dict) -> Dict:
        """Which cached channels to read and where they go. A channel whose label (with the 10-20 aliases) is a
        canonical name keeps that slot; every other EEG channel with a known position fills a free slot. More than Nc channels -> 'interp': all of them feed
        _interp_matrix. -> {src, slots, labels, coords, named, interp, pos}."""
        chans = ds_config['data_metadata']['channels']
        include_non_eeg = ds_config['dataset_params'].get('include_non_eeg_channels', False)
        keys = sorted((k for k in chans if isinstance(k, str) and k.isdigit()), key=int)
        slot_of = {self._normalize_label(n): s for s, n in enumerate(desired_channels)}
        src, labels, pos, slot, dropped = [], [], [], [], []
        for k in keys:
            info = chans[k]
            label = info.get('label', '') if isinstance(info, dict) else ''
            s = slot_of.get(self._normalize_label(label))
            if s is not None and s in slot:
                s = None                                       # two labels for one site (e.g. T3 and T7)
            if s is None and not include_non_eeg and label.upper() in NON_EEG_CHANNELS:
                continue
            p = channel_xyz(info) if isinstance(info, dict) else None
            if p is None:
                dropped.append(label)
                continue
            src.append(int(k) - 1); labels.append(label); pos.append(p); slot.append(s)
        if dropped:
            print(f"  [channel map] no position, dropped: {dropped}")
        # canonical-slot order first, the other channels after in metadata order (the per-trial z-score sums channels
        # in read order)
        order = sorted(range(len(src)), key=lambda j: (slot[j] is None, slot[j] if slot[j] is not None else j))
        src, labels, pos, slot = ([v[j] for j in order] for v in (src, labels, pos, slot))
        named = [s is not None for s in slot]
        pos = np.array(pos)
        interp = len(src) > self.Nc
        if not interp:
            free = iter(s for s in range(self.Nc) if s not in slot)
            slot = [s if s is not None else next(free) for s in slot]
        print(f"  [channel map real] {len(src)} EEG channels, {sum(named)} on canonical slots"
              + (f", > {self.Nc}: interpolated to the canonical sites" if interp else ""))
        return {'src': src, 'slots': slot, 'labels': labels, 'coords': pos.astype(np.float32), 'named': named,
                'interp': interp, 'pos': pos}

    def _interp_matrix(self, plan: Dict, good: np.ndarray, desired_channels: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """> Nc channels -> (W [Nc, n_src] mapping the recording to the Nc canonical sites, coords [Nc, 3]). A site
        the recording has (and whose electrode is good) is copied (one-hot row, the electrode's own position); every
        other site is an inverse-distance-weighted row (idw_matrix) from the good electrodes, at the site's standard
        position."""
        n = len(plan['src'])
        W = np.zeros((self.Nc, n))
        coords = np.zeros((self.Nc, 3))
        have = {s: j for j, s in enumerate(plan['slots']) if s is not None and good[j]}
        missing = [s for s in range(self.Nc) if s not in have]
        for s, j in have.items():
            W[s, j], coords[s] = 1.0, plan['pos'][j]
        if missing:
            std = np.array([get_standard_coords(desired_channels[s]) for s in missing], dtype=np.float64)
            gi = np.flatnonzero(good)
            W[np.ix_(missing, gi)] = idw_matrix(plan['pos'][gi], std)
            coords[missing] = std
        return W, coords.astype(np.float32)

    def __getitem__(self, index):
        return self.data[index], self.labels[index]

    def __len__(self):
        return len(self.data)


# --- Sanity checks ---

# --- Dataset Wrappers ---

# --- Factory ---

def build_dataset_from_config(config_dict: Dict, transform: Optional[Callable] = None, mode: str = 'pretrain',
                               assemble_trials: Optional[bool] = None) -> Dataset:
    ds_mode        = mode if mode in ('pretrain', 'finetune') else 'pretrain'
    dataset_params = config_dict.get('dataset_params', {}).get(ds_mode, {})
    pp             = config_dict.get('preprocess_params', {})
    patch_len      = pp.get('patch_length', 100)
    patch_stride   = pp.get('patch_stride', patch_len)

    loading_tasks = []
    for ds_name, ds_args in dataset_params.items():
        meta_path = os.path.join(ds_args['dataset_path'], 'metadata.json')
        with open(meta_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        data_metadata = metadata.get('data_metadata', {})
        data_structure = metadata.get('data_structure', {})

        ds_transform = transform if transform is not None else build_normalizer_from_config(config_dict)
        ds_cache_suffix = cache_suffix(pp['sample_freq'], pp['bandpass_filter'],
                                        pp.get('pre_event_seconds', 0.0), pp.get('post_event_seconds', 0.0),
                                        pp.get('continuous_seconds', 0.0) if ds_mode == 'pretrain' else 0.0)

        loader_config = {
            'dataset_params': ds_args,
            'data_metadata': data_metadata,
            'data_structure': data_structure
        }

        requested_subjects = ds_args['subject_to_use']
        if requested_subjects in (['all'], 'all'):
            all_ids = list(data_structure.keys())
            try:
                requested_subjects = sorted(all_ids, key=int)
            except ValueError:
                requested_subjects = sorted(all_ids)

        for sub_id in requested_subjects:
            loading_tasks.append({
                'dataset_name': ds_name,
                'subject_id': sub_id,
                'transform': ds_transform,
                'dataset_config': loader_config,
                'cache_suffix': ds_cache_suffix,
            })

    target_channels = resolve_target_channels(dataset_params, pp=pp)

    if assemble_trials is None:
        assemble_trials = mode == 'pretrain'  # explicit override: e.g. real
        # per-trial labels for codebook diagnostics (pretrain/tokenizer normally assemble
        # trials into continuous-signal windows, which discards real labels -- see
        # IO/preprocessing.py's window_continuous_signal)
    assembly_params = pp

    base_dataset = EEGDataset(
        config=config_dict,
        loading_tasks=loading_tasks,
        desired_channels=target_channels,
        assemble_trials=assemble_trials,
        assembly_params=assembly_params
    )
    sanity_check_base(base_dataset)

    if mode == 'base':
        return base_dataset
    elif mode == 'pretrain':
        # The tokenizer phase ignores masks; train_pretrain.py re-applies the strategy (with
        # its epoch) from the first masked epoch on.
        strategy = build_masking_strategy_from_config(pp.get('mask', {}))
        ds = PretrainDataset(base_dataset, patch_len=patch_len, patch_stride=patch_stride,
                             masking_strategy=strategy)
        sanity_check_wrapper(ds)
        return ds
    elif mode == 'finetune':
        ds = FinetuneDataset(base_dataset)
        sanity_check_wrapper(ds)
        return ds
    else:
        raise ValueError(f"Unknown mode: '{mode}'. Expected one of: base, pretrain, finetune.")
