"""Artificial noise with a known size, for the denoiser_ica_inject panel: shapes of four noise kinds (eye, muscle, electrode pop, line), the quantity each is scored on, and the scale that puts the
quantity `db` over the clean window's own (restored from the synthetic-noise panel deleted 2026-11-07)."""
import json
import os

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import tukey

from panels.shared.task_filter.cells import FS, MONT
from panels.shared.task_filter.tests import hann_at

NOISE = ('eye', 'muscle', 'electrode', 'line', 'eye_edn', 'muscle_edn')    # draw order: the EEGdenoiseNet kinds last, with their own random draws, so the first four stay as before
SHOW = ('eye', 'eye_edn', 'muscle', 'muscle_edn', 'electrode', 'line')         # figure order: each EEGdenoiseNet kind beside its measured counterpart
BASE = {'eye_edn': 'eye', 'muscle_edn': 'muscle'}                              # scored on the same quantity as the measured kind
EDN = 'output/reference/dl_denoisers/EEGdenoiseNet'                            # EEGdenoiseNet's EOG / EMG segments (Zhang et al. 2021, MIT): the noise DeepSeparator and 1D-ResCNN were trained on
TITLE = {'eye_edn': 'eye (EEGdenoiseNet EOG)\nfrontal 1-10 Hz power', 'muscle_edn': 'muscle (EEGdenoiseNet EMG)\n20-90 Hz power', 'eye': 'eye (blink + saccade)\nfrontal 1-10 Hz power', 'muscle': 'muscle (measured TUAR maps)\n20-90 Hz power', 'electrode': 'electrode pop\npair peak amplitude, squared', 'line': 'line 50/60 Hz (measured)\npower vs clean total, dB - 18'}
EMGMAP = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'emg_maps.json')))   # 76 TUAR recordings' muscle maps, event durations, channel correlation (card 2026-11-22-muscle-injection)
EOG = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eog_maps.json')))   # measured blink / saccade maps, width, size (card 2026-11-20-eye-injection)
HP = butter(4, 0.5, btype='highpass', fs=FS, output='sos')                     # the cache's band-pass low edge (configs/compile.json), so a saccade step decays like in the data
LINE_DB = 18                                                                    # line level offset: see scale(); 13 + 5 dB since 2026-11-22: the injected line lost its common mode (templates keep a median 0.33 of their power, -4.9 dB)
SLOW, HIGH, LINE, LINE50, EMG = (butter(4, b, btype='band', fs=FS, output='sos') for b in ([1, 10], [20, 90], [59, 61], [49, 51], [20, 90]))      # muscle 20-90 Hz since 2026-11-22 (measured excess spectrum flat over 20-100 Hz)


LINEMAP = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'line_maps.json')))   # measured line patterns (card 2026-11-20-line-noise-map)
POS = {m['label'].upper(): [m['cartesian'][k] for k in 'xyz'] for m in MONT}


def on_sites(vals, xyz):
    """{10-10 name: value (real or complex)} on the channels at xyz [C, 3]: the site's value at that position, else 1/d^2 over the 4 nearest sites."""
    names = [n for n in vals if n.upper() in POS]; val = np.array([vals[n] for n in names])
    d = np.linalg.norm(xyz[:, None] - np.array([POS[n.upper()] for n in names])[None], axis=-1)
    j = np.argsort(d, 1)[:, :4]; dj = np.take_along_axis(d, j, 1); w = 1 / np.maximum(dj, 1e-9) ** 2
    return np.where(dj[:, 0] < 1e-4, val[j[:, 0]], (w * val[j]).sum(1) / w.sum(1))


def eog_map(which, xyz):
    """EOG['blink'|'saccade'] on the channels at xyz [C, 3]."""
    return on_sites(EOG[which], xyz)


_EDN = {}
EDN_SEGMENTS = slice(3000, 3400)                                              # the held-out segments (the panels); the token detector trains on slice(0, 3000) (card 2026-12-07-detector-hilbert)


def edn_traces(which, n, T, rng):
    """n traces [n, T] at FS from EEGdenoiseNet's held-out 'EOG' / 'EMG' segments (3000-3399, not seen in the networks' training): 2 s segments at 256 Hz,
    each scaled to unit std, resampled to FS and overlap-added at half overlap with a periodic Hann (sums to 1), one random segment per slot."""
    from scipy.signal import resample_poly
    from scipy.signal.windows import hann
    if which not in _EDN:
        z = np.load(os.path.join(EDN, f'{which}_all_epochs.npy'))[EDN_SEGMENTS].astype(np.float64); z = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)   # stored unscaled: each segment to unit std, as its mixing does
        _EDN[which] = resample_poly(z, FS, 256, axis=-1)
    seg = _EDN[which]; L = seg.shape[-1]; w = hann(L, sym=False); out = np.zeros((n, T + 2 * L))
    for k in range(n):
        for s0 in range(0, T + L, L // 2):
            out[k, s0:s0 + L] += w * seg[rng.integers(len(seg))]
    return out[:, L:L + T]


def shapes(kind, B, C, T, xyz, rng, parts=False):
    """Noise shapes [B, C, T] (scaled later). xyz [C, 3]: the channels' positions. parts (eye only): (blink part, step part) instead of their sum, same draws."""
    t = np.arange(T)
    if kind == 'eye_edn':                                                       # one EOG trace per window on the measured blink map (EEGdenoiseNet mixes VEOG and HEOG unlabelled); the cache's high-pass
        return sosfiltfilt(HP, eog_map('blink', xyz)[None, :, None] * edn_traces('EOG', B, T, rng)[:, None], axis=-1)
    if kind == 'muscle_edn':                                                    # EMG traces on one measured TUAR muscle map, the measured channel correlation as a shared trace + one trace per channel
        rho = EMGMAP['corr_mean']; m = np.clip(on_sites(EMGMAP['maps'][rng.integers(len(EMGMAP['maps']))], xyz), 0, None)
        e = np.sqrt(1 - rho) * edn_traces('EMG', B * C, T, rng).reshape(B, C, T) + np.sqrt(rho) * edn_traces('EMG', B, T, rng)[:, None]
        return np.sqrt(m)[None, :, None] * e
    if kind == 'eye':                                                           # maps, blink width and saccade size measured on SPIS (eog_maps.json); then the cache's high-pass
        blink = np.stack([hann_at(T, rng.integers(T // 5, 4 * T // 5), 2 * EOG['blink_fwhm_s'] * FS) for _ in range(B)])    # a Hann's half-height width is half its length
        step = np.stack([np.tanh((t - rng.integers(T // 5, 4 * T // 5)) / (0.05 * FS)) for _ in range(B)])
        sign = rng.choice([-1, 1], B)[:, None, None]
        b = eog_map('blink', xyz)[None, :, None] * blink[:, None]
        s = EOG['saccade_to_blink'] * sign * eog_map('saccade', xyz)[None, :, None] * step[:, None]
        b, s = sosfiltfilt(HP, b, axis=-1), sosfiltfilt(HP, s, axis=-1)
        return (b, s) if parts else b + s
    if kind == 'muscle':
        rho = EMGMAP['corr_mean']; out = np.zeros((B, C, T))                  # measured on TUAR muscle annotations, no ICA (card 2026-11-22-muscle-injection)
        m = np.clip(on_sites(EMGMAP['maps'][rng.integers(len(EMGMAP['maps']))], xyz), 0, None)            # one measured recording's map for this call (one recording's windows: its muscles stay the same)
        for b in range(B):
            e = sosfiltfilt(EMG, np.sqrt(1 - rho) * rng.standard_normal((C, T)) + np.sqrt(rho) * rng.standard_normal(T), axis=-1)   # shared part: the measured mean channel correlation
            L = int(np.clip(EMGMAP['durations_s'][rng.integers(len(EMGMAP['durations_s']))] * FS, 0.1 * FS, T)); s0 = rng.integers(0, T - L + 1)   # a measured event duration (most fill the window)
            env = np.zeros(T); env[s0:s0 + L] = tukey(L, 0.2)
            out[b] = np.sqrt(m)[:, None] * e * env
        return out
    if kind == 'electrode':
        # the textbook electrode pop: a sudden jump on one channel that decays (0.3 s). A measured TUAR 'elec' shape was built and dropped
        # 2026-11-22: the annotated excess is mostly on every channel (state / reference), not an electrode artifact (card 2026-11-22-muscle-injection)
        out = np.zeros((B, C, T)); ch = rng.integers(0, C, B); t0 = rng.integers(T // 5, 4 * T // 5, B)
        for b in range(B):
            u = np.maximum(t - t0[b], 0) / (0.3 * FS)
            out[b, ch[b]] = rng.choice([-1, 1]) * np.where(t >= t0[b], np.exp(-u), 0.0)
        return out
    out = np.zeros((B, C, T)); lp = butter(2, 1, btype='lowpass', fs=FS, output='sos')       # line: one measured template recording per call (pattern, frequency, drift), as real line noise per recording
    r = LINEMAP['recordings'][rng.integers(len(LINEMAP['recordings']))]
    c = on_sites({n: a * np.exp(1j * p) for n, (a, p) in r['pattern'].items()}, xyz)                    # complex amplitude per channel
    c = c - c.mean()                                                                                  # without its common mode: average referencing cancels it (about 70% of the templates' power) before ICA ever sees it (2026-11-22)
    for b in range(B):
        e = sosfiltfilt(lp, rng.standard_normal(T)); e = 1 + r['drift'] * e / max(e.std(), 1e-12)     # slow amplitude drift, its measured depth
        out[b] = np.real(c[:, None] * np.exp(1j * (2 * np.pi * r['line_hz'] * t / FS + rng.uniform(0, 2 * np.pi)))) * e
    return out


def quantity(kind, v, fp, ch=None, nbr=None):
    """The scored quantity of every window of v [N, C, T] -> [N]. electrode: with ch (the popped channel of each window) and nbr (its nearest channel), the squared peak of that bipolar pair."""
    f = lambda s, a: sosfiltfilt(s, a, axis=-1); kind = BASE.get(kind, kind)
    if kind == 'eye':
        return (f(SLOW, v[:, fp].mean(1)) ** 2).mean(-1)
    if kind == 'muscle':
        return (f(HIGH, v) ** 2).mean((1, 2))
    if kind == 'line':                                                          # 50 or 60 Hz (the measured line noise has either)
        return (f(LINE, v) ** 2).mean((1, 2)) + (f(LINE50, v) ** 2).mean((1, 2))
    return np.array([np.percentile(np.abs(v[i, c] - v[i, nbr[c]]), 99.9) ** 2 for i, c in enumerate(ch)])


def scale(kind, x, n, db, fp, ch=None, nbr=None):
    """n * a per window so that the scored quantity of x + a*n is `db` over x's own. Line (since 2026-11-20): relative to the clean window's total
    power instead, the line noise's power at db - LINE_DB dB (since 2026-11-22 without its common mode, LINE_DB 18: shares of the noisy window about 0.02 / 0.03 / 0.05 / 0.09 / 0.20 at 1 / 3 / 5 / 8 /
    12 dB): a clean window has almost no 50/60 Hz power, so `db` over its own line band was far weaker than real line noise (template median
    share 0.35), card 2026-11-20-line-noise-map."""
    if kind == 'line':
        return n * np.sqrt((x ** 2).mean((1, 2)) * 10 ** ((db - LINE_DB) / 10) / np.maximum((n ** 2).mean((1, 2)), 1e-30))[:, None, None]
    qx = quantity(kind, x, fp, ch, nbr)
    if kind != 'electrode':
        return n * np.sqrt(qx * (10 ** (db / 10) - 1) / np.maximum(quantity(kind, n, fp), 1e-30))[:, None, None]   # a window without the event (eye share) stays 0
    lo, hi = np.zeros(len(x)), np.full(len(x), 100 * np.sqrt(qx.max()))
    for _ in range(25):                                                       # bisection: the percentile is not additive
        a = (lo + hi) / 2
        up = quantity(kind, x + a[:, None, None] * n, fp, ch, nbr) > qx * 10 ** (db / 10)
        hi = np.where(up, a, hi); lo = np.where(up, lo, a)
    return n * ((lo + hi) / 2)[:, None, None]


def frontal(chans):
    """Indices of the frontal-most channels present (the eye noise is scored on their mean): Fp1 / Fp2, else the AF, F channels."""
    up = [c.upper() for c in chans]
    for names in (('FP1', 'FP2'), ('FPZ',), ('AF3', 'AF4'), ('AFZ',), ('F3', 'F4'), ('FZ',)):
        got = [up.index(n) for n in names if n in up]
        if got:
            return got
    raise ValueError(f'no frontal channel among {chans}')
