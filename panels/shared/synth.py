"""Artificial noise with a known size, for the denoiser_ica_inject panel: shapes of four noise kinds (eye, muscle, electrode pop, line), the quantity each is scored on, and the scale that puts the
quantity `db` over the clean window's own (restored from the synthetic-noise panel deleted 2026-11-07)."""
import json
import os

import numpy as np
from scipy.signal import butter, sosfiltfilt

from panels.shared.task_filter.cells import FS, MONT
from panels.shared.task_filter.tests import hann_at

NOISE = ('eye', 'muscle', 'electrode', 'line')
TITLE = {'eye': 'eye (blink + saccade)\nfrontal 1-10 Hz power', 'muscle': 'muscle burst\n30-90 Hz power', 'electrode': 'electrode pop\npair peak amplitude, squared', 'line': 'line 50/60 Hz (measured)\npower vs clean total, dB - 13 (power'}
T7, T8 = (-0.08416, -0.01602, -0.00935), (0.08508, -0.01502, -0.00949)
EOG = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eog_maps.json')))   # measured blink / saccade maps, width, size (card 2026-11-20-eye-injection)
HP = butter(4, 0.5, btype='highpass', fs=FS, output='sos')                     # the cache's band-pass low edge (configs/compile.json), so a saccade step decays like in the data
LINE_DB = 13                                                                    # line level offset: see scale()
SLOW, HIGH, LINE, LINE50, EMG = (butter(4, b, btype='band', fs=FS, output='sos') for b in ([1, 10], [30, 90], [59, 61], [49, 51], [30, 90]))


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


def shapes(kind, B, C, T, xyz, rng, parts=False):
    """Noise shapes [B, C, T] (scaled later). xyz [C, 3]: the channels' positions. parts (eye only): (blink part, step part) instead of their sum, same draws."""
    near = lambda p, tau: np.exp(-np.linalg.norm(xyz - np.array(p), axis=1) / tau)
    t = np.arange(T)
    if kind == 'eye':                                                           # maps, blink width and saccade size measured on SPIS (eog_maps.json); then the cache's high-pass
        blink = np.stack([hann_at(T, rng.integers(T // 5, 4 * T // 5), 2 * EOG['blink_fwhm_s'] * FS) for _ in range(B)])    # a Hann's half-height width is half its length
        step = np.stack([np.tanh((t - rng.integers(T // 5, 4 * T // 5)) / (0.05 * FS)) for _ in range(B)])
        sign = rng.choice([-1, 1], B)[:, None, None]
        b = eog_map('blink', xyz)[None, :, None] * blink[:, None]
        s = EOG['saccade_to_blink'] * sign * eog_map('saccade', xyz)[None, :, None] * step[:, None]
        b, s = sosfiltfilt(HP, b, axis=-1), sosfiltfilt(HP, s, axis=-1)
        return (b, s) if parts else b + s
    if kind == 'muscle':
        emg = sosfiltfilt(EMG, rng.standard_normal((B, C, T)), axis=-1)
        side = np.where(rng.random(B)[:, None] < 0.5, near(T7, 0.04)[None], near(T8, 0.04)[None]) + 0.15       # one temporal side, a diffuse part everywhere
        env = np.stack([hann_at(T, rng.integers(T // 4, 3 * T // 4), FS) for _ in range(B)])[:, None]
        return side[:, :, None] * emg * env
    if kind == 'electrode':
        out = np.zeros((B, C, T)); ch = rng.integers(0, C, B); t0 = rng.integers(T // 5, 4 * T // 5, B)
        for b in range(B):
            u = np.maximum(t - t0[b], 0) / (0.3 * FS)
            out[b, ch[b]] = rng.choice([-1, 1]) * np.where(t >= t0[b], np.exp(-u), 0.0)
        return out
    out = np.zeros((B, C, T)); lp = butter(2, 1, btype='lowpass', fs=FS, output='sos')       # line: a measured template recording per window (pattern, frequency, drift)
    for b in range(B):
        r = LINEMAP['recordings'][rng.integers(len(LINEMAP['recordings']))]
        c = on_sites({n: a * np.exp(1j * p) for n, (a, p) in r['pattern'].items()}, xyz)                # complex amplitude per channel
        e = sosfiltfilt(lp, rng.standard_normal(T)); e = 1 + r['drift'] * e / max(e.std(), 1e-12)     # slow amplitude drift, its measured depth
        out[b] = np.real(c[:, None] * np.exp(1j * (2 * np.pi * r['line_hz'] * t / FS + rng.uniform(0, 2 * np.pi)))) * e
    return out


def quantity(kind, v, fp, ch=None, nbr=None):
    """The scored quantity of every window of v [N, C, T] -> [N]. electrode: with ch (the popped channel of each window) and nbr (its nearest channel), the squared peak of that bipolar pair."""
    f = lambda s, a: sosfiltfilt(s, a, axis=-1)
    if kind == 'eye':
        return (f(SLOW, v[:, fp].mean(1)) ** 2).mean(-1)
    if kind == 'muscle':
        return (f(HIGH, v) ** 2).mean((1, 2))
    if kind == 'line':                                                          # 50 or 60 Hz (the measured line noise has either)
        return (f(LINE, v) ** 2).mean((1, 2)) + (f(LINE50, v) ** 2).mean((1, 2))
    return np.array([np.percentile(np.abs(v[i, c] - v[i, nbr[c]]), 99.9) ** 2 for i, c in enumerate(ch)])


def scale(kind, x, n, db, fp, ch=None, nbr=None):
    """n * a per window so that the scored quantity of x + a*n is `db` over x's own. Line (since 2026-11-20): relative to the clean window's total
    power instead, the line noise's power at db - LINE_DB dB (shares of the noisy window about 0.06 / 0.09 / 0.14 / 0.24 / 0.44 at 1 / 3 / 5 / 8 /
    12 dB): a clean window has almost no 50/60 Hz power, so `db` over its own line band was far weaker than real line noise (template median
    share 0.35), card 2026-11-20-line-noise-map."""
    if kind == 'line':
        return n * np.sqrt((x ** 2).mean((1, 2)) * 10 ** ((db - LINE_DB) / 10) / np.maximum((n ** 2).mean((1, 2)), 1e-30))[:, None, None]
    qx = quantity(kind, x, fp, ch, nbr)
    if kind != 'electrode':
        return n * np.sqrt(qx * (10 ** (db / 10) - 1) / np.maximum(quantity(kind, n, fp), 1e-30))[:, None, None]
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
