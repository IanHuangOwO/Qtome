"""Artificial noise with a known size, for the denoiser_ica_inject panel: shapes of four noise kinds (eye, muscle, electrode pop, line), the quantity each is scored on, and the scale that puts the
quantity `db` over the clean window's own (restored from the synthetic-noise panel deleted 2026-11-07)."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from panels.shared.task_filter.cells import FS
from panels.shared.task_filter.tests import hann_at

NOISE = ('eye', 'muscle', 'electrode', 'line')
TITLE = {'eye': 'eye (blink + step)\nfrontal 1-10 Hz power', 'muscle': 'muscle burst\n30-90 Hz power', 'electrode': 'electrode pop\npair peak amplitude, squared', 'line': 'line 60 Hz\n59-61 Hz power'}
FPZ, T7, T8 = (0.00011, 0.08825, -0.00171), (-0.08416, -0.01602, -0.00935), (0.08508, -0.01502, -0.00949)
SLOW, HIGH, LINE, EMG = (butter(4, b, btype='band', fs=FS, output='sos') for b in ([1, 10], [30, 90], [59, 61], [30, 90]))


def shapes(kind, B, C, T, xyz, rng):
    """Noise shapes [B, C, T] (scaled later). xyz [C, 3]: the channels' positions."""
    near = lambda p, tau: np.exp(-np.linalg.norm(xyz - np.array(p), axis=1) / tau)
    t = np.arange(T)
    if kind == 'eye':
        blink = np.stack([hann_at(T, rng.integers(T // 5, 4 * T // 5), 0.4 * FS) for _ in range(B)])
        step = np.stack([np.tanh((t - rng.integers(T // 5, 4 * T // 5)) / (0.05 * FS)) for _ in range(B)])
        lateral = np.sign(xyz[:, 0])[None, :, None] * near(FPZ, 0.1)[None, :, None]
        sign = rng.choice([-1, 1], B)[:, None, None]
        return near(FPZ, 0.06)[None, :, None] * blink[:, None] + 0.5 * sign * lateral * step[:, None]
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
    return (0.5 + rng.random((1, C, 1))) * np.sin(2 * np.pi * (60 * t / FS + rng.random((B, 1, 1))))


def quantity(kind, v, fp, ch=None, nbr=None):
    """The scored quantity of every window of v [N, C, T] -> [N]. electrode: with ch (the popped channel of each window) and nbr (its nearest channel), the squared peak of that bipolar pair."""
    f = lambda s, a: sosfiltfilt(s, a, axis=-1)
    if kind == 'eye':
        return (f(SLOW, v[:, fp].mean(1)) ** 2).mean(-1)
    if kind == 'muscle':
        return (f(HIGH, v) ** 2).mean((1, 2))
    if kind == 'line':
        return (f(LINE, v) ** 2).mean((1, 2))
    return np.array([np.percentile(np.abs(v[i, c] - v[i, nbr[c]]), 99.9) ** 2 for i, c in enumerate(ch)])


def scale(kind, x, n, db, fp, ch=None, nbr=None):
    """n * a per window so that the scored quantity of x + a*n is `db` over x's own."""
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
