"""Matching the slots of two backbones (seeds) on their real waves per recording (the numbers of the pretrain panel slot_waves), for the group panels
atom_seed_match and slot_labels. Per recording, slot i of A and slot j of B are compared by their mean spectra (spectral similarity: cosine of the
amplitude spectra, phase-free, the matching measure) and by their dominant waves (shape similarity: |cosine|, sign-free, depends on the phase inside
the patch); both are averaged over the recordings both backbones were read on, then matched one-to-one (Hungarian) on the spectral similarity.
Chance level: the same match after the slots of B are permuted independently in every recording (the per-recording similarities are kept, a
slot identity that holds across recordings is broken)."""
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

from panels.core.numbers import load_npz
from panels.shared.groups import numbers_path


def load_waves(bb, datasets):
    """-> {dataset: slot_waves numbers} of a backbone, for the datasets it has."""
    out = {}
    for d in datasets:
        p = numbers_path(bb, f'slot_waves_{d}.npz')
        if os.path.exists(p):
            out[d] = load_npz(p)
    return out


def _amp(spec):
    a = np.sqrt(np.maximum(spec, 0))
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def per_recording(wa, wb, datasets):
    """-> spectral and shape similarity per recording [R, K, K] over the given datasets (recordings concatenated)."""
    sp = np.concatenate([np.einsum('rif,rjf->rij', _amp(wa[d]['spec']), _amp(wb[d]['spec'])) for d in datasets])
    sh = np.concatenate([np.abs(np.einsum('ril,rjl->rij', wa[d]['shape'], wb[d]['shape'])) for d in datasets])
    return sp, sh


def match(S):
    """One-to-one assignment maximising the summed similarity -> (rows, cols, matched similarity)."""
    r, c = linear_sum_assignment(-S)
    return r, c, S[r, c]


def null_matched(sp, draws, rng):
    """Matched spectral similarity with B's slots permuted per recording -> [draws * K]."""
    R, K, _ = sp.shape
    return np.concatenate([match(np.mean([sp[r][:, rng.permutation(K)] for r in range(R)], 0))[2] for _ in range(draws)])


def mean_spectrum(w, datasets):
    """Strength-weighted mean spectrum of each slot over every recording [K, F] and the frequencies."""
    spec = np.concatenate([w[d]['spec'] for d in datasets]); h = np.concatenate([w[d]['strength'] for d in datasets])
    return (spec * h[..., None]).sum(0) / np.maximum(h.sum(0)[:, None], 1e-12), w[datasets[0]]['freqs']
