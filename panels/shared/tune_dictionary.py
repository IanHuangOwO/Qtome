"""Choir bank readouts used by more than one panel: the slots' prior waves D (the static part of the wave, not the slot's real wave: see slot_waves), band names, peak frequency."""
import os

import numpy as np


def tune_templates(model):
    """-> D ([n_tunes, patch_len] numpy, the slots' prior waves), ids (every tune)."""
    D = model.tunes.templates().detach().cpu().numpy()
    return D, np.arange(D.shape[0])


FS = 200.0                       # shortcut: sample rate fixed at 200 Hz (the corpus rate), for the peak frequency of a template
BANDS = (('delta', 0.5, 4), ('theta', 4, 8), ('alpha', 8, 13), ('beta', 13, 30), ('gamma', 30, 45), ('high', 45, 100))


def peak_freq(d, fs=FS):
    """Peak frequency (Hz) of each template [n, L], from the zero-padded spectrum."""
    f = np.fft.rfftfreq(8 * d.shape[1], 1 / fs)
    return f[np.abs(np.fft.rfft(d, n=8 * d.shape[1], axis=1)).argmax(1)]


def band_of(freq):
    """Name of the classical band holding freq (Hz); 'dc' below 0.5 Hz."""
    return next((n for n, lo, hi in BANDS if lo <= freq < hi), 'dc' if freq < 0.5 else 'high')


def slot_peaks(analysis_dir, model=None):
    """Peak frequency (Hz) of each slot's real content: argmax of the spectrum of its source (pretrain panel slot_labels, psd_feature, 1-100 Hz,
    held-out pool) in <analysis_dir>/slot_labels.npz. The prior (tune_templates) is not the slot's wave and its peak can be far off (80 Hz for a 15 Hz
    slot); it is used only when slot_labels has not run, with a warning."""
    from panels.core.numbers import load_npz
    p = os.path.join(analysis_dir, 'slot_labels.npz')
    if os.path.exists(p):
        return np.arange(1, 101)[load_npz(p)['psd_feature'].argmax(1)].astype(float)
    print(f'  slot_peaks: no {p}; using the prior waves (run --panel slot_labels for the real peaks)')
    return peak_freq(tune_templates(model)[0])
