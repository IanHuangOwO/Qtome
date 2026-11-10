"""Qlet bank readouts used by more than one panel: the slots' prior waves D and their similarity."""
import numpy as np


def atom_templates(model):
    """-> D ([n_atoms, patch_len] numpy, the slots' prior waves), ids (every qlet)."""
    D = model.atoms.templates().detach().cpu().numpy()
    return D, np.arange(D.shape[0])


def atom_similarity(model):
    """Sign-invariant wave similarity: a gain is signed, so qlet j can show qlet i's waveform inverted; sim(i, j) =
    |<D_i, D_j>| in [0, 1] (1 = the same wave up to sign), diagonal NaN. -> (sim over the qlets, their labels)."""
    D, ids = atom_templates(model)
    sim = np.abs(D[ids] @ D[ids].T)
    np.fill_diagonal(sim, np.nan)
    return sim, [str(i) for i in ids]


FS = 200.0                       # shortcut: sample rate fixed at 200 Hz (the corpus rate), for the peak frequency of a template
BANDS = (('delta', 0.5, 4), ('theta', 4, 8), ('alpha', 8, 13), ('beta', 13, 30), ('gamma', 30, 45), ('high', 45, 100))


def peak_freq(d, fs=FS):
    """Peak frequency (Hz) of each template [n, L], from the zero-padded spectrum."""
    f = np.fft.rfftfreq(8 * d.shape[1], 1 / fs)
    return f[np.abs(np.fft.rfft(d, n=8 * d.shape[1], axis=1)).argmax(1)]


def band_of(freq):
    """Name of the classical band holding freq (Hz); 'dc' below 0.5 Hz."""
    return next((n for n, lo, hi in BANDS if lo <= freq < hi), 'dc' if freq < 0.5 else 'high')
