"""Shared by the ica_def_* panels, which test the ICA + ICLabel definition of noise itself (stability, per-window SNR, task information in the artifact part). They are separate from the
denoiser_ica panels, which use the definition to score denoising methods. Sampling, cached fits, per-window component power, component removal, output paths."""
import glob
import os

import numpy as np

from panels.core.context import FIGURES
from panels.shared.noise import ARTIFACT
from panels.shared.task_filter.cells import CHANNELS, names
from panels.shared.task_filter.tests import _raw, iclabel_clean

DATASETS = ['TUAR', 'TUEV', 'PhysionetMI', 'CHB_MIT', 'Lee2019_ERP', 'Siena']
NOISY = {'TUAR': (1,), 'TUEV': (3, 4)}                                  # cache label values that are annotated artifact windows (TUEV: eyem, artf)
CLEAN = {'TUAR': (0,), 'TUEV': (5,)}                                    # annotated background (TUEV: bckg); other datasets have no labels


def add_args(flags):
    flags.add('--def-datasets', nargs='+', default=DATASETS, help='ica_def panels: the datasets')
    flags.add('--def-recs', type=int, default=30, help='ica_def panels: recordings per dataset (spread out)')
    flags.add('--def-thr', type=float, default=0.5, help='ica_def panels: ICLabel probability a component needs to take its class')
    flags.add('--def-windows', type=int, default=120, help='ica_def panels: windows per recording (labelled datasets: up to half from each group)')


def out(panel, name, ext):                                              # numbers and tables: output/ica_def/<panel>_<name>.<ext>; figures: docs/figures/analysis/ica_def/<panel>.png
    path = os.path.join(FIGURES, 'analysis', 'ica_def', f'{panel}.png') if ext == 'png' else os.path.join('output', 'ica_def', f'{panel}_{name}.{ext}')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def channels(ds):
    dst_r, chans = names(ds); chans = [n for n in chans if n in CHANNELS]
    return chans, [dst_r.index(n) for n in chans]


def recordings(ds):                                                     # cache files in a spread-out order
    files = sorted(glob.glob(f'datas/finetune/{ds}/cache/*_fs200*.npz'))
    return [files[i] for i in np.argsort((np.arange(len(files)) * 0.6180339887) % 1)]


def sample(ds, f, idx, n=120, min_group=6):
    """One recording -> (windows [N, C, T] scaled by one constant for the recording (power across windows stays comparable), group [N]: 1 annotated artifact, 0 background, -1 no labels), or None.
    Labelled datasets: up to n/2 windows of each group (needs min_group of each); the others: n random windows (needs 30). Deterministic per recording, so every panel sees the same windows and the ICA cache is shared."""
    z = np.load(f); T = int(z['valid_end'][0]); name = os.path.basename(f).split('_')[0]; y = z['labels']; rng = np.random.default_rng(int(name))
    if ds in NOISY:
        a = np.flatnonzero(np.isin(y, NOISY[ds])); b = np.flatnonzero(np.isin(y, CLEAN[ds]))
        if len(a) < min_group or len(b) < min_group:
            return None
        a, b = rng.permutation(a)[:n // 2], rng.permutation(b)[:n // 2]; sel = np.concatenate([a, b]); group = np.r_[np.ones(len(a), int), np.zeros(len(b), int)]
    else:
        if len(y) < 30:
            return None
        sel = rng.permutation(len(y))[:n]; group = -np.ones(len(sel), int)
    x = z['data'].astype(np.float64)[sel][:, idx, :T]
    return x / x.std(), group


def fit(x, chans, thr, ds, seed=0, n_components=None):
    """Cached ICA + ICLabel of windows x (scaled to unit spread) -> keep dict (ica, classes, labels, proba)."""
    keep = {}; iclabel_clean(x.astype(np.float32) * 1e-5, chans, thr, keep, n_components, f'datas/finetune/{ds}/ica_cache', seed)
    return keep


def win_power(x, chans, keep):
    """windows [N, C, T] (same scaling as fit) -> [n components, N] power each component puts into the channels in each window, under keep's fixed unmixing."""
    raw = _raw(x.astype(np.float32) * 1e-5, chans).set_eeg_reference('average', projection=False)
    s = keep['ica'].get_sources(raw).get_data(); n = len(x)
    return (keep['ica'].get_components() ** 2).sum(0)[:, None] * (s.reshape(len(s), n, -1) ** 2).mean(-1)     # the time axis was concatenated windows: split it back, nothing merged


def artifact_mask(keep):
    return np.array([c in ARTIFACT for c in keep['classes']])


def remove(w, chans, ica, idx):
    """windows [B, C, T] (volts) -> what components idx of ica carry in each window (average-referenced ICA, the part is subtracted in the windows' own reference like iclabel_clean)."""
    raw = _raw(w, chans).set_eeg_reference('average', projection=False); ica = ica.copy(); ica.exclude = [int(i) for i in idx]
    removed = raw.get_data() - ica.apply(raw.copy()).get_data()
    return np.stack(np.split(removed, len(w), -1))


CLASS_COLS = ('brain', 'muscle', 'eye', 'heart', 'line noise', 'channel noise', 'other')                    # soft_proba's columns, in order


def soft_proba(x, chans, keep, ds):
    """windows x (scaled as in fit) and the keep of fit(x) -> [n components, 7] ICLabel probabilities (brain, muscle, eye, heart, line noise, channel noise, other), cached next to the ICA fits.
    No cut-off: the score of a window can weight each component's power by its probability of being an artifact (columns 1-5) or brain (column 0)."""
    import hashlib
    from mne_icalabel.iclabel import iclabel_label_components
    key = hashlib.sha1(np.ascontiguousarray(x).tobytes() + ','.join(chans).encode() + keep['ica'].get_components().tobytes()).hexdigest()[:20]
    path = f'datas/finetune/{ds}/ica_cache/{key}-soft.npy'
    if os.path.exists(path):
        return np.load(path)
    p = np.asarray(iclabel_label_components(_raw(x.astype(np.float32) * 1e-5, chans).set_eeg_reference('average', projection=False), keep['ica'], inplace=False))
    np.save(path + '.tmp.npy', p); os.replace(path + '.tmp.npy', path)
    return p


def soft_scores(p, proba):
    """component power per window p [n, N] and ICLabel probabilities proba [n, 7] -> (soft artifact power [N], soft brain power [N], soft artifact share [N])."""
    art, brain = (proba[:, 1:6].sum(1, keepdims=True) * p).sum(0), (proba[:, :1] * p).sum(0)
    return art, brain, art / p.sum(0)
