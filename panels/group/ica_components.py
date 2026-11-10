"""ica_components: the methods mode of the pretrain panel ica_components (ICLabel classes of the ICA components before, and of a fresh ICA after each denoising method, power as a share of the before power),
averaged over the seeds of the group -> ica_components_<dataset>.png and .md. The recordings of every seed are stacked, so each row is the mean over all of them (n shown in the table title).
Needs the pretrain panel on each backbone first: analyze.py pretrain --run <backbone> --panel ica_components --ilc-dataset <ds> --ilc-methods."""
import numpy as np

from panels.core.numbers import load_npz
from panels.pretrain.ica_components import render_methods
from panels.shared.groups import load_all

PRESETS = {'standard'}
DATASETS = ('TUAR', 'TUEV', 'CHB_MIT', 'PhysionetMI')


def stacked(parts):
    """Stack the per-seed numbers of one dataset: every label's recordings concatenated over the seeds."""
    first = parts[0]; labs = [str(l) for l in first['labels']]
    out = {'thr': first['thr'], 'labels': np.array(labs), 'methods': first['methods']}
    for lab in labs:
        out[lab] = np.concatenate([p[lab] for p in parts if len(p[lab])]) if any(len(p[lab]) for p in parts) else first[lab]
    return out


def compute(ctx):
    pass                                                                              # numbers are the pretrain panel's; the figure and table are made in draw


def draw(ctx):
    for ds in DATASETS:
        data = load_all(ctx.groups, load_npz, f'ica_components_{ds}.npz')
        parts = [p for v in data.values() for p in v]
        if not parts:
            print(f'  {ds}: no ica_components numbers (run the pretrain panel with --ilc-methods)'); continue
        render_methods(ds, stacked(parts), f'mean over {len(parts)} seeds', ctx.numbers('denoise', f'ica_components_{ds}.md'), ctx.figure('denoise', 'ica', f'ica_components_{ds}.png'))
