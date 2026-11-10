"""denoiser_ica_inject_task: does a denoiser give back the task information that injected noise took? -> pretrain/analysis/denoiser_ica_inject_task.npz (numbers only; the group panel denoiser_ica_inject_task draws).
Labelled datasets (--injt-datasets: BNCI2014001 4-class MI, BNCI2014009 P300). Per subject: the same artificial noise as denoiser_ica_inject (panels/shared/synth.py, per trial, at --injt-levels dB over the trial's own clean value)
is added to every trial, every method (panels/shared/denoise_methods.py) is applied to the noisy trials, and the cross-validated shrinkage LDA of denoiser_ica_task (balanced accuracy, 5-fold within subject; features
as ica_def_task) is read on: 'clean' (the trials before the noise), 'raw' (the noisy trials: what the noise costs) and each method's output. A method that gives back accuracy sits between raw and clean.
Saved [subjects, rows] per kind and level, rows = ('clean', *METHODS minus raw-first duplicate)."""
import os

import numpy as np

from panels.core.numbers import save_npz
from panels.pretrain.ica_def_task import TASKS, score
from panels.shared import ica_def as D
from panels.shared.methods import names
from panels.shared.denoise_methods import build
from panels.shared.synth import NOISE, frontal, scale, shapes
from panels.shared.task_filter.cells import MONT
from panels.shared.task_filter.context import filter_context

PRESETS = set()
ROWS = ('clean', *names(without=('random-removed',)))          # raw = the noisy trials


def add_args(flags):
    flags.add('--filter-source', default='multi', help="'multi' or a dataset name")
    flags.add('--filter-sources', nargs='+', help='the datasets whose heads build the multi filter (default: task_filter/fit.py SOURCES)')
    flags.add('--nr-thr', type=float, default=0.5, help='denoiser_ica: ICLabel probability for the ICLabel method')
    flags.add('--injt-datasets', nargs='+', default=['BNCI2014001'], help='denoiser_ica_inject_task: the labelled datasets')
    flags.add('--injt-subjects', type=int, default=5, help='denoiser_ica_inject_task: subjects per dataset (spread out)')
    flags.add('--injt-levels', type=float, nargs='+', default=[3, 8], help='denoiser_ica_inject_task: dB the scored quantity rises over the clean trial')


def compute(ctx):
    _, tf = filter_context(ctx, ctx.args.filter_source); rng = np.random.default_rng(0); arrays = {}
    for ds in ctx.args.injt_datasets:
        chans, apply = build(tf, ds, ctx.args.nr_thr); _, idx = D.channels(ds); kind_t = TASKS[ds]; fp = frontal(chans)
        lab = {m['label']: [m['cartesian'][k] for k in 'xyz'] for m in MONT}; xyz = np.array([lab[n] for n in chans])
        dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1); np.fill_diagonal(dist, np.inf); nbr = dist.argmin(1); res = {}; subs = 0
        for f in D.recordings(ds):
            if subs >= ctx.args.injt_subjects:
                break
            z = np.load(f); T = int(z['valid_end'][0]); y = np.unique(z['labels'], return_inverse=True)[1]; x = z['data'].astype(np.float64)[:, idx, :T]; x = x / x.std(); name = os.path.basename(f).split('_')[0]; row = {}
            try:
                clean = score(x, y, kind_t)[0]
                for kind in NOISE:
                    n0 = shapes(kind, len(x), len(chans), T, xyz, rng); ch = np.abs(n0).max(-1).argmax(-1) if kind == 'electrode' else None
                    for db in ctx.args.injt_levels:
                        n = scale(kind, x, n0, db, fp, ch, nbr); sig = apply(x + n)
                        row[(kind, db)] = [clean] + [score(sig[m], y, kind_t)[0] for m in ROWS[1:]]
                        print(f'  {ds} {name} {kind} {db:g} dB: ' + ' '.join(f'{m} {v:.2f}' for m, v in zip(ROWS, row[(kind, db)])), flush=True)
            except Exception as e:
                print(f'  {ds} {name}: skipped ({type(e).__name__}: {e})'); continue
            for k, v in row.items():
                res.setdefault(k, []).append(v)
            subs += 1
        for (kind, db), v in res.items():
            arrays[f'{ds}__{kind}__{db:g}'] = np.array(v, float)
    save_npz(ctx.numbers('denoiser_ica_inject_task.npz'), rows=np.array(ROWS), levels=np.array(ctx.args.injt_levels), datasets=np.array(ctx.args.injt_datasets), **arrays)
