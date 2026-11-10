"""denoiser_ica_inject: third definition of noise, noise we add ourselves -> pretrain/analysis/denoiser_ica_inject_<dataset>.npz (numbers only; the group panel denoiser_ica_inject draws). Windows of a mostly clean dataset
(--inj-dataset) get one artificial noise added (panels/shared/synth.py: eye blink + step, muscle burst, electrode pop, 60 Hz line) at --inj-levels dB over the window's own clean value of the quantity that noise is scored on.
Both the clean windows x and the noise n are known, so every method's output c (panels/shared/denoise_methods.py, applied to x + n) is regressed on them, c ~ s*x + a*n over the recording: s = signal kept (1 = all),
a = noise left (1 = untouched, 0 = gone). Raw reads s = a = 1. SNR change = 20 log10(s / a) (0 = no change, > 0 cleaner); rrmse = ||c - x|| / ||x|| (raw = the noise's own size). Saved per kind and level, [recordings, methods]:
<kind>__<db>__{signal,left,rrmse}. Caveat: injected noise is simpler than recorded noise (known shape, one source), so a method can do better here than on real recordings."""
import os

import numpy as np

from panels.core.numbers import save_npz
from panels.shared import ica_def as D
from panels.shared.methods import names
from panels.shared.denoise_methods import build
from panels.shared.synth import NOISE, frontal, scale, shapes
from panels.shared.task_filter.cells import MONT
from panels.shared.task_filter.context import filter_context
from panels.shared.task_filter.tests import kept

PRESETS = set()
METHODS = names(without=('random-removed',))


def add_args(flags):
    flags.add('--filter-source', default='multi', help="'multi' or a dataset name")
    flags.add('--filter-sources', nargs='+', help='the datasets whose heads build the multi filter (default: task_filter/fit.py SOURCES)')
    flags.add('--nr-thr', type=float, default=0.5, help='denoiser_ica: ICLabel probability for the ICLabel method')
    flags.add('--inj-dataset', default='PhysionetMI', help='denoiser_ica_inject: the mostly clean dataset the noise is added to')
    flags.add('--inj-recs', type=int, default=4, help='denoiser_ica_inject: recordings (spread out)')
    flags.add('--inj-windows', type=int, default=60, help='denoiser_ica_inject: windows per recording')
    flags.add('--inj-levels', type=float, nargs='+', default=[1, 3, 5, 8, 12], help='denoiser_ica_inject: dB the scored quantity rises over the clean window')


def compute(ctx):
    ds = ctx.args.inj_dataset; _, tf = filter_context(ctx, ctx.args.filter_source); chans, apply = build(tf, ds, ctx.args.nr_thr); _, idx = D.channels(ds)
    lab = {m['label']: [m['cartesian'][k] for k in 'xyz'] for m in MONT}; xyz = np.array([lab[n] for n in chans])
    dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1); np.fill_diagonal(dist, np.inf); nbr = dist.argmin(1); fp = frontal(chans)
    rng = np.random.default_rng(0); res = {}; done = 0
    for f in D.recordings(ds):
        if done >= ctx.args.inj_recs:
            break
        s = D.sample(ds, f, idx, ctx.args.inj_windows)
        if s is None:
            continue
        x = s[0]; x = x / x.std((1, 2), keepdims=True); name = os.path.basename(f).split('_')[0]; T = x.shape[-1]; row = {}
        try:
            for kind in NOISE:
                n0 = shapes(kind, len(x), len(chans), T, xyz, rng); ch = np.abs(n0).max(-1).argmax(-1) if kind == 'electrode' else None
                for db in ctx.args.inj_levels:
                    n = scale(kind, x, n0, db, fp, ch, nbr); sig = apply(x + n)
                    for m in METHODS:
                        s_, a_ = kept(sig[m], x, n); row.setdefault((kind, db, m), []).append((s_, a_, float(np.sqrt(((sig[m] - x) ** 2).sum() / (x ** 2).sum()))))
                    print(f'  {ds} {name} {kind} {db:g} dB: ' + ' '.join(f'{m} {row[(kind, db, m)][-1][0]:.2f}/{row[(kind, db, m)][-1][1]:.2f}' for m in METHODS), flush=True)
        except Exception as e:
            print(f'  {ds} {name}: skipped ({type(e).__name__}: {e})'); continue
        for k, v in row.items():
            res.setdefault(k, []).append(v[0])
        done += 1
    arrays = {}
    for kind in NOISE:
        for db in ctx.args.inj_levels:
            a = np.array([res[(kind, db, m)] for m in METHODS], float).transpose(1, 0, 2)               # [recordings, methods, 3]
            for j, k in enumerate(('signal', 'left', 'rrmse')):
                arrays[f'{kind}__{db:g}__{k}'] = a[..., j]
    save_npz(ctx.numbers(f'denoiser_ica_inject_{ds}.npz'), methods=np.array(METHODS), levels=np.array(ctx.args.inj_levels), dataset=np.array(ds), **arrays)
