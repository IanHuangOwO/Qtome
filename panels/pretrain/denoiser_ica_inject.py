"""denoiser_ica_inject: third definition of noise, noise we add ourselves -> pretrain/analysis/denoiser_ica_inject_<dataset>.npz (numbers only; the group panel denoiser_ica_inject draws). Windows of a mostly clean dataset
(--inj-dataset) get one artificial noise added (panels/shared/synth.py: measured eye, measured muscle, electrode pop, measured line; since 2026-11-23 also eye_edn / muscle_edn, EEGdenoiseNet's own EOG / EMG segments,
the noise the two outside networks were trained on, scored like eye / muscle) at --inj-levels dB over the window's own clean value of the quantity that noise is scored on.
Both the clean windows x and the noise n are known, so every method's output c (panels/shared/denoise_methods.py, applied to x + n) is regressed on them, c ~ s*x + a*n over the recording: s = signal kept (1 = all),
a = noise left (1 = untouched, 0 = gone). Raw reads s = a = 1. SNR change = 20 log10(s / a) (0 = no change, > 0 cleaner); rrmse = ||c - x|| / ||x|| (raw = the noise's own size). Saved per kind and level, [recordings, methods]:
<kind>__<db>__{signal,left,rrmse}; eye also {blink_left,step_left} (c ~ s*x + a_b*blink + a_s*step: the two parts scored apart, since the step carries most of the eye's
energy). Since 2026-11-20 the eye event (blink + step) is in --inj-eye-share of the windows only (a separate draw, so the other kinds are unchanged): with an event in every window
the recording-relative gates calibrate on blinks. Caveat: injected noise is simpler than recorded noise (known shape, one source), so a method can do better here than on real recordings."""
import os

import numpy as np

from panels.core.numbers import save_npz
from panels.shared import ica_def as D
from panels.shared.methods import names
from panels.shared.denoise_methods import build
from panels.shared.synth import BASE, FS, NOISE, frontal, scale, shapes
from panels.shared.task_filter.cells import MONT
from panels.shared.task_filter.context import filter_context
from panels.shared.task_filter.tests import kept

PRESETS = set()
METHODS = names(without=('random-removed',)) + ('notch 50/60',)      # notch: injection panel only, the line-noise reference (since 2026-11-22)


def notch(y):
    from scipy.signal import filtfilt, iirnotch
    for hz in (50, 60):
        b, a = iirnotch(hz, 30, FS); y = filtfilt(b, a, y, axis=-1)
    return y


def add_args(flags):
    flags.add('--filter-source', default='multi', help="'multi' or a dataset name")
    flags.add('--filter-sources', nargs='+', help='the datasets whose heads build the multi filter (default: task_filter/fit.py SOURCES)')
    flags.add('--nr-thr', type=float, default=0.5, help='denoiser_ica: ICLabel probability for the ICLabel method')
    flags.add('--inj-dataset', default='PhysionetMI', help='denoiser_ica_inject: the mostly clean dataset the noise is added to')
    flags.add('--inj-recs', type=int, default=4, help='denoiser_ica_inject: recordings (spread out)')
    flags.add('--inj-windows', type=int, default=60, help='denoiser_ica_inject: windows per recording')
    flags.add('--inj-eye-share', type=float, default=0.2, help='denoiser_ica_inject: share of windows that get the eye event (the rest stay clean)')
    flags.add('--inj-kinds', nargs='+', help='denoiser_ica_inject: run only these noise kinds (the others are still drawn, so every draw stays the same) and merge them into the saved numbers')
    flags.add('--inj-levels', type=float, nargs='+', default=[1, 3, 5, 8, 12], help='denoiser_ica_inject: dB the scored quantity rises over the clean window')


def kept_parts(c, x, nb, ns):
    """c ~ s*x + a_b*nb + a_s*ns over everything -> (a_b, a_s): how much of the blink and of the step is left."""
    A = np.stack([x.ravel(), nb.ravel(), ns.ravel()], 1)
    return tuple(float(v) for v in np.linalg.lstsq(A, c.ravel(), rcond=None)[0][1:])


def compute(ctx):
    ds = ctx.args.inj_dataset; _, tf = filter_context(ctx, ctx.args.filter_source); chans, apply = build(tf, ds, ctx.args.nr_thr); _, idx = D.channels(ds)
    lab = {m['label']: [m['cartesian'][k] for k in 'xyz'] for m in MONT}; xyz = np.array([lab[n] for n in chans])
    dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1); np.fill_diagonal(dist, np.inf); nbr = dist.argmin(1); fp = frontal(chans)
    rng = np.random.default_rng(0); erng = np.random.default_rng(1); nrng = np.random.default_rng(2);   # nrng: the EEGdenoiseNet kinds (added after the others, own draws)
    res = {}; done = 0
    for f in D.recordings(ds):
        if done >= ctx.args.inj_recs:
            break
        s = D.sample(ds, f, idx, ctx.args.inj_windows)
        if s is None:
            continue
        x = s[0]; x = x / x.std((1, 2), keepdims=True); name = os.path.basename(f).split('_')[0]; T = x.shape[-1]; row = {}
        try:
            for kind in NOISE:
                if kind == 'eye':
                    nb, ns = shapes(kind, len(x), len(chans), T, xyz, rng, parts=True)
                    on = np.zeros(len(x), bool); on[erng.choice(len(x), max(1, round(ctx.args.inj_eye_share * len(x))), replace=False)] = True
                    nb, ns = nb * on[:, None, None], ns * on[:, None, None]; n0 = nb + ns
                elif kind == 'eye_edn':                                  # the same eye share as the measured eye
                    on = np.zeros(len(x), bool); on[nrng.choice(len(x), max(1, round(ctx.args.inj_eye_share * len(x))), replace=False)] = True
                    n0 = shapes(kind, len(x), len(chans), T, xyz, nrng) * on[:, None, None]
                else:
                    n0 = shapes(kind, len(x), len(chans), T, xyz, nrng if kind in BASE else rng)
                if ctx.args.inj_kinds and kind not in ctx.args.inj_kinds:
                    continue                                              # drawn above (the random sequence stays the same), not run
                ch = np.abs(n0).max(-1).argmax(-1) if kind == 'electrode' else None
                for db in ctx.args.inj_levels:
                    n = scale(kind, x, n0, db, fp, ch, nbr); sig = apply(x + n); sig['notch 50/60'] = notch(x + n)
                    if kind == 'eye':
                        w = np.sqrt((n ** 2).sum((1, 2)) / np.maximum((n0 ** 2).sum((1, 2)), 1e-30))[:, None, None]      # the per-window scale, applied to each part
                    for m in METHODS:
                        s_, a_ = kept(sig[m], x, n); rr = float(np.sqrt(((sig[m] - x) ** 2).sum() / (x ** 2).sum()))
                        ab, as_ = kept_parts(sig[m], x, nb * w, ns * w) if kind == 'eye' else (np.nan, np.nan)
                        row.setdefault((kind, db, m), []).append((s_, a_, rr, ab, as_))
                    print(f'  {ds} {name} {kind} {db:g} dB: ' + ' '.join(f'{m} {row[(kind, db, m)][-1][0]:.2f}/{row[(kind, db, m)][-1][1]:.2f}' for m in METHODS), flush=True)
        except Exception as e:
            print(f'  {ds} {name}: skipped ({type(e).__name__}: {e})'); continue
        for k, v in row.items():
            res.setdefault(k, []).append(v[0])
        done += 1
    arrays, path = {}, ctx.numbers(f'denoiser_ica_inject_{ds}.npz')
    if ctx.args.inj_kinds:                                                # keep the other kinds' saved numbers (same methods and levels only)
        old = np.load(path)
        assert [str(m) for m in old['methods']] == list(METHODS) and list(old['levels']) == list(ctx.args.inj_levels), 'saved numbers have other methods / levels: run all kinds'
        arrays = {k: old[k] for k in old.files if k.split('__')[0] in NOISE and k.split('__')[0] not in ctx.args.inj_kinds}
    for kind in (ctx.args.inj_kinds or NOISE):
        for db in ctx.args.inj_levels:
            a = np.array([res[(kind, db, m)] for m in METHODS], float).transpose(1, 0, 2)               # [recordings, methods, 5]
            for j, k in enumerate(('signal', 'left', 'rrmse') + (('blink_left', 'step_left') if kind == 'eye' else ())):
                arrays[f'{kind}__{db:g}__{k}'] = a[..., j]
    save_npz(path, methods=np.array(METHODS), levels=np.array(ctx.args.inj_levels), dataset=np.array(ds), **arrays)
