"""denoiser_ica_task: does a denoiser keep the task information? -> pretrain/analysis/denoiser_ica_task.npz (numbers only; the group panel denoiser_ica reads them). Labelled datasets only: BNCI2014001 (4-class MI)
and BNCI2014009 (P300). Per subject, every method is applied to the subject's trials (panels/shared/denoise_methods.py), then the same cross-validated shrinkage LDA as panels/pretrain/ica_def_task.py (balanced accuracy).
Rows: raw, ICLabel (the artifact components removed), random-removed (as many randomly chosen ICA components removed as ICLabel removed, mean of draws: the dimension control), backbone64, atoms -artifacts (and keep eye), ASR 5, shuffled labels (raw trials, labels permuted, mean of draws: the chance level of this probe).
Two probes: the within-subject 5-fold CV above (arrays[<dataset>]) and a leave-one-subject-out score (arrays[<dataset>__loso], same layout): per method, the features of every subject (each subject's features standardised over its own trials, no labels used) from that method's output, the LDA trained on the other subjects and tested on the held-out one; random-removed = mean over the draws (a subject without an artifact component keeps its raw features), shuffled labels = the training labels permuted within each subject.
Read: method minus raw (does it cost task information?) and method minus random-removed (is the loss specific?). The ICA behind ICLabel is the one of ica_def_task (shared cache); subjects without an artifact component have no random row."""

import numpy as np

from panels.core.numbers import save_npz
from panels.pretrain.ica_def_task import TASKS, features, score
from panels.shared import ica_def as D
from panels.shared.methods import names
from panels.shared.denoise_methods import build
from panels.shared.loso import loso
from panels.shared.task_filter.context import filter_context

PRESETS = set()
METHODS = (*names(), 'shuffled labels')


def add_args(flags):
    flags.add('--filter-source', default='multi', help="'multi' or a dataset name")
    flags.add('--filter-sources', nargs='+', help='the datasets whose heads build the multi filter (default: task_filter/fit.py SOURCES)')
    flags.add('--nr-thr', type=float, default=0.5, help='denoiser_ica: ICLabel probability for the ICLabel method')
    flags.add('--nrt-datasets', nargs='+', default=['BNCI2014001', 'PhysionetMI', 'BNCI2014004', 'BNCI2014009', 'BNCI2014008', 'Nakanishi2015', 'Kalunga2016', 'Sleep_EDFx', 'TUAB'],
              help='denoiser_ica_task: the labelled datasets (MI, P300, SSVEP, sleep, clinical since 2026-11-22)')
    flags.add('--nrt-recs', type=int, default=12, help='denoiser_ica_task: subjects per dataset, spread over the list (TUAB: half normal, half abnormal)')
    flags.add('--nrt-trials', type=int, default=300, help='denoiser_ica_task: at most this many trials per subject (stratified)')
    flags.add('--task-draws', type=int, default=3, help='ica_def_task / denoiser_ica_task: random component draws for the control rows')


def pick(ds, n):
    """n recordings spread evenly over the dataset's list; TUAB: n / 2 of each label (one label per recording)."""
    r = D.recordings(ds)
    if ds != 'TUAB':
        return [r[i] for i in np.unique(np.linspace(0, len(r) - 1, min(n, len(r))).round().astype(int))]
    by = {}
    for f in r:
        by.setdefault(int(np.load(f)['labels'][0]), []).append(f)
        if all(len(v) >= n // 2 for v in by.values()) and len(by) == 2:
            break
    return [f for v in by.values() for f in v[:n // 2]]


def cap(lab, n, rng):
    """Indices of at most n trials, stratified by label (every trial if fewer)."""
    if len(lab) <= n:
        return np.arange(len(lab))
    u, c = np.unique(lab, return_counts=True); k = np.maximum(1, np.round(c / c.sum() * n).astype(int))
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(lab == a), min(m, (lab == a).sum()), replace=False) for a, m in zip(u, k)]))


def compute(ctx):
    _, tf = filter_context(ctx, ctx.args.filter_source); thr, rng = ctx.args.nr_thr, np.random.default_rng(0)
    arrays = {}
    for ds in ctx.args.nrt_datasets:
        chans, apply = build(tf, ds, thr); _, idx = D.channels(ds); kind = TASKS[ds]; res = []; Fs, Rfs, Ys = [], [], []
        for f in pick(ds, ctx.args.nrt_recs):
            z = np.load(f); T = int(z['valid_end'][0]); lab = np.asarray(z['labels']); sel = cap(lab, ctx.args.nrt_trials, rng)
            y = lab[sel]; x = z['data'][sel].astype(np.float64)[:, idx, :T]; x = x / x.std(); one = len(np.unique(y)) < 2      # TUAB: one label per recording -> loso only
            try:
                keep = {}; sig = apply(x, keep); row = {m: (score(sig[m], np.unique(y, return_inverse=True)[1], kind) if not one else (np.nan, np.nan)) for m in METHODS if m in sig}
                art = np.flatnonzero(D.artifact_mask(keep)) if 'ica' in keep else np.zeros(0, int); n = keep['ica'].n_components_ if 'ica' in keep else 0      # no ICA (< 3 channels): no random row
                row['shuffled labels'] = tuple(np.mean([score(x, rng.permutation(np.unique(y, return_inverse=True)[1]), kind) for _ in range(ctx.args.task_draws)], 0)) if not one else (np.nan, np.nan)      # chance control: raw trials, labels permuted
                rsig = [x - D.remove(x.astype(np.float32) * 1e-5, chans, keep['ica'], rng.choice(n, len(art), replace=False)).astype(np.float64) * 1e5 for _ in range(ctx.args.task_draws)] if len(art) else []
                if rsig:
                    row['random-removed'] = tuple(np.mean([score(w, np.unique(y, return_inverse=True)[1], kind) for w in rsig], 0)) if not one else (np.nan, np.nan)
                fm = {m: features(sig[m], kind) for m in METHODS if m in sig}; rf = [features(w, kind) for w in rsig] if rsig else [fm['raw']] * ctx.args.task_draws
            except Exception as e:
                print(f'  {ds} {f}: skipped ({type(e).__name__}: {e})'); continue
            res.append([row.get(m, (np.nan, np.nan)) for m in METHODS]); Fs.append(fm); Rfs.append(rf); Ys.append(y)
            print(f'  {ds} {len(res)}: {len(art)} artifact components, balanced accuracy ' + ' '.join(f'{m} {r[0]:.2f}' for m, r in zip(METHODS, res[-1])), flush=True)
        arrays[ds] = np.array(res, float)
        if len(Ys) > 2:
            arrays[f'{ds}__loso'] = loso(Fs, Ys, METHODS, rng, ctx.args.task_draws, Rfs, between=ds == 'TUAB'); print(f'  {ds} leave-one-subject-out balanced accuracy: ' + ' '.join(f'{m} {np.nanmean(arrays[ds + "__loso"][:, j, 0]):.3f}' for j, m in enumerate(METHODS)), flush=True)
    save_npz(ctx.numbers('denoiser_ica_task.npz'), methods=np.array(METHODS), datasets=np.array(ctx.args.nrt_datasets), **arrays)
