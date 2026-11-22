"""ica_def_task: does the 'artifact' part of the ICA + ICLabel definition carry task information? A test of the definition (not of a denoiser) -> output/ica_def/task_<dataset>.npz, task.md,
docs/figures/analysis/ica_def/task.png. Needs labelled trials: BNCI2014001 (4-class MI), BNCI2015001 (2-class MI), BNCI2014009 (P300 target / non-target); the Lee2019_ERP and Siena caches carry no event labels.
Per subject: one ICA + ICLabel on all the subject's trials (unsupervised, so no label leaks; cached), then a cross-validated linear classifier (shrinkage LDA, 5 stratified folds) on five signals:
  raw; clean = raw minus the artifact components; random-removed = raw minus the same number of randomly chosen components (3 draws, mean); artifact-only = the artifact components' part; random-only = the same
  number of random components' part (3 draws, mean). The random rows control for dimension: a signal made of k components has less to classify with than raw.
Features: MI = log variance of 8-30 Hz per channel in samples 300-700 of the trial window (0.5 to 3.5 s after the cue; the cache holds 1 s before to 4 s after); P300 = the 1 s epoch averaged to 25 Hz.
Scores: balanced accuracy (chance 1 / classes) and, for 2 classes, AUC. Reads: clean against raw (does the removal cost task information?), clean against random-removed (is the loss specific?), artifact-only against
random-only (is the artifact part more or less informative than any k components?). Subjects with no artifact component are NaN in the artifact rows. Components at --def-thr."""
import numpy as np

from panels.shared import ica_def as D
from panels.shared.task_filter.tests import iclabel_clean

PRESETS = set()
NEEDS_CHECKPOINT = False
TASKS = {'BNCI2014001': 'mi', 'BNCI2015001': 'mi', 'BNCI2014009': 'p300',
         'PhysionetMI': 'mi', 'BNCI2014004': 'mi', 'BNCI2014008': 'p300', 'Nakanishi2015': 'ssvep', 'Kalunga2016': 'ssvep',      # the rest: denoiser_ica_task's
         'Sleep_EDFx': 'band', 'TUAB': 'band'}                         # wider set (2026-11-22, user)
SIGNALS = ('raw', 'clean', 'random-removed', 'artifact-only', 'random-only')


def add_args(flags):
    flags.add('--def-thr', type=float, default=0.5, help='ica_def panels: ICLabel probability a component needs to take its class')
    flags.add('--task-datasets', nargs='+', default=['BNCI2014001', 'BNCI2015001', 'BNCI2014009'], help='ica_def_task: the labelled datasets')
    flags.add('--task-draws', type=int, default=3, help='ica_def_task: random component draws for the control rows')


def features(w, kind):                                                  # w [N, C, T] -> [N, F]
    from scipy.signal import butter, sosfiltfilt
    if kind == 'mi':
        v = sosfiltfilt(butter(4, [8, 30], 'bandpass', fs=200, output='sos'), w, axis=-1)[..., 300:700]
        return np.log(v.var(-1) + 1e-12)
    if kind in ('ssvep', 'band'):                                         # ssvep: log power 5-45 Hz at the trial's own resolution (no stimulus list); band: 5 log band powers
        from scipy.signal import periodogram
        f, P = periodogram(w, fs=200, axis=-1)
        if kind == 'ssvep':
            return np.log(P[..., (f >= 5) & (f <= 45)] + 1e-12).reshape(len(w), -1)
        return np.log(np.stack([P[..., (f >= a) & (f < b)].mean(-1) for a, b in ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))], -1) + 1e-12).reshape(len(w), -1)
    n = w.shape[-1] // 8 * 8
    return w[..., :n].reshape(len(w), w.shape[1], -1, 8).mean(-1).reshape(len(w), -1)       # split time into (25 x 8), average the 8; channels stay in front


def score(w, y, kind):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    f = features(w, kind); pred = np.zeros(len(y), int); prob = np.zeros((len(y), len(np.unique(y))))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(f, y):
        m = LDA(solver='lsqr', shrinkage='auto').fit(f[tr], y[tr]); pred[te] = m.predict(f[te]); prob[np.ix_(te, m.classes_)] = m.predict_proba(f[te])   # a rare class can miss a training fold
    return balanced_accuracy_score(y, pred), (roc_auc_score(y, prob[:, 1]) if prob.shape[1] == 2 else np.nan)


def compute(ctx):
    thr, rng = ctx.args.def_thr, np.random.default_rng(0)
    for ds in ctx.args.task_datasets:
        chans, idx = D.channels(ds); kind = TASKS[ds]; res = []; ks = []
        for f in D.recordings(ds):
            z = np.load(f); T = int(z['valid_end'][0]); y = np.unique(z['labels'], return_inverse=True)[1]; x = z['data'].astype(np.float64)[:, idx, :T]; x = x / x.std()
            keep = {}; w = x.astype(np.float32) * 1e-5
            try:
                iclabel_clean(w, chans, thr, keep, None, f'datas/finetune/{ds}/ica_cache')
                art = np.flatnonzero(D.artifact_mask(keep)); k = len(art); ica = keep['ica']; n = ica.n_components_
                row = {'raw': score(x, y, kind)}
                if k:
                    only = D.remove(w, chans, ica, art).astype(np.float64) * 1e5; row['clean'] = score(x - only, y, kind); row['artifact-only'] = score(only, y, kind)
                    rr, ro = [], []
                    for _ in range(ctx.args.task_draws):
                        r = rng.choice(n, k, replace=False); part = D.remove(w, chans, ica, r).astype(np.float64) * 1e5; rr.append(score(x - part, y, kind)); ro.append(score(part, y, kind))
                    row['random-removed'], row['random-only'] = tuple(np.mean(rr, 0)), tuple(np.mean(ro, 0))
            except Exception as e:
                print(f'  {ds} {f}: skipped ({type(e).__name__}: {e})'); continue
            res.append([row.get(s, (np.nan, np.nan)) for s in SIGNALS]); ks.append(k)
            print(f'  {ds} {len(res)}: {k} artifact components, balanced accuracy ' + ' '.join(f'{s} {r[0]:.2f}' for s, r in zip(SIGNALS, res[-1])), flush=True)
        np.savez(D.out('task', ds, 'npz'), res=np.array(res, float), k=np.array(ks), thr=np.array(thr))


def draw(ctx):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = {ds: np.load(D.out('task', ds, 'npz')) for ds in ctx.args.task_datasets}; data = {ds: z for ds, z in data.items() if len(z['res'])}
    se = lambda v: np.nanstd(v, ddof=1) / np.sqrt(max(1, np.sum(~np.isnan(v))))
    L = [f'Task information in ICA + ICLabel parts (threshold {ctx.args.def_thr:g}); shrinkage LDA, 5-fold CV per subject; mean over subjects (SE). bal.acc = balanced accuracy; chance 1 / classes. '
         'random rows = the same number of randomly chosen components (mean of draws).', '', '| dataset | subjects | artifact comps (mean) | metric | ' + ' | '.join(SIGNALS) + ' |', '|---|---|---|---|' + '---|' * len(SIGNALS)]
    for ds, z in data.items():
        for j, m in enumerate(('bal.acc', 'AUC')):
            if np.isnan(z['res'][:, :, j]).all():
                continue
            L.append(f'| {ds} | {len(z["res"])} | {z["k"].mean():.1f} | {m} | ' + ' | '.join(f'{np.nanmean(z["res"][:, i, j]):.3f} ({se(z["res"][:, i, j]):.3f})' for i in range(len(SIGNALS))) + ' |')
    L += ['', 'Paired differences in balanced accuracy (second minus first), mean over subjects (subjects where it is higher / subjects compared):', '']
    for ds, z in data.items():
        b = z['res'][:, :, 0]
        for a, c in (('raw', 'clean'), ('random-removed', 'clean'), ('random-only', 'artifact-only')):
            d = b[:, SIGNALS.index(c)] - b[:, SIGNALS.index(a)]; ok = ~np.isnan(d)
            L.append(f'- {ds}: {a} -> {c}: {np.nanmean(d):+.3f} ({np.sum(d[ok] > 0)}/{ok.sum()})')
    open(D.out('task', 'all', 'md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    fig, ax = plt.subplots(1, len(data), figsize=(5 * len(data), 4), squeeze=False)
    for a, (ds, z) in zip(ax[0], data.items()):
        b = z['res'][:, :, 0]; a.bar(range(len(SIGNALS)), np.nanmean(b, 0), yerr=[se(b[:, i]) for i in range(len(SIGNALS))], color=['#222222', '#eda100', '#b9b9b9', '#d62728', '#e8b3b3'])
        a.axhline(1 / len(np.unique(np.load(D.recordings(ds)[0])['labels'])), color='k', lw=.8, ls='--'); a.set_xticks(range(len(SIGNALS))); a.set_xticklabels(SIGNALS, rotation=30, ha='right', fontsize=8); a.set_title(f'{ds} ({TASKS[ds]})'); a.set_ylabel('balanced accuracy')
    fig.suptitle(f'Task information in the ICA + ICLabel parts (threshold {ctx.args.def_thr:g}); dashed = chance', fontsize=10); fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(D.out('task', '', 'png'), dpi=110); plt.close(fig); print('  -> ' + D.out('task', '', 'png'))
