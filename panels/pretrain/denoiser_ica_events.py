"""denoiser_ica_events: where does a denoiser act, judged by the experts' annotations (TUAR, TUEV)? -> pretrain/analysis/denoiser_ica_events.npz (numbers only; the group panel denoiser_ica_events draws).
Per recording up to --ev-windows windows of each annotation group (TUAR: background, eye movement, muscle, electrode, chewing, mixed; TUEV: background, eyem, artf, spsw, gped, pled), one scale per recording. Every method is applied
to the recording's windows (panels/shared/denoise_methods.py). Two readings that need no retraining and no ICLabel label:
  removed: per group and band (1-4, 4-8, 8-13, 13-30, 30-45 Hz, and 1-45 Hz) the share of the raw power the method took away, 1 - power after / power before. A denoiser that targets the artifact removes more in the artifact groups
    than in background, and the type's own band (muscle: 30-45 Hz) the most; one that keeps the clinical events (TUEV spsw / gped / pled) removes no more there than in background.
  auc_loro: [recordings, methods], the AUC of the artifact probability of score_loro on the labelled windows (artifact groups against background; the TUEV events are not in it), read on the raw windows (method 'raw': the quality of the detector itself) and on each method's output.
  shift: [recordings, methods], how far each method's windows lie from the raw windows in the detector's feature space (squared Mahalanobis distance / dimension, median over windows; raw on held-out folds = the baseline, about 1). A method far above it
    hands the detector windows it never saw, so its score and AUC are not trustworthy there. No labels needed.
  bin_removed: targeting, the windows of a recording ranked by their raw 1-45 Hz power (no label) in five bins, the power removed in each bin (1 = highest raw power); bin_art: the share of each bin annotated artifact.
  score_loro: the same read with one shared detector: trained on the RAW windows of every other recording (leave-one-recording-out; each recording's features standardised with the raw windows' own mean and spread, and the method's
    output with those same numbers, so a shift of the output is kept), read on the held-out recording's raw windows and each method's output."""
import numpy as np

from panels.core.numbers import save_npz
from panels.shared import ica_def as D
from panels.shared.methods import names
from panels.shared.denoise_methods import build
from panels.shared.task_filter.context import filter_context
from panels.shared.tuar_types import TYPES as TUAR_TYPES, window_types

PRESETS = set()
BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))
METHODS = names()
GROUPS = {'TUAR': TUAR_TYPES, 'TUEV': ('bckg', 'eyem', 'artf', 'spsw', 'gped', 'pled')}
ARTIFACT_GROUPS = {'TUAR': TUAR_TYPES[1:], 'TUEV': ('eyem', 'artf')}                   # the groups the score detector learns as artifact (against background)
TUEV_CODE = {'bckg': 5, 'eyem': 3, 'artf': 4, 'spsw': 0, 'gped': 1, 'pled': 2}         # cache label values (panels/shared/ica_def.py)


def add_args(flags):
    flags.add('--filter-source', default='multi', help="'multi' or a dataset name")
    flags.add('--filter-sources', nargs='+', help='the datasets whose heads build the multi filter (default: task_filter/fit.py SOURCES)')
    flags.add('--nr-thr', type=float, default=0.5, help='denoiser_ica: ICLabel probability for the ICLabel method')
    flags.add('--nr-patients', type=int, default=8, help='denoiser_ica: recordings per dataset (spread out)')
    flags.add('--task-draws', type=int, default=3, help='denoiser_ica_task / _events: random component draws for the control rows')
    flags.add('--det-datasets', nargs='+', default=['TUAR', 'TUEV'], help='denoiser_ica_events: the datasets with annotated artifacts')
    flags.add('--ev-windows', type=int, default=20, help='denoiser_ica_events: windows per annotation group and recording')
    flags.add('--ev-min', type=int, default=4, help='denoiser_ica_events: windows a group needs in a recording to be read')


def group_index(ds, f, z):
    """Per-window group index (into GROUPS[ds]) of one cache file, or None (TUAR recording whose windows do not match the annotations)."""
    y = z['labels']
    if ds == 'TUEV':
        inv = {TUEV_CODE[g]: i for i, g in enumerate(GROUPS['TUEV'])}
        return np.array([inv.get(int(v), -1) for v in y])
    import os
    t = window_types(int(os.path.basename(f).split('_')[0]), y)
    return None if t is None else np.asarray(t)


def sample(ds, f, idx, n, nmin, spare=True):
    """-> (windows [N, C, T] on one scale per recording, group index [N]) or None: up to n windows of every group, the recording needs a background and at least one artifact group of nmin (TUEV: and clinical events too, unless spare=False: the detector's pool does not need them)."""
    z = np.load(f); g = group_index(ds, f, z)
    if g is None:
        return None
    T = int(z['valid_end'][0]); rng = np.random.default_rng(int(f.split('/')[-1].split('_')[0]))
    counts = np.bincount(g[g >= 0], minlength=len(GROUPS[ds]))
    art = [GROUPS[ds].index(a) for a in ARTIFACT_GROUPS[ds]]
    if counts[0] < nmin or counts[art].sum() < nmin or (spare and ds == 'TUEV' and counts[[GROUPS[ds].index(e) for e in ('spsw', 'gped', 'pled')]].sum() < nmin):     # TUEV: a recording needs clinical events too
        return None
    sel, grp = [], []
    for k in range(len(GROUPS[ds])):
        ii = np.flatnonzero(g == k)
        if len(ii) >= nmin:
            ii = rng.permutation(ii)[:n]; sel.append(ii); grp.append(np.full(len(ii), k))
    sel = np.concatenate(sel); grp = np.concatenate(grp)
    x = z['data'][sel][:, idx, :T].astype(np.float64)
    return x / x.std(), grp


DETECT = {'TUAR': ARTIFACT_GROUPS['TUAR'], 'TUEV': ('eyem',)}          # what the detector calls artifact: TUEV's generic `artf` is not separable from background (AUC 0.54, 17 recordings), so only eye movement (0.99)


def features(w):
    """windows [N, C, T] (200 Hz) -> [N, C * 5] log band power."""
    from scipy.signal import welch
    f, P = welch(w, fs=200, nperseg=200, axis=-1)
    return np.log(np.stack([P[..., (f >= lo) & (f < hi)].mean(-1) for lo, hi in BANDS], -1) + 1e-12).reshape(len(w), -1)


def band_power(w):
    """windows [N, C, T] -> [N, 6] mean power over channels: the five bands and 1-45 Hz."""
    from scipy.signal import welch
    f, P = welch(w, fs=200, nperseg=200, axis=-1); P = P.mean(1)
    return np.stack([P[:, (f >= lo) & (f < hi)].mean(-1) for lo, hi in BANDS] + [P[:, (f >= 1) & (f < 45)].mean(-1)], -1)


def removed(raw_p, out_p, grp, ng):
    """[ng, 6]: 1 - power after / before per group (nan: group absent)."""
    r = np.full((ng, raw_p.shape[1]), np.nan)
    for k in range(ng):
        m = grp == k
        if m.any():
            r[k] = 1 - out_p[m].sum(0) / raw_p[m].sum(0)
    return r


NB = 5


def targeting(raw_p, out_p, grp, art_k):
    """Windows ranked by their raw 1-45 Hz power (within the recording, lowest first), in NB equal bins -> (power removed per bin [NB] = 1 - power after / before, share of the bin's windows annotated artifact [NB]).
    The ranking uses no label and no ICLabel; the second number says whether the top bins are the annotated noisy ones."""
    rank = np.argsort(np.argsort(raw_p[:, 5])); b = np.minimum(rank * NB // len(rank), NB - 1)
    return (np.array([1 - out_p[b == k, 5].sum() / raw_p[b == k, 5].sum() for k in range(NB)]), np.array([np.isin(grp[b == k], art_k).mean() for k in range(NB)]))


def shift(Fr, Fms):
    """How far a method's windows lie from the raw windows in the detector's own feature space, no labels: squared Mahalanobis distance / dimension to the raw cloud (mean and shrunk covariance of the raw features of the other folds, 5-fold),
    median over windows. Raw read on its held-out folds = the baseline (about 1); a method clearly above it hands the detector windows it was never trained on. Fms: list of feature arrays (draws), averaged. -> (raw, method)."""
    from sklearn.covariance import LedoitWolf
    from sklearn.model_selection import KFold
    dr = np.zeros(len(Fr)); dm = [np.zeros(len(Fr)) for _ in Fms]
    for tr, te in KFold(5, shuffle=True, random_state=0).split(Fr):
        lw = LedoitWolf().fit(Fr[tr]); dr[te] = lw.mahalanobis(Fr[te]) / Fr.shape[1]
        for d, F in zip(dm, Fms):
            d[te] = lw.mahalanobis(F[te]) / Fr.shape[1]
    return float(np.median(dr)), float(np.mean([np.median(d) for d in dm]))


def scores_loro(rec, names, pool, ng):
    """rec: per evaluated recording (raw features Fr, {method: [features of each draw]}, group index, target); names: their files; pool: {file: (raw features, target)} of EVERY recording of the dataset that qualifies (the detector needs no ICA, so
    it trains on all of them). -> [recordings, methods, ng] mean artifact probability per group of the shared leave-one-recording-out detector (the held-out recording is not in its training), [recordings, methods] AUC."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.metrics import roc_auc_score
    st = {f: ((F - F.mean(0)) / (F.std(0) + 1e-6))[t >= 0] for f, (F, t) in pool.items()}; yy = {f: t[t >= 0] for f, (F, t) in pool.items()}
    out = np.full((len(rec), len(METHODS), ng), np.nan); auc = np.full((len(rec), len(METHODS)), np.nan)
    for r, (Fr, Fm, grp, target) in enumerate(rec):
        keys = [f for f in pool if f != names[r]]; mu, sd = Fr.mean(0), Fr.std(0) + 1e-6
        mdl = LDA(solver='lsqr', shrinkage='auto').fit(np.concatenate([st[f] for f in keys]), np.concatenate([yy[f] for f in keys]))
        for j, m in enumerate(METHODS):
            p = np.mean([mdl.predict_proba((F - mu) / sd)[:, 1] for F in Fm[m]], 0) if m != 'raw' else mdl.predict_proba((Fr - mu) / sd)[:, 1]
            for k in range(ng):
                if (grp == k).any():
                    out[r, j, k] = p[grp == k].mean()
            lab = target >= 0; auc[r, j] = roc_auc_score(target[lab], p[lab]) if len(set(target[lab])) == 2 else np.nan
    return out, auc


def compute(ctx):
    _, tf = filter_context(ctx, ctx.args.filter_source); thr, rng = ctx.args.nr_thr, np.random.default_rng(0)
    arrays = {}
    for ds in ctx.args.det_datasets:
        groups = GROUPS[ds]; det_k = [groups.index(a) for a in DETECT[ds]]; ng = len(groups); chans, apply = build(tf, ds, thr); _, idx = D.channels(ds); R, N, REC, TB, TF, DS, FN = [], [], [], [], [], [], []; pool = {}
        for f in D.recordings(ds):                                                  # the detector trains on every qualifying recording: raw windows only, no ICA
            s_ = sample(ds, f, idx, ctx.args.ev_windows, ctx.args.ev_min, spare=False)
            if s_ is not None:
                pool[f] = (features(s_[0]), np.where(np.isin(s_[1], det_k), 1, np.where(s_[1] == 0, 0, -1)))
        print(f'  {ds}: the detector trains on {len(pool)} recordings (leave one out)', flush=True)
        art_k = [groups.index(a) for a in ARTIFACT_GROUPS[ds]]
        for f in D.recordings(ds):
            if len(R) >= ctx.args.nr_patients:
                break
            s = sample(ds, f, idx, ctx.args.ev_windows, ctx.args.ev_min)
            if s is None:
                continue
            x, grp = s
            try:
                keep = {}; sig = apply(x, keep); art = np.flatnonzero(D.artifact_mask(keep)); n = keep['ica'].n_components_
                rsig = [x - D.remove(x.astype(np.float32) * 1e-5, chans, keep['ica'], rng.choice(n, len(art), replace=False)).astype(np.float64) * 1e5 for _ in range(ctx.args.task_draws)] if len(art) else [x]
                outs = {m: [sig[m]] for m in METHODS if m in sig}; outs['random-removed'] = rsig
                raw_p = band_power(x); Fr = features(x); target = np.where(np.isin(grp, det_k), 1, np.where(grp == 0, 0, -1))
                row_r, row_d = [], []; Fm = {m: [features(w) for w in outs[m]] for m in METHODS if m != 'raw'}
                row_b = [np.mean([targeting(raw_p, band_power(w), grp, art_k)[0] for w in outs[m]], 0) for m in METHODS]; frac = targeting(raw_p, raw_p, grp, art_k)[1]
                for m in METHODS:
                    row_r.append(np.mean([removed(raw_p, band_power(w), grp, ng) for w in outs[m]], 0))
                    row_d.append(shift(Fr, [features(w) for w in outs[m]])[1] if m != 'raw' else shift(Fr, [Fr])[0])
            except Exception as e:
                print(f'  {ds} {f}: skipped ({type(e).__name__}: {e})'); continue
            R.append(row_r); DS.append(row_d); TB.append(row_b); TF.append(frac); N.append(np.bincount(grp, minlength=ng)); REC.append((Fr, Fm, grp, target)); FN.append(f)
            print(f'  {ds} {len(R)}: {len(art)} artifact components, windows per group ' + ' '.join(f'{g} {c}' for g, c in zip(groups, N[-1])) + '; 1-45 Hz removed in background / artifact: ' +
                  ' '.join(f'{m} {np.nanmean(row_r[j][0, 5]):.2f}/{np.nanmean(row_r[j][art_k, 5]):.2f}' for j, m in enumerate(METHODS) if m in ('ICLabel', 'atoms -artifacts', 'ASR 5')), flush=True)
        arrays[f'{ds}__shift'] = np.array(DS, float); arrays[f'{ds}__bin_removed'] = np.array(TB, float); arrays[f'{ds}__bin_art'] = np.array(TF, float); arrays[f'{ds}__removed'] = np.array(R, float); arrays[f'{ds}__n'] = np.array(N, int)
        if len(REC) > 2:
            arrays[f'{ds}__score_loro'], arrays[f'{ds}__auc_loro'] = scores_loro(REC, FN, pool, ng)
    save_npz(ctx.numbers('denoiser_ica_events.npz'), methods=np.array(METHODS), datasets=np.array(ctx.args.det_datasets), bands=np.array([f'{lo}-{hi}' for lo, hi in BANDS] + ['1-45']),
             **{f'{d}__groups': np.array(GROUPS[d]) for d in ctx.args.det_datasets}, **arrays)
