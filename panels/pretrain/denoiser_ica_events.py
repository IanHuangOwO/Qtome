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
from panels.shared.tuar_types import TYPES as TUAR_TYPES, segment_types, window_types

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
    flags.add('--ev-recs', type=int, default=16, help='denoiser_ica_events: recordings per dataset that get every method (the detector trains on all qualifying ones; 16 since 2026-11-22, 8 left the detector AUC on a hard few)')
    flags.add('--ev-min', type=int, default=4, help='denoiser_ica_events: windows a group needs in a recording to be read')


def group_index(ds, f, z):
    """Per-window group index (into GROUPS[ds]) of one cache file, or None (TUAR recording whose windows do not match the annotations)."""
    y = z['labels']
    if ds == 'TUEV':
        inv = {TUEV_CODE[g]: i for i, g in enumerate(GROUPS['TUEV'])}
        return np.array([inv.get(int(v), -1) for v in y])
    import os
    t = window_types(int(os.path.basename(f).split('_')[0]), y, clean_bckg=True)      # background = no annotated artifact in the window (2026-11-22)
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
    if ds == 'TUAR':                                                      # per 1 s segment: one annotation type over all of it, background (none touches it) or -1
        sl = segment_types(int(f.split('/')[-1].split('_')[0]), z['labels'])[sel]
    else:                                                                 # TUEV: the 5 s window is centred on its 1 s event: the middle second carries the label
        sl = np.full((len(sel), T // SEG), -1); sl[:, (T // SEG) // 2] = grp
    return x / x.std(), grp, sl


COVER = 3                                                                # each artifact group (TUEV: and clinical event) evaluated in at least this many recordings


def pick_recordings(ds, idx, args):
    """The recordings that get every method: first, for each group (rarest first), the recordings with the most of its labelled segments until
    COVER of them have >= ev_min; then the rest in file order up to ev_recs; returned in file order. File order alone missed rare groups
    (TUAR chewing: 12 recordings, none among the first 16; 2026-11-22)."""
    cnt = {}
    for f in D.recordings(ds):
        s = sample(ds, f, idx, args.ev_windows, args.ev_min)
        if s is not None:
            cnt[f] = np.bincount(cut(s[0][:, :1], s[2])[1], minlength=len(GROUPS[ds]))
    chosen = []
    for k in sorted(range(1, len(GROUPS[ds])), key=lambda k: sum(c[k] >= args.ev_min for c in cnt.values())):
        have = sum(cnt[f][k] >= args.ev_min for f in chosen)
        for f in sorted((f for f in cnt if f not in chosen and cnt[f][k] >= args.ev_min), key=lambda f: -cnt[f][k]):
            if have >= COVER or len(chosen) >= args.ev_recs:
                break
            chosen.append(f); have += 1
    chosen += [f for f in cnt if f not in chosen][:max(0, args.ev_recs - len(chosen))]
    order = list(cnt)
    return sorted(chosen, key=order.index)


def cut(w, sl):
    """windows [N, C, T] and segment labels [N, T // SEG] -> (segments [M, C, SEG] with a label, their labels [M]): every reading of the panel
    is done on these, so no unit mixes background and artifact."""
    wi, si = np.nonzero(sl >= 0)
    return np.stack([w[a, :, b * SEG:(b + 1) * SEG] for a, b in zip(wi, si)]), sl[wi, si]


DETECT = {'TUAR': ARTIFACT_GROUPS['TUAR'], 'TUEV': ('eyem',)}           # read on clean 1 s segments since 2026-11-22. TUAR: every type (bench AUC 0.85). TUEV: eye only: artf barely separates (bench 0.67; 0.58 on the panel's recordings) and a detector trained on it calls the clinical events artifact (raw probability spsw 0.75, pled 0.60 vs background 0.36), user 2026-11-22
SEG = 200                                                                # the detector's unit: 1 s at 200 Hz (every TUEV annotation is 1 s; TUAR segments inside one annotation)


RICH = {'TUAR', 'TUEV'}                                                  # datasets on the rich pooled detector + logistic regression (2026-11-22; fixed settings, not tuned per dataset; LORO AUC TUAR 0.84 -> 0.89 over 102 recordings with the elec-free target, TUEV eye 0.83 -> 0.88 over 26)
EDGES = (1, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 75, 90)


def features(w, ds=None):
    """windows [N, C, T] (200 Hz) -> features. Default: [N, C * 5] log band power. ds in RICH: per channel log power in 15 bands to 90 Hz, line
    length, kurtosis, peak / RMS and largest step / mean step, each pooled over channels (mean, max, min, SD): [N, 76], no electrode identity."""
    from scipy.signal import welch
    f, P = welch(w, fs=200, nperseg=200, axis=-1)
    if ds not in RICH:
        return np.log(np.stack([P[..., (f >= lo) & (f < hi)].mean(-1) for lo, hi in BANDS], -1) + 1e-12).reshape(len(w), -1)
    from scipy.stats import kurtosis
    bp = np.log(np.stack([P[..., (f >= a) & (f < b)].mean(-1) for a, b in zip(EDGES[:-1], EDGES[1:])], -1) + 1e-12)
    d = np.abs(np.diff(w, axis=-1)); sd = w.std(-1) + 1e-12
    per = np.concatenate([bp, np.log(d.mean(-1) + 1e-12)[..., None], kurtosis(w, axis=-1)[..., None], np.log(np.abs(w).max(-1) / sd)[..., None],
                          np.log(d.max(-1) / (d.mean(-1) + 1e-12))[..., None]], -1)
    return np.concatenate([per.mean(1), per.max(1), per.min(1), per.std(1)], -1)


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


def scores_loro(rec, names, pool, ng, ds=None):
    """rec: per evaluated recording (raw features Fr, {method: [features of each draw]}, group index, target); names: their files; pool: {file: (raw features, target)} of EVERY recording of the dataset that qualifies (the detector needs no ICA, so
    it trains on all of them). -> [recordings, methods, ng] mean artifact probability per group of the shared leave-one-recording-out detector (the held-out recording is not in its training), [recordings, methods] AUC."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    st = {f: ((F - F.mean(0)) / (F.std(0) + 1e-6))[t >= 0] for f, (F, t) in pool.items()}; yy = {f: t[t >= 0] for f, (F, t) in pool.items()}
    out = np.full((len(rec), len(METHODS), ng), np.nan); det = out.copy(); auc = np.full((len(rec), len(METHODS)), np.nan)
    for r, (Fr, Fm, grp, target) in enumerate(rec):
        keys = [f for f in pool if f != names[r]]; mu, sd = Fr.mean(0), Fr.std(0) + 1e-6
        mdl = (LogisticRegression(C=0.1, max_iter=2000) if ds in RICH else LDA(solver='lsqr', shrinkage='auto')).fit(np.concatenate([st[f] for f in keys]), np.concatenate([yy[f] for f in keys]))
        for j, m in enumerate(METHODS):
            p = np.mean([mdl.predict_proba((F - mu) / sd)[:, 1] for F in Fm[m]], 0) if m != 'raw' else mdl.predict_proba((Fr - mu) / sd)[:, 1]
            for k in range(ng):
                if (grp == k).any():
                    out[r, j, k] = p[grp == k].mean(); det[r, j, k] = (p[grp == k] > 0.5).mean()      # det: share of the group's windows called artifact
            lab = target >= 0; auc[r, j] = roc_auc_score(target[lab], p[lab]) if len(set(target[lab])) == 2 else np.nan
    return out, auc, det


def compute(ctx):
    _, tf = filter_context(ctx, ctx.args.filter_source); thr, rng = ctx.args.nr_thr, np.random.default_rng(0)
    arrays = {}
    for ds in ctx.args.det_datasets:
        groups = GROUPS[ds]; det_k = [groups.index(a) for a in DETECT[ds]]; ng = len(groups); chans, apply = build(tf, ds, thr); _, idx = D.channels(ds); R, N, REC, TB, TF, DS, FN = [], [], [], [], [], [], []; pool = {}
        for f in D.recordings(ds):                                                  # the detector trains on every qualifying recording: raw windows only, no ICA
            s_ = sample(ds, f, idx, ctx.args.ev_windows, ctx.args.ev_min, spare=False)
            if s_ is not None:
                xs_, gs_ = cut(s_[0], s_[2]); pool[f] = (features(xs_, ds), np.where(np.isin(gs_, det_k), 1, np.where(gs_ == 0, 0, -1)))
        print(f'  {ds}: the detector trains on {len(pool)} recordings (leave one out)', flush=True)
        art_k = [groups.index(a) for a in ARTIFACT_GROUPS[ds]]
        for f in pick_recordings(ds, idx, ctx.args):                           # by coverage: every group in >= COVER recordings, then file order
            s = sample(ds, f, idx, ctx.args.ev_windows, ctx.args.ev_min)
            if s is None:
                continue
            x, _, sl = s
            try:
                keep = {}; sig = apply(x, keep); art = np.flatnonzero(D.artifact_mask(keep)); n = keep['ica'].n_components_
                rsig = [x - D.remove(x.astype(np.float32) * 1e-5, chans, keep['ica'], rng.choice(n, len(art), replace=False)).astype(np.float64) * 1e5 for _ in range(ctx.args.task_draws)] if len(art) else [x]
                outs = {m: [sig[m]] for m in METHODS if m in sig}; outs['random-removed'] = rsig
                xs, grp = cut(x, sl); outs = {m: [cut(w, sl)[0] for w in ws] for m, ws in outs.items()}           # read on the labelled 1 s segments of the denoised windows
                raw_p = band_power(xs); Fr = features(xs, ds); target = np.where(np.isin(grp, det_k), 1, np.where(grp == 0, 0, -1))
                row_r, row_d = [], []; Fm = {m: [features(w, ds) for w in outs[m]] for m in METHODS if m != 'raw'}
                row_b = [np.mean([targeting(raw_p, band_power(w), grp, art_k)[0] for w in outs[m]], 0) for m in METHODS]; frac = targeting(raw_p, raw_p, grp, art_k)[1]
                for m in METHODS:
                    row_r.append(np.mean([removed(raw_p, band_power(w), grp, ng) for w in outs[m]], 0))
                    row_d.append(shift(Fr, [features(w, ds) for w in outs[m]])[1] if m != 'raw' else shift(Fr, [Fr])[0])
            except Exception as e:
                print(f'  {ds} {f}: skipped ({type(e).__name__}: {e})'); continue
            R.append(row_r); DS.append(row_d); TB.append(row_b); TF.append(frac); N.append(np.bincount(grp, minlength=ng)); REC.append((Fr, Fm, grp, target)); FN.append(f)
            print(f'  {ds} {len(R)}: {len(art)} artifact components, windows per group ' + ' '.join(f'{g} {c}' for g, c in zip(groups, N[-1])) + '; 1-45 Hz removed in background / artifact: ' +
                  ' '.join(f'{m} {np.nanmean(row_r[j][0, 5]):.2f}/{np.nanmean(row_r[j][art_k, 5]):.2f}' for j, m in enumerate(METHODS) if m in ('ICLabel', 'atoms -artifacts', 'ASR 5')), flush=True)
        arrays[f'{ds}__shift'] = np.array(DS, float); arrays[f'{ds}__bin_removed'] = np.array(TB, float); arrays[f'{ds}__bin_art'] = np.array(TF, float); arrays[f'{ds}__removed'] = np.array(R, float); arrays[f'{ds}__n'] = np.array(N, int)
        if len(REC) > 2:
            arrays[f'{ds}__score_loro'], arrays[f'{ds}__auc_loro'], arrays[f'{ds}__det_loro'] = scores_loro(REC, FN, pool, ng, ds)
    save_npz(ctx.numbers('denoiser_ica_events.npz'), methods=np.array(METHODS), datasets=np.array(ctx.args.det_datasets), bands=np.array([f'{lo}-{hi}' for lo, hi in BANDS] + ['1-45']),
             **{f'{d}__groups': np.array(GROUPS[d]) for d in ctx.args.det_datasets}, **arrays)
