"""denoiser_phenomena: does each denoising method keep the textbook effect of each finetune dataset? -> pretrain/analysis/denoiser_phenomena.npz
(numbers only; the group panel denoiser_phenomena draws). The same trials are measured raw and after each denoising method (ICLabel, ASR 5 and
the registered methods; panels/shared/denoise_methods.build, as the denoiser_ica panels), on the first 5 s of every trial (raw cut the same way),
and the class effect is computed on each.
Effects (EFFECTS below, from the class names of each dataset's metadata):
  band  log band power of class A minus class B (dB), per channel and band (delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-45 Hz):
        motor imagery (left vs right hand, hand vs feet), workload (arithmetic vs rest), sleep (N2 and N3 vs wake), seizure (ictal vs interictal),
        and between subjects (abnormal vs normal, Alzheimer's vs control: one class per recording, recording means compared).
  erp   mean target minus mean non-target waveform per channel, in 40 ms bins (P300).
  ssvep amplitude at the trial's own stimulus frequency (and its 2nd harmonic) over the mean amplitude at the other classes' frequencies (dB),
        per channel.
Within-subject effects are computed per recording and averaged over recordings. Per dataset and method: r = correlation of the method's effect map
with the raw one over its entries, ratio = <raw, recon> / <raw, raw> (the share of the raw effect the method keeps along it: 1 = kept,
0 = gone). SNR = Cohen's d per map entry: the class difference over the pooled trial-to-trial standard deviation (within subject: per recording,
then averaged; between subjects: over the recording means; ssvep: the own-over-other value over its standard deviation across trials). The
summary SNR is the mean d over the entries where the raw effect is strongest (top 10% of |raw effect|, the expected phenomenon), signed by the
raw effect: snr_raw against snr_rec (the same entries). The windows (seeded per recording) are the same for every backbone.
Decoding (since 2026-11-23, replaces the denoiser_ica_task panel): on the same trials (every class of the recording, up to --ph-trials each;
between-subject datasets: the contrast classes), the balanced accuracy of raw and every method's output, with one standard pipeline per
paradigm (DECODE): mi = 8-30 Hz covariance (OAS) -> tangent space -> logistic regression; erp = 1-20 Hz xDAWN covariances -> tangent space
-> logistic regression; band = log band power -> shrinkage LDA; all within subject, stratified 5-fold CV with fixed folds (paired across
methods); ssvep = CCA against sine / cosine references at each class's stimulus frequency and 2 harmonics (no training, no folds);
between-subject datasets (TUAB, ADFTD): band features, leave-one-recording-out over the recordings, trial predictions pooled. Chance =
the same score on raw with shuffled labels (between: recording labels shuffled). Saved: <ds>__acc [recordings, raw + methods],
<ds>__acc_methods, <ds>__acc_chance [recordings] (between-subject: one row).
No ICA rows below 3 channels (Sleep_EDFx)."""
import os

import numpy as np

from panels.core.numbers import save_npz
from panels.shared import ica_def as D
from panels.shared.denoise_methods import build
from panels.shared.task_filter.context import filter_context

PRESETS = set()
FS, CHUNK = 200, 1000                                                    # CHUNK: the 5 s each trial is cut to
BANDS = (('delta', 1, 4), ('theta', 4, 8), ('alpha', 8, 13), ('beta', 13, 30), ('gamma', 30, 45))
# dataset -> (kind, contrasts [(name, class A, class B)], between subjects); ssvep: {class: stimulus Hz}
EFFECTS = {
    'BNCI2014001': ('band', [('left - right hand', 0, 1)], False),
    'BNCI2014004': ('band', [('left - right hand', 0, 1)], False),
    'PhysionetMI': ('band', [('left - right fist', 1, 2)], False),
    'BNCI2015001': ('band', [('right hand - feet', 0, 1)], False),
    'EEGMAT_workload': ('band', [('arithmetic - rest', 1, 0)], False),
    'Sleep_EDFx': ('band', [('N2 - wake', 2, 0), ('N3 - wake', 3, 0)], False),
    'CHB_MIT': ('band', [('ictal - interictal', 1, 0)], False),
    'TUAB': ('band', [('abnormal - normal', 1, 0)], True),
    'ADFTD': ('band', [("Alzheimer's - control", 0, 2)], True),
    'BNCI2014008': ('erp', [('target - non-target', 1, 0)], False),
    'BNCI2014009': ('erp', [('target - non-target', 1, 0)], False),
    'Nakanishi2015': ('ssvep', {i: f for i, f in enumerate([9.25, 11.25, 13.25, 9.75, 11.75, 13.75, 10.25, 12.25, 14.25, 10.75, 12.75, 14.75])}, False),
    'Kalunga2016': ('ssvep', {0: 13.0, 1: 17.0, 2: 21.0}, False),
    'Wang2016_dev': ('ssvep', {i: f for i, f in enumerate([10 + 0.2 * k for k in range(30)] + [8 + 0.2 * k for k in range(10)])}, False),
}
DECODE = {'BNCI2014001': 'mi', 'BNCI2014004': 'mi', 'PhysionetMI': 'mi', 'BNCI2015001': 'mi', 'BNCI2014008': 'erp', 'BNCI2014009': 'erp',
          'Nakanishi2015': 'ssvep', 'Kalunga2016': 'ssvep', 'Wang2016_dev': 'ssvep'}               # the rest: band


def add_args(flags):
    flags.add('--ph-datasets', nargs='+', default=list(EFFECTS), help='denoiser_phenomena: the finetune datasets')
    flags.add('--ph-recs', type=int, default=10, help='denoiser_phenomena: recordings per dataset (between-subject effects: per class)')
    flags.add('--ph-trials', type=int, default=40, help='denoiser_phenomena: trials per class and recording (30 before 2026-11-23)')
    flags.add('--filter-source', default='multi', help="'multi' or a dataset name")
    flags.add('--filter-sources', nargs='+', help='the datasets whose heads build the multi filter (default: task_filter/fit.py SOURCES)')
    flags.add('--nr-thr', type=float, default=0.5, help='denoiser_ica: ICLabel probability for the ICLabel method')


def band_feat(x):
    """[N, C, T] -> log band power [N, C, bands] (dB), Hann-windowed periodogram."""
    f = np.fft.rfftfreq(x.shape[-1], 1 / FS); P = np.abs(np.fft.rfft(x * np.hanning(x.shape[-1]), axis=-1)) ** 2
    return 10 * np.log10(np.stack([P[..., (f >= lo) & (f < hi)].mean(-1) for _, lo, hi in BANDS], -1) + 1e-20)


def erp_feat(x):
    """[N, C, T] -> waveform in 40 ms bins [N, C, bins]."""
    b = 8; n = x.shape[-1] // b
    return x[..., :n * b].reshape(*x.shape[:2], n, b).mean(-1)


def ssvep_feat(x, y, freqs):
    """[N, C, T], class [N] -> own-frequency over other-frequencies amplitude (dB) at the 1st and 2nd harmonic [N, C, 2]."""
    n = 4 * x.shape[-1]; f = np.fft.rfftfreq(n, 1 / FS); A = np.abs(np.fft.rfft(x * np.hanning(x.shape[-1]), n=n, axis=-1))
    at = lambda hz: A[..., np.argmin(np.abs(f - hz))]
    out = np.zeros((*x.shape[:2], 2))
    for i, c in enumerate(y):
        for h in (1, 2):
            own = at(h * freqs[int(c)])[i]; other = np.mean([at(h * g)[i] for k, g in freqs.items() if k != int(c)], 0)
            out[i, :, h - 1] = 20 * np.log10((own + 1e-12) / (other + 1e-12))
    return out


def pick(ds, f, classes, n, rng):
    """One recording -> (x [N, C, T], y [N]) with up to n trials of each class, or None."""
    z = np.load(f); y = z['labels']; T = int(z['valid_end'][0]); sel = []
    for c in (np.unique(y) if classes is None else classes):
        k = np.flatnonzero(y == c)
        sel += list(rng.permutation(k)[:n])
    return (z['data'][np.sort(sel)][..., :T].astype(np.float64), y[np.sort(sel)]) if sel else None


def _bp(x, lo, hi):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo, hi], 'bandpass', fs=FS, output='sos'), x, axis=-1)


def cca_pred(x, freqs):
    """SSVEP, no training: per trial the class whose sine / cosine references (stimulus frequency, 3 harmonics) have the largest canonical
    correlation with the channels."""
    t = np.arange(x.shape[-1]) / FS; cls = sorted(freqs)
    Q = [np.linalg.qr(np.stack([fn(2 * np.pi * h * freqs[c] * t) for h in (1, 2, 3) for fn in (np.sin, np.cos)], 1))[0] for c in cls]
    out = []
    for w in x:
        qx = np.linalg.qr(w.T - w.T.mean(0))[0]
        out.append(cls[int(np.argmax([np.linalg.svd(qx.T @ q, compute_uv=False)[0] for q in Q]))])
    return np.array(out)


def decode(kind, x, y, freqs=None):
    """Within-subject balanced accuracy of one recording's trials x [N, C, T] with labels y; nan when a class has < 2 trials."""
    from sklearn.metrics import balanced_accuracy_score as bacc
    if kind == 'ssvep':
        return bacc(y, cca_pred(x, freqs))
    u, c = np.unique(y, return_counts=True)
    if len(u) < 2 or c.min() < 2:
        return np.nan
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from pyriemann.estimation import Covariances, XdawnCovariances
    from pyriemann.tangentspace import TangentSpace
    if kind == 'mi':
        X, clf = _bp(x, 8, 30), make_pipeline(Covariances('oas'), TangentSpace(), LogisticRegression(max_iter=1000))
    elif kind == 'erp':
        X, clf = _bp(x, 1, 20), make_pipeline(XdawnCovariances(4, estimator='oas', xdawn_estimator='oas'), TangentSpace(), LogisticRegression(max_iter=1000))
    else:
        X, clf = band_feat(x).reshape(len(x), -1), LDA(solver='lsqr', shrinkage='auto')
    return bacc(y, cross_val_predict(clf, X, y, cv=StratifiedKFold(min(5, c.min()), shuffle=True, random_state=0)))


def decode_between(F, Y, rng):
    """Leave-one-recording-out over recordings with one label each: F [recordings][N, F] band features, Y [recordings] labels ->
    balanced accuracy of the pooled trial predictions (training-set standardisation, shrinkage LDA)."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.metrics import balanced_accuracy_score as bacc
    yt, yp = [], []
    for k in range(len(F)):
        tr = [j for j in range(len(F)) if j != k]; Xtr = np.concatenate([F[j] for j in tr]); ytr = np.concatenate([np.full(len(F[j]), Y[j]) for j in tr])
        if len(np.unique(ytr)) < 2:
            continue
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; m = LDA(solver='lsqr', shrinkage='auto').fit((Xtr - mu) / sd, ytr)
        yp += list(m.predict((F[k] - mu) / sd)); yt += [Y[k]] * len(F[k])
    return bacc(yt, yp) if yt else np.nan


def _stats(v, y, kind):
    """features [N, C, F] -> {class: (mean, variance over trials)}; ssvep: one pseudo-class 0 (the own-over-other value)."""
    st = lambda m: (v[m].mean(0), v[m].var(0, ddof=1) if m.sum() > 1 else np.full(v.shape[1:], np.nan))
    return {0: st(np.ones(len(y), bool))} if kind == 'ssvep' else {int(c): st(y == c) for c in np.unique(y)}


def _maps(src, contrasts, kind, between):
    """{recording: {class: (mean, var)}} -> effect [contrasts, C, F] and Cohen's d [contrasts, C, F]."""
    E, Dd = [], []
    for _, a, b in contrasts:
        if kind == 'ssvep':
            e = np.mean([v[0][0] for v in src.values()], 0); d = np.nanmean([v[0][0] / np.sqrt(v[0][1]) for v in src.values()], 0)
        elif between:
            ma = np.array([v[a][0] for v in src.values() if a in v]); mb = np.array([v[b][0] for v in src.values() if b in v])
            e = ma.mean(0) - mb.mean(0); d = e / np.sqrt((ma.var(0, ddof=1) + mb.var(0, ddof=1)) / 2)
        else:
            keys = [k for k in src if a in src[k] and b in src[k]]
            e = np.mean([src[k][a][0] - src[k][b][0] for k in keys], 0)
            d = np.nanmean([(src[k][a][0] - src[k][b][0]) / np.sqrt((src[k][a][1] + src[k][b][1]) / 2) for k in keys], 0)
        E.append(e); Dd.append(d)
    return np.stack(E), np.stack(Dd)


def _score(R, DR, M, DM):
    """-> r, ratio, snr_raw, snr (the variant's SNR on the strongest raw entries, signed by the raw effect)."""
    top = np.abs(R) >= np.quantile(np.abs(R), 0.9); sg = np.sign(R)
    return (float(np.corrcoef(R.ravel(), M.ravel())[0, 1]), float((R * M).sum() / (R * R).sum()),
            float(np.nanmean((DR * sg)[top])), float(np.nanmean((DM * sg)[top])))


def compute(ctx):
    _, tf = filter_context(ctx, ctx.args.filter_source); arrays = {}; done = []
    for ds in ctx.args.ph_datasets:
        kind, spec, between = EFFECTS[ds]
        try:
            chans, idx = D.channels(ds); mchans, apply = build(tf, ds, ctx.args.nr_thr); assert list(mchans) == list(chans), (mchans, chans)
        except Exception as e:
            print(f'  {ds}: skipped ({type(e).__name__}: {e})'); continue
        classes = sorted({c for _, a, b in spec for c in (a, b)}) if between else (sorted(spec) if kind == 'ssvep' else None)   # within: every class (ssvep: the stimulus ones)
        dk = DECODE.get(ds, 'band'); acc, chance, BF, BY = {}, {}, {}, {}                                 # decoding; between: features and label per recording
        raw, var, ny = {}, {}, {}                                         # per recording: {class: (mean, var)} of raw and of each variant
        for f in D.recordings(ds):
            if (not between and len(raw) >= ctx.args.ph_recs) or (between and all(sum(1 for v in ny.values() if c in v) >= ctx.args.ph_recs for c in classes)):
                break
            name = os.path.basename(f).split('_')[0]; s = pick(ds, f, classes, ctx.args.ph_trials, np.random.default_rng(int(name)))
            if s is None:
                continue
            x, y = s; x = x[:, idx]
            if between and sum(1 for v in ny.values() if int(y[0]) in v) >= ctx.args.ph_recs:
                continue
            try:
                xr = x[..., :CHUNK]; sc = xr.std(); out = apply(xr / sc); outs = {m: v * sc for m, v in out.items() if m != 'raw'}
            except Exception as e:
                print(f'  {ds} {name}: skipped ({type(e).__name__}: {e})'); continue
            feat = (lambda v: ssvep_feat(v, y, spec)) if kind == 'ssvep' else (band_feat if kind == 'band' else erp_feat)
            raw[name] = _stats(feat(xr), y, kind); ny[name] = {int(c): int((y == c).sum()) for c in np.unique(y)}
            for m, v in outs.items():
                var.setdefault(m, {})[name] = _stats(feat(v[..., :xr.shape[-1]]), y, kind)
            sig = {'raw': xr, **{m: v[..., :xr.shape[-1]] for m, v in outs.items()}}
            if between:
                BY[name] = int(y[0]); BF[name] = {m: band_feat(v).reshape(len(v), -1) for m, v in sig.items()}
            else:
                acc[name] = {m: decode(dk, v, y, spec) for m, v in sig.items()}
                chance[name] = decode(dk, xr, np.random.default_rng(int(name)).permutation(y), spec)
        if not raw:
            print(f'  {ds}: no recording'); continue
        contrasts = [('own - other stimulus frequency', 0, None)] if kind == 'ssvep' else spec
        R, DR = _maps(raw, contrasts, kind, between)
        arrays.update({f'{ds}__raw': R, f'{ds}__d_raw': DR, f'{ds}__channels': np.array(chans), f'{ds}__contrasts': np.array([c[0] for c in contrasts]),
                       f'{ds}__kind': np.array(kind), f'{ds}__n_recordings': np.array(len(raw)), f'{ds}__methods': np.array(list(var))})
        line = []
        for m, src in var.items():
            M, DM = _maps(src, contrasts, kind, between); r, ratio, snr_raw, snr = _score(R, DR, M, DM)
            p = f'{ds}__{m}__'
            arrays.update({f'{p}rec': M, f'{p}d_rec': DM, f'{p}r': np.array(r), f'{p}ratio': np.array(ratio), f'{p}snr_rec': np.array(snr)})
            arrays[f'{ds}__snr_raw'] = np.array(snr_raw); line.append(f'{m}: r {r:.2f} ratio {ratio:.2f} SNR {snr:.2f}')
        if between and len(BY) > 2:
            names = list(BY); Y = [BY[k] for k in names]; rg = np.random.default_rng(0)
            acc = {'all': {m: decode_between([BF[k][m] for k in names], Y, rg) for m in BF[names[0]]}}
            chance = {'all': np.mean([decode_between([BF[k]['raw'] for k in names], list(rg.permutation(Y)), rg) for _ in range(3)])}
        if acc:
            am = ['raw'] + list(var)
            arrays.update({f'{ds}__acc': np.array([[a.get(m, np.nan) for m in am] for a in acc.values()], float), f'{ds}__acc_methods': np.array(am),
                           f'{ds}__acc_chance': np.array([chance[k] for k in acc], float)})
            line.append('decoding ' + ' '.join(f'{m} {v:.2f}' for m, v in zip(am, np.nanmean(arrays[f'{ds}__acc'], 0))) + f' (chance {np.nanmean(arrays[f"{ds}__acc_chance"]):.2f})')
        done.append(ds)
        print(f'  {ds} ({kind}, {len(raw)} recordings), raw SNR {float(arrays[f"{ds}__snr_raw"]):.2f}; ' + '; '.join(line), flush=True)
    save_npz(ctx.numbers('denoiser_phenomena.npz'), datasets=np.array(done), bands=np.array([b[0] for b in BANDS]), **arrays)
