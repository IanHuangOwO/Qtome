"""ica_label_agreement: how stable is the ICLabel class of an ICA component? The same measure as the slot-label agreement of the tunes (panel slot_labels), so the two can be set side by side. Needs no backbone ->
output/ica_def/label_agreement_<dataset>.npz and label_agreement_all.md (numbers only; the group panel ica_label_agreement draws docs/figures/analysis/ica_def/ica_label_agreement.png).
Per recording (windows sampled by panels/shared/ica_def.py, fits cached): A (seed 0, all windows), B (seed 1, same windows), C and D (seed 0, two random halves). Components of two fits are matched one to one by the absolute cosine of their scalp patterns
(Hungarian); a matched pair agrees when ICLabel's top class (argmax of its 7 probabilities) is the same, and its probability overlap is sum_k min(p_a, p_b). Levels: seed (A-B, only the random start differs), recording (C-D, different windows of
one recording), dataset (A fits of two different recordings of the dataset: same channels, the components matched by topography). Chance: class = sum of the products of the two fits' class frequencies; probability overlap = the same match with
one fit's components rolled by half. Unweighted mean over matched pairs; mean over recordings (dataset level: over recording pairs, the first --agree-pairs recordings)."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from panels.pretrain.slot_labels import CLASSES
from panels.shared import ica_def as D

PRESETS = set()
NEEDS_CHECKPOINT = False
LEVELS = ('seed', 'recording', 'dataset')
def add_args(flags):
    D.add_args(flags)
    flags.add('--agree-pairs', type=int, default=10, help='ica_label_agreement: recordings whose pairs make the dataset level')


def pair(ka, pa, kb, pb):
    """-> (class agreement, chance, probability overlap, chance) of the components of fit a matched to those of fit b; pa, pb [n, 7] ICLabel probabilities."""
    ta, tb = ka['ica'].get_components(), kb['ica'].get_components()
    cs = np.abs((ta / np.linalg.norm(ta, axis=0)).T @ (tb / np.linalg.norm(tb, axis=0))); r, c = linear_sum_assignment(-cs)
    ca, cb = pa.argmax(1), pb.argmax(1); fa, fb = np.bincount(ca, minlength=7) / len(ca), np.bincount(cb, minlength=7) / len(cb)
    ag = (ca[r] == cb[c]); ov = np.minimum(pa[r], pb[c]).sum(1); k = ca[r]                           # per class of fit a's component: agreeing pairs, pairs, overlap sum
    return [ag.mean(), (fa * fb).sum(), ov.mean(), np.minimum(pa[r], pb[np.roll(c, len(c) // 2)]).sum(1).mean()] + [ag[k == q].sum() for q in range(7)] + [(k == q).sum() for q in range(7)] + [ov[k == q].sum() for q in range(7)]


def compute(ctx):
    thr = ctx.args.def_thr
    for ds in ctx.args.def_datasets:
        chans, idx = D.channels(ds); rows, fits = [], []
        for f in D.recordings(ds):
            if len(rows) >= ctx.args.def_recs:
                break
            s = D.sample(ds, f, idx, ctx.args.def_windows)
            if s is None:
                continue
            x, _ = s; perm = np.random.default_rng(1).permutation(len(x)); h1, h2 = np.sort(perm[:len(x) // 2]), np.sort(perm[len(x) // 2:])
            try:
                parts = [(x, 0), (x, 1), (x[h1], 0), (x[h2], 0)]; ks = [D.fit(w, chans, thr, ds, seed=sd) for w, sd in parts]; ps = [D.soft_proba(w, chans, k, ds) for (w, _), k in zip(parts, ks)]
                rows.append(pair(ks[0], ps[0], ks[1], ps[1]) + pair(ks[2], ps[2], ks[3], ps[3])); fits.append((ks[0], ps[0]))
            except Exception as e:
                print(f'  {ds} {f}: skipped ({type(e).__name__}: {e})'); continue
            print(f'  {ds} {len(rows)}/{ctx.args.def_recs}: class agreement seed {rows[-1][0]:.2f} (chance {rows[-1][1]:.2f}) recording {rows[-1][25]:.2f} ({rows[-1][26]:.2f})', flush=True)
        n = min(len(fits), ctx.args.agree_pairs); cross = [pair(*fits[i], *fits[j]) for i in range(n) for j in range(i + 1, n)]
        np.savez(D.out('label_agreement', ds, 'npz'), rows=np.array(rows, float), cross=np.array(cross, float))


def _load(ctx):
    out = {}
    for ds in ctx.args.def_datasets:
        z = np.load(D.out('label_agreement', ds, 'npz')); out[ds] = [z['rows'][:, :25], z['rows'][:, 25:], z['cross']]
    return out


def draw(ctx):
    data = {ds: v for ds, v in _load(ctx).items() if len(v[0])}
    L = [f'ICLabel class of an ICA component: agreement of matched components (top class; probability overlap = sum of min of the two probability vectors). Chance: class = product of class frequencies; overlap = components rolled by half. '
         f'Threshold-free (argmax of the 7 ICLabel probabilities). Mean over recordings (dataset level: over recording pairs). Choir slots for comparison (slot_labels, seed 1 labels): across windows 0.53 / 0.36, within recording 0.62 / 0.43, '
         f'within dataset 0.83 / 0.58, across seeds 0.73 / 0.59.', '', '| dataset | level | pairs | class agreement | chance | probability overlap | chance |', '|---|---|---|---|---|---|---|']
    for ds, v in data.items():
        for lv, a in zip(LEVELS, v):
            L.append(f'| {ds} | {lv} | {len(a)} | ' + ' | '.join(f'{np.nanmean(a[:, i]):.2f}' for i in range(4)) + ' |')
    open(D.out('label_agreement', 'all', 'md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
