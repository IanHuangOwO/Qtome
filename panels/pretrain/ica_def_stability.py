"""ica_def_stability: are the ICA + ICLabel noise components reproducible? A test of the definition (not of a denoiser) -> output/ica_def/stability_<dataset>.npz, stability.md, docs/figures/analysis/ica_def/stability.png.
Per recording (windows sampled by panels/shared/ica_def.py), four fits: A (seed 0, all windows), B (seed 1, same windows), C and D (seed 0, two random halves of the windows). Two pairs are compared:
  seed pair A-B (only the ICA's random start differs), halves pair C-D (different data, same recording).
Per pair: components matched one to one by the absolute cosine of their scalp patterns (Hungarian); the power-weighted mean cosine of the matches; the share of A's artifact components whose match is also an artifact
(artifact recall) and of A's brain components whose match is brain (brain keep); the agreement of the artifact / not-artifact status over all matches; the Spearman correlation over windows of the per-window artifact
power share each fit gives (the fits C, D read all windows through their own unmixing), and the difference of their mean shares. No label needed. Component classes at --def-thr."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from panels.shared import ica_def as D

PRESETS = set()
NEEDS_CHECKPOINT = False
METRICS = ('cos', 'art_recall', 'brain_keep', 'agree', 'win_rho', 'share_diff')
PAIRS = ('seed', 'halves')
add_args = D.add_args


def compare(ka, kb, x, chans):
    pa, pb = ka['ica'].get_components(), kb['ica'].get_components()
    cs = np.abs((pa / np.linalg.norm(pa, axis=0)).T @ (pb / np.linalg.norm(pb, axis=0))); r, c = linear_sum_assignment(-cs)
    wa, wb = D.win_power(x, chans, ka), D.win_power(x, chans, kb); aa, ab = D.artifact_mask(ka)[r], D.artifact_mask(kb)[c]
    sa, sb = wa[D.artifact_mask(ka)].sum(0) / wa.sum(0), wb[D.artifact_mask(kb)].sum(0) / wb.sum(0)
    w = wa.mean(1)[r]; brain = np.array([k == 'brain' for k in ka['classes']])[r]; bb = np.array([k == 'brain' for k in kb['classes']])[c]
    return [np.average(cs[r, c], weights=w), ab[aa].mean() if aa.any() else np.nan, bb[brain].mean() if brain.any() else np.nan, (aa == ab).mean(),
            spearmanr(sa, sb)[0], abs(sa.mean() - sb.mean())]


def compute(ctx):
    thr = ctx.args.def_thr
    for ds in ctx.args.def_datasets:
        chans, idx = D.channels(ds); rows = []
        for f in D.recordings(ds):
            if len(rows) >= ctx.args.def_recs:
                break
            s = D.sample(ds, f, idx, ctx.args.def_windows)
            if s is None:
                continue
            x, _ = s; perm = np.random.default_rng(1).permutation(len(x)); h1, h2 = np.sort(perm[:len(x) // 2]), np.sort(perm[len(x) // 2:])
            try:
                ka, kb = D.fit(x, chans, thr, ds), D.fit(x, chans, thr, ds, seed=1); kc, kd = D.fit(x[h1], chans, thr, ds), D.fit(x[h2], chans, thr, ds)
                rows.append(compare(ka, kb, x, chans) + compare(kc, kd, x, chans))
            except Exception as e:
                print(f'  {ds} {f}: skipped ({type(e).__name__}: {e})'); continue
            print(f'  {ds} {len(rows)}/{ctx.args.def_recs}: seed cos {rows[-1][0]:.2f} agree {rows[-1][3]:.2f} rho {rows[-1][4]:.2f} | halves cos {rows[-1][6]:.2f} agree {rows[-1][9]:.2f} rho {rows[-1][10]:.2f}', flush=True)
        np.savez(D.out('stability', ds, 'npz'), rows=np.array(rows, float), thr=np.array(thr))


def _load(ctx):
    return {ds: np.load(D.out('stability', ds, 'npz'))['rows'] for ds in ctx.args.def_datasets}


def draw(ctx):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = {ds: r for ds, r in _load(ctx).items() if len(r)}; k = len(METRICS)
    L = [f'ICA + ICLabel stability, threshold {ctx.args.def_thr:g}; mean over recordings (SE). seed = same windows, other random start; halves = two random halves of the windows. cos = power-weighted scalp-pattern '
         'cosine of the matched components; art. recall = A\'s artifact components that are artifact in the match; brain keep likewise; agree = artifact / not-artifact status agrees over all matches; '
         'window rho = Spearman over windows of the artifact power share; share diff = difference of the mean artifact share.', '', '| dataset | recs | pair | ' + ' | '.join(METRICS) + ' |', '|---|---|---|' + '---|' * k]
    ms = lambda v: f'{np.nanmean(v):.2f} ({np.nanstd(v, ddof=1) / np.sqrt(np.sum(~np.isnan(v))):.2f})' if np.sum(~np.isnan(v)) > 1 else 'n/a'
    for ds, r in data.items():
        for i, pair in enumerate(PAIRS):
            L.append(f'| {ds} | {len(r)} | {pair} | ' + ' | '.join(ms(r[:, i * k + j]) for j in range(k)) + ' |')
    open(D.out('stability', 'all', 'md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4)); x = np.arange(len(data)); cols = ('#2a78d6', '#eb6834')
    for a, j in zip(ax, (0, 3, 1, 4)):
        for i, pair in enumerate(PAIRS):
            v = [np.nanmean(r[:, i * k + j]) for r in data.values()]; e = [np.nanstd(r[:, i * k + j], ddof=1) / np.sqrt(max(1, np.sum(~np.isnan(r[:, i * k + j])))) for r in data.values()]
            a.bar(x + (i - 0.5) * 0.38, v, 0.36, yerr=e, color=cols[i], label=pair)
        a.set_xticks(x); a.set_xticklabels(list(data), rotation=30, ha='right', fontsize=8); a.set_ylim(0, 1.05); a.set_title(METRICS[j].replace('_', ' '), fontsize=10)
    ax[0].legend(fontsize=8); fig.suptitle(f'ICA + ICLabel noise definition: reproducibility of the components (threshold {ctx.args.def_thr:g})', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(D.out('stability', '', 'png'), dpi=110); plt.close(fig); print('  -> ' + D.out('stability', '', 'png'))
