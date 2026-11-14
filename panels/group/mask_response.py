"""mask_response (group): how the reconstruction responds to the masking strategy, mean +- SE over the seeds of each recipe -> reconstruction/mask_response.png (2 x 2: the standard test masks beside the model-free references from backbone_eval, the hidden fraction per strategy, the number of
visible electrodes, the length of a time hole) and reconstruction/mask_response.md. Needs the pretrain panels backbone_eval and mask_response run on
each backbone first."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.shared.groups import color_of, load_all, mean_se

PRESETS = set()
STRATS = ('token_runs', 'random_channel', 'channel_cluster', 'time_block')
BAR_MASKS = ('token_runs', 'random_channel', 'channel_cluster', 'motor3_to_bci22', 'bci22_to_64', 'time_block', 'time_block_short', 'time_block_3', 'time_block_2')
BAR_NAMES = {'token_runs': 'token runs', 'random_channel': 'random\nchannels', 'channel_cluster': 'channel\nclusters', 'time_block': 'time blocks', 'motor3_to_bci22': 'motor-3 to\nBCI-22', 'bci22_to_64': 'BCI-22\nto 64', 'time_block_short': 'time hole\n4 patches', 'time_block_3': 'time hole\n3 patches', 'time_block_2': 'time hole\n2 patches'}
STRAT_COL = {'token_runs': '#1f77b4', 'random_channel': '#2ca02c', 'channel_cluster': '#ff7f0e', 'time_block': '#d62728'}
STRAT_NAME = {'token_runs': 'token runs (3 patches)', 'random_channel': 'random channels', 'channel_cluster': 'channel clusters', 'time_block': 'time blocks'}
MASKS = ('token_runs', 'random_channel', 'channel_cluster', 'time_block', 'motor3_to_bci22', 'bci22_to_64', 'time_block_short', 'time_block_3', 'time_block_2')
REFS = {'zero': '#999999', 'idw': '#6b8e23', 'ar': '#8b4513'}
REF_TEXT = {'zero': 'predict 0', 'idw': 'inverse-distance (hidden channels)', 'ar': 'AR(32) in time'}


def _load_npz(p):
    z = np.load(p)
    return {k: z[k] for k in z.files}


def _grp(m, s):
    """Masks that hide stretches of time are scored on the samples no visible patch covers (the references keep the visible half of a masked patch exactly)."""
    return 'hidden' if f'{m}|hidden|model' in s else 'all'


def _lines(ax, x, rec, recipes, col, key, refs, xlabel=None):
    for r in recipes:
        if key('model') not in rec[r][0]:
            continue
        mu, se = mean_se([d[key('model')] for d in rec[r]])
        ax.plot(x, mu, '-o', color=col[r], ms=3, lw=1.5, label=r); ax.fill_between(x, mu - se, mu + se, color=col[r], alpha=0.25, lw=0)
    first = recipes[0]
    for p in refs:
        if key(p) in rec[first][0]:
            ax.plot(x, mean_se([d[key(p)] for d in rec[first]])[0], '--', color=REFS[p], lw=1.1, label=REF_TEXT[p])


def compute(ctx):
    sweep = load_all(ctx.groups, _load_npz, 'mask_response.npz')
    ev = load_all(ctx.groups, lambda p: json.load(open(p))['test_masks'], 'backbone_eval.json')
    if not sweep and not ev:
        print('  no numbers: run the pretrain panels mask_response and backbone_eval on each backbone'); return
    lines = []
    if ev:
        recs = list(ev); lines += ['| mask | ' + ' | '.join(f'model {r}' for r in recs) + ' | zero | idw | ar |', '|---|' + '---|' * (len(recs) + 3)]
        for m in MASKS:
            if not all(f'{m}|all|model' in s for v in ev.values() for s in v):
                continue
            g = _grp(m, ev[recs[0]][0])
            row = [(lambda mu, se: f'{mu[0]:.4f} ± {se[0]:.4f}')(*mean_se([[s[f'{m}|{g}|model']] for s in ev[r]])) for r in recs]
            first = ev[recs[0]]
            row += [f"{np.mean([s[f'{m}|{g}|{p}'] for s in first]):.4f}" if f'{m}|{g}|{p}' in first[0] else '-' for p in REFS]
            lines.append(f'| {m} | ' + ' | '.join(row) + ' |')
    open(ctx.numbers('reconstruction', 'mask_response.md'), 'w').write('\n'.join(lines) + '\n\nMasked MSE (plain patch MSE on the masked tokens), held-out pretrain windows; model: mean ± SE over seeds, references on the first recipe.\n')
    np.savez(ctx.numbers('reconstruction', 'mask_response.npz'), recipes=np.array(list(sweep) or list(ev)))
    print('\n'.join(lines))


def draw(ctx):
    """One figure, 2 x 2: (a) the five standard test masks beside the model-free references, (b) the four strategies against the hidden fraction,
    (c) montage sparsity, (d) length of a time hole. Time-type masks are scored on the samples no visible patch covers."""
    sweep = load_all(ctx.groups, _load_npz, 'mask_response.npz')
    ev = load_all(ctx.groups, lambda p: json.load(open(p))['test_masks'], 'backbone_eval.json')
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.0)); (a, b), (c, d) = axes
    if ev:                                                                   # (a)
        recs = list(ev); col = color_of(recs); first = ev[recs[0]]
        masks = [m for m in BAR_MASKS if all(f'{m}|all|model' in s for v in ev.values() for s in v)]
        ref_of = {m: 'idw' if m in ('random_channel', 'channel_cluster', 'motor3_to_bci22', 'bci22_to_64') else 'ar' for m in masks}
        def ref(m, p): return np.mean([s[f'{m}|{_grp(m, first[0])}|{p}'] for s in first]) if f'{m}|{_grp(m, first[0])}|{p}' in first[0] else np.nan
        series = [(r, col[r], [mean_se([[s[f'{m}|{_grp(m, first[0])}|model']] for s in ev[r]]) for m in masks]) for r in recs]
        series += [('predict 0', REFS['zero'], [(np.array([ref(m, 'zero')]), np.zeros(1)) for m in masks]),
                   ('model-free reference: inverse-distance (channel masks), AR(32) (time masks)', REFS['ar'], [(np.array([ref(m, ref_of[m])]), np.zeros(1)) for m in masks])]
        n = len(series); w = 0.85 / n
        for i, (lab, cc, vals) in enumerate(series):
            a.bar(np.arange(len(masks)) + (i - (n - 1) / 2) * w, [v[0][0] for v in vals], w * 0.95, yerr=[v[1][0] for v in vals], color=cc, capsize=1.5, label=lab)
        a.set_xticks(np.arange(len(masks))); a.set_xticklabels([BAR_NAMES[m] for m in masks], fontsize=8)
        a.set_ylabel('masked MSE (lower is better)'); a.set_ylim(0, 1.4); a.legend(fontsize=6.5, loc='upper left'); a.set_title('(a) The standard test masks', fontsize=9.5, fontweight='bold')
    if sweep:
        recs = list(sweep); col = color_of(recs); first = recs[0]; d0 = sweep[first][0]
        for r in recs:                                                       # (b) model only, coloured by strategy
            for kind in STRATS:
                key = f'ratio__{kind}__model'
                if key not in sweep[r][0]:
                    continue
                mu, se = mean_se([s[key] for s in sweep[r]])
                b.plot(d0['ratios'], mu, marker='o', ms=3, lw=1.5, color=STRAT_COL[kind], ls='-' if r == first else '--', label=STRAT_NAME[kind] if r == first else None)
                b.fill_between(d0['ratios'], mu - se, mu + se, color=STRAT_COL[kind], alpha=0.2, lw=0)
        b.axhline(1.0, color=REFS['zero'], ls=':', lw=1.1, label='predict 0')
        b.set_xlabel('hidden fraction'); b.set_ylabel('masked MSE'); b.legend(fontsize=7); b.set_title('(b) Against the hidden fraction', fontsize=9.5, fontweight='bold')
        _lines(c, d0['visible'], sweep, recs, col, lambda p: f'visible__{p}', ('zero', 'idw'))
        c.set_xlabel('visible electrodes (windows with 32 or more channels)'); c.set_ylabel('masked MSE'); c.legend(fontsize=7)
        c.set_title('(c) Montage sparsity', fontsize=9.5, fontweight='bold')
        _lines(d, (d0['holes'] - 1) * float(d0['stride']) / 200.0, sweep, recs, col, lambda p: f'hole__{p}', ('zero', 'ar'))
        d.set_xlabel('hidden time on every channel, s'); d.set_ylabel('masked MSE on the hidden samples'); d.legend(fontsize=7)
        d.set_title('(d) Length of a time hole', fontsize=9.5, fontweight='bold')
    fig.suptitle('Masked reconstruction on held-out windows (time masks: samples no visible patch covers; mean over seeds, band = SE)', fontsize=10)
    fig.tight_layout(); out = ctx.figure('reconstruction', 'mask_response.png'); fig.savefig(out, dpi=140); plt.close(fig); print(f'  -> {out}')
    draw_bands(ctx)


BAND_MASKS = ('token_runs', 'random_channel', 'channel_cluster', 'time_block', 'motor3_to_bci22', 'bci22_to_64')
BAND_REF = {'token_runs': 'AR(32)', 'time_block': 'AR(32)', 'random_channel': 'inverse-distance', 'channel_cluster': 'inverse-distance', 'motor3_to_bci22': 'inverse-distance', 'bci22_to_64': 'inverse-distance'}


def draw_bands(ctx):
    """mask_bands.png: per frequency band, on the hidden samples of the five standard masks, (top) the error power over the true power and (bottom) the reconstruction power over the
    true power, for the model and its model-free reference; mean over the seeds of each recipe, band = SE. Predict 0 is 1 in the top row and 0 in the bottom row."""
    sweep = load_all(ctx.groups, _load_npz, 'mask_response.npz')
    sweep = {r: v for r, v in sweep.items() if all(f'band__{BAND_MASKS[0]}__true' in d for d in v)}
    if not sweep:
        return
    recs = list(sweep); col = color_of(recs); names = [str(b) for b in sweep[recs[0]][0]['band_names']]; xs = np.arange(len(names))
    fig, axes = plt.subplots(2, len(BAND_MASKS), figsize=(3.1 * len(BAND_MASKS), 6.0), sharex=True)
    for j, kind in enumerate(BAND_MASKS):
        for i, q in enumerate(('err', 'pred')):
            ax = axes[i, j]
            ratio = lambda d, p: d[f'band__{kind}__{q}__{p}'] / d[f'band__{kind}__true']
            for r in recs:
                mu, se = mean_se([ratio(d, 'model') for d in sweep[r]])
                ax.plot(xs, mu, '-o', ms=3, lw=1.5, color=col[r], label=r); ax.fill_between(xs, mu - se, mu + se, color=col[r], alpha=0.25, lw=0)
            mu, _ = mean_se([ratio(d, 'ref') for d in sweep[recs[0]]])
            ax.plot(xs, mu, '--o', ms=3, lw=1.2, color=REFS['idw' if 'inverse' in BAND_REF[kind] else 'ar'], label=BAND_REF[kind])
            ax.axhline(1.0 if q == 'err' else 0.0, color=REFS['zero'], ls=':', lw=1.0, label='predict 0')
            if q == 'pred':
                ax.axhline(1.0, color='0.6', ls='-', lw=0.6)
            ax.set_xticks(xs); ax.set_xticklabels(names, rotation=40, ha='right', fontsize=7)
            if i == 0:
                ax.set_title(BAR_NAMES[kind].replace('\n', ' '), fontsize=9, fontweight='bold')
            if j == 0:
                ax.set_ylabel('error power / true power' if q == 'err' else 'reconstruction power / true power', fontsize=8)
    from matplotlib.lines import Line2D                              # one legend for every panel: each panel shows only its own reference
    handles = [Line2D([], [], color=col[r], marker='o', ms=3, lw=1.5, label=f'model ({r})') for r in recs] + [
        Line2D([], [], color=REFS['ar'], ls='--', marker='o', ms=3, lw=1.2, label=REF_TEXT['ar'] + ': token runs, time blocks'),
        Line2D([], [], color=REFS['idw'], ls='--', marker='o', ms=3, lw=1.2, label=REF_TEXT['idw'] + ': random channels, clusters, cap filling'),
        Line2D([], [], color=REFS['zero'], ls=':', lw=1.0, label='predict 0')]
    fig.suptitle('Per band, on the hidden samples (time masks: samples no visible patch covers): the error and the power kept, model against its reference', fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), fontsize=7.5, frameon=False)
    out = ctx.figure('reconstruction', 'mask_bands.png'); fig.savefig(out, dpi=140); plt.close(fig); print(f'  -> {out}')
