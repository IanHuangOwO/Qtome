"""denoiser_ica (group): what each denoiser does to the noise defined by ICA + ICLabel -> denoise/ica/ica_denoise_<dataset>.png and
denoise/denoiser_ica.md, from the pretrain panel denoiser_ica on each backbone; mean over a recipe's seeds, SE over
them (one seed: over its recordings). Every output gets its own ICA + ICLabel (the fresh read; the fixed read through the raw windows' ICA is
computed by the pretrain panel as its grounding check, not shown). Per dataset one figure, two rows of three panels: top on power (trade-off
of noise removed against non-noise kept, targeting over fifths of the windows ranked by raw artifact share, power left per
ICLabel class; the noise-left bars were dropped 2026-11-24, the trade-off's x axis), bottom the same on ICLabel probabilities (each component counted by its class probability, power not weighed).
Task information: the decoding row of phenomena.png. Grounding: raw = 0 removed, 1 kept; ICLabel about 1, 1."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.ica_def import CLASS_COLS
from panels.shared.methods import current
from panels.shared.noise import CLASSES
from panels.shared.groups import describe, load_all, mean_se
from panels.shared.noise import COLORS, REPORT_HIDE, REPORT_NAMES, recolor

PRESETS = {'standard'}
MEAN_EXCLUDE = ()            # CHB_MIT back in 2026-12-02 (user) with the share-form class bars; was   # left out of the mean figure (user 2026-12-02): the detector misses its weak real 60 Hz and recon adds 50 / 60 Hz peaks on its notched recordings (line-weighted retrain failed, 2026-12-02); its own figure stays
TARGETING = False      # the targeting column (removal per fifth of the windows ranked by raw artifact share) dropped from the figure 2026-12-01 (user); code and numbers kept: True draws it again


def seed_stats(z, ds):
    """One seed's numbers on a dataset -> {name: array over the after methods [M]} (mean over recordings), all on the fresh ICA of each output,
    its power scaled to the output's real power as a share of raw's: removed / left = the hard artifact power after / before, kept = the rest
    (total - artifact) after / before, sremoved = soft (probability-weighted) artifact power, bkept = brain-labelled power (can pass 1: the refit
    relabels), bins [M, 5] = artifact power removed per fifth of the windows; cls_left / prob_left [M, 7] = per ICLabel class, soft power and
    summed probability after / raw; premoved / pleft / pkept / pbins = the probability versions; 'after' {field: [M]}."""
    fields = [str(f) for f in z['after_fields']]
    after = z[f'{ds}__after']; f = lambda name: after[:, :, fields.index(name)]                      # [recordings, M]
    art, tot, brain = f('art_abs'), f('total_abs'), f('brain_abs')
    soft = f('art_share') * tot                                                                          # soft noise power: every component weighted by ICLabel's artifact probability, no cut-off
    rom = lambda a: np.nanmean(a, 0) / max(np.nanmean(a[:, 0]), 1e-12)      # ratio of the means over recordings (user 2026-12-02): a mean of per-recording ratios blows up where raw is near zero
    left = rom(art); kept = rom(tot - art); bkept = rom(brain)
    out = {'removed': 1 - left, 'sremoved': 1 - rom(soft), 'left': left, 'kept': kept, 'bkept': bkept,
           'bins': 1 - np.nanmean(np.stack([f(f'bin{b}') for b in range(5)], -1), 0)}
    a = np.nanmean(after, 0)
    out['after'] = {name: a[:, i] for i, name in enumerate(fields)}
    cp = np.stack([f(f'soft_{c}') for c in CLASS_COLS], -1); out['cls_left'] = np.nanmean(cp / cp[:, :1], 0)                   # per class: soft power left
    cq = np.stack([f(f'prob_{c}') for c in CLASS_COLS], -1); out['prob_left'] = np.nanmean(cq / np.maximum(cq[:, :1], 1e-6), 0)  # per class: summed probability left
    # share forms (user 2026-12-02): each class over raw's TOTAL in the column's own unit, raw included, so a class near zero in raw (line on a notched
    # recording) cannot blow up the bar; soft_<c> is already a share of raw's total power, prob_<c> is divided by raw's summed probability (its component count)
    out['cls_share'] = np.nanmean(cp, 0); out['prob_share'] = np.nanmean(cq / cq[:, :1].sum(-1, keepdims=True), 0)
    pa = cq[..., 1:6].sum(-1); pb = cq[..., 0]                                                          # summed artifact / brain probability (expected component counts)
    pq = np.stack([f(f'pbin{b}') for b in range(5)], -1); out['pbins'] = np.nanmean(1 - pq / pq[:, :1], 0)
    out['premoved'] = 1 - rom(pa); out['pleft'] = rom(pa); out['pkept'] = rom(pb)
    if 'n_brain' in fields:                                                                              # count row (user 2026-12-01): hard-class component counts, power and probability not weighed
        an, bn = f('art_n'), f('brain_n')
        out['nremoved'] = 1 - np.nanmean(an, 0) / max(np.nanmean(an[:, 0]), 1e-9); out['nkept'] = np.nanmean(bn, 0) / max(np.nanmean(bn[:, 0]), 1e-9)   # ratio of the mean counts (a mean of per-recording ratios blows up where raw has 0-1 components)
        out['n_cls'] = np.nanmean(np.stack([f(f'n_{c}') for c in CLASSES], -1), 0)                     # [M, classes] mean components per recording (absolute: raw often has 0 or 1 of a class)
    return out


def compute(ctx):
    data = load_all(ctx.groups, load_npz, 'denoiser_ica.npz')
    if not data:
        print('  no denoiser_ica numbers: run the pretrain panel denoiser_ica on each backbone'); return
    first = next(iter(data.values()))[0]; datasets = [str(d) for d in first['datasets']]; am = [str(m) for m in first['after_methods']]
    out, L = {'methods': np.array(am), 'datasets': np.array(datasets), 'after_methods': np.array(am)}, []
    for ds in datasets:
        for r, v in data.items():
            st = [seed_stats(s, ds) for s in v if len(s[f'{ds}__sart'])]
            if not st:
                continue
            n = len(v[0][f'{ds}__sart'])
            L += ['', f'### {ds}, {r} ({len(st)} seeds, {n} recordings in the first; mean over recordings, SE over seeds)', '',
                  'A fresh ICA + ICLabel is fitted on each method\'s output (the same component count), and its power is scaled to the output\'s real power, as a share of raw\'s total power. noise removed = 1 - noise power after / before (noise = the hard artifact classes, class above the threshold); non-noise kept = (total - noise power) after / before; soft noise removed = the same with each component power weighted by its ICLabel artifact probability (no cut-off; ICLabel itself stays below 1 because it removes only the hard-flagged components); brain-labelled kept = the brain class alone (the refit relabels, so it can pass 1); comps after = components of the fresh ICA by hard class.', '',
                  '| method | noise removed | soft noise removed | noise left | non-noise kept | brain-labelled kept | brain comps after | artifact comps after |', '|---|---|---|---|---|---|---|---|']
            ms = {k: mean_se([s[k] for s in st]) for k in ('removed', 'sremoved', 'left', 'kept', 'bkept', 'bins', 'cls_left', 'prob_left', 'cls_share', 'prob_share', 'premoved', 'pleft', 'pkept', 'pbins', 'nremoved', 'nkept', 'n_cls') if k in st[0]}
            for k, (mu, se) in ms.items():
                out[f'{ds}__{r}__{k}'] = mu; out[f'{ds}__{r}__{k}_se'] = se
            L_cls = []
            for key, what in (('cls_left', 'Soft power left by ICLabel class (fresh ICA on each output; after / raw)'),
                              ('prob_left', 'Summed ICLabel probability left by class (expected component count, power not weighed; after / raw)')):
                L_cls += ['', f'{what}, {ds}:', '', '| method | ' + ' | '.join(CLASS_COLS) + ' |', '|---|' + '---|' * len(CLASS_COLS)]
                L_cls += [f'| {m} | ' + ' | '.join(f'{v:.2f}' for v in ms[key][0][j]) + ' |' for j, m in enumerate(am) if m in current([m])]
            if 'n_cls' in ms:
                L_cls += ['', f'Components by hard ICLabel class (fresh ICA on each output, top class with p >= the threshold, uncertain = under it; mean per recording), {ds}:', '',
                          '| method | ' + ' | '.join(CLASSES) + ' | artifact comps removed | brain comps kept |', '|---|' + '---|' * (len(CLASSES) + 2)]
                L_cls += [f'| {m} | ' + ' | '.join(f'{v:.1f}' for v in ms['n_cls'][0][j]) + f' | {ms["nremoved"][0][j]:.2f} | {ms["nkept"][0][j]:.2f} |' for j, m in enumerate(am) if m in current([m])]
            af = {}
            for f in st[0]['after']:
                mu, se = mean_se([s['after'][f] for s in st]); af[f] = (mu, se); out[f'{ds}__{r}__after_{f}'] = mu; out[f'{ds}__{r}__after_{f}_se'] = se
            cell = lambda k, j, d=2: f'{ms[k][0][j]:.{d}f} ({ms[k][1][j]:.2f})'
            for j, m in enumerate(am):
                if m not in current([m]):
                    continue
                a = lambda f, d=2: f'{af[f][0][j]:.{d}f} ({af[f][1][j]:.2f})'
                L.append(f'| {m} | {cell("removed", j)} | {cell("sremoved", j)} | {cell("left", j)} | {cell("kept", j)} | {cell("bkept", j)} | {a("brain_n", 1)} | {a("art_n", 1)} |')
            L += L_cls
    np.savez(ctx.numbers('denoise', 'denoiser_ica.npz'), recipes=np.array(list(data)), **out)
    open(ctx.numbers('denoise', 'denoiser_ica.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


def class_panel(a, z, ds, r, key='cls_left'):
    """On axis a: which kinds of noise each method takes out, by a fresh ICA + ICLabel on its output: each ICLabel class's soft power
    (component power x the class probability) left, after / raw (1 = untouched), mean over seeds; brain and other shown as what should stay."""
    am = [str(m) for m in z['after_methods']]; share = key.endswith('_share'); shown = [m for m in current(am) if share or m != 'raw']
    mu, se = z[f'{ds}__{r}__{key}'], z[f'{ds}__{r}__{key}_se']
    order = [CLASS_COLS.index(c) for c in ('eye', 'muscle', 'heart', 'line noise', 'channel noise', 'brain', 'other')]
    w = 0.8 / len(shown); x = np.arange(len(order))
    for q, m in enumerate(shown):
        jj = am.index(m)
        a.bar(x + (q - len(shown) / 2 + .5) * w, mu[jj, order], w, yerr=se[jj, order], color=COLORS.get(m, '#888888'), error_kw=dict(lw=.7), label=m)
    if not share:
        a.axhline(1, color='k', lw=.7, ls=':')
    a.axvline(4.5, color='#bbbbbb', lw=1); a.set_xticks(x)
    a.set_xticklabels([CLASS_COLS[i].replace(' noise', '') for i in order], rotation=30, fontsize=8)
    a.set_ylabel({'cls_left': 'class power left (after / raw)', 'prob_left': 'class probability left (after / raw)',
                  'cls_share': "class power (share of raw's total)", 'prob_share': "class probability (share of raw's total)"}[key])
    a.legend(fontsize=7, loc='upper left')
    a.set_title('by ICLabel class, power: fresh ICA on each output\n(power x class probability; artifacts left of the line, lower is better)' if key == 'cls_left' else
                'by ICLabel class, probability: fresh ICA on each output\n(class probability summed over components, power not weighed)', fontsize=9)


def prob_row(ax, z, ds, r, methods, shown):
    """Second row: the first row's panels read on ICLabel probabilities instead of power (each component counts by its class probability,
    whatever its power, so the strongest class does not dominate); targeting on the per-window soft artifact share (each window counts once)."""
    g = lambda k, j: (z[f'{ds}__{r}__{k}'][j], z[f'{ds}__{r}__{k}_se'][j])
    a = ax[0]
    for m in current(methods):
        j = methods.index(m); (x, xe), (y, ye) = g('premoved', j), g('pkept', j)
        a.errorbar(x, y, xerr=xe, yerr=ye, fmt='o', color=COLORS.get(m, '#888888'), ms=7, label=m)
    a.axvline(1, color='k', lw=.6, ls=':'); a.axhline(1, color='k', lw=.6, ls=':'); a.set_xlabel('artifact probability removed (1 - summed artifact probability after / before)')
    a.set_ylabel('brain probability kept (summed brain probability, vs raw)'); a.set_title('trade-off, probability: fresh ICA on each output\n(component count fixed: brain can pass 1 as artifact slots are relabelled)', fontsize=9)
    a = ax[1]                                                            # the noise-left bars were dropped 2026-11-24 (user): the trade-off's x axis shows the same
    if a is not None:
      for m in shown:
        a.plot(np.arange(1, 6), z[f'{ds}__{r}__pbins'][methods.index(m)], 'o-', color=COLORS.get(m, '#888888'), lw=1.2, ms=4)
      a.axhline(0, color='k', lw=.6); a.set_xlabel('windows ranked by raw artifact share (1 = lowest, 5 = highest)'); a.set_ylabel("share of the bin's artifact share removed")
      a.set_title("targeting, probability: fresh ICA on each output\n(per window: artifact probability x the component's share of that window; each window counts once)", fontsize=9)
    class_panel(ax[2], z, ds, r, 'prob_share')


def count_row(ax, z, ds, r, methods, shown):
    """Third row (user 2026-12-01): the fresh ICA read by component count, each component counted once by its hard ICLabel class (power and probability
    not weighed). a: artifact components removed vs brain components kept (after / raw); b: unused (a count has no per-window share);
    c: mean components per class, absolute (raw has 0 or 1 of some classes, so a ratio blows up)."""
    g = lambda k, j: (z[f'{ds}__{r}__{k}'][j], z[f'{ds}__{r}__{k}_se'][j])
    a = ax[0]
    for m in current(methods):
        j = methods.index(m); (x, xe), (y, ye) = g('nremoved', j), g('nkept', j)
        a.errorbar(x, y, xerr=xe, yerr=ye, fmt='o', color=COLORS.get(m, '#888888'), ms=7, label=m)
    a.axvline(1, color='k', lw=.6, ls=':'); a.axhline(1, color='k', lw=.6, ls=':'); a.set_xlabel('artifact components removed (1 - artifact components after / before)')
    a.set_ylabel('brain components kept (after / before)'); a.set_title('trade-off, count: fresh ICA on each output\n(each component counted once by its hard class)', fontsize=9)
    if ax[1] is not None:
        ax[1].axis('off')
    a = ax[2]; mu, se = z[f'{ds}__{r}__n_cls'], z[f'{ds}__{r}__n_cls_se']
    order = [CLASSES.index(c) for c in ('eye', 'muscle', 'heart', 'line noise', 'channel noise', 'brain', 'other', 'uncertain')]
    ms = [m for m in current(methods)]; w = 0.8 / len(ms); x = np.arange(len(order))
    for q, m in enumerate(ms):
        jj = methods.index(m)
        a.bar(x + (q - len(ms) / 2 + .5) * w, mu[jj, order], w, yerr=se[jj, order], color=COLORS.get(m, '#888888'), error_kw=dict(lw=.7), label=m)
    a.axvline(4.5, color='#bbbbbb', lw=1); a.set_xticks(x); a.set_xticklabels([CLASSES[i].replace(' noise', '') for i in order], rotation=30, fontsize=8)
    a.set_ylabel('components per recording'); a.legend(fontsize=7, loc='upper left')
    a.set_title('by ICLabel class, count: fresh ICA on each output\n(hard class, p >= threshold; artifacts left of the line, raw included)', fontsize=9)


def draw_mean(ctx, z, r, methods, dsets):
    """The report's figure (user 2026-12-01): the mean over the datasets, one column per metric of the fresh ICA read (power, ICLabel probability,
    component count), the trade-off on top and what is left per ICLabel class below; short titles, one legend, no method notes."""
    shown = [m for m in current(methods) if m != 'raw']
    fig, axs = plt.subplots(2, 3, figsize=(18, 10.5))
    a = axs[0, 0]
    for m in current(methods):
        j = methods.index(m)
        a.errorbar(z[f'mean__{r}__removed'][j], z[f'mean__{r}__bkept'][j], xerr=z[f'mean__{r}__removed_se'][j], yerr=z[f'mean__{r}__bkept_se'][j], fmt='o', color=COLORS.get(m, '#888888'), ms=7, label=m)
    a.axvline(1, color='k', lw=.6, ls=':'); a.axhline(1, color='k', lw=.6, ls=':')
    class_panel(axs[1, 0], z, 'mean', r, 'cls_share')
    prob_row([axs[0, 1], None, axs[1, 1]], z, 'mean', r, methods, shown)
    count_row([axs[0, 2], None, axs[1, 2]], z, 'mean', r, methods, shown)
    head = ('Power', 'ICLabel probability', 'Component count')
    xl = ('noise power removed', 'artifact probability removed', 'artifact components removed')
    yl = ('brain power kept', 'brain probability kept', 'brain components kept')      # brain only in every column (user 2026-12-01)
    bl = ("class power (share of raw's total)", "class probability (share of raw's total)", 'components per recording')
    for c in range(3):
        t, b = axs[0, c], axs[1, c]
        t.set_title(head[c], fontsize=13, fontweight='bold', pad=12); t.set_xlabel(xl[c]); t.set_ylabel(yl[c])
        b.set_title('per ICLabel class', fontsize=10); b.set_ylabel(bl[c])
        for ax in (t, b):
            if ax.get_legend():
                ax.get_legend().remove()
            ax.spines[['top', 'right']].set_visible(False)
    recolor(fig)                                                                  # the report's palette (Figure 3's colours)
    h, l = axs[1, 2].get_legend_handles_labels()                                  # every bottom panel includes raw: every method once
    fig.legend(h, [REPORT_NAMES.get(x, x) for x in l], loc='lower center', ncol=len(l), fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); out = ctx.figure('denoise', 'ica', 'ica_denoise_mean.png'); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')


def draw(ctx):
    z = dict(np.load(ctx.numbers('denoise', 'denoiser_ica.npz'))); methods = [str(m) for m in z['methods']]; recs = [str(r) for r in z['recipes']]
    dsets = [str(d) for d in z['datasets']]; mean_sets = [d for d in dsets if d not in MEAN_EXCLUDE]
    for r in recs:                                                       # 'mean' (user 2026-12-01): the same figure averaged over the datasets, SE over the datasets
        for k in {key.split('__', 2)[2] for key in z if key.count('__') >= 2 and key.split('__')[1] == r and not key.endswith('_se')}:
            v = [z[f'{d}__{r}__{k}'] for d in mean_sets if f'{d}__{r}__{k}' in z]
            if len(v) == len(mean_sets):
                v = np.stack(v); z[f'mean__{r}__{k}'] = np.nanmean(v, 0); z[f'mean__{r}__{k}_se'] = np.nanstd(v, 0) / np.sqrt(len(v))
    if all(f'mean__{recs[0]}__{k}' in z for k in ('removed', 'premoved', 'nremoved', 'n_cls')):
        from panels.shared import methods as M
        hid = set(REPORT_HIDE) - M.HIDDEN; M.HIDDEN |= hid              # the report figure leaves out REPORT_HIDE (user 2026-12-02: Choir recon)
        try:
            draw_mean(ctx, z, recs[0], methods, mean_sets)
        finally:
            M.HIDDEN -= hid
    for ds in dsets:
        rd = [r for r in recs if f'{ds}__{r}__removed' in z]
        if not rd:
            continue
        cnt = f'{ds}__{rd[0]}__n_cls' in z
        nc = 3 if TARGETING else 2
        fig, axs = plt.subplots(3 if cnt else 2, nc, figsize=(17 if TARGETING else 12, 19.5 if cnt else 13))
        axs = [list(row) if TARGETING else [row[0], None, row[1]] for row in axs]; ax = axs[0]; r = rd[0]; shown = [m for m in current(methods) if m != 'raw']
        a = ax[0]
        for m in current(methods):
            j = methods.index(m)
            a.errorbar(z[f'{ds}__{r}__removed'][j], z[f'{ds}__{r}__kept'][j], xerr=z[f'{ds}__{r}__removed_se'][j], yerr=z[f'{ds}__{r}__kept_se'][j], fmt='o', color=COLORS.get(m, '#888888'), ms=7, label=m)
        a.axvline(1, color='k', lw=.6, ls=':'); a.axhline(1, color='k', lw=.6, ls=':'); a.plot([0, 1], [1, 0], color='#bbbbbb', lw=1, ls='--', zorder=0); a.set_xlabel('noise removed (1 - noise power after / before)'); a.set_ylabel('non-noise power kept (everything outside the noise components, vs raw)'); a.set_title('trade-off: fresh ICA on each output\n(top right = noise out, non-noise in; grey = proportional removal)', fontsize=9)
        a = ax[1]                                                        # the noise-left bars were dropped 2026-11-24 (user): the trade-off's x axis shows the same
        for m in (shown if a is not None else []):
            j = methods.index(m); c = COLORS.get(m, '#888888')
            a.plot(np.arange(1, 6), z[f'{ds}__{r}__bins'][j], 'o-', color=c, lw=1.2, ms=4, label=m)
        if a is not None:
          a.set_xlabel('windows ranked by raw artifact share (1 = lowest, 5 = highest)'); a.set_ylabel('share of the bin\'s artifact power removed'); a.set_title('targeting: fresh ICA on each output', fontsize=9); a.axhline(0, color='k', lw=.6)
        class_panel(ax[2], z, ds, r, 'cls_share')
        prob_row(axs[1], z, ds, r, methods, shown)
        if cnt:
            count_row(axs[2], z, ds, r, methods, shown)
        ax[0].legend(fontsize=6, ncol=2, loc='lower left')
        import textwrap
        head = f'Mean over the {len(dsets)} datasets ({", ".join(dsets)}; whiskers: SE over the datasets)' if ds == 'mean' else ds
        if ds != 'mean':                                                 # the mean figure (the report's) carries no in-figure title or method notes (user 2026-12-01)
          fig.suptitle(textwrap.fill(f'{head}: noise = ICA components ICLabel calls artifact; every output gets its own ICA (fresh fit on that output), power scaled to the output\'s real power; mean over seeds. Grounding: raw = 0 removed, 1 kept; ICLabel = about 1 removed, 1 kept.', 130), fontsize=9)
        fig.tight_layout(rect=describe(fig, current(methods), 0.18) if ds != 'mean' else None); out = ctx.figure('denoise', 'ica', f'ica_denoise_{ds}.png'); fig.savefig(out, dpi=110); plt.close(fig); print(f'  -> {out}')
