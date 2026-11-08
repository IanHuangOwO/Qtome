"""denoiser_ica: what each denoising method does to the noise, defined by ICA + ICLabel (main scores on the hard classes, class above the threshold; soft columns weight component power by ICLabel's probabilities as a sensitivity read; windows are ranked by the soft score for targeting), per recipe (mean over its seeds, SE over the seeds;
with one seed, over the recordings) -> denoiser_ica.md (tables) and denoiser_ica_<dataset>.png. Needs the pretrain panels denoiser_ica (and denoiser_ica_task for the task table) on each backbone; their docstrings have the definition.
Per dataset: table and a figure of three panels: (1) trade-off: noise removed as a share of what ICLabel removes (x) against brain kept (y); (2) double ICLabel: the soft artifact power a fresh ICA finds in each method's output
(raw = before, the others after, as a share of raw's total power); (3) targeting: the share of the artifact power a method removes in each fifth of the windows ranked by raw artifact share. Task table: balanced accuracy
change of each method against raw and against random removal of as many components. Grounding: raw = 0 removed, 1 kept; ICLabel = 1 removed by definition."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.groups import color_of, describe, load_all, mean_se
from panels.shared.noise import COLORS

PRESETS = {'standard'}
HATCH = ('', '//', '..', 'xx')


def seed_stats(z, ds):
    """One seed's numbers on a dataset -> {name: array over methods [M]} (mean over recordings), 'bins' [M, 5], 'after' {field: [MA]}."""
    sa, sb, ha, hb, bins = (z[f'{ds}__{k}'] for k in ('sart', 'sbrain', 'hart', 'hbrain', 'bins'))
    icl = 1                                                                          # ICLabel is method 1 (raw is method 0); main scores on the hard classes (ICLabel = 0 left by definition), soft = sensitivity
    left, kept = ha / ha[:, :1], hb / hb[:, :1]; sleft, skept = sa / sa[:, :1], sb / sb[:, :1]
    ref = 1 - left[:, icl:icl + 1]; ok = (ref > 0.05)[:, 0]                          # recordings where ICLabel removes something
    removed = np.where(ok[:, None], (1 - left) / np.where(ref > 0.05, ref, np.nan), np.nan)
    out = {'removed': np.nanmean(removed, 0), 'left': np.nanmean(left, 0), 'kept': np.nanmean(kept, 0), 'sleft': np.nanmean(sleft, 0), 'skept': np.nanmean(skept, 0), 'bins': np.nanmean(bins, 0)}
    after = z[f'{ds}__after']; fields = [str(f) for f in z['after_fields']]
    if after.size:
        a = np.nanmean(after, 0)
        out['after'] = {f: a[:, i] for i, f in enumerate(fields)}
    return out


def compute(ctx):
    data = load_all(ctx.groups, load_npz, 'denoiser_ica.npz')
    task = load_all(ctx.groups, load_npz, 'denoiser_ica_task.npz')
    if not data:
        print('  no denoiser_ica numbers: run the pretrain panel denoiser_ica on each backbone'); return
    first = next(iter(data.values()))[0]; methods = [str(m) for m in first['methods']]; datasets = [str(d) for d in first['datasets']]; am = [str(m) for m in first['after_methods']]
    out, L = {'methods': np.array(methods), 'datasets': np.array(datasets), 'after_methods': np.array(am)}, []
    for ds in datasets:
        for r, v in data.items():
            st = [seed_stats(s, ds) for s in v if len(s[f'{ds}__sart'])]
            if not st:
                continue
            n = len(v[0][f'{ds}__sart'])
            L += ['', f'### {ds}, {r} ({len(st)} seeds, {n} recordings in the first; mean over recordings, SE over seeds)', '',
                  'noise removed = share of what ICLabel removes; noise left / brain kept = power of the artifact / brain components (class above the threshold) against raw; soft = the same with ICLabel probabilities as weights (no cut-off); after = a fresh ICA on the output (fixed component count): artifact power left and brain power as a share of raw\'s total power, brain / artifact components (class above 0.5).', '',
                  '| method | noise removed | noise left | brain kept | soft noise left | soft brain kept | artifact power after | brain power after | brain comps after | artifact comps after |', '|---|---|---|---|---|---|---|---|---|---|']
            ms = {k: mean_se([s[k] for s in st]) for k in ('removed', 'left', 'kept', 'sleft', 'skept', 'bins')}
            for k, (mu, se) in ms.items():
                out[f'{ds}__{r}__{k}'] = mu; out[f'{ds}__{r}__{k}_se'] = se
            af = {}
            if all('after' in s for s in st):
                for f in st[0]['after']:
                    mu, se = mean_se([s['after'][f] for s in st]); af[f] = (mu, se); out[f'{ds}__{r}__after_{f}'] = mu; out[f'{ds}__{r}__after_{f}_se'] = se
            cell = lambda k, j, d=2: f'{ms[k][0][j]:.{d}f} ({ms[k][1][j]:.2f})'
            for j, m in enumerate(methods):
                if m in am and af:
                    q = am.index(m); a = lambda f, d=2: f'{af[f][0][q]:.{d}f} ({af[f][1][q]:.2f})'
                    tail = f'{a("art_soft")} | {a("brain_soft")} | {a("brain_n", 1)} | {a("art_n", 1)}'
                else:
                    tail = ' | | | '
                L.append(f'| {m} | {cell("removed", j)} | {cell("left", j)} | {cell("kept", j)} | {cell("sleft", j)} | {cell("skept", j)} | {tail} |')
    if task:
        L += ['', '### Task information (balanced accuracy, shrinkage LDA, 5-fold CV per subject; change = method minus reference, mean over subjects, SE over seeds)', '']
        for r, v in task.items():
            tm = [str(m) for m in v[0]['methods']]
            for ds in map(str, v[0]['datasets']):
                a = [s[ds] for s in v if len(s[ds])]
                if not a:
                    continue
                bal = [x[:, :, 0] for x in a]; ri, rr = tm.index('raw'), tm.index('random-removed')
                L += ['', f'#### {ds}, {r} ({len(a)} seeds, {len(a[0])} subjects)', '', '| method | balanced accuracy | change vs raw | change vs random-removed |', '|---|---|---|---|']
                for j, m in enumerate(tm):
                    acc = mean_se([np.nanmean(b[:, j]) for b in bal]); d1 = mean_se([np.nanmean(b[:, j] - b[:, ri]) for b in bal]); d2 = mean_se([np.nanmean(b[:, j] - b[:, rr]) for b in bal])
                    L.append(f'| {m} | {acc[0]:.3f} ({acc[1]:.3f}) | {d1[0]:+.3f} ({d1[1]:.3f}) | {d2[0]:+.3f} ({d2[1]:.3f}) |')
                    for kk, vv in (('acc', acc), ('draw', d1)):
                        out[f'task__{ds}__{r}__{kk}_{m}'] = vv[0]; out[f'task__{ds}__{r}__{kk}_{m}_se'] = vv[1]
                out[f'task__{ds}__{r}__n'] = np.array(len(a[0])); out.setdefault('task_methods', np.array(tm)); out['task_datasets'] = np.array(sorted({*map(str, out.get('task_datasets', [])), ds}))
    np.savez(ctx.numbers('denoiser_ica.npz'), recipes=np.array(list(data)), **out)
    open(ctx.numbers('denoiser_ica.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


def draw_task(ctx, z, recs):
    """Task information after each method (one figure): change of the balanced accuracy against raw, per labelled dataset; the random-removed row is the control for 'any removal of as many components'."""
    if 'task_datasets' not in z.files:
        return
    tm = [str(m) for m in z['task_methods']]; tds = [str(d) for d in z['task_datasets']]; r = recs[0]
    fig, ax = plt.subplots(1, len(tds), figsize=(6.5 * len(tds), 4.6), sharey=True)
    for a, ds in zip(np.atleast_1d(ax), tds):
        shown = [m for m in tm if m != 'raw']; y = np.arange(len(shown))[::-1]
        mu = [z[f'task__{ds}__{r}__draw_{m}'] for m in shown]; se = [z[f'task__{ds}__{r}__draw_{m}_se'] for m in shown]
        a.barh(y, mu, 0.7, xerr=se, color=[COLORS.get(m, '#888888') for m in shown]); a.axvline(0, color='k', lw=.8)
        a.axvline(z[f'task__{ds}__{r}__draw_random-removed'], color='#999999', lw=1, ls='--')
        a.set_yticks(y); a.set_yticklabels(shown, fontsize=9); a.set_xlabel('change in balanced accuracy against raw\n(mean over subjects; line = SE over seeds)', fontsize=9)
        a.set_title(f'{ds}: raw {float(z[f"task__{ds}__{r}__acc_raw"]):.3f} (chance {1 / (4 if ds == "BNCI2014001" else 2):.2f})', fontsize=10)
    fig.suptitle('Does the removal hurt the downstream task? Shrinkage LDA, 5-fold CV per subject, on each method\'s output\n(MI: BNCI2014001 band power; P300: BNCI2014009 epoch). Left of 0 = lost task information; dashed line = as many random components removed as ICLabel removes.', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.88)); out = ctx.figure('denoiser_ica_task.png'); fig.savefig(out, dpi=110); plt.close(fig); print(f'  -> {out}')


def draw(ctx):
    z = np.load(ctx.numbers('denoiser_ica.npz')); methods = [str(m) for m in z['methods']]; am = [str(m) for m in z['after_methods']]; recs = [str(r) for r in z['recipes']]; col = color_of(recs)
    for ds in map(str, z['datasets']):
        rd = [r for r in recs if f'{ds}__{r}__removed' in z.files]
        if not rd:
            continue
        fig, ax = plt.subplots(1, 3, figsize=(17, 7.2)); r = rd[0]; shown = [m for m in methods if m != 'raw']
        a = ax[0]
        for i, m in enumerate(methods):
            j = methods.index(m)
            a.errorbar(z[f'{ds}__{r}__removed'][j], z[f'{ds}__{r}__kept'][j], xerr=z[f'{ds}__{r}__removed_se'][j], yerr=z[f'{ds}__{r}__kept_se'][j], fmt='o', color=COLORS.get(m, '#888888'), ms=7, label=m)
        a.axvline(1, color='k', lw=.6, ls=':'); a.axhline(1, color='k', lw=.6, ls=':'); a.plot([0, 1], [1, 0], color='#bbbbbb', lw=1, ls='--', zorder=0); a.set_xlabel('noise removed (share of what ICLabel removes)'); a.set_ylabel('brain kept (power of the brain components vs raw)'); a.set_title('trade-off (top right = noise out, brain in; grey = removing everything in proportion)', fontsize=9)
        a = ax[1]
        if f'{ds}__{r}__after_art_soft' in z.files:
            y = np.arange(len(am))[::-1]
            for q, m in enumerate(am):
                a.barh(y[q], z[f'{ds}__{r}__after_art_soft'][q], 0.7, xerr=z[f'{ds}__{r}__after_art_soft_se'][q], color=COLORS.get(m, '#888888'))
            a.set_yticks(y); a.set_yticklabels(am, fontsize=8); a.set_xlabel('share of raw total power'); a.set_title('double ICLabel: artifact power a fresh ICA finds after (raw = before)', fontsize=9)
        a = ax[2]
        for m in shown:
            j = methods.index(m); a.plot(np.arange(1, 6), z[f'{ds}__{r}__bins'][j], 'o-', color=COLORS.get(m, '#888888'), lw=1.2, ms=4, label=m)
        a.set_xlabel('windows ranked by raw artifact share (1 = lowest, 5 = highest)'); a.set_ylabel('share of the bin\'s artifact power removed'); a.set_title('targeting', fontsize=9); a.axhline(0, color='k', lw=.6)
        ax[0].legend(fontsize=6, ncol=2, loc='lower left')
        fig.suptitle(f'{ds}: noise = ICA components ICLabel calls artifact (ICA fitted on the windows themselves); every output read through that one unmixing; mean over 3 seeds. Grounding: raw = 0 removed, 1 kept; ICLabel = 1 removed, 1 kept.', fontsize=9)
        fig.tight_layout(rect=describe(fig, methods, 0.30)); out = ctx.figure(f'denoiser_ica_{ds}.png'); fig.savefig(out, dpi=110); plt.close(fig); print(f'  -> {out}')
    draw_task(ctx, z, recs)
