"""denoiser_ica: what each denoising method does to the noise, defined by ICA + ICLabel (main read: a fresh ICA + ICLabel on each method's output, hard classes above the threshold; soft columns weight component power by ICLabel's probabilities; only the fresh read is shown (the fixed read through the raw windows' ICA is computed, not drawn, since 2026-11-22, user); windows are ranked by the soft score for targeting), per recipe (mean over its seeds, SE over the seeds;
with one seed, over the recordings) -> denoiser_ica.md (tables) and denoise/ica/ica_denoise_<dataset>.png. Needs the pretrain panels denoiser_ica (and denoiser_ica_task for the task table) on each backbone; their docstrings have the definition.
Per dataset: table and a figure of three panels: (1) trade-off: noise removed (x) against non-noise power kept (y), fresh read; (2) double ICLabel: the soft artifact power a fresh ICA finds in each method's output
(raw = before, the others after, as a share of raw's total power); (3) targeting: the share of the artifact power a method removes in each fifth of the windows ranked by raw artifact share. Task table: balanced accuracy
change of each method against raw. Grounding: raw = 0 removed, 1 kept; ICLabel = 1 removed by definition."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.ica_def import CLASS_COLS
from panels.shared.methods import current
from panels.shared.groups import color_of, describe, load_all, mean_se
from panels.shared.noise import COLORS

PRESETS = {'standard'}
HATCH = ('', '//', '..', 'xx')


def seed_stats(z, ds):
    """One seed's numbers on a dataset -> {name: array over the after methods [M]} (mean over recordings). Main scores: a fresh ICA fitted on each method's output (ICA + ICLabel, the same number of components),
    its power scaled to the output's real power as a share of raw's total power: noise power before and after (the hard artifact classes) -> noise removed = 1 - after / before; non-noise kept = (total
    power - noise power) after / before (everything the noise classes do not hold, so brain / other / uncertain relabelling inside the refit does not matter). 'sleft' / 'skept' = the fixed-unmixing read of the
    same outputs (the raw windows' ICA; sensitivity), 'bkept' = brain-labelled power kept (the refit relabels, so it can pass 1), 'bins' [M, 5] = noise removed in each fifth of the windows (fresh read), 'fbins' the same through the raw windows' ICA (fixed read), 'after' {field: [M]}."""
    ha, hb = z[f'{ds}__hart'], z[f'{ds}__hbrain']
    methods = [str(m) for m in z['methods']]; am = [str(m) for m in z['after_methods']]; fields = [str(f) for f in z['after_fields']]; fi = [methods.index(m) for m in am]
    after = z[f'{ds}__after']; f = lambda name: after[:, :, fields.index(name)]                      # [recordings, M]
    art, tot, brain = f('art_abs'), f('total_abs'), f('brain_abs')
    soft = f('art_share') * tot                                                                          # soft noise power: every component weighted by ICLabel's artifact probability, no cut-off
    left = art / art[:, :1]; kept = (tot - art) / (tot - art)[:, :1]; bkept = brain / brain[:, :1]
    out = {'removed': np.nanmean(1 - left, 0), 'sremoved': np.nanmean(1 - soft / soft[:, :1], 0), 'left': np.nanmean(left, 0), 'kept': np.nanmean(kept, 0), 'bkept': np.nanmean(bkept, 0),
           'sleft': np.nanmean((ha / ha[:, :1])[:, fi], 0), 'skept': np.nanmean((hb / hb[:, :1])[:, fi], 0), 'bins': 1 - np.nanmean(np.stack([f(f'bin{b}') for b in range(5)], -1), 0), 'fbins': np.nanmean(z[f'{ds}__bins'], 0)[fi]}
    a = np.nanmean(after, 0)
    out['after'] = {name: a[:, i] for i, name in enumerate(fields)}
    if 'soft_eye' in fields:                                                                            # per ICLabel class: the class's soft power left (after / raw), [M, 7]
        cp = np.stack([f(f'soft_{c}') for c in CLASS_COLS], -1); out['cls_left'] = np.nanmean(cp / cp[:, :1], 0)
    if 'prob_eye' in fields:                                                                            # per class: summed ICLabel probability (expected component count) left, after / raw
        cq = np.stack([f(f'prob_{c}') for c in CLASS_COLS], -1); out['prob_left'] = np.nanmean(cq / np.maximum(cq[:, :1], 1e-6), 0)
        pa = cq[..., 1:6].sum(-1); pb = cq[..., 0]                                                      # summed artifact / brain probability (expected component counts)
        pq = np.stack([f(f'pbin{b}') for b in range(5)], -1); out['pbins'] = np.nanmean(1 - pq / pq[:, :1], 0)      # [M, 5]
        out['premoved'] = np.nanmean(1 - pa / pa[:, :1], 0); out['pleft'] = np.nanmean(pa / pa[:, :1], 0); out['pkept'] = np.nanmean(pb / pb[:, :1], 0)
    return out


def compute(ctx):
    data = load_all(ctx.groups, load_npz, 'denoiser_ica.npz')
    task = load_all(ctx.groups, load_npz, 'denoiser_ica_task.npz')
    if not data:
        print('  no denoiser_ica numbers: run the pretrain panel denoiser_ica on each backbone'); return
    first = next(iter(data.values()))[0]; methods = [str(m) for m in first['methods']]; datasets = [str(d) for d in first['datasets']]; am = [str(m) for m in first['after_methods']]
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
            ms = {k: mean_se([s[k] for s in st]) for k in ('removed', 'sremoved', 'left', 'kept', 'bkept', 'sleft', 'skept', 'bins', 'fbins', 'cls_left', 'prob_left', 'premoved', 'pleft', 'pkept', 'pbins') if all(k in s for s in st)}
            for k, (mu, se) in ms.items():
                out[f'{ds}__{r}__{k}'] = mu; out[f'{ds}__{r}__{k}_se'] = se
            if 'cls_left' in ms:
                mu_c = ms['cls_left'][0]
                L_cls = ['', f'Soft power left by ICLabel class (fresh ICA on each output; after / raw), {ds}:', '', '| method | ' + ' | '.join(CLASS_COLS) + ' |', '|---|' + '---|' * len(CLASS_COLS)]
                L_cls += [f'| {m} | ' + ' | '.join(f'{v:.2f}' for v in mu_c[j]) + ' |' for j, m in enumerate(am) if m in current([m])]
                if 'prob_left' in ms:
                    L_cls += ['', f'Summed ICLabel probability left by class (expected component count, power not weighed; after / raw), {ds}:', '', '| method | ' + ' | '.join(CLASS_COLS) + ' |', '|---|' + '---|' * len(CLASS_COLS)]
                    L_cls += [f'| {m} | ' + ' | '.join(f'{v:.2f}' for v in ms['prob_left'][0][j]) + ' |' for j, m in enumerate(am) if m in current([m])]
            else:
                L_cls = []
            af = {}
            if all('after' in s for s in st):
                for f in st[0]['after']:
                    mu, se = mean_se([s['after'][f] for s in st]); af[f] = (mu, se); out[f'{ds}__{r}__after_{f}'] = mu; out[f'{ds}__{r}__after_{f}_se'] = se
            cell = lambda k, j, d=2: f'{ms[k][0][j]:.{d}f} ({ms[k][1][j]:.2f})'
            for j, m in enumerate(am):
                if m not in current([m]):
                    continue
                a = lambda f, d=2: f'{af[f][0][j]:.{d}f} ({af[f][1][j]:.2f})'
                L.append(f'| {m} | {cell("removed", j)} | {cell("sremoved", j)} | {cell("left", j)} | {cell("kept", j)} | {cell("bkept", j)} | {a("brain_n", 1)} | {a("art_n", 1)} |')
            L += L_cls
    if task:
        for tag, suffix, what in (('task', '', 'shrinkage LDA, 5-fold CV per subject'), ('tasklo', '__loso', 'shrinkage LDA, leave-one-subject-out')):
            L += ['', f'### Task information (balanced accuracy, {what}; change = method minus reference, mean over subjects, SE over seeds)', '']
            for r, v in task.items():
                tm = [str(m) for m in v[0]['methods']]
                for ds in map(str, v[0]['datasets']):
                    a = [s[ds + suffix] for s in v if ds + suffix in s and len(s[ds + suffix])]
                    if not a:
                        continue
                    bal = [x[:, :, 0] for x in a]; ri = tm.index('raw')
                    L += ['', f'#### {ds}, {r}, {tag} ({len(a)} seeds, {len(a[0])} subjects)', '', '| method | balanced accuracy | change vs raw |', '|---|---|---|']
                    for j, m in enumerate(tm):
                        if m == 'random-removed' or m not in current([m]):
                            continue
                        acc = mean_se([np.nanmean(b[:, j]) for b in bal]); d1 = mean_se([np.nanmean(b[:, j] - b[:, ri]) for b in bal])
                        L.append(f'| {m} | {acc[0]:.3f} ({acc[1]:.3f}) | {d1[0]:+.3f} ({d1[1]:.3f}) |')
                        for kk, vv in (('acc', acc), ('draw', d1)):
                            out[f'{tag}__{ds}__{r}__{kk}_{m}'] = vv[0]; out[f'{tag}__{ds}__{r}__{kk}_{m}_se'] = vv[1]
                    out[f'{tag}__{ds}__{r}__n'] = np.array(len(a[0])); out.setdefault('task_methods', np.array(tm)); out['task_datasets'] = np.array(sorted({*map(str, out.get('task_datasets', [])), ds}))
    np.savez(ctx.numbers('denoise', 'denoiser_ica.npz'), recipes=np.array(list(data)), **out)
    open(ctx.numbers('denoise', 'denoiser_ica.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


def draw_task(ctx, z, recs):
    """Task information after each method (one figure): change of the balanced accuracy against raw, per labelled dataset."""
    if 'task_datasets' not in z.files:
        return
    tm = [str(m) for m in z['task_methods']]; tds = [str(d) for d in z['task_datasets']]; r = recs[0]
    tags = [(t, n) for t, n in (('task', 'within-subject 5-fold CV'), ('tasklo', 'leave-one-subject-out')) if any(f'{t}__{ds}__{r}__draw_raw' in z.files for ds in tds)]
    fig, axes = plt.subplots(len(tags), len(tds), figsize=(6.5 * len(tds), 4.2 * len(tags) + 2.2), sharey=True, squeeze=False)
    for row, (tag, tname) in enumerate(tags):
        for a, ds in zip(axes[row], tds):
            shown = [m for m in current(tm) if m not in ('raw', 'shuffled labels', 'random-removed')]; y = np.arange(len(shown))[::-1]
            mu = [z[f'{tag}__{ds}__{r}__draw_{m}'] for m in shown]; se = [z[f'{tag}__{ds}__{r}__draw_{m}_se'] for m in shown]
            a.barh(y, mu, 0.7, xerr=se, color=[COLORS.get(m, '#888888') for m in shown]); a.axvline(0, color='k', lw=.8)
            a.set_yticks(y); a.set_yticklabels(shown, fontsize=9)
            if row == len(tags) - 1:
                a.set_xlabel('change in balanced accuracy against raw\n(mean over subjects; line = SE over seeds)', fontsize=9)
            a.set_title(f'{ds}, {tname}:\nraw {float(z[f"{tag}__{ds}__{r}__acc_raw"]):.3f} (shuffled labels {float(z[f"{tag}__{ds}__{r}__acc_shuffled labels"]):.3f}, nominal chance {1 / (4 if ds == "BNCI2014001" else 2):.2f})', fontsize=9)
    fig.suptitle('Does the removal hurt the downstream task? Shrinkage LDA on each method\'s output, within subject (5-fold CV) and leave-one-subject-out\n(MI: BNCI2014001 band power; P300: BNCI2014009 epoch). Left of 0 = lost task information.', fontsize=9)
    fig.text(0.01, 0.285, 'Balanced accuracy: per subject, every method is applied to the subject trials, then a shrinkage LDA (lsqr, automatic shrinkage) is trained and tested with 5-fold stratified cross-validation (shuffled, seed 0); each trial gets one out-of-fold prediction and the score is the mean recall per class. '
             'Leave-one-subject-out: the LDA is trained on the other subjects\' outputs of the same method and tested on the held-out subject; every subject\'s features are standardised over its own trials (no labels). Features: motor imagery = log variance of the 8-30 Hz band, samples 300-700, per channel; P300 = the signal averaged in blocks of 8 samples, per channel.', fontsize=7.5, va='top', wrap=True)
    fig.tight_layout(rect=describe(fig, [m for m in current(tm) if m not in ('raw', 'random-removed')], top=0.32)); out = ctx.figure('denoise', 'task_denoise.png'); fig.savefig(out, dpi=110); plt.close(fig); print(f'  -> {out}')


def class_panel(a, z, ds, r, key='cls_left'):
    """On axis a: which kinds of noise each method takes out, by a fresh ICA + ICLabel on its output: each ICLabel class's soft power
    (component power x the class probability) left, after / raw (1 = untouched), mean over seeds; brain and other shown as what should stay."""
    am = [str(m) for m in z['after_methods']]; shown = [m for m in current(am) if m != 'raw']
    if f'{ds}__{r}__{key}' not in z.files:
        a.axis('off'); a.text(0.5, 0.5, 'no per-class numbers\n(rerun the pretrain panel denoiser_ica)', ha='center', va='center', fontsize=9); return
    mu, se = z[f'{ds}__{r}__{key}'], z[f'{ds}__{r}__{key}_se']
    order = [CLASS_COLS.index(c) for c in ('eye', 'muscle', 'heart', 'line noise', 'channel noise', 'brain', 'other')]
    w = 0.8 / len(shown); x = np.arange(len(order))
    for q, m in enumerate(shown):
        jj = am.index(m)
        a.bar(x + (q - len(shown) / 2 + .5) * w, mu[jj, order], w, yerr=se[jj, order], color=COLORS.get(m, '#888888'), error_kw=dict(lw=.7), label=m)
    a.axhline(1, color='k', lw=.7, ls=':'); a.axvline(4.5, color='#bbbbbb', lw=1); a.set_xticks(x)
    a.set_xticklabels([CLASS_COLS[i].replace(' noise', '') for i in order], rotation=30, fontsize=8)
    a.set_ylabel('class power left (after / raw)' if key == 'cls_left' else 'class probability left (after / raw)')
    a.legend(fontsize=7, loc='upper left')
    a.set_title('by ICLabel class, power: fresh ICA on each output\n(power x class probability; artifacts left of the line, lower is better)' if key == 'cls_left' else
                'by ICLabel class, probability: fresh ICA on each output\n(class probability summed over components, power not weighed)', fontsize=9)

def prob_row(ax, z, ds, r, methods, shown):
    """Second row: the first row's panels read on ICLabel probabilities instead of power (each component counts by its class probability,
    whatever its power, so the strongest class does not dominate). No per-window form: targeting is power only."""
    if f'{ds}__{r}__premoved' not in z.files:
        for a in ax:
            a.axis('off')
        ax[0].text(0.5, 0.5, 'no probability numbers\n(rerun the pretrain panel denoiser_ica)', ha='center', va='center', fontsize=9); return
    g = lambda k, j: (z[f'{ds}__{r}__{k}'][j], z[f'{ds}__{r}__{k}_se'][j])
    a = ax[0]
    for m in current(methods):
        j = methods.index(m); (x, xe), (y, ye) = g('premoved', j), g('pkept', j)
        a.errorbar(x, y, xerr=xe, yerr=ye, fmt='o', color=COLORS.get(m, '#888888'), ms=7, label=m)
    a.axvline(1, color='k', lw=.6, ls=':'); a.axhline(1, color='k', lw=.6, ls=':'); a.set_xlabel('artifact probability removed (1 - summed artifact probability after / before)')
    a.set_ylabel('brain probability kept (summed brain probability, vs raw)'); a.set_title('trade-off, probability: fresh ICA on each output\n(component count fixed: brain can pass 1 as artifact slots are relabelled)', fontsize=9)
    a = ax[1]; y = np.arange(len(shown))[::-1]
    for q, m in enumerate(shown):
        mu, se = g('pleft', methods.index(m)); a.barh(y[q], mu, 0.6, xerr=se, color=COLORS.get(m, '#888888'))
    a.set_yticks(y); a.set_yticklabels(shown, fontsize=8); a.axvline(1, color='k', lw=.6, ls=':'); a.set_xlabel('artifact probability left (summed, share of before)')
    a.set_title('noise left, probability: fresh ICA on each output', fontsize=9)
    a = ax[2]
    if f'{ds}__{r}__pbins' in z.files:
        for m in shown:
            a.plot(np.arange(1, 6), z[f'{ds}__{r}__pbins'][methods.index(m)], 'o-', color=COLORS.get(m, '#888888'), lw=1.2, ms=4)
        a.axhline(0, color='k', lw=.6); a.set_xlabel('windows ranked by raw artifact share (1 = lowest, 5 = highest)'); a.set_ylabel("share of the bin's artifact share removed")
        a.set_title("targeting, probability: fresh ICA on each output\n(per window: artifact probability x the component's share of that window; each window counts once)", fontsize=9)
    else:
        a.axis('off')
    class_panel(ax[3], z, ds, r, 'prob_left')


def draw(ctx):
    z = np.load(ctx.numbers('denoise', 'denoiser_ica.npz')); methods = [str(m) for m in z['methods']]; am = [str(m) for m in z['after_methods']]; recs = [str(r) for r in z['recipes']]; col = color_of(recs)
    for ds in map(str, z['datasets']):
        rd = [r for r in recs if f'{ds}__{r}__removed' in z.files]
        if not rd:
            continue
        fig, axs = plt.subplots(2, 4, figsize=(22, 13)); ax = axs[0]; r = rd[0]; shown = [m for m in current(methods) if m != 'raw']
        a = ax[0]
        for m in current(methods):
            j = methods.index(m)
            a.errorbar(z[f'{ds}__{r}__removed'][j], z[f'{ds}__{r}__kept'][j], xerr=z[f'{ds}__{r}__removed_se'][j], yerr=z[f'{ds}__{r}__kept_se'][j], fmt='o', color=COLORS.get(m, '#888888'), ms=7, label=m)
        a.axvline(1, color='k', lw=.6, ls=':'); a.axhline(1, color='k', lw=.6, ls=':'); a.plot([0, 1], [1, 0], color='#bbbbbb', lw=1, ls='--', zorder=0); a.set_xlabel('noise removed (1 - noise power after / before)'); a.set_ylabel('non-noise power kept (everything outside the noise components, vs raw)'); a.set_title('trade-off: fresh ICA on each output\n(top right = noise out, non-noise in; grey = proportional removal)', fontsize=9)
        a = ax[1]
        y = np.arange(len(shown))[::-1]
        for q, m in enumerate(shown):
            jj = methods.index(m); c = COLORS.get(m, '#888888')
            a.barh(y[q], z[f'{ds}__{r}__left'][jj], 0.6, xerr=z[f'{ds}__{r}__left_se'][jj], color=c)
        a.set_yticks(y); a.set_yticklabels(shown, fontsize=8); a.axvline(1, color='k', lw=.6, ls=':'); a.set_xlabel('noise left (share of the before noise power)'); a.set_title('noise left: fresh ICA on each output', fontsize=9)
        a = ax[2]
        for m in shown:
            j = methods.index(m); c = COLORS.get(m, '#888888')
            a.plot(np.arange(1, 6), z[f'{ds}__{r}__bins'][j], 'o-', color=c, lw=1.2, ms=4, label=m)
        a.set_xlabel('windows ranked by raw artifact share (1 = lowest, 5 = highest)'); a.set_ylabel('share of the bin\'s artifact power removed'); a.set_title('targeting: fresh ICA on each output', fontsize=9); a.axhline(0, color='k', lw=.6)
        class_panel(ax[3], z, ds, r)
        prob_row(axs[1], z, ds, r, methods, shown)
        ax[0].legend(fontsize=6, ncol=2, loc='lower left')
        fig.suptitle(f'{ds}: noise = ICA components ICLabel calls artifact; every output gets its own ICA (fresh fit on that output), power scaled to the output\'s real power; mean over seeds. Grounding: raw = 0 removed, 1 kept; ICLabel = about 1 removed, 1 kept.', fontsize=9)
        fig.tight_layout(rect=describe(fig, current(methods), 0.18)); out = ctx.figure('denoise', 'ica', f'ica_denoise_{ds}.png'); fig.savefig(out, dpi=110); plt.close(fig); print(f'  -> {out}')
    draw_task(ctx, z, recs)
