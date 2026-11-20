"""denoiser_ica_events (group): where does each denoiser act, judged by the experts' annotation groups (TUAR types, TUEV events)? -> denoise/annotations/annotation_denoise_{<dataset>,score}.png and denoise/denoiser_ica_events.md, from the pretrain panel
denoiser_ica_events on each backbone. removed = the share of the raw power a method takes away per annotation group (total 1-45 Hz, and per band); score = the artifact probability of a detector fixed on the raw windows, read on each method's
output, as a change against raw. Mean over the recordings that have the group, SE over seeds."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.groups import describe, load_all, mean_se
from panels.shared.noise import COLORS

PRESETS = {'standard'}

SPARE = ('spsw', 'gped', 'pled')
NOSCORE = ()                                                             # datasets whose raw detector is too weak to score (none now: TUAR 0.79, TUEV eye movement 0.99)
LOW = 3                                                                          # fewer windows per recording than this: marked with * (read with care)


def compute(ctx):
    pass


def spare(a, groups):
    """Shade the clinical-event groups (TUEV spsw, gped, pled): brain activity a denoiser should leave alone."""
    for k, g in enumerate(groups):
        if g in SPARE:
            a.axvspan(k - .5, k + .5, color='#2e9e5b', alpha=.15, lw=0, zorder=0); a.get_xticklabels()[k].set_color('#1d7a42'); a.get_xticklabels()[k].set_fontweight('bold')


def per_seed(v, key, ds):
    """-> [seeds, methods, groups, ...] mean over each seed's recordings (nan where no recording has the group)."""
    out = []
    for s in v:
        a = s.get(f'{ds}__{key}')
        if a is not None and len(a):
            with np.errstate(all='ignore'):
                out.append(np.nanmean(a, 0))
    return np.array(out) if out else None


def draw(ctx):
    data = {r: v for r, v in load_all(ctx.groups, load_npz, 'denoiser_ica_events.npz').items() if v}
    if not data:
        print('  no denoiser_ica_events numbers: run the pretrain panel denoiser_ica_events on each backbone'); return
    v = next(iter(data.values())); methods = [str(m) for m in v[0]['methods']]; dsets = [str(d) for d in v[0]['datasets']]; bands = [str(b) for b in v[0]['bands']]
    shown = [m for m in methods if m != 'raw']; ix = [methods.index(m) for m in shown]; L = []
    figs1 = {}
    fig3, ax3 = plt.subplots(len(dsets), 3, figsize=(19, 4.6 * len(dsets) + 2), squeeze=False, gridspec_kw=dict(width_ratios=[4, 1, 1]))
    for r, ds in enumerate(dsets):
        fig1, ax1 = plt.subplots(1, 3, figsize=(21, 5.6), squeeze=False, gridspec_kw=dict(width_ratios=[1, 2.4, 1.2])); ax1 = np.vstack([ax1, ax1]); figs1[ds] = fig1
        groups = [str(g) for g in v[0][f'{ds}__groups']]; rem = per_seed(v, 'removed', ds); n = per_seed(v, 'n', ds)
        if n is not None:
            nm = n.mean(0); tick = [f'{g}\n{c:.0f} win/rec' + ('*' if c < LOW else '') for g, c in zip(groups, nm)]
        if rem is None:
            ax1[0, 1].set_title(f'{ds}: no numbers')
            continue
        nrec = len(v[0][f'{ds}__removed']); L += [f'#### {ds} ({len(rem)} seeds, {nrec} recordings; windows per recording and group: ' + ', '.join(f'{g} {c:.0f}' for g, c in zip(groups, n.mean(0))) + ')', '']
        L += ['Share of raw power removed, 1-45 Hz (mean over recordings; SE over seeds):', '', '| method | ' + ' | '.join(groups) + ' | artifact groups / background |', '|---|' + '---|' * (len(groups) + 1)]
        w = 0.8 / len(shown); art = [k for k, g in enumerate(groups) if g not in ('bckg', 'spsw', 'gped', 'pled')]
        for j, m in zip(range(len(shown)), shown):
            i = methods.index(m); cells = []
            for k in range(len(groups)):
                b = mean_se(list(rem[:, i, k, 5])); cells.append(f'{b[0]:.3f} ({b[1]:.3f})')
            ratio = mean_se([np.nanmean(x[i, art, 5]) / x[i, 0, 5] if x[i, 0, 5] > 0.005 else np.nan for x in rem])
            L.append(f'| {m} | ' + ' | '.join(cells) + f' | {ratio[0]:.2f} |')
            ax1[0, 1].bar(np.arange(len(groups)) + (j - len(shown) / 2 + .5) * w, [np.nanmean(rem[:, i, k, 5]) for k in range(len(groups))], w, color=COLORS.get(m, '#888888'), label=m,
                          yerr=[np.nanstd(rem[:, i, k, 5]) / np.sqrt(len(rem)) for k in range(len(groups))], error_kw=dict(lw=.7))
        ax1[0, 1].set_xticks(range(len(groups))); ax1[0, 1].set_xticklabels(tick); ax1[0, 1].set_ylabel('share of raw power removed (1-45 Hz)'); ax1[0, 1].set_title(f'{ds}: power removed per annotation group', fontsize=9)
        ax1[0, 1].axhline(0, color='k', lw=.5); spare(ax1[0, 1], groups)
        a = ax1[0, 0]; sp = [k for k, g in enumerate(groups) if g == 'bckg' or g in SPARE]; ex = np.nanmean(rem[:, :, art, 5], 2); ey = 1 - np.nanmean(rem[:, :, sp, 5], 2)      # same axes as the ICA figures: noise removed against non-noise kept
        for m in shown:
            i = methods.index(m); a.errorbar(np.nanmean(ex[:, i]), np.nanmean(ey[:, i]), xerr=np.nanstd(ex[:, i]) / np.sqrt(len(ex)), yerr=np.nanstd(ey[:, i]) / np.sqrt(len(ex)), fmt='o', color=COLORS.get(m, '#888888'), ms=7, label=m)
        a.plot(0, 1, 's', color='k', ms=6, label='raw'); a.axvline(1, color='k', lw=.6, ls=':'); a.axhline(1, color='k', lw=.6, ls=':'); a.plot([0, 1], [1, 0], color='#bbbbbb', lw=1, ls='--', zorder=0)
        a.set_xlabel('noise removed (power removed in the artifact groups)'); a.set_ylabel('non-noise kept (1 - removed in ' + ('background' if len(sp) == 1 else 'bckg + clinical events') + ')', fontsize=8); a.set_title(f'{ds}: trade-off (top right = best; dashed = removing at random)', fontsize=9)
        tb, ta = per_seed(v, 'bin_removed', ds), per_seed(v, 'bin_art', ds)
        if tb is not None:
            a = ax1[0, 2]; x = np.arange(1, 6)
            for m in shown:
                i = methods.index(m); a.errorbar(x, np.nanmean(tb[:, i], 0), yerr=np.nanstd(tb[:, i], 0) / np.sqrt(len(tb)), marker='o', ms=5, lw=1.4, color=COLORS.get(m, '#888888'), label=m)
            a.axhline(0, color='k', lw=.5); a.set_xticks(x); a.set_xticklabels([f'{k}\n{f:.0%} art' for k, f in zip(x, np.nanmean(ta, 0))], fontsize=8)
            a.set_xlabel('windows ranked by raw 1-45 Hz power within the recording (1 = lowest, 5 = highest)\n% art = share of the bin annotated artifact', fontsize=8); a.set_ylabel('share of the bin\'s power removed (1-45 Hz)'); a.set_title(f'{ds}: targeting', fontsize=9)
            L += ['', f'Targeting, {ds}: share of power removed (1-45 Hz) per fifth of the windows ranked by raw power (annotated-artifact share per fifth: ' + ', '.join(f'{f:.2f}' for f in np.nanmean(ta, 0)) + '):', '', '| method | 1 | 2 | 3 | 4 | 5 |', '|---|---|---|---|---|---|']
            L += [f'| {m} | ' + ' | '.join(f'{b:.3f}' for b in np.nanmean(tb[:, methods.index(m)], 0)) + ' |' for m in shown]
        for row, (key, what) in enumerate((('score_loro', 'one shared detector (leave-one-recording-out)'),)):
            sco = per_seed(v, key, ds); a3 = ax3[r, 0]; au = per_seed(v, 'auc_loro', ds)
            if sco is None:
                a3.set_title(f'{ds}, {what}: no numbers'); continue
            L += ['', f'Change of the raw-trained artifact detector\'s mean probability on the method\'s output against raw, {what} (raw probability: ' + ', '.join(f'{g} {np.nanmean(sco[:, 0, k]):.2f}' for k, g in enumerate(groups)) + '):', '',
                  '| method | ' + ' | '.join(groups) + ' |', '|---|' + '---|' * len(groups)]
            for j, m in enumerate(shown):
                i = methods.index(m); d = sco[:, i, :] - sco[:, 0, :]
                L.append(f'| {m} | ' + ' | '.join(f'{mean_se(list(d[:, k]))[0]:+.3f} ({mean_se(list(d[:, k]))[1]:.3f})' for k in range(len(groups))) + ' |')
                a3.bar(np.arange(len(groups)) + (j - len(shown) / 2 + .5) * w, [np.nanmean(d[:, k]) for k in range(len(groups))], w, color=COLORS.get(m, '#888888'), label=m,
                       yerr=[np.nanstd(d[:, k]) / np.sqrt(len(d)) for k in range(len(groups))], error_kw=dict(lw=.7))
            ref = np.nanmean(sco[:, methods.index('backbone64'), :] - sco[:, 0, :], 0) if 'backbone64' in methods else None                  # reference of the qlet methods only: what the reconstruction alone does (ICLabel and ASR run on the raw windows: their reference is raw = 0 and random-removed)
            for j, m in enumerate(shown):
                if m.startswith('atoms') and ref is not None:
                    for k in range(len(groups)):
                        x = k + (j - len(shown) / 2 + .5) * w; a3.hlines(ref[k], x - w / 2, x + w / 2, color='k', lw=1.6, ls='--', label='backbone64 level (the reference of the qlet bars)' if (row, k, m) == (0, 0, 'atoms -artifacts') else None, zorder=5)
            a3.set_xticks(range(len(groups))); a3.set_xticklabels(tick); a3.axhline(0, color='k', lw=.5); spare(a3, groups)
            a3.set_ylabel('change of the artifact probability\n(output minus raw)'); a3.set_title(f'{ds}, {what}', fontsize=9)
            if au is not None:
                b3 = ax3[r, 1]; b3.bar(range(len(shown)), [np.nanmean(au[:, methods.index(m)]) for m in shown], color=[COLORS.get(m, '#888888') for m in shown], yerr=[np.nanstd(au[:, methods.index(m)]) / np.sqrt(len(au)) for m in shown], error_kw=dict(lw=.7))
                b3.axhline(np.nanmean(au[:, 0]), color='k', lw=1.2, ls='--'); b3.axhline(.5, color='#a61c1c', lw=.8, ls=':'); b3.set_ylim(.3, 1); b3.set_xticks([]); b3.set_title(f'AUC on the labelled windows\n(dashed: raw {np.nanmean(au[:, 0]):.2f}; dotted: chance)', fontsize=7); b3.set_ylabel('AUC, artifact vs background')
                L += ['', f'AUC of the detector, {ds}, {what} (artifact groups against background; raw = the detector\'s own quality, a method below raw = it took out what told artifact from background): ' + ', '.join(f'{m} {np.nanmean(au[:, methods.index(m)]):.3f}' for m in methods)]
        sh = per_seed(v, 'shift', ds)
        if sh is not None:
            c3 = ax3[r, 2]; c3.bar(range(len(shown)), [np.nanmean(sh[:, methods.index(m)]) for m in shown], color=[COLORS.get(m, '#888888') for m in shown], yerr=[np.nanstd(sh[:, methods.index(m)]) / np.sqrt(len(sh)) for m in shown], error_kw=dict(lw=.7))
            c3.axhline(np.nanmean(sh[:, 0]), color='k', lw=1.2, ls='--'); c3.set_xticks([]); c3.set_ylabel('distance to the raw windows'); c3.set_title(f'shift of the output from the raw windows\n(dashed: raw {np.nanmean(sh[:, 0]):.2f}; above = windows\nthe detector never trained on)', fontsize=7)
            L += ['', f'Shift of the output from the raw windows in the detector feature space, {ds} (squared Mahalanobis distance / dimension, median over windows; raw on held-out folds = baseline): ' + ', '.join(f'{m} {np.nanmean(sh[:, methods.index(m)]):.2f}' for m in methods)]
        L.append('')
        L += ['']
    for ds, fig in figs1.items():
        fig.suptitle(f'{ds}: noise removed against non-noise kept (left), power removed per annotation group (middle; green = clinical events, to be spared), targeting (right); random-removed = the control\n* fewer than %d windows per recording in that group: read with care' % LOW, fontsize=9)
        fig.axes[0].legend(fontsize=7, loc='lower left'); fig.tight_layout(rect=describe(fig, shown, top=0.2)); out = ctx.figure('denoise', 'annotations', f'annotation_denoise_{ds}.png'); fig.savefig(out, dpi=110); plt.close(fig); print(f'  -> {out}')
    for r, ds in enumerate(dsets):
        if ds in NOSCORE:
            for row in (0,):
                a = ax3[r, 0]; a.set_title(a.get_title() + ' (WEAK DETECTOR: see its AUC on the right)', fontsize=9, color='#a61c1c')
    fig3.suptitle('A detector trained on the raw windows (artifact vs background), read on each method\'s output.\nGood = unchanged on background, lower on the artifact groups. ICLabel and ASR: read against 0 and random-removed; the qlet bars: against the dashed backbone64 level\n'
                  '* fewer than %d windows per recording in that group: read with care. The detector is trained on every other recording of the dataset (TUAR: all artifact types; TUEV: eye movement only). Every output lies far from the raw windows it was trained on (right panel), so a change of its score is partly a spectrum shift' % LOW, fontsize=8)
    h, l = ax3[0, 0].get_legend_handles_labels(); fig3.legend(h, l, fontsize=8, loc='center right'); fig3.tight_layout(rect=describe(fig3, shown, top=0.12)[:2] + (0.8, 0.97)); out = ctx.figure('denoise', 'annotations', 'annotation_denoise_score.png'); fig3.savefig(out, dpi=110); plt.close(fig3); print(f'  -> {out}')
    open(ctx.numbers('denoise', 'denoiser_ica_events.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
