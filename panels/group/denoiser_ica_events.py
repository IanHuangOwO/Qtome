"""denoiser_ica_events (group): where does each denoiser act, judged by the experts' annotation groups (TUAR types, TUEV events)?
-> denoise/annotations/annotation_denoise_<dataset>.png and denoise/denoiser_ica_events.md, from the pretrain panel denoiser_ica_events on
each backbone (clean 1 s segments of the denoised windows). Per dataset one figure: top, the share of raw power a method removes per
annotation group (1-45 Hz; per band in the table); bottom, the mean artifact probability of a detector trained on raw segments of the other
recordings, read on each output (dashed: raw), with the detector's AUC on each output beside it. Trade-off, targeting, the share
of segments called artifact and the output shift are in the table. Mean over the recordings that have the group, SE over seeds."""
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.methods import current
from panels.shared.groups import align_methods, describe, load_all, mean_se
from panels.shared.noise import COLORS, REPORT_HIDE, REPORT_NAMES, recolor

PRESETS = {'standard'}

SPARE = ('spsw', 'gped', 'pled')
LOW = 3                                                                  # fewer segments per recording than this: marked with * (read with care)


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


def _draw(ctx, report=False):
    """report=False: the panel figures and the table; report=True: the report versions only (annotation_denoise_<ds>_report.png)."""
    data = {r: align_methods(v, ('auc_loro', 'bin_removed', 'removed', 'score_loro', 'shift', 'det_loro')) for r, v in load_all(ctx.groups, load_npz, 'denoiser_ica_events.npz').items() if v}
    if not data:
        print('  no denoiser_ica_events numbers: run the pretrain panel denoiser_ica_events on each backbone'); return
    v = next(iter(data.values())); methods = [str(m) for m in v[0]['methods']]; dsets = [str(d) for d in v[0]['datasets']]
    shown = [m for m in current(methods) if m != 'raw']; L = []
    A = np.empty((2, len(dsets)), object); AU = []; FIGS = {}            # per dataset one figure: A[0, r] power removed, A[1, r] detector, AU[r] its AUC
    for r, ds_ in enumerate(dsets):
        fig = plt.figure(figsize=(14, 11)); gs = fig.add_gridspec(2, 2, width_ratios=[4, 1]); FIGS[ds_] = fig
        A[0, r] = fig.add_subplot(gs[0, :]); A[1, r] = fig.add_subplot(gs[1, 0]); AU.append(fig.add_subplot(gs[1, 1]))
    for r, ds in enumerate(dsets):
        groups = [str(g) for g in v[0][f'{ds}__groups']]; rem = per_seed(v, 'removed', ds); n = per_seed(v, 'n', ds)
        if n is not None:
            nm = n.mean(0); tick = [f'{g}\n{c:.0f} seg/rec' + ('*' if c < LOW else '') for g, c in zip(groups, nm)]
        if rem is None:
            A[0, r].set_title(f'{ds}: no numbers')
            continue
        nrec = len(v[0][f'{ds}__removed']); L += [f'#### {ds} ({len(rem)} seeds, {nrec} recordings; segments per recording and group: ' + ', '.join(f'{g} {c:.0f}' for g, c in zip(groups, n.mean(0))) + ')', '']
        L += ['Share of raw power removed, 1-45 Hz (mean over recordings; SE over seeds):', '', '| method | ' + ' | '.join(groups) + ' | artifact groups / background |', '|---|' + '---|' * (len(groups) + 1)]
        w = 0.8 / len(shown); art = [k for k, g in enumerate(groups) if g not in ('bckg', 'spsw', 'gped', 'pled')]
        for j, m in zip(range(len(shown)), shown):
            i = methods.index(m); cells = []
            for k in range(len(groups)):
                b = mean_se(list(rem[:, i, k, 5])); cells.append(f'{b[0]:.3f} ({b[1]:.3f})')
            ratio = mean_se([np.nanmean(x[i, art, 5]) / x[i, 0, 5] if x[i, 0, 5] > 0.005 else np.nan for x in rem])
            L.append(f'| {m} | ' + ' | '.join(cells) + f' | {ratio[0]:.2f} |')
            A[0, r].bar(np.arange(len(groups)) + (j - len(shown) / 2 + .5) * w, [np.nanmean(rem[:, i, k, 5]) for k in range(len(groups))], w, color=COLORS.get(m, '#888888'), label=m,
                          yerr=[np.nanstd(rem[:, i, k, 5]) / np.sqrt(len(rem)) for k in range(len(groups))], error_kw=dict(lw=.7))
        A[0, r].set_xticks(range(len(groups))); A[0, r].set_xticklabels(tick); A[0, r].set_ylabel('share of raw power removed (1-45 Hz)'); A[0, r].set_title(f'{ds}: power removed per annotation group', fontsize=9)
        A[0, r].axhline(0, color='k', lw=.5); spare(A[0, r], groups)
        tb, ta = per_seed(v, 'bin_removed', ds), per_seed(v, 'bin_art', ds)
        if tb is not None:
            L += ['', f'Targeting, {ds}: share of power removed (1-45 Hz) per fifth of the windows ranked by raw power (annotated-artifact share per fifth: ' + ', '.join(f'{f:.2f}' for f in np.nanmean(ta, 0)) + '):', '', '| method | 1 | 2 | 3 | 4 | 5 |', '|---|---|---|---|---|---|']
            L += [f'| {m} | ' + ' | '.join(f'{b:.3f}' for b in np.nanmean(tb[:, methods.index(m)], 0)) + ' |' for m in shown]
        what = 'one shared detector (leave-one-recording-out)'
        sco = per_seed(v, 'score_loro', ds); a3 = A[1, r]; au = per_seed(v, 'auc_loro', ds)
        if sco is not None:
            L += ['', f'Change of the raw-trained artifact detector\'s mean probability on the method\'s output against raw, {what} (raw probability: ' + ', '.join(f'{g} {np.nanmean(sco[:, 0, k]):.2f}' for k, g in enumerate(groups)) + '):', '',
                  '| method | ' + ' | '.join(groups) + ' |', '|---|' + '---|' * len(groups)]
            for j, m in enumerate(shown):
                i = methods.index(m); d = sco[:, i, :] - sco[:, 0, :]
                L.append(f'| {m} | ' + ' | '.join(f'{mean_se(list(d[:, k]))[0]:+.3f} ({mean_se(list(d[:, k]))[1]:.3f})' for k in range(len(groups))) + ' |')
            a3.set_xticks(range(len(groups))); a3.set_xticklabels(tick); a3.axhline(0, color='k', lw=.5); spare(a3, groups)
            dt = per_seed(v, 'det_loro', ds)                                  # share of the group's windows called artifact (probability > 0.5), since 2026-11-22
            if dt is not None:
                L += ['', f'Share of windows the detector calls artifact (probability > 0.5), {what}:', '', '| method | ' + ' | '.join(groups) + ' |', '|---|' + '---|' * len(groups)]
                L += [f'| {m} | ' + ' | '.join(f'{np.nanmean(dt[:, methods.index(m), k]):.2f}' for k in range(len(groups))) + ' |' for m in ['raw'] + shown]
            for j, m in enumerate(shown):                                     # the plot: mean artifact probability per group (smoother than the share above 0.5 for small groups; user 2026-11-22)
                i = methods.index(m); a3.bar(np.arange(len(groups)) + (j - len(shown) / 2 + .5) * w, [np.nanmean(sco[:, i, k]) for k in range(len(groups))], w, color=COLORS.get(m, '#888888'), label=m,
                                             yerr=[np.nanstd(sco[:, i, k]) / np.sqrt(len(sco)) for k in range(len(groups))], error_kw=dict(lw=.7))
            a3.hlines([np.nanmean(sco[:, 0, k]) for k in range(len(groups))], np.arange(len(groups)) - 0.42, np.arange(len(groups)) + 0.42, color='k', lw=1.6, ls='--', label='raw')
            a3.set_ylim(0, 1.02)                                  # no 0.5 line (2026-11-24, user): read against raw's dashed line
            a3.set_ylabel('mean artifact probability'); a3.set_title(f'{ds}, {what}', fontsize=9)
            if au is not None:
                b3 = AU[r]; b3.bar(range(len(shown)), [np.nanmean(au[:, methods.index(m)]) for m in shown], color=[COLORS.get(m, '#888888') for m in shown], yerr=[np.nanstd(au[:, methods.index(m)]) / np.sqrt(len(au)) for m in shown], error_kw=dict(lw=.7))
                b3.axhline(np.nanmean(au[:, 0]), color='k', lw=1.2, ls='--'); b3.axhline(.5, color='#a61c1c', lw=.8, ls=':'); b3.set_ylim(0, 1); b3.set_xticks([]); b3.set_title(f'detector AUC on each output\n(dashed: raw {np.nanmean(au[:, 0]):.2f}; dotted: chance)', fontsize=8); b3.set_ylabel('AUC, artifact vs background')
                L += ['', f'AUC of the detector, {ds}, {what} (artifact groups against background; raw = the detector\'s own quality, a method below raw = it took out what told artifact from background): ' + ', '.join(f'{m} {np.nanmean(au[:, methods.index(m)]):.3f}' for m in methods)]
        sh = per_seed(v, 'shift', ds)
        if sh is not None:
            L += ['', f'Shift of the output from the raw windows in the detector feature space, {ds} (squared Mahalanobis distance / dimension, median over windows; raw on held-out folds = baseline): ' + ', '.join(f'{m} {np.nanmean(sh[:, methods.index(m)]):.2f}' for m in methods)]
        L += ['', '']
    for r, ds in enumerate(dsets):
        au = per_seed(v, 'auc_loro', ds)
        if au is not None:                                                # the detector's own quality, on raw
            A[1, r].set_title(f'{ds}: mean artifact probability of the raw-trained detector (dashed: raw; detector AUC on raw {np.nanmean(au[:, 0]):.2f})', fontsize=9)
    for r, ds in enumerate(dsets):                                        # one figure per dataset: annotation_denoise_<ds>.png
        cap = f'{ds}: ' + ('Expert annotations (TUAR artifacts, TUEV artifacts and clinical events). Top: share of raw power removed per annotation group (green = clinical events, '
                 'to be kept).\nBottom: a detector trained on the raw segments (artifact vs background, other recordings), read on each output: the mean artifact probability of each group\'s '
                 'segments (dashed: raw). Good = lower than raw on the artifact groups, unchanged on background and clinical events.\n* fewer than %d segments per recording in that group. Right of each detector panel: the detector\'s AUC on '
                 'each output (its reliability; raw dashed). Trade-off, targeting and output shift: in the table (denoiser_ica_events.md).' % LOW)
        fig = FIGS[ds]; h, l = A[0, r].get_legend_handles_labels()
        if report:                                                        # report version (user 2026-12-01): short titles, one legend below, no caption or method notes
          L = 'abcdefghi'[3 * r:3 * r + 3]                                # one letter run across the datasets' figures (user 2026-12-02: TUAR a-c, TUEV d-f)
          A[0, r].set_title(f'{L[0]}  {ds}: power removed per annotation group (1-45 Hz)', loc='center', fontsize=11)
          A[1, r].set_title(f'{L[1]}  Artifact probability from a detector trained on raw segments (dashed: raw)', fontsize=10)
          AU[r].set_title(f'{L[2]}  Detector AUC per output\n(dashed: raw; dotted: chance)', fontsize=10)
          recolor(fig, order=shown)                                       # the report's palette (Figure 4's colours); the AUC bars follow `shown`
          fig.legend(h, [REPORT_NAMES.get(x, x) for x in l], fontsize=9, loc='lower center', ncol=len(l), frameon=False)
          fig.tight_layout(rect=(0, 0.05, 1, 1)); out = ctx.figure('denoise', 'annotations', f'annotation_denoise_{ds}_report.png'); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')
          continue
        fig.suptitle('\n'.join(textwrap.fill(t, 175) for t in cap.split('\n')), fontsize=9)
        fig.legend(h, l, fontsize=8, loc='center right')
        fig.tight_layout(rect=describe(fig, shown, top=0.14)[:2] + (0.82, 0.93)); out = ctx.figure('denoise', 'annotations', f'annotation_denoise_{ds}.png'); fig.savefig(out, dpi=110); plt.close(fig); print(f'  -> {out}')
    if not report:
        open(ctx.numbers('denoise', 'denoiser_ica_events.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


def draw(ctx):
    from panels.shared import methods as M
    _draw(ctx)
    hid = set(REPORT_HIDE) - M.HIDDEN; M.HIDDEN |= hid                  # the report versions leave out REPORT_HIDE (user 2026-12-02: Choir recon)
    try:
        _draw(ctx, report=True)
    finally:
        M.HIDDEN -= hid
