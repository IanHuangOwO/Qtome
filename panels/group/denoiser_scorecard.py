"""denoiser_scorecard (group): one table of every method against the criteria of the denoising evaluation -> denoise/scorecard.png and denoise/denoiser_scorecard.md. Each cell is a mean over datasets (and, where there are several,
noise kinds and strengths) of the number the criterion's own figure draws; the value in brackets is the SE over seeds (nothing with one seed). Every column reads "higher is better"; a cell is coloured by its rank among the methods of that
column (raw = the input, white). A method that is missing from a source (a new method before its panels ran, random-removed where it is not a method) shows '-'.

  ICA + ICLabel: noise removed and non-noise kept (fresh ICA read; the numbers of denoise/denoiser_ica.md), mean over its datasets; task information (change of the balanced accuracy against raw, cross-validated and leave-one-subject-out).
  Annotations (TUAR, TUEV): noise removed = the share of power taken out of the artifact groups, non-noise kept = 1 - the share taken out of background and clinical events (the trade-off plot of annotation_denoise_<dataset>).
  Injected noise (PhysionetMI, CHB_MIT): noise removed = 1 - noise left, signal kept, SNR change in dB, mean over the four noises and the strengths; task recovery = balanced accuracy of the method's output on the noisy trials minus that of the noisy trials.
Needs the group panel denoiser_ica run first (it writes the ICA numbers) and the pretrain panels of the other criteria; a criterion without numbers is left out of the table."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.groups import load_all
from panels.shared.methods import names

PRESETS = {'standard'}
SPARE = ('bckg', 'spsw', 'gped', 'pled')
INJ = ('PhysionetMI', 'CHB_MIT')
NOISES = ('eye', 'muscle', 'electrode', 'line')


def compute(ctx):
    pass


def seeds_of(groups, name):
    return [s for v in load_all(groups, load_npz, name).values() for s in v]


def per_method(z_methods, vals):
    return {str(m): float(v) for m, v in zip(z_methods, vals)}


def events(v):
    """-> per seed {'removed': {method: x}, 'kept': {method: y}} (mean over the datasets)."""
    out = []
    for s in v:
        ms = [str(m) for m in s['methods']]; xs, ys = [], []
        for ds in map(str, s['datasets']):
            g = [str(x) for x in s[f'{ds}__groups']]; r = np.nanmean(s[f'{ds}__removed'], 0)[:, :, 5]                      # [methods, groups]
            art = [k for k, n in enumerate(g) if n not in SPARE]; sp = [k for k, n in enumerate(g) if n in SPARE]
            xs.append(np.nanmean(r[:, art], 1)); ys.append(1 - np.nanmean(r[:, sp], 1))
        out.append({'removed': per_method(ms, np.mean(xs, 0)), 'kept': per_method(ms, np.mean(ys, 0))})
    return out


def inject(groups):
    per = {d: seeds_of(groups, f'denoiser_ica_inject_{d}.npz') for d in INJ}; per = {d: v for d, v in per.items() if v}
    if not per:
        return []
    n = min(len(v) for v in per.values()); out = []
    for i in range(n):
        acc = {'removed': [], 'kept': [], 'snr': []}
        for d, v in per.items():
            s = v[i]; ms = [str(m) for m in s['methods']]; lv = [float(x) for x in s['levels']]
            sig = np.mean([np.nanmean(s[f'{k}__{db:g}__signal'], 0) for k in NOISES for db in lv], 0); left = np.mean([np.nanmean(s[f'{k}__{db:g}__left'], 0) for k in NOISES for db in lv], 0)
            snr = np.mean([20 * np.log10(np.maximum(np.nanmean(s[f'{k}__{db:g}__signal'], 0), 1e-2) / np.maximum(np.nanmean(s[f'{k}__{db:g}__left'], 0), 1e-2)) for k in NOISES for db in lv], 0)
            acc['removed'].append(1 - left); acc['kept'].append(sig); acc['snr'].append(snr)
        out.append({k: per_method(ms, np.mean(v, 0)) for k, v in acc.items()})
    return out


def inject_task(groups):
    out = []
    for s in seeds_of(groups, 'denoiser_ica_inject_task.npz'):
        rows = [str(r) for r in s['rows']]; vals = []
        for ds in map(str, s['datasets']):
            ks = [k for k in s if k.startswith(f'{ds}__')]
            vals.append(np.mean([np.nanmean(s[k], 0) - np.nanmean(s[k][:, rows.index('raw')]) for k in ks], 0))
        out.append({'taskinj': per_method(rows, np.mean(vals, 0))})
    return out


def ica_numbers(ctx):
    """The ICA columns from denoise/denoiser_ica.npz (written by the group panel denoiser_ica): removed, kept (fresh read), task change vs raw. One 'seed' entry with the SE over seeds it already holds."""
    path = ctx.numbers('denoise', 'denoiser_ica.npz')
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True); r = str(z['recipes'][0]); ms = [str(m) for m in z['methods']]; dsets = [str(d) for d in z['datasets']]
    val = {'removed': per_method(ms, np.mean([z[f'{d}__{r}__removed'] for d in dsets], 0)), 'kept': per_method(ms, np.mean([z[f'{d}__{r}__kept'] for d in dsets], 0))}
    se = {'removed': per_method(ms, np.mean([z[f'{d}__{r}__removed_se'] for d in dsets], 0)), 'kept': per_method(ms, np.mean([z[f'{d}__{r}__kept_se'] for d in dsets], 0))}
    if 'task_datasets' in z.files:
        tm = [str(m) for m in z['task_methods']]; v, e = {}, {}
        for m in tm:
            xs = [z[f'{t}__{d}__{r}__draw_{m}'] for t in ('task', 'tasklo') for d in map(str, z['task_datasets']) if f'{t}__{d}__{r}__draw_{m}' in z.files]
            es = [z[f'{t}__{d}__{r}__draw_{m}_se'] for t in ('task', 'tasklo') for d in map(str, z['task_datasets']) if f'{t}__{d}__{r}__draw_{m}_se' in z.files]
            if xs:
                v[m], e[m] = float(np.mean(xs)), float(np.mean(es))
        val['task'], se['task'] = v, e
    return val, se


COLUMNS = (('ICA + ICLabel', (('removed', 'noise\nremoved', 3), ('kept', 'non-noise\nkept', 3), ('task', 'task\nchange', 3))),
           ('Annotations', (('a_removed', 'noise\nremoved', 3), ('a_kept', 'non-noise\nkept', 3))),
           ('Injected noise', (('i_removed', 'noise\nremoved', 3), ('i_kept', 'signal\nkept', 3), ('i_snr', 'SNR change\n(dB)', 1), ('taskinj', 'task\nrecovery', 3))))


def collect(ctx):
    """-> {column key: ({method: mean}, {method: SE over seeds})}."""
    seeds = {}; se_fixed = {}
    ica = ica_numbers(ctx)
    if ica:
        for k, v in ica[0].items():
            seeds[k] = [v]; se_fixed[k] = ica[1][k]
    ev = events(seeds_of(ctx.groups, 'denoiser_ica_events.npz'))
    for k, key in (('removed', 'a_removed'), ('kept', 'a_kept')):
        if ev:
            seeds[key] = [s[k] for s in ev]
    inj = inject(ctx.groups)
    for k, key in (('removed', 'i_removed'), ('kept', 'i_kept'), ('snr', 'i_snr')):
        if inj:
            seeds[key] = [s[k] for s in inj]
    it = inject_task(ctx.groups)
    if it:
        seeds['taskinj'] = [s['taskinj'] for s in it]
    out = {}
    for k, lst in seeds.items():
        ms = sorted({m for d in lst for m in d}); mean = {m: float(np.mean([d[m] for d in lst if m in d])) for m in ms}
        se = {m: (float(np.std([d[m] for d in lst if m in d], ddof=1) / np.sqrt(len(lst))) if len(lst) > 1 else 0.0) for m in ms} if k not in se_fixed else se_fixed[k]
        out[k] = (mean, se)
    return out


def draw(ctx):
    data = collect(ctx); rows = names(without=('random-removed',)); cols = [(g, c) for g, cs in COLUMNS for c in cs if c[0] in data]
    if not cols:
        print('  no numbers for the scorecard'); return
    fig, ax = plt.subplots(figsize=(1.45 * len(cols) + 3.2, 0.62 * len(rows) + 2.6)); L = ['| method | ' + ' | '.join(f'{g}: {c[1].replace(chr(10), " ")}' for g, c in cols) + ' |', '|---|' + '---|' * len(cols)]
    for j, (g, (key, lab, dec)) in enumerate(cols):
        mean, se = data[key]; shown = [m for m in rows if m != 'raw' and m in mean]; lo, hi = (min(mean[m] for m in shown), max(mean[m] for m in shown)) if shown else (0, 1)
        for i, m in enumerate(rows):
            if m not in mean:
                ax.text(j, i, '-', ha='center', va='center', fontsize=8, color='#999999'); continue
            t = 0.5 if hi == lo else (mean[m] - lo) / (hi - lo)
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color='white' if m == 'raw' else plt.cm.RdYlGn(0.15 + 0.7 * t), ec='white', lw=1.5))
            ax.text(j, i, f'{mean[m]:.{dec}f}' + (f'\n({se[m]:.{dec}f})' if se[m] else ''), ha='center', va='center', fontsize=8)
    for i, m in enumerate(rows):
        L.append(f'| {m} | ' + ' | '.join((f'{data[k][0][m]:.{d}f}' + (f' ({data[k][1][m]:.{d}f})' if data[k][1][m] else '') if m in data[k][0] else '-') for _, (k, _, d) in cols) + ' |')
    ax.set_xlim(-.5, len(cols) - .5); ax.set_ylim(len(rows) - .5, -.5); ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[1] for _, c in cols], fontsize=8); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=9)
    ax.xaxis.tick_top(); [s.set_visible(False) for s in ax.spines.values()]; ax.tick_params(length=0)
    start = 0
    for g, cs in COLUMNS:
        n = sum(1 for c in cs if c[0] in data)
        if n:
            ax.text(start + (n - 1) / 2, -1.25, g, ha='center', va='bottom', fontsize=10, fontweight='bold'); ax.plot([start - .45, start + n - .55], [-1.15, -1.15], color='k', lw=1, clip_on=False); start += n
    fig.suptitle('Scorecard: every method against every criterion (higher is better in every column; colour = rank within the column, raw white; in brackets the SE over seeds)', fontsize=9, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); out = ctx.figure('denoise', 'scorecard.png'); fig.savefig(out, dpi=120); plt.close(fig); print(f'  -> {out}')
    open(ctx.numbers('denoise', 'denoiser_scorecard.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
