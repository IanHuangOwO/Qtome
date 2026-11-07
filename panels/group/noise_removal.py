"""noise_removal: what each removal method does to the noise, defined as the ICA components ICLabel calls eye, muscle, heart, line noise or channel noise, per recipe (mean over its seeds, SE over
the seeds; with one seed, over the recordings) -> noise_removal_<dataset>.png and noise_removal.md. Needs the pretrain panel noise_removal on each backbone (its docstring has the definition).
Panels: power per ICLabel class as a share of the raw windows' power (raw adds to 1); noise left (1 = untouched) and brain kept (1 = all); temporal / spectral RRMSE and correlation with the
brain-only signal (raw minus the artifact components, what ICLabel returns). Raw and ICLabel are the grounding rows: raw 1 | 1, ICLabel 0 | 1."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.groups import color_of, describe, load_all, mean_se
from panels.shared.noise import ARTIFACT, CLASSES, CLASS_COLORS, COLORS

PRESETS = {'standard'}
HATCH = ('', '//', '..', 'xx')
ART = [CLASSES.index(k) for k in ARTIFACT]


def seed_stats(z, ds):
    """One seed's numbers on a dataset -> {score: [methods]} (mean over recordings) and {score: [methods]} (SE over recordings). noise left is read from recordings that have an artifact component."""
    sh = z[f'{ds}__share']
    left = sh[:, :, ART].sum(-1) / np.where(sh[:, :1, ART].sum(-1) > 0, sh[:, :1, ART].sum(-1), np.nan); kept = sh[:, :, 0] / sh[:, :1, 0]
    per = {'left': left, 'kept': kept, **{k: z[f'{ds}__{k}'] for k in ('rrmse_t', 'rrmse_f', 'cc')}}
    se = lambda a: np.nanstd(a, 0, ddof=1) / np.sqrt(np.sum(~np.isnan(a), 0)) if len(a) > 1 else np.zeros(a.shape[1:])
    return {k: np.nanmean(v, 0) for k, v in per.items()}, {k: se(v) for k, v in per.items()}, np.nanmean(sh, 0)


def compute(ctx):
    data = load_all(ctx.groups, load_npz, 'noise_removal.npz')
    if not data:
        print('  no noise_removal numbers: run the pretrain panel noise_removal on each backbone'); return
    first = next(iter(data.values()))[0]; methods = [str(m) for m in first['methods']]; datasets = [str(d) for d in first['datasets']]
    out, lines = {'methods': np.array(methods), 'datasets': np.array(datasets)}, []
    for ds in datasets:
        lines.append(f'{ds}: noise left | brain kept | RRMSE_t | RRMSE_f | CC against the brain-only signal (raw = 1 | 1 grounding, ICLabel = 0 | 1 | 0 | 0 | 1)')
        for r, v in data.items():
            st = [seed_stats(s, ds) for s in v if len(s[f'{ds}__share'])]
            if not st:
                continue
            for k in ('left', 'kept', 'rrmse_t', 'rrmse_f', 'cc'):
                mu, se = mean_se([s[0][k] for s in st])
                out[f'{ds}__{r}__{k}'] = mu; out[f'{ds}__{r}__{k}_se'] = se if len(st) > 1 else st[0][1][k]
            out[f'{ds}__{r}__share'] = np.mean([s[2] for s in st], 0)
            if all(f'{ds}__ctl_share' in z for z in v):                                  # control: the methods run on the ICA-cleaned windows (damage; raw = the cleaned windows, 1 | 0 | 1)
                ctl = {k: np.mean([np.nanmean(z[f'{ds}__ctl_{k}'], 0) for z in v], 0) for k in ('rrmse_t', 'rrmse_f', 'cc')}
                ctl['kept'] = np.mean([np.nanmean(z[f'{ds}__ctl_share'][:, :, 0] / z[f'{ds}__ctl_share'][:, :1, 0], 0) for z in v], 0)
                lines.append(f'  {r}, control on the ICA-cleaned windows: brain kept | RRMSE_t | RRMSE_f | CC against those windows (raw = 1 | 0 | 0 | 1)')
                for j, m in enumerate(methods):
                    lines.append(f'    {m:28s} ' + ' | '.join(f'{ctl[k][j]:5.2f}' for k in ('kept', 'rrmse_t', 'rrmse_f', 'cc')))
                out.update({f'{ds}__{r}__ctl_{k}': val for k, val in ctl.items()})
            lines.append(f'  {r} ({len(st)} seeds, {len(v[0][f"{ds}__share"])} recordings in the first):')
            for j, m in enumerate(methods):
                lines.append(f'    {m:28s} ' + ' | '.join(f'{out[f"{ds}__{r}__{k}"][j]:5.2f}' for k in ('left', 'kept', 'rrmse_t', 'rrmse_f', 'cc')))
            lines.append('    power share per class (' + ', '.join(CLASSES) + '):')
            for j, m in enumerate(methods):
                lines.append(f'    {m:28s} ' + ' '.join(f'{x:5.2f}' for x in out[f'{ds}__{r}__share'][j]))
    np.savez(ctx.numbers('noise_removal.npz'), recipes=np.array(list(data)), **out)
    open(ctx.numbers('noise_removal.md'), 'w').write('```\n' + '\n'.join(lines) + '\n```\n'); print('\n'.join(lines))


def draw(ctx):
    z = np.load(ctx.numbers('noise_removal.npz')); methods = [str(m) for m in z['methods']]; recs = [str(r) for r in z['recipes']]; col = color_of(recs); n = len(recs); w = 0.8 / n
    y = np.arange(len(methods))[::-1]
    for ds in map(str, z['datasets']):
        recs_ds = [r for r in recs if f'{ds}__{r}__left' in z.files]
        if not recs_ds:
            continue
        fig, ax = plt.subplots(2, 3, figsize=(15, 0.42 * len(methods) * 2 + 3.2))
        a = ax[0, 0]; sh = np.mean([z[f'{ds}__{r}__share'] for r in recs_ds], 0); left = np.zeros(len(methods))
        for k, c in enumerate(CLASSES):
            a.barh(y, sh[:, k], 0.7, left=left, color=CLASS_COLORS[c], label=c, linewidth=0); left += sh[:, k]
        a.set_title('power per ICLabel class\n(share of the raw windows\' power)', fontsize=9); a.legend(fontsize=6, loc='lower right', ncol=2)
        for a, (k, title, ref) in zip(ax.ravel()[1:], (('left', 'noise left (1 = untouched)', 1), ('kept', 'brain kept (1 = all)', 1), ('rrmse_t', 'temporal RRMSE to the brain-only signal', None),
                                                      ('rrmse_f', 'spectral RRMSE to the brain-only signal', None), ('cc', 'correlation with the brain-only signal', None))):
            for i, r in enumerate(recs_ds):
                a.barh(y + (i - (len(recs_ds) - 1) / 2) * w, z[f'{ds}__{r}__{k}'], w * 0.95, xerr=z[f'{ds}__{r}__{k}_se'], color=[COLORS.get(m, '#888888') for m in methods],
                       hatch=HATCH[i % len(HATCH)], edgecolor='white', linewidth=0, error_kw={'lw': 0.8})
            if ref is not None:
                a.axvline(ref, color='k', lw=.8, ls='--')
            a.set_title(title, fontsize=9)
        for a in ax.ravel():
            a.set_yticks(y); a.set_yticklabels(methods if a in ax[:, 0] else [], fontsize=8); a.set_ylim(-0.6, len(methods) - 0.4)
        fig.suptitle(f'{ds}: noise = the ICA components ICLabel calls eye / muscle / heart / line noise / channel noise (ICA fitted on the windows themselves); every output read through that one unmixing. '
                     'Grounding: raw = 1 | 1, ICLabel = 0 | 1.', fontsize=9)
        fig.tight_layout(rect=describe(fig, methods, 0.16)); out = ctx.figure(f'noise_removal_{ds}.png'); fig.savefig(out, dpi=110); plt.close(fig); print(f'  -> {out}')
