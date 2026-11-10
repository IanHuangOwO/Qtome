"""denoiser_ica_inject_task (group): task information before and after injected noise, and after each denoiser -> denoise/injected/inject_denoise_<dataset>_task.png and denoise/denoiser_ica_inject_task.md, from the pretrain panel
denoiser_ica_inject_task on each backbone. Per subject, the same noise as denoiser_ica_inject is added to every trial; the cross-validated shrinkage LDA (balanced accuracy, 5-fold within subject) is read on the clean trials
(solid line), on the noisy trials (the 'raw' bar: what the noise costs) and on each method's output of the noisy trials. A method that gives task information back sits between raw and the clean line. Mean over subjects per
seed, SE over seeds (one seed: SE over subjects)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.groups import describe, load_all
from panels.shared.noise import COLORS
from panels.shared.synth import NOISE, TITLE

PRESETS = {'standard'}


def compute(ctx):
    pass


def draw(ctx):
    v = [s for seeds in load_all(ctx.groups, load_npz, 'denoiser_ica_inject_task.npz').values() for s in seeds]
    if not v:
        print('  no denoiser_ica_inject_task numbers: run the pretrain panel on each backbone'); return
    rows = [str(r) for r in v[0]['rows']]; levels = [float(x) for x in v[0]['levels']]; shown = [m for m in rows if m != 'clean']; L = []
    for ds in map(str, v[0]['datasets']):
        get = lambda kind, db: np.concatenate([s[f'{ds}__{kind}__{db:g}'] for s in v])                      # [subjects (all seeds), rows]
        nsub = len(get(NOISE[0], levels[0])); fig, ax = plt.subplots(len(levels), len(NOISE), figsize=(4.4 * len(NOISE), 3.8 * len(levels) + 2), squeeze=False); L += [f'### {ds} ({len(v)} seeds, {nsub} subject runs): balanced accuracy, mean (SE over subject runs)', '']
        for r, db in enumerate(levels):
            for c, kind in enumerate(NOISE):
                a = get(kind, db); m, se = np.nanmean(a, 0), np.nanstd(a, 0, ddof=1) / np.sqrt(len(a)); x = ax[r, c]
                x.bar(range(len(shown)), [m[rows.index(k)] for k in shown], color=[COLORS.get(k, '#888888') for k in shown], yerr=[se[rows.index(k)] for k in shown], error_kw=dict(lw=.7))
                x.axhline(m[0], color='k', lw=1.2); x.set_ylim(min(m[1:]) - 0.04, max(m) + 0.03); x.set_xticks(range(len(shown))); x.set_xticklabels(shown, rotation=45, ha='right', fontsize=7)
                x.set_title(f'{TITLE[kind]}\n{db:g} dB over clean', fontsize=8, fontweight='bold')
                if c == 0:
                    x.set_ylabel('balanced accuracy')
                L += [f'#### {kind} {db:g} dB', '', '| clean | ' + ' | '.join(shown) + ' |', '|---|' + '---|' * len(shown), f'| {m[0]:.3f} | ' + ' | '.join(f'{m[rows.index(k)]:.3f} ({se[rows.index(k)]:.3f})' for k in shown) + ' |', '']
        fig.suptitle(f'{ds}: task information with injected noise. Solid line = the clean trials; the raw bar = the noisy trials (what the noise costs); the other bars = each method on the noisy trials. Higher is better, a method that gives\n'
                     'information back sits between raw and the line. Shrinkage LDA, 5-fold cross-validation within subject (motor imagery: log variance of 8-30 Hz per channel). Noise made and added as in the injected-noise figures.', fontsize=8)
        fig.tight_layout(rect=describe(fig, shown, top=0.2)[:3] + (0.93,)); out = ctx.figure('denoise', 'injected', f'inject_denoise_{ds}_task.png'); fig.savefig(out, dpi=110); plt.close(fig); print(f'  -> {out}')
    open(ctx.numbers('denoise', 'denoiser_ica_inject_task.md'), 'w').write('\n'.join(L) + '\n')
