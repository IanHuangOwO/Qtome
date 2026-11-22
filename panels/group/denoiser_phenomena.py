"""denoiser_phenomena (group): does each denoising method keep each finetune dataset's task signal? -> denoise/phenomena.png: r, ratio and
SNR of the textbook effect (no classifier), and a fourth row with the decoding score (within-subject shrinkage LDA, balanced accuracy of raw
and each method, mean over subjects; dashed = shuffled labels) of every method per dataset (first recipe, mean +- SE over its seeds; grey = raw SNR). Needs the pretrain panels
denoiser_phenomena and denoiser_ica_task on each backbone (definitions there); TUAB is left out of the decoding row (one label per recording:
no within-subject score, and its leave-one-subject-out score is at chance with 12 recordings). Leave-one-subject-out: denoiser_ica.md."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.methods import current
from panels.shared.groups import load_all, mean_se
from panels.shared.noise import COLORS

PRESETS = set()
FRONT = ('ICLabel', 'ASR 5')                            # the methods without the backbone first, then the backbone, then what is built on it
NO_DECODE = ('TUAB',)
HIDE = ('refill + ICLabel no eye',)                     # not drawn here (user 2026-11-23): keeping eye is irrelevant to the task signal


def compute(ctx):
    pass


def decode(ax, ctx, dsets, methods, x, w):
    """Row 4: within-subject balanced accuracy (mean over subjects) of raw (grey) and each method, mean +- SE over seeds; dashed = shuffled labels
    (chance); empty where not scored."""
    task = load_all(ctx.groups, load_npz, 'denoiser_ica_task.npz'); seeds = next((v for v in task.values() if v), [])
    ax.set_title('decoding: balanced accuracy (within-subject 5-fold CV, shrinkage LDA; grey = raw, dashed = shuffled labels)', fontsize=9, fontweight='bold')
    if not seeds:
        return
    tm = [str(m) for m in seeds[0]['methods']]
    def acc(m, d):
        a = [s[d][:, :, 0] for s in seeds if d in s and len(s[d])] if m in tm and d not in NO_DECODE else []
        return mean_se([np.nanmean(b[:, tm.index(m)]) for b in a]) if a else (np.nan, 0.0)
    for i, (m, c) in enumerate([('raw', '0.6')] + [(m, COLORS.get(m, '#888888')) for m in methods]):
        v = [acc(m, d) for d in dsets]
        ax.bar(x - 0.425 + (i + 0.5) * w, [a[0] for a in v], w * 0.95, yerr=[a[1] for a in v], color=c, capsize=1)
    ch = [acc('shuffled labels', d)[0] for d in dsets]
    ax.hlines(ch, x - 0.425, x + 0.425, color='k', lw=1, ls='--')
    ax.set_ylim(0, 1)

def draw(ctx):
    data = load_all(ctx.groups, load_npz, 'denoiser_phenomena.npz')
    if not data or not any(data.values()):
        print('  no denoiser_phenomena numbers: run the pretrain panel denoiser_phenomena on each backbone'); return
    seeds = next(v for v in data.values() if v); first = seeds[0]
    dsets = [str(d) for d in first['datasets'] if all(str(d) in [str(x) for x in s['datasets']] for s in seeds)]
    methods = [m for m in current([str(m) for m in first[f'{dsets[0]}__methods']]) if m not in HIDE]
    methods.sort(key=lambda m: FRONT.index(m) if m in FRONT else len(FRONT))         # stable: the backbone-based methods keep their run order
    x = np.arange(len(dsets)); n = len(methods) + 1; w = 0.85 / n
    fig, axes = plt.subplots(4, 1, figsize=(max(12, 1.1 * len(dsets) * n * 0.35), 14.5), sharex=True)
    for ax, key, title in zip(axes, ('r', 'ratio', 'snr_rec'), ('r: effect map against the raw one', 'ratio: share of the raw effect kept (1 = all)',
                                                                 "SNR: Cohen's d of the effect on its strongest raw entries (grey = raw)")):
        if key == 'snr_rec':
            ax.bar(x - 0.425 + w / 2, [np.mean([float(s[f'{d}__snr_raw']) for s in seeds]) for d in dsets], w * 0.95, color='0.6', label='raw')
        for i, m in enumerate(methods):
            vals = [mean_se([[float(s[f'{d}__{m}__{key}'])] for s in seeds]) if f'{d}__{m}__{key}' in first else (np.array([np.nan]), np.array([0.0])) for d in dsets]
            ax.bar(x - 0.425 + (i + 1.5) * w, [v[0][0] for v in vals], w * 0.95, yerr=[v[1][0] for v in vals], color=COLORS.get(m, '#888888'), capsize=1, label=m)
        if key != 'snr_rec':
            ax.axhline(1.0, color='0.5', ls=':', lw=0.8)
        ax.axhline(0, color='0.5', lw=0.5); ax.set_title(title, fontsize=9, fontweight='bold')
    decode(axes[3], ctx, dsets, methods, x, w)
    axes[0].legend(fontsize=7, ncol=4); axes[-1].set_xticks(x); axes[-1].set_xticklabels(dsets, rotation=45, ha='right', fontsize=8)
    fig.suptitle(f'Does each denoiser keep the datasets\' task signal? Textbook effect (rows 1-3, no classifier; first 5 s of every trial) and decoding (row 4); {len(seeds)} seed(s)', fontsize=10)
    fig.tight_layout(); out = ctx.figure('denoise', 'phenomena.png'); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')
