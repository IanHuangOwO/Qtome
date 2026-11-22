"""denoiser_phenomena (group): does each denoising method keep each finetune dataset's textbook effect? -> denoise/phenomena.png: r, ratio and
SNR of every denoising method per dataset (first recipe, mean +- SE over its seeds; grey = raw SNR). Needs the pretrain panel denoiser_phenomena
on each backbone (definitions there)."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.methods import current
from panels.shared.groups import load_all, mean_se

PRESETS = set()
FRONT = ('ICLabel', 'ASR 5', 'backbone64')                            # the methods without the backbone first, then the backbone, then what is built on it


def compute(ctx):
    pass


def draw(ctx):
    data = load_all(ctx.groups, load_npz, 'denoiser_phenomena.npz')
    if not data or not any(data.values()):
        print('  no denoiser_phenomena numbers: run the pretrain panel denoiser_phenomena on each backbone'); return
    seeds = next(v for v in data.values() if v); first = seeds[0]
    dsets = [str(d) for d in first['datasets'] if all(str(d) in [str(x) for x in s['datasets']] for s in seeds)]
    methods = current([str(m) for m in first[f'{dsets[0]}__methods']])
    methods.sort(key=lambda m: FRONT.index(m) if m in FRONT else len(FRONT))         # stable: the backbone-based methods keep their run order
    cmap = plt.get_cmap('tab10'); x = np.arange(len(dsets)); n = len(methods) + 1; w = 0.85 / n
    fig, axes = plt.subplots(3, 1, figsize=(max(12, 1.1 * len(dsets) * n * 0.35), 11), sharex=True)
    for ax, key, title in zip(axes, ('r', 'ratio', 'snr_rec'), ('r: effect map against the raw one', 'ratio: share of the raw effect kept (1 = all)',
                                                                 "SNR: Cohen's d of the effect on its strongest raw entries (grey = raw)")):
        if key == 'snr_rec':
            ax.bar(x - 0.425 + w / 2, [np.mean([float(s[f'{d}__snr_raw']) for s in seeds]) for d in dsets], w * 0.95, color='0.6', label='raw')
        for i, m in enumerate(methods):
            vals = [mean_se([[float(s[f'{d}__{m}__{key}'])] for s in seeds]) if f'{d}__{m}__{key}' in first else (np.array([np.nan]), np.array([0.0])) for d in dsets]
            ax.bar(x - 0.425 + (i + 1.5) * w, [v[0][0] for v in vals], w * 0.95, yerr=[v[1][0] for v in vals], color=cmap(i % 10), capsize=1, label=m)
        if key != 'snr_rec':
            ax.axhline(1.0, color='0.5', ls=':', lw=0.8)
        ax.axhline(0, color='0.5', lw=0.5); ax.set_title(title, fontsize=9, fontweight='bold')
    axes[0].legend(fontsize=7, ncol=4); axes[-1].set_xticks(x); axes[-1].set_xticklabels(dsets, rotation=45, ha='right', fontsize=8)
    fig.suptitle(f'Does each denoiser keep the datasets\' textbook effects, and raise their SNR? ({len(seeds)} seed(s); first 5 s of every trial)', fontsize=10)
    fig.tight_layout(); out = ctx.figure('denoise', 'phenomena.png'); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')
