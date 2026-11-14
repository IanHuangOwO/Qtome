"""ica_label_agreement (group): the slot_label_agreement figure for ICA components -> docs/figures/analysis/ica_def/ica_label_agreement.png (no backbone: the same figure for every group; same layout: agreement bars with chance, then per-class maps), from the numbers of the pretrain panel
ica_label_agreement (output/ica_def/label_agreement_<dataset>.npz, no backbone; run it with --def-datasets TUAR TUEV PhysionetMI CHB_MIT). Components have no fixed identity like a slot, so the per-slot maps become per-class maps: of the components
whose top ICLabel class in fit A is the row, the share whose matched component in fit B has the same class (and the mean probability overlap). Levels: seed = the same windows, another random start of the ICA; recording = two halves of the
windows of one recording; dataset = two recordings (components matched by scalp pattern). Mean over recordings (dataset level: pairs of the first recordings)."""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.pretrain.slot_labels import CLASSES
from panels.shared import ica_def

PRESETS = set()
LEVELS = ('seed', 'recording', 'dataset')
NAME = ('class', 'probability')
COL = ('#2a78d6', '#f28e2b')


def compute(ctx):
    pass


def load():
    out = {}
    for f in sorted(glob.glob('output/ica_def/label_agreement_*.npz')):
        ds = os.path.basename(f)[len('label_agreement_'):-4]
        if ds != 'all':
            z = np.load(f); out[ds] = [z['rows'][:, :25], z['rows'][:, 25:], z['cross']]
    return out


def draw(ctx):
    data = {d: v for d, v in load().items() if len(v[0])}
    if not data:
        print('  no ica_label_agreement numbers: run the pretrain panel ica_label_agreement --def-datasets TUAR TUEV PhysionetMI CHB_MIT'); return
    dsets = list(data); fig, ax = plt.subplots(1, 4, figsize=(26, 6.5), gridspec_kw={'width_ratios': [1.3, 0.9, 0.9, 0.9], 'wspace': 0.3}); a = ax[0]
    for k in range(2):
        for i in range(3):
            v = [np.nanmean(data[d][i][:, 2 * k]) for d in dsets]; ch = [np.nanmean(data[d][i][:, 2 * k + 1]) for d in dsets]; off = (k - 0.5) * 0.36
            a.bar(i + off, np.mean(v), 0.34, color=COL[k], label=NAME[k] if i == 0 else None); a.scatter([i + off + (j - (len(dsets) - 1) / 2) * 0.05 for j in range(len(dsets))], v, s=16, color='k', zorder=3)
            a.plot([i + off - 0.17, i + off + 0.17], [np.mean(ch)] * 2, color='#d62728', lw=2)
    a.set_xticks(range(3)); a.set_xticklabels(LEVELS, fontsize=9); a.set_ylim(0, 1.02); a.set_ylabel('agreement (mean over components)'); a.legend(fontsize=8, loc='upper right')
    a.set_title('Do the labels of an ICA component agree? (bars = mean, dots = datasets, red = chance)', fontsize=10)
    comp = np.array([[sum(data[d][0][:, 11 + q].sum() for _ in [0]) for q in range(7)] for d in dsets]); comp = comp / comp.sum(1, keepdims=True)           # class share of fit A's components
    a = ax[1]; im = a.imshow(comp, aspect='auto', cmap='magma', vmin=0, vmax=max(0.5, comp.max()))
    for i in range(comp.shape[0]):
        for j in range(7):
            a.text(j, i, f'{comp[i, j]:.2f}', ha='center', va='center', fontsize=8, color='w' if comp[i, j] < 0.3 else 'k')
    a.set_xticks(range(7)); a.set_xticklabels(CLASSES, rotation=40, ha='right', fontsize=8); a.set_yticks(range(len(dsets))); a.set_yticklabels(dsets, fontsize=9); a.set_title('share of the components in each top class\n(fit A, seed level)', fontsize=9)
    fig.colorbar(im, ax=a, location='bottom', fraction=0.05, pad=0.18)
    for k in range(2):
        a = ax[k + 2]; mat = np.full((7, 3), np.nan)
        for i in range(3):
            n = sum(data[d][i][:, 11:18].sum(0) for d in dsets); s = sum(data[d][i][:, 4:11].sum(0) if k == 0 else data[d][i][:, 18:25].sum(0) for d in dsets); mat[:, i] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        im = a.imshow(mat, aspect='auto', cmap='viridis', vmin=0, vmax=1)
        for q in range(7):
            for i in range(3):
                a.text(i, q, f'{mat[q, i]:.2f}' if np.isfinite(mat[q, i]) else '', ha='center', va='center', fontsize=8, color='w' if mat[q, i] < 0.6 else 'k')
        a.set_xticks(range(3)); a.set_xticklabels(LEVELS, fontsize=9); a.set_yticks(range(7)); a.set_yticklabels(CLASSES, fontsize=9)
        a.set_title(f'per class, {NAME[k]}\n(rows: class of the component in fit A; all datasets pooled)', fontsize=9); fig.colorbar(im, ax=a, location='bottom', fraction=0.05, pad=0.18)
    note = ('Components of two ICA fits (extended infomax, channels - 1 components) are matched one to one by the absolute cosine of their scalp patterns. Class agreement = share of matched pairs with the same top ICLabel class (chance = sum of the products of the class frequencies of the two fits). '
            'Probability agreement = overlap of the two 7-class probability vectors, sum of min (chance = the same match with one fit rolled by half).\nSeed: the same windows, another random start. Recording: two random halves of the windows of one recording. Dataset: two different recordings, each fitted on its own windows (a looser match: '
            'components have no identity across recordings, unlike a slot). Datasets: ' + ', '.join(f'{d} ({len(v[0])} recordings)' for d, v in data.items()) + '.')
    fig.text(0.01, 0.005, note, fontsize=7.5, va='bottom', wrap=True); fig.suptitle('ICA component label agreement: seed, recording, dataset', fontsize=11); fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    out = ica_def.out('ica_label_agreement', '', 'png'); fig.savefig(out, dpi=120); plt.close(fig); print(f'  -> {out}')   # no backbone: docs/figures/analysis/ica_def/, not a group folder
