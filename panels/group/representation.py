"""representation (group): the representation at every depth, per recipe (mean +- SE over its seeds) -> representation/:
  geometry.png        effective rank, TwoNN intrinsic dimension and anisotropy per layer, trained (solid) against random weights (dashed).
  cka.png             layer x layer linear CKA (first recipe, mean over its seeds; random weights beside) and, with 2+ seeds, the CKA of the
                      same layer between seeds on the same tokens (do the seeds learn the same representation, up to a rotation?).
  probes.png          what a linear readout finds per layer: channel slot, time position, band power, dataset, recording (pretrain panel
                      representation) and the task class on the Compass loso cells (pretrain panel layer_probe); chance dotted, random dashed.
  attention_range.png where each block's attention looks (pretrain panel attention_range): temporal mean |dt| against uniform attention,
                      spatial distance ratio, attention entropy, weight on itself.
  montage.png         how much each layer of a kept channel changes when the other channels are removed (pretrain panel montage_robustness).
  artifact.png        artifact vs background and artifact type on TUAR per layer, raw-input rows as reference lines (pretrain panel artifact_probe).
  attention_heads.png each temporal head's attention weight against |lag| per block (pretrain panel attention_range, per-head numbers;
                      grey = uniform over the window), and each head's spatial distance ratio.
  temporal_ablation.png  reconstruction error with one block's temporal attention swapped for a window average, against the intact
                      model, per test mask (pretrain panel temporal_ablation).
  models.png          the task probe at every depth of Qlet and of LaBraM, CBraMod, EEGPT (pretrain panel fm_probe; depth as a fraction of each
                      model's layers; Qlet's gains at the end), PCA 8 per token and matched to Qlet's features per trial; each model's
                      raw floor on its own grid dotted.
The task subplots of probes.png carry the raw-input floor (pretrain panel raw_probe) as grey lines.
Needs the pretrain panels representation, layer_probe, raw_probe, montage_robustness, artifact_probe and attention_range on each backbone (a figure whose numbers are missing is
skipped); definitions in their docstrings."""
import json
from itertools import combinations

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from panels.core.numbers import load_npz
from panels.pretrain.representation import cka
from panels.shared.groups import color_of, load_all, mean_se

PRESETS = set()
LABEL = {'channel': 'channel slot (bal. acc.)', 'time': 'time position (R$^2$)', 'band': 'band power of the patch (R$^2$)',
         'dataset': 'dataset (bal. acc.)', 'recording': 'recording (bal. acc.)'}


def compute(ctx):
    pass


def _json(path):
    return json.load(open(path))


def _line(ax, x, rows, color, label, ls='-'):
    mu, se = mean_se(rows)
    ax.plot(x, mu, ls, color=color, label=label, marker='o', ms=3, lw=1.3)
    if len(rows) > 1:
        ax.fill_between(x, mu - se, mu + se, color=color, alpha=0.2, lw=0)


def _ticks(ax, layers):
    ax.set_xticks(range(len(layers))); ax.set_xticklabels([l.replace('block', 'b') for l in layers], fontsize=7)


def draw_geometry(ctx, data, col):
    layers = [str(l) for l in next(v for v in data.values() if v)[0]['layers']]; x = np.arange(len(layers))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, k, t in zip(axes, ('erank', 'twonn', 'anisotropy'), ('effective rank (of the centred tokens)', 'intrinsic dimension (TwoNN)', 'anisotropy (mean cosine of token pairs)')):
        for r, v in data.items():
            if v:
                _line(ax, x, [s[f'trained_{k}'] for s in v], col[r], r)
                _line(ax, x, [s[f'random_{k}'] for s in v], col[r], f'{r} random weights', '--')
        _ticks(ax, layers); ax.set_title(t, fontsize=9, fontweight='bold')
    axes[0].legend(fontsize=7)
    fig.suptitle('Geometry of the tokens at every depth (held-out pretrain windows; mean +- SE over seeds)', fontsize=10)
    fig.tight_layout(); out = ctx.figure('representation', 'geometry.png'); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')


def draw_cka(ctx, data):
    r0, seeds = next((r, v) for r, v in data.items() if v); layers = [str(l) for l in seeds[0]['layers']]
    pairs = list(combinations(range(len(seeds)), 2))
    fig, axes = plt.subplots(1, 3 if pairs else 2, figsize=(17 if pairs else 11, 5))
    for ax, k, t in zip(axes, ('trained_cka', 'random_cka'), (f'{r0}: layer x layer CKA', f'{r0} random weights')):
        im = ax.imshow(np.mean([s[k] for s in seeds], 0), vmin=0, vmax=1, cmap='viridis')
        ax.set_xticks(range(len(layers))); ax.set_yticks(range(len(layers)))
        ax.set_xticklabels([l.replace('block', 'b') for l in layers], fontsize=7); ax.set_yticklabels(layers, fontsize=7)
        ax.set_title(t, fontsize=9, fontweight='bold'); fig.colorbar(im, ax=ax, fraction=0.046)
    if pairs:
        ax = axes[2]
        for r, v in data.items():
            for a, b in combinations(range(len(v)), 2):
                assert np.array_equal(v[a]['token_ids'], v[b]['token_ids']), 'the seeds were measured on different tokens'
            rows = [[cka(torch.from_numpy(v[a][f'feat_{l}'].astype(np.float64)), torch.from_numpy(v[b][f'feat_{l}'].astype(np.float64))) for l in layers] for a, b in combinations(range(len(v)), 2)]
            if rows:
                _line(ax, np.arange(len(layers)), rows, color_of(list(data))[r], f'{r} ({len(rows)} seed pairs)')
        _ticks(ax, layers); ax.set_ylim(0, 1.02); ax.legend(fontsize=7)
        ax.set_title('the same layer in two seeds (same tokens): CKA', fontsize=9, fontweight='bold')
    fig.suptitle('Linear CKA (1 = the same up to rotation and scale; held-out pretrain tokens)', fontsize=10)
    fig.tight_layout(); out = ctx.figure('representation', 'cka.png'); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')


RAW = (('raw_wave', '-.'), ('raw_spec', ':'))


def _raw_lines(ax, vals):
    """vals {raw_name: [one value per seed]} -> grey reference lines."""
    for k, ls in RAW:
        if vals.get(k):
            ax.axhline(float(np.mean(vals[k])), color='0.35', ls=ls, lw=1, label=f'{k} (raw input)')


def draw_probes(ctx, data, task, col, raw=None):
    src = next((v for v in data.values() if v), None) or []
    layers = [str(l) for l in (src[0]['layers'] if src else next(v for v in task.values() if v)[0]['layers'])]; x = np.arange(len(layers))
    probes = [str(p) for p in src[0]['probes']] if src else []
    cells = [k for k in (next(v for v in task.values() if v)[0] if any(task.values()) else {}) if k != 'layers']
    n = len(probes) + len(cells); cols = min(n, 4)
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(4.2 * cols, 3.6 * ((n + cols - 1) // cols)), squeeze=False)
    axes = axes.ravel()
    for ax, p in zip(axes, probes):
        for r, v in data.items():
            if v:
                _line(ax, x, [s[f'trained_probe_{p}'] for s in v], col[r], r); _line(ax, x, [s[f'random_probe_{p}'] for s in v], col[r], f'{r} random', '--')
        ax.axhline(float(src[0][f'chance_{p}']), color='0.5', ls=':', lw=0.9)
        ax.set_title(LABEL.get(p, p), fontsize=9, fontweight='bold'); _ticks(ax, layers)
    for ax, c in zip(axes[len(probes):], cells):
        for r, v in task.items():
            if v:
                _line(ax, x, [s[c]['trained'] for s in v], col[r], r); _line(ax, x, [s[c]['random'] for s in v], col[r], f'{r} random', '--')
        _raw_lines(ax, {k: [s[c][k] for v in (raw or {}).values() for s in v if c in s] for k, _ in RAW})
        ax.set_title(f'{c} task class, loso (bal. acc.)', fontsize=9, fontweight='bold'); _ticks(ax, layers)
        if c == cells[0]:
            ax.legend(fontsize=6)
    for ax in axes[n:]:
        ax.axis('off')
    axes[0].legend(fontsize=7)
    fig.suptitle('Linear readout per layer (ridge; folds never split a recording or, for the task, a subject); dotted = chance, dashed = random weights', fontsize=10)
    fig.tight_layout(); out = ctx.figure('representation', 'probes.png'); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')


def draw_attention(ctx, att, col):
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    get = lambda s, br, k: [b.get(br, {}).get(k, np.nan) for b in s['blocks']]
    for r, v in att.items():
        if not v:
            continue
        x = np.arange(1, len(v[0]['blocks']) + 1)
        _line(axes[0], x, [get(s, 'temporal', 'mean_dt_s') for s in v], col[r], r)
        axes[0].plot(x, np.mean([get(s, 'temporal', 'uniform_dt_s') for s in v], 0), ':', color=col[r], lw=1, label=f'{r} uniform attention')
        _line(axes[1], x, [get(s, 'spatial', 'dist_ratio') for s in v], col[r], r)
        _line(axes[2], x, [get(s, 'temporal', 'entropy') for s in v], col[r], f'{r} temporal'); _line(axes[2], x, [get(s, 'spatial', 'entropy') for s in v], col[r], f'{r} spatial', '--')
        _line(axes[3], x, [get(s, 'temporal', 'self_w') for s in v], col[r], f'{r} temporal'); _line(axes[3], x, [get(s, 'spatial', 'self_w') for s in v], col[r], f'{r} spatial', '--')
    axes[1].axhline(1, color='0.5', ls=':', lw=0.8)
    for ax, t in zip(axes, ('temporal: mean |dt| (s)', 'spatial: distance / uniform (< 1 = neighbours)', 'entropy / log(#keys) (1 = uniform)', 'weight on itself')):
        ax.set_title(t, fontsize=9, fontweight='bold'); ax.set_xlabel('block', fontsize=8); ax.legend(fontsize=6)
    fig.suptitle('Where each block attends (held-out pretrain windows, heads averaged; mean +- SE over seeds)', fontsize=10)
    fig.tight_layout(); out = ctx.figure('representation', 'attention_range.png'); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')


def draw_montage(ctx, mont, col):
    v0 = next(v for v in mont.values() if v); layers = [str(l) for l in v0[0]['layers']]; x = np.arange(len(layers)); keeps = [float(k) for k in v0[0]['keep']]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, k, t in zip(axes, ('cka', 'relerr'), ('CKA, full cap vs reduced cap (1 = unchanged up to rotation)', 'relative change ||reduced - full|| / spread (0 = unchanged)')):
        for r, v in mont.items():
            for j, kf in enumerate(keeps):
                lw = dict(alpha=1 - 0.4 * j)
                _line(ax, x, [s[f'trained_{k}_keep{kf}'] for s in v], col[r], f'{r} keep {kf:.0%}'); ax.lines[-1].set(**lw)
                _line(ax, x, [s[f'random_{k}_keep{kf}'] for s in v], col[r], f'{r} keep {kf:.0%} random', '--'); ax.lines[-1].set(**lw)
        _ticks(ax, layers); ax.set_title(t, fontsize=9, fontweight='bold')
    axes[0].legend(fontsize=6)
    fig.suptitle(f"Channels removed: the kept channels' tokens at every depth ({int(v0[0]['n_windows'])} held-out windows with a dense cap)", fontsize=10)
    fig.tight_layout(); out = ctx.figure('representation', 'montage.png'); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')


def draw_artifact(ctx, art, col):
    v0 = next(v for v in art.values() if v)[0]; names = v0['layers']; layers = [n for n in names if not n.startswith('raw_')]; x = np.arange(len(layers))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, k, chance, t in zip(axes, ('binary', 'type'), (0.5, 1 / len(v0['types'])), ('artifact vs background', f"type ({', '.join(v0['types'])})")):
        for r, v in art.items():
            _line(ax, x, [s['trained'][k][:len(layers)] for s in v], col[r], r); _line(ax, x, [s['random'][k][:len(layers)] for s in v], col[r], f'{r} random', '--')
        _raw_lines(ax, {n: [s['trained'][k][names.index(n)] for v in art.values() for s in v] for n, _ in RAW})
        ax.axhline(chance, color='0.5', ls=':', lw=0.9); _ticks(ax, layers); ax.set_title(f'TUAR {t} (bal. acc.)', fontsize=9, fontweight='bold')
    axes[0].legend(fontsize=6)
    fig.suptitle(f"Artifacts readable per layer (TUAR, out of the pretraining corpus: {v0['n_patients']} patients, {v0['n_windows']} windows; folds by patient)", fontsize=10)
    fig.tight_layout(); out = ctx.figure('representation', 'artifact.png'); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')


FM_COL = {'LaBraM': '#8e44ad', 'CBraMod': '#16a085', 'EEGPT': '#d35400'}


def draw_models(ctx, fm, task, col):
    fm0 = next(v for v in fm.values() if v)[0]; t0 = next(v for v in task.values() if v); cells = [c for c in fm0[next(iter(fm0))] if c != 'layers']
    fig, axes = plt.subplots(2, len(cells), figsize=(5 * len(cells), 7.5), squeeze=False)
    for row, key in enumerate(('pca8', 'matched')):
        for ax, c in zip(axes[row], cells):
            for name, r in fm0.items():
                v = np.array(r[c]['trained'][key]) * 100; x = np.linspace(0, 1, len(v))
                ax.plot(x, v, '-', color=FM_COL.get(name, '0.3'), marker='o', ms=2.5, lw=1.2, label=name)
                ax.plot(x, np.array(r[c]['random'][key]) * 100, ':', color=FM_COL.get(name, '0.3'), lw=0.8)
                ax.axhline(max(r[c]['raw'].values()) * 100, color=FM_COL.get(name, '0.3'), ls='--', lw=0.7, alpha=0.6)
            for rec, v in task.items():
                if not v:
                    continue
                L = v[0]['layers']; enc = [i for i, l in enumerate(L) if l == 'embed' or l.startswith('block')]; g = L.index('gains')
                a = np.array([s[c]['trained'] for s in v]) * 100
                _line(ax, np.linspace(0, 1, len(enc)), a[:, enc], col[rec], f'Qlet {rec} (encoder)')
                ax.errorbar([1.08], [a[:, g].mean()], yerr=[a[:, g].std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0], fmt='*', ms=9, color=col[rec], label=f'Qlet {rec} gains')
            ax.set_title(f"{c}, {'PCA 8 per token' if key == 'pca8' else 'features matched to Qlet'}", fontsize=9, fontweight='bold')
            ax.set_xlabel('depth (fraction of the model\'s layers; * = Qlet gains)', fontsize=8)
    axes[0, 0].legend(fontsize=6); axes[0, 0].set_ylabel('loso balanced accuracy (%)'); axes[1, 0].set_ylabel('loso balanced accuracy (%)')
    fig.suptitle('Task probe at every depth: Qlet and other EEG foundation models (dotted = random weights, dashed = the model\'s raw floor on its own grid)', fontsize=10)
    fig.tight_layout(); out = ctx.figure('representation', 'models.png'); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')


def draw_heads(ctx, att):
    v = next(x for x in att.values() if x); blocks = v[0]['blocks']
    if 'heads' not in blocks[0].get('temporal', {}):
        return
    n = len(blocks); fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.6), squeeze=False)
    for i in range(n):
        ax = axes[0, i]; h = [s['blocks'][i]['temporal']['heads'] for s in v]
        lag = np.mean([np.array(x['lag']) for x in h], 0); lag_s = h[0]['lag_s']
        for j, row in enumerate(lag):
            ax.plot(lag_s, row, lw=1, label=f'head {j + 1}')
        ax.plot(lag_s, np.mean([x['lag_uniform'] for x in h], 0), color='0.5', lw=1.6, ls='--', label='uniform')
        ax.set_title(f'block {i + 1} (temporal LS {blocks[i]["scale_t"]:.2f})', fontsize=8, fontweight='bold'); ax.set_xlabel('|lag| (s)', fontsize=7)
        ax2 = axes[1, i]; hs = np.mean([s['blocks'][i]['spatial']['heads']['dist_ratio'] for s in v], 0)
        ht = np.mean([s['blocks'][i]['temporal']['heads']['entropy'] for s in v], 0)
        ax2.bar(np.arange(len(hs)) - 0.2, hs, 0.4, label='spatial distance / uniform'); ax2.bar(np.arange(len(ht)) + 0.2, ht, 0.4, label='temporal entropy')
        ax2.axhline(1, color='0.5', ls=':', lw=0.8); ax2.set_xticks(range(len(hs))); ax2.set_xticklabels([f'h{j + 1}' for j in range(len(hs))], fontsize=7)
    axes[0, 0].set_ylabel('attention weight per query (summed over keys at that |lag|)', fontsize=7); axes[0, 0].legend(fontsize=5)
    axes[1, 0].legend(fontsize=6)
    fig.suptitle('Attention per head (held-out pretrain windows; mean over seeds): temporal weight vs time lag (top), spatial distance ratio and temporal entropy (bottom)', fontsize=10)
    fig.tight_layout(); out = ctx.figure('representation', 'attention_heads.png'); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')


def draw_temporal_ablation(ctx, ta, col):
    v = next(x for x in ta.values() if x); conds = [c for c in v[0]['conditions'] if c != 'baseline']; kinds = list(v[0]['conditions']['baseline'])
    fig, ax = plt.subplots(figsize=(14, 4.2)); w = 0.8 / len(kinds); x = np.arange(len(conds))
    for j, k in enumerate(kinds):
        rel = np.array([[s['conditions'][c][k] / s['conditions']['baseline'][k] * 100 - 100 for c in conds] for s in v])
        mu, se = mean_se(rel)
        ax.bar(x + (j - len(kinds) / 2 + 0.5) * w, mu, w, yerr=se if len(rel) > 1 else None, label=k, capsize=1.5)
    ax.axhline(0, color='0.3', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(conds, fontsize=8, rotation=20); ax.set_ylabel('MSE change vs intact (%)')
    ax.set_yscale('symlog', linthresh=5); ax.legend(fontsize=7, ncol=5)
    ax.set_title("Reconstruction error with a block's temporal attention swapped for a window average at test time (mean +- SE over seeds)", fontsize=10, fontweight='bold')
    fig.tight_layout(); out = ctx.figure('representation', 'temporal_ablation.png'); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')


def draw(ctx):
    data = load_all(ctx.groups, load_npz, 'representation.npz'); task = load_all(ctx.groups, _json, 'layer_probe.json')
    att = load_all(ctx.groups, _json, 'attention_range.json'); raw = load_all(ctx.groups, _json, 'raw_probe.json')
    mont = load_all(ctx.groups, load_npz, 'montage_robustness.npz'); art = load_all(ctx.groups, _json, 'artifact_probe.json')
    col = color_of(list(ctx_recipes(data, task, att, mont, art)))
    if any(data.values()):
        draw_geometry(ctx, data, col); draw_cka(ctx, data)
    if any(data.values()) or any(task.values()):
        draw_probes(ctx, data, task, col, raw)
    if any(mont.values()):
        draw_montage(ctx, {r: v for r, v in mont.items() if v}, col)
    if any(art.values()):
        draw_artifact(ctx, {r: v for r, v in art.items() if v}, col)
    fm = load_all(ctx.groups, _json, 'fm_probe.json')
    if any(fm.values()) and any(task.values()):
        draw_models(ctx, fm, task, col)
    if any(att.values()):
        draw_attention(ctx, att, col); draw_heads(ctx, att)
    ta = load_all(ctx.groups, _json, 'temporal_ablation.json')
    if any(ta.values()):
        draw_temporal_ablation(ctx, ta, col)


def ctx_recipes(*dicts):
    return list(dict.fromkeys(r for d in dicts for r in d))
