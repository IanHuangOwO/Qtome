"""representation (group): the representation at every depth, per recipe (mean +- SE over its seeds), in four figures -> representation/:
  layers.png     what each layer holds. Top: the task class on the Compass loso cells (pretrain panel layer_probe) with the raw-input floor
                 (raw_probe, grey). Bottom: content (band power R^2, TUAR artifact vs background, pretrain panels representation, artifact_probe),
                 nuisance (channel slot, dataset, recording: lower = more neutral) and montage stability (relative change of a kept channel's
                 tokens when 50% / 75% of the channels are removed, montage_robustness). Dashed = random weights.
  models.png     Choir against LaBraM, CBraMod, EEGPT (pretrain panel fm_probe, PCA 8 per token): per model the best layer and the last layer
                 (Choir: best encoder layer and the signed gains, the head's input); o = features matched to Choir, x = random weights (best
                 layer), - = the model's raw floor on its own grid (Choir: raw_probe).
  structure.png  how the tokens change with depth: layer x layer CKA, the same layer across seeds (CKA, same tokens), effective rank.
  attention.png  what attention does (pretrain panels attention_range, temporal_ablation): temporal weight / uniform against lag per block
                 (heads averaged), mean |dt| against uniform, spatial distance ratio, and the reconstruction error when a block's temporal
                 attention is swapped for a window average.
Everything a figure leaves out (time probe, TwoNN, anisotropy, random CKA, artifact type, montage CKA, every-depth model curves, per-head
attention, entropy, self weight) is in the table representation.md.
Needs the pretrain panels representation, layer_probe, raw_probe, montage_robustness, artifact_probe, fm_probe, attention_range and
temporal_ablation on each backbone (a figure or subplot whose numbers are missing is skipped); definitions in their docstrings."""
import json
from itertools import combinations

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from panels.core.numbers import load_npz
from panels.pretrain.representation import cka
from panels.shared.groups import load_all, mean_se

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


SHORT = {'gains': 'a', 'gains_power': 'log a$^2$', 'gains_both': 'both'}


def _ticks(ax, layers):
    ax.set_xticks(range(len(layers))); ax.set_xticklabels([SHORT.get(l, l.replace('block', 'b')) for l in layers], fontsize=7, rotation=45)


RAW = (('raw_wave', '-.'), ('raw_spec', ':'))
SERIES = ('#1f77b4', '#d62728', '#2ca02c', '#9467bd')          # series inside one subplot; recipes differ by line style
RECIPE_LS = ('-', '-.', (0, (5, 1)), (0, (1, 1)))
FM_COL = {'LaBraM': '#8e44ad', 'CBraMod': '#16a085', 'EEGPT': '#d35400', 'Choir': '#1f77b4'}


def _save(ctx, fig, name):
    fig.tight_layout(); out = ctx.figure('representation', name); fig.savefig(out, dpi=130); plt.close(fig); print(f'  -> {out}')


def _series(ax, x, recipes, get, color, label):
    """One series for every recipe: trained solid (recipe line style), random weights dashed and thin. get(seed, kind) -> values or None."""
    for i, (r, v) in enumerate(recipes.items()):
        tr = [get(s, 'trained') for s in v]
        if not v or tr[0] is None:
            continue
        name = label if len(recipes) == 1 else f'{label} ({r})'
        _line(ax, x, tr, color, name, RECIPE_LS[i % len(RECIPE_LS)])
        rd = [get(s, 'random') for s in v]
        if rd[0] is not None:
            mu = np.mean(rd, 0); ax.plot(x, mu, '--', color=color, lw=0.8, alpha=0.6)


def _at(names, layers, values):
    """values on `names` -> on the figure's layer axis (nan where a layer is missing)."""
    pos = {str(n): i for i, n in enumerate(names)}
    return np.array([values[pos[l]] if l in pos else np.nan for l in layers], dtype=float)


def draw_layers(ctx, data, task, raw, art, mont):
    src = next((v for v in data.values() if v), None)
    t0 = next((v for v in task.values() if v), None)
    layers = [str(l) for l in (src[0]['layers'] if src else t0[0]['layers'])]; x = np.arange(len(layers))
    cells = [k for k in t0[0] if k != 'layers'] if t0 else []
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    for ax, c in zip(axes[0], cells):
        _series(ax, x, task, lambda s, k: _at(s['layers'], layers, s[c][k]), SERIES[0], 'Choir')
        for k, ls in RAW:
            vals = [s[c][k] for v in (raw or {}).values() for s in v if c in s]
            if vals:
                ax.axhline(float(np.mean(vals)), color='0.35', ls=ls, lw=1, label=f'{k} (raw input)')
        ax.set_title(f'(a) task: {c}, loso bal. acc.' if c == cells[0] else f'task: {c}', fontsize=9, fontweight='bold')
        if c == cells[0]:
            ax.legend(fontsize=6)
    for ax in axes[0][len(cells):]:
        ax.axis('off')
    ax = axes[1, 0]                                                  # content we want kept
    if src:
        _series(ax, x, data, lambda s, k: s[f'{k}_probe_band'], SERIES[0], 'band power (R$^2$)')
    if any(art.values()):
        a0 = next(v for v in art.values() if v)[0]
        _series(ax, x, art, lambda s, k: _at(s['layers'], layers, s[k]['binary']), SERIES[1], 'TUAR artifact vs background (bal. acc.)')
        for n, ls in RAW:
            ax.axhline(float(np.mean([s['trained']['binary'][s['layers'].index(n)] for v in art.values() for s in v])), color=SERIES[1], ls=ls, lw=0.8, alpha=0.7)
    ax.set_ylim(0, 1); ax.set_title('(b) content: band power, artifacts (higher = kept)', fontsize=9, fontweight='bold'); ax.legend(fontsize=6)
    ax = axes[1, 1]                                                  # nuisance we want removed
    if src:
        for j, p in enumerate(('channel', 'dataset', 'recording')):
            _series(ax, x, data, lambda s, k, p=p: s[f'{k}_probe_{p}'], SERIES[j], p)
            ax.axhline(float(src[0][f'chance_{p}']), color=SERIES[j], ls=':', lw=0.8)
    ax.set_title('(c) nuisance: channel slot, dataset, recording\n(bal. acc.; lower = more neutral, dotted = chance)', fontsize=9, fontweight='bold'); ax.legend(fontsize=6)
    ax = axes[1, 2]                                                  # montage stability
    if any(mont.values()):
        m0 = next(v for v in mont.values() if v)[0]
        for j, kf in enumerate(float(k) for k in m0['keep']):
            _series(ax, x, mont, lambda s, k, kf=kf: _at(s['layers'], layers, s[f'{k}_relerr_keep{kf}']), SERIES[j], f'{1 - kf:.0%} of the channels removed')
    ax.set_title("(d) montage: change of a kept channel's tokens\n(||reduced - full|| / spread; 0 = unchanged)", fontsize=9, fontweight='bold'); ax.legend(fontsize=6)
    for ax in axes.ravel():
        if ax.axison:
            _ticks(ax, layers)
    fig.suptitle('What each layer holds (linear readouts; folds never split a recording or, for the task, a subject; dashed = random weights; mean +- SE over seeds)', fontsize=10)
    _save(ctx, fig, 'layers.png')


def _best_last(curve):
    curve = np.asarray(curve, float) * 100
    return float(np.nanmax(curve)), int(np.nanargmax(curve)), float(curve[-1])


def draw_models(ctx, fm, task, raw=None):
    fm0 = next(v for v in fm.values() if v)[0]; t0 = next(v for v in task.values() if v)
    cells = [c for c in fm0[next(iter(fm0))] if c != 'layers']; L = t0[0]['layers']
    enc = [i for i, l in enumerate(L) if l == 'embed' or l.startswith('block')]; g = L.index('gains')
    fig, axes = plt.subplots(1, len(cells), figsize=(5 * len(cells), 4.2), squeeze=False); axes = axes[0]
    for ax, c in zip(axes, cells):
        names = list(fm0) + ['Choir']
        for i, name in enumerate(names):
            col = FM_COL.get(name, '0.3')
            if name == 'Choir':
                a = np.array([s[c]['trained'] for s in t0]) * 100
                best_i = int(np.argmax(a[:, enc].mean(0))); vals = [a[:, enc[best_i]], a[:, g]]
                bars = [(v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0) for v in vals]
                tick = [f'{L[enc[best_i]]}', 'gains']
                rnd = np.max(np.mean([s[c]['random'] for s in t0], 0)[enc]) * 100; mat = None
                rv = [max(s[c][k] for k, _ in RAW if k in s[c]) for v in (raw or {}).values() for s in v if c in s]
                rawf = float(np.mean(rv)) * 100 if rv else None
            else:
                r = fm0[name][c]; best, bi, last = _best_last(r['trained']['pca8'])
                bars = [(best, 0), (last, 0)]; tick = [f'L{bi}', 'last']
                rnd = float(np.nanmax(r['random']['pca8'])) * 100
                mat = float(r['trained']['matched'][bi]) * 100
                rawf = max(r['raw'].values()) * 100
            xs = [i - 0.18, i + 0.18]
            for xx, (h, e), t, al in zip(xs, bars, tick, (0.9, 0.4)):
                ax.bar(xx, h, 0.34, yerr=e, color=col, alpha=al, edgecolor=col, capsize=2)
                ax.text(xx, h + 0.8, f'{t}\n{h:.1f}', ha='center', va='bottom', fontsize=6)
            ax.plot(xs[0], rnd, 'x', color='k', ms=6)
            if mat is not None:
                ax.plot(xs[0], mat, 'o', mfc='none', mec='k', ms=6)
            if rawf is not None:
                ax.plot([i - 0.4, i + 0.4], [rawf, rawf], '-', color='0.3', lw=1.5)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8); ax.set_title(c, fontsize=9, fontweight='bold')
        lo = min(p.get_height() for p in ax.patches if p.get_height() > 0)
        ax.set_ylim(max(0, lo - 15), None)
    axes[0].set_ylabel('loso balanced accuracy (%)')
    fig.suptitle('Task probe, PCA 8 per token. Bars: best layer (dark) and last layer (light; Choir: the signed gains). '
                 'x = random weights, o = features matched to Choir, - = raw floor', fontsize=9)
    _save(ctx, fig, 'models.png')


def draw_structure(ctx, data):
    r0, seeds = next((r, v) for r, v in data.items() if v); layers = [str(l) for l in seeds[0]['layers']]; x = np.arange(len(layers))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    im = axes[0].imshow(np.mean([s['trained_cka'] for s in seeds], 0), vmin=0, vmax=1, cmap='viridis')
    _ticks(axes[0], layers); axes[0].set_yticks(x); axes[0].set_yticklabels([SHORT.get(l, l) for l in layers], fontsize=7)
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    axes[0].set_title(f"(a) layer x layer CKA{f' ({r0})' if len(data) > 1 else ''}, mean over {len(seeds)} seeds", fontsize=9, fontweight='bold')
    ax = axes[1]
    for i, (r, v) in enumerate(data.items()):
        pairs = list(combinations(range(len(v)), 2))
        for a, b in pairs:
            assert np.array_equal(v[a]['token_ids'], v[b]['token_ids']), 'the seeds were measured on different tokens'
        rows = [[cka(torch.from_numpy(v[a][f'feat_{l}'].astype(np.float64)), torch.from_numpy(v[b][f'feat_{l}'].astype(np.float64))) for l in layers] for a, b in pairs]
        if rows:
            _line(ax, x, rows, SERIES[0], f'{r} ({len(rows)} seed pairs)', RECIPE_LS[i % len(RECIPE_LS)])
    ax.set_ylim(0, 1.02); _ticks(ax, layers); ax.legend(fontsize=7)
    ax.set_title('(b) the same layer in two seeds (CKA, same tokens)', fontsize=9, fontweight='bold')
    _series(axes[2], x, data, lambda s, k: s[f'{k}_erank'], SERIES[0], 'effective rank'); _ticks(axes[2], layers); axes[2].legend(fontsize=7)
    axes[2].set_title('(c) effective rank of the centred tokens (dashed = random weights)', fontsize=9, fontweight='bold')
    fig.suptitle('How the tokens change with depth (linear CKA: 1 = the same up to rotation and scale; held-out pretrain tokens)', fontsize=10)
    _save(ctx, fig, 'structure.png')


def draw_attention(ctx, att, ta):
    v = next((x for x in att.values() if x), None); tv = next((x for x in ta.values() if x), None)
    fig = plt.figure(figsize=(16, 8)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.9])
    if v:
        blocks = v[0]['blocks']; nb = len(blocks); bx = np.arange(1, nb + 1)
        get = lambda s, br, k: [b[br][k] for b in s['blocks']]
        ax = fig.add_subplot(gs[0, 0])
        if 'heads' in blocks[0]['temporal']:
            lag_s = np.array(blocks[0]['temporal']['heads']['lag_s'])
            ratio = np.array([[np.mean([np.mean(s['blocks'][i]['temporal']['heads']['lag'], 0) / np.maximum(s['blocks'][i]['temporal']['heads']['lag_uniform'], 1e-9) for s in v], 0)[j]
                               for j in range(len(lag_s))] for i in range(nb)])
            im = ax.imshow(np.log2(np.clip(ratio, 1e-3, None)), aspect='auto', cmap='RdBu_r', vmin=-2, vmax=2,
                           extent=(lag_s[0] - 0.125, lag_s[-1] + 0.125, nb + 0.5, 0.5))
            fig.colorbar(im, ax=ax, fraction=0.046, label='log2 weight / uniform')
            ax.set_xlabel('|lag| (s)', fontsize=8); ax.set_ylabel('block', fontsize=8)
        ax.set_title('(a) temporal weight against lag (heads averaged;\nred = favoured over uniform)', fontsize=9, fontweight='bold')
        ax = fig.add_subplot(gs[0, 1])
        for i, (r, sv) in enumerate(att.items()):
            if sv:
                _line(ax, bx, [get(s, 'temporal', 'mean_dt_s') for s in sv], SERIES[0], f'mean |dt| ({r})', RECIPE_LS[i % len(RECIPE_LS)])
        ax.plot(bx, np.mean([get(s, 'temporal', 'uniform_dt_s') for s in v], 0), ':', color='0.4', label='uniform attention')
        ax.set_xlabel('block', fontsize=8); ax.legend(fontsize=7); ax.set_title('(b) temporal: mean |dt| attended (s)', fontsize=9, fontweight='bold')
        ax = fig.add_subplot(gs[0, 2])
        for i, (r, sv) in enumerate(att.items()):
            if sv:
                _line(ax, bx, [get(s, 'spatial', 'dist_ratio') for s in sv], SERIES[1], f'heads averaged ({r})', RECIPE_LS[i % len(RECIPE_LS)])
        if 'heads' in blocks[0]['spatial']:
            hs = np.mean([[b['spatial']['heads']['dist_ratio'] for b in s['blocks']] for s in v], 0)   # [block, head]
            ax.plot(bx, hs.min(1), 'v', color=SERIES[1], ms=4, label='most local head'); ax.plot(bx, hs.max(1), '^', color=SERIES[1], ms=4, label='least local head')
        ax.axhline(1, color='0.5', ls=':', lw=0.8); ax.set_xlabel('block', fontsize=8); ax.legend(fontsize=7)
        ax.set_title('(c) spatial: distance attended / uniform (< 1 = neighbours)', fontsize=9, fontweight='bold')
    if tv:
        ax = fig.add_subplot(gs[1, :]); conds = [c for c in tv[0]['conditions'] if c != 'baseline']; kinds = list(tv[0]['conditions']['baseline'])
        w = 0.8 / len(kinds); x = np.arange(len(conds))
        for j, k in enumerate(kinds):
            rel = np.array([[s['conditions'][c][k] / s['conditions']['baseline'][k] * 100 - 100 for c in conds] for s in tv])
            mu, se = mean_se(rel)
            ax.bar(x + (j - len(kinds) / 2 + 0.5) * w, mu, w, yerr=se if len(rel) > 1 else None, label=k, capsize=1.5)
        ax.axhline(0, color='0.3', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(conds, fontsize=8); ax.set_ylabel('MSE change vs intact (%)')
        ax.set_yscale('symlog', linthresh=5); ax.legend(fontsize=7, ncol=len(kinds))
        ax.set_title("(d) reconstruction error with a block's temporal attention swapped for a window average at test time (per test mask)", fontsize=9, fontweight='bold')
    fig.suptitle('What attention does (held-out pretrain windows; mean +- SE over seeds)', fontsize=10)
    _save(ctx, fig, 'attention.png')


def _fmt(v):
    return '' if v is None or not np.isfinite(v) else f'{v:.3f}'


def write_table(ctx, data, task, art, mont, fm, att):
    """Every number the four figures draw or leave out, mean over each recipe's seeds."""
    L = []
    for r, v in data.items():
        if not v:
            continue
        layers = [str(l) for l in v[0]['layers']]
        cols = [('time R2', 'trained_probe_time'), ('band R2', 'trained_probe_band'), ('channel', 'trained_probe_channel'),
                ('dataset', 'trained_probe_dataset'), ('recording', 'trained_probe_recording'), ('erank', 'trained_erank'),
                ('TwoNN', 'trained_twonn'), ('anisotropy', 'trained_anisotropy'), ('erank random', 'random_erank')]
        L += [f'## {r}: per layer ({len(v)} seeds)', '', '| layer | ' + ' | '.join(c for c, _ in cols) + ' | artifact bin | artifact type | '
              + ' | '.join(f'montage {k}' for k in ('cka 50%', 'relerr 50%', 'cka 75%', 'relerr 75%')) + ' |', '|' + '---|' * (len(cols) + 7)]
        av = art.get(r) or []; mv = mont.get(r) or []
        for i, l in enumerate(layers):
            row = [_fmt(np.mean([s[k][i] for s in v])) for _, k in cols]
            for k in ('binary', 'type'):
                row.append(_fmt(np.mean([s['trained'][k][s['layers'].index(l)] for s in av])) if av and l in av[0]['layers'] else '')
            for kf in ('0.5', '0.25'):
                for k in ('cka', 'relerr'):
                    row.append(_fmt(np.mean([s[f'trained_{k}_keep{kf}'][list(map(str, s['layers'])).index(l)] for s in mv])) if mv and l in list(map(str, mv[0]['layers'])) else '')
            L.append(f'| {l} | ' + ' | '.join(row) + ' |')
        L.append('')
    for r, v in task.items():
        if not v:
            continue
        layers = v[0]['layers']; cells = [k for k in v[0] if k != 'layers']
        L += [f'## {r}: task probe per layer (loso bal. acc. %, trained / random)', '', '| layer | ' + ' | '.join(cells) + ' |', '|' + '---|' * (len(cells) + 1)]
        for i, l in enumerate(layers):
            L.append(f'| {l} | ' + ' | '.join(f"{np.mean([s[c]['trained'][i] for s in v]) * 100:.1f} / {np.mean([s[c]['random'][i] for s in v]) * 100:.1f}" for c in cells) + ' |')
        L.append('')
    f0 = next((v for v in fm.values() if v), None)
    if f0:
        f0 = f0[0]
        L += ['## Other models: task probe at every depth (loso bal. acc. %; PCA 8 / matched / random PCA 8)', '']
        for name, rr in f0.items():
            for c in (k for k in rr if k != 'layers'):
                t = rr[c]['trained']; rd = rr[c]['random']['pca8']
                L.append(f"- {name} {c}: " + ', '.join(f"{a * 100:.1f}/{b * 100:.1f}/{d * 100:.1f}" for a, b, d in zip(t['pca8'], t['matched'], rd))
                         + f"; raw floor {', '.join(f'{k} {x * 100:.1f}' for k, x in rr[c]['raw'].items())}")
        L.append('')
    a0 = next((v for v in att.values() if v), None)
    if a0:
        L += ['## Attention per block (first recipe, mean over seeds)', '', '| block | temporal mean dt (s) | uniform dt | temporal entropy | temporal self w | spatial dist ratio | spatial entropy | spatial self w | per-head temporal mean dt | per-head spatial dist ratio |', '|' + '---|' * 10]
        for i in range(len(a0[0]['blocks'])):
            g = lambda br, k: np.mean([s['blocks'][i][br][k] for s in a0])
            ht = np.mean([s['blocks'][i]['temporal']['heads']['mean_dt_s'] for s in a0], 0) if 'heads' in a0[0]['blocks'][i]['temporal'] else []
            hs = np.mean([s['blocks'][i]['spatial']['heads']['dist_ratio'] for s in a0], 0) if 'heads' in a0[0]['blocks'][i]['spatial'] else []
            L.append(f"| {i + 1} | {g('temporal', 'mean_dt_s'):.2f} | {g('temporal', 'uniform_dt_s'):.2f} | {g('temporal', 'entropy'):.3f} | {g('temporal', 'self_w'):.3f} | "
                     f"{g('spatial', 'dist_ratio'):.3f} | {g('spatial', 'entropy'):.3f} | {g('spatial', 'self_w'):.3f} | {' '.join(f'{h:.2f}' for h in ht)} | {' '.join(f'{h:.2f}' for h in hs)} |")
        L.append('')
    out = ctx.numbers('representation.md'); open(out, 'w').write('\n'.join(L)); print(f'  -> {out}')


def draw(ctx):
    data = load_all(ctx.groups, load_npz, 'representation.npz'); task = load_all(ctx.groups, _json, 'layer_probe.json')
    att = load_all(ctx.groups, _json, 'attention_range.json'); raw = load_all(ctx.groups, _json, 'raw_probe.json')
    mont = load_all(ctx.groups, load_npz, 'montage_robustness.npz'); art = load_all(ctx.groups, _json, 'artifact_probe.json')
    fm = load_all(ctx.groups, _json, 'fm_probe.json'); ta = load_all(ctx.groups, _json, 'temporal_ablation.json')
    keep = lambda d: {r: v for r, v in d.items() if v}
    data, task, att, mont, art, ta = map(keep, (data, task, att, mont, art, ta))
    if data or task:
        draw_layers(ctx, data, task, raw, art, mont)
    if fm and task and any(fm.values()):
        draw_models(ctx, fm, task, raw)
    if data:
        draw_structure(ctx, data)
    if att or ta:
        draw_attention(ctx, att, ta)
    write_table(ctx, data, task, art, mont, fm, att)

