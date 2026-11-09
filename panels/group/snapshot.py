"""snapshot (group): one real trial, the original and every seed's reconstruction on the same trial -> reconstruction/snapshot_<target>.png and snapshot.md
(numbers of the pretrain panel snapshot, run on each backbone first; only targets every backbone has are drawn). Four channels (Cz, C3, C4, Fz when present, else the first real channels), the
trial's valid samples; the table gives per seed the mean channel correlation and the squared error as a share of the trial's power (real channels, valid samples)."""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.groups import color_of, mean_se, numbers_path, recipes

PRESETS = {'standard'}
PREFER = ('Cz', 'C3', 'C4', 'Fz')


def compute(ctx):
    pass


def _metrics(raw, rec):
    real = raw.std(1) > 0; x, y = raw[real], rec[real]
    corr = np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(x, y)]); nmse = ((x - y) ** 2).mean() / (x ** 2).mean()
    return float(corr), float(nmse)


def draw(ctx):
    import json
    recs = recipes(ctx.groups); col = color_of(list(recs)); L = []
    members = [(r, g, bb) for r, v in recs.items() for g, bb in v]
    first = sorted(glob.glob(numbers_path(members[0][2], 'snapshot', '*.npz')))
    if not first:
        print('  no snapshot numbers: run the pretrain panel snapshot on each backbone'); return
    for path in first:
        name = os.path.basename(path)[:-4]; zs = {}
        for r, g, bb in members:
            p = numbers_path(bb, 'snapshot', name + '.npz')
            if os.path.exists(p):
                zs[(r, g)] = load_npz(p)
            else:
                print(f'  {g} ({bb}): no snapshot/{name}.npz; left out')
        if len(zs) < 1:
            continue
        z0 = next(iter(zs.values())); meta = json.loads(str(z0['meta'])); names = meta['channel_names']; v0, v1 = meta['valid_start'], meta['valid_end']
        raw = z0['raw_t'][0][:, v0:v1]; real = np.flatnonzero(raw.std(1) > 0)
        pick = [names.index(c) for c in PREFER if c in names and names.index(c) in real] or list(real[:4])
        pick = (pick + [c for c in real if c not in pick])[:4]; fs = float(json.loads(str(z0['cfg']))['preprocess_params'].get('sample_freq') or 200.0); t = np.arange(raw.shape[1]) / fs
        fig, ax = plt.subplots(len(pick), 1, figsize=(11, 1.9 * len(pick) + 1), sharex=True)
        for a, c in zip(np.atleast_1d(ax), pick):
            a.plot(t, raw[c], color='k', lw=1.0, label='original')
            for (r, g), z in zs.items():
                a.plot(t, z['recon_t'][0][c, v0:v1], color=col[r], lw=0.8, alpha=0.75, label=f'{g}')
            a.set_ylabel(names[c], fontsize=9)
        np.atleast_1d(ax)[0].legend(ncol=len(zs) + 1, fontsize=7, loc='upper right'); np.atleast_1d(ax)[-1].set_xlabel('time (s)')
        fig.suptitle(f'{name}: original and reconstruction of every seed (per-trial z-scored signal)', fontsize=10); fig.tight_layout()
        out = ctx.figure('reconstruction', f'snapshot_{name}.png'); fig.savefig(out, dpi=120); plt.close(fig); print(f'  -> {out}')
        L += [f'### {name}', '', '| recipe | seeds | channel correlation | error / power |', '|---|---|---|---|']
        for r in recs:
            m = [_metrics(z['raw_t'][0][:, v0:v1], z['recon_t'][0][:, v0:v1]) for (rr, g), z in zs.items() if rr == r]
            if m:
                a = np.array(m); cm, cs = mean_se(a[:, 0:1]); nm, ns = mean_se(a[:, 1:2])
                L.append(f'| {r} | {len(m)} | {cm[0]:.3f} ± {cs[0]:.3f} | {nm[0]:.3f} ± {ns[0]:.3f} |')
        L.append('')
    open(ctx.numbers('reconstruction', 'snapshot.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
