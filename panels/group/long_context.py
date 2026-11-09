"""long_context (group): masked reconstruction MSE on inputs 1x, 2x and 4x the 5 s training window, mean +- SE over the seeds of each recipe -> reconstruction/long_context.png and .md
(numbers of the pretrain panel long_context, run on each backbone first). Per mask kind, MSE at 5 / 10 / 20 s and the ratio against 5 s (a backbone whose time position generalises stays near 1)."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.shared.groups import color_of, load_all, mean_se

PRESETS = {'standard'}
LENGTHS = ('5s', '10s', '20s')


def compute(ctx):
    pass                                                                              # numbers are the pretrain panel's; the table and figure are made in draw


def draw(ctx):
    data = load_all(ctx.groups, lambda p: json.load(open(p)), 'long_context.json')
    if not data:
        print('  no long_context numbers: run the pretrain panel long_context on each backbone'); return
    kinds = [k for k in next(iter(data.values()))[0]['5s']['masked_mse']]; col = color_of(list(data))
    fig, ax = plt.subplots(1, len(kinds), figsize=(4.6 * len(kinds), 4.2), sharey=False)
    L = ['| recipe (seeds) | mask | ' + ' | '.join(f'MSE {k}' for k in LENGTHS) + ' | ratio 10 s / 5 s | ratio 20 s / 5 s |', '|---|---|---|---|---|---|---|']
    for a, kind in zip(np.atleast_1d(ax), kinds):
        for r, v in data.items():
            m = np.array([[s[k]['masked_mse'][kind] for k in LENGTHS] for s in v]); mu, se = mean_se(m); rat = m / m[:, :1]
            a.errorbar(np.arange(3), mu, yerr=se, marker='o', color=col[r], label=f'{r} (n={len(v)})', capsize=2)
            rmu, rse = mean_se(rat)
            L.append(f'| {r} ({len(v)}) | {kind} | ' + ' | '.join(f'{mu[i]:.4f} ± {se[i]:.4f}' for i in range(3)) + f' | {rmu[1]:.2f} ± {rse[1]:.2f} | {rmu[2]:.2f} ± {rse[2]:.2f} |')
        a.set_xticks(range(3)); a.set_xticklabels(LENGTHS); a.set_title(kind); a.set_xlabel('input length'); a.set_ylabel('masked MSE')
    np.atleast_1d(ax)[0].legend(fontsize=8)
    fig.suptitle('Long-input reconstruction: masked MSE at 1x, 2x and 4x the 5 s training window (mean +- SE over seeds)', fontsize=10)
    fig.tight_layout(); out = ctx.figure('reconstruction', 'long_context.png'); fig.savefig(out, dpi=130); plt.close(fig)
    open(ctx.numbers('reconstruction', 'long_context.md'), 'w').write('\n'.join(L) + '\n\nMasked MSE on held-out continuous recordings, mean ± SE over seeds; ratio = each seed against its own 5 s MSE.\n'); print('\n'.join(L)); print(f'  -> {out}')
