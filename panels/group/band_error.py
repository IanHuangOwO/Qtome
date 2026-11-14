"""band_error (group): the backbone's reconstruction error per frequency band and finetune dataset, mean +- SE over the seeds of each recipe -> reconstruction/band_error.png and .md
(numbers of the pretrain panel band_error, run on each backbone first; its docstring has the definition). Heatmaps, datasets x bands, each with an 'all bands' column (the mean of the bands) and an
'all datasets' row (the mean of the datasets): relative error (lower is better), predicted / true power (1 = right) and the band's share of the dataset's power (where the information is)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.pretrain.band_error import BANDS
from panels.shared.groups import load_all, mean_se

PRESETS = {'standard'}


def compute(ctx):
    pass


FLOOR = 1e-3                                                                          # a band holding under 0.1% of a recording's power is left out (the data are filtered there; a ratio of two near-zeros means nothing)


def _table(z, key):
    """-> [datasets + all, bands + all] per seed: mean over recordings (bands under FLOOR of a recording's power left out), then the all-bands column and all-datasets row (means of what is left)."""
    ds = [str(d) for d in z['datasets']]
    per = np.array([np.nanmean(np.where(z[f'{d}__share'] >= FLOOR, z[f'{d}__{key}'], np.nan), 0) if key != 'share' else np.mean(z[f'{d}__share'], 0) for d in ds])       # [D, B]
    t = np.concatenate([per, np.nanmean(per, 1, keepdims=True)], 1)
    return np.concatenate([t, np.nanmean(t, 0, keepdims=True)], 0)


def draw(ctx):
    data = load_all(ctx.groups, load_npz, 'band_error.npz')
    if not data:
        print('  no band_error numbers: run the pretrain panel band_error on each backbone'); return
    for r, v in data.items():
        ds = [str(d) for d in v[0]['datasets']]; bands = [str(b) for b in v[0]['bands']]
        ok = [s for s in v if [str(d) for d in s['datasets']] == ds]
        spec = (('err', 'relative error |X^ - X|^2 / |X|^2 (lower is better)', 'viridis_r', None), ('pow', 'predicted / true power (1 = right)', 'coolwarm', 1.0), ('share', 'share of the dataset\'s power', 'magma_r', None))
        fig, ax = plt.subplots(1, 2, figsize=(7.2 * 2, 0.45 * (len(ds) + 1) + 2.8)); L = []
        for i_, (key, title, cmap, mid) in enumerate(spec):
            mu, se = mean_se([_table(s, key) for s in ok]); a = ax[i_] if i_ < 2 else None      # the share of power is in the table only
            if a is not None:
                if mid:
                    im = a.imshow(mu, cmap=cmap, vmin=1 - max(0.5, np.abs(mu - 1).max()), vmax=1 + max(0.5, np.abs(mu - 1).max()), aspect='auto')
                else:
                    im = a.imshow(mu, cmap=cmap, aspect='auto')
                for i in range(mu.shape[0]):
                    for j in range(mu.shape[1]):
                        a.text(j, i, f'{mu[i, j]:.2f}', ha='center', va='center', fontsize=7, color='w' if im.norm(mu[i, j]) > 0.6 else 'k')
                a.set_xticks(range(len(bands) + 1)); a.set_xticklabels(bands + ['all bands'], rotation=30, ha='right', fontsize=8)
                a.set_yticks(range(len(ds) + 1)); a.set_yticklabels(ds + ['all datasets'], fontsize=8); a.set_title(title, fontsize=9)
                a.axvline(len(bands) - 0.5, color='w', lw=2); a.axhline(len(ds) - 0.5, color='w', lw=2); fig.colorbar(im, ax=a, fraction=0.04)
            L += [f'### {r}: {title} ({len(ok)} seeds; mean over recordings, ± SE over seeds)', '', '| dataset | ' + ' | '.join(bands + ['all bands']) + ' |', '|---|' + '---|' * (len(bands) + 1)]
            L += [f'| {name} | ' + ' | '.join(f'{mu[i, j]:.3f} ± {se[i, j]:.3f}' for j in range(mu.shape[1])) + ' |' for i, name in enumerate(ds + ['all datasets'])] + ['']
        fig.suptitle(f'{r}: reconstruction per frequency band, per finetune dataset (unmasked, the dataset\'s own channels; {len(ok)} seed(s))', fontsize=10)
        note = ('Bands (Hz): ' + ', '.join(f'{b} {lo}-{hi}' for b, (lo, hi) in BANDS.items()) + '. Delta starts at 1 Hz because the data are cut at 1 Hz in preprocessing; low and high gamma split the gamma range (30 Hz and above) at 70 Hz; 100 Hz is the cut of the preprocessing. The 50 / 60 Hz line and muscle activity fall in low gamma.\n'
                'Per recording: 5 s windows, z-scored, STFT 128 samples / hop 32 (200 Hz), power summed inside each band. Relative error = sum |X^ - X|^2 / sum |X|^2 over the band (0 = exact, 1 = as bad as predicting nothing); '
                'predicted / true power = sum |X^|^2 / sum |X|^2 (1 = right power, under 1 = the band is damped); share (table only) = the band\'s part of the dataset\'s total power.\n'
                'Unmasked: the backbone encodes the dataset\'s own channels and decodes them again. A band holding under 0.1% of a recording\'s power is left out (blank cell). All bands / all datasets = plain means of the cells shown.')
        fig.text(0.01, 0.005, note, fontsize=7.5, va='bottom', ha='left'); fig.tight_layout(rect=(0, 0.12, 1, 0.95)); out = ctx.figure('reconstruction', 'band_error.png'); fig.savefig(out, dpi=120); plt.close(fig)
        open(ctx.numbers('reconstruction', 'band_error.md'), 'w').write('\n'.join(L) + '\nBands in Hz: delta 1-4, theta 4-8, alpha 8-13, beta 13-30, low gamma 30-70, high gamma 70-100. All bands / all datasets = plain means of the cells shown; a band with under 0.1% of a recording power is left out of that recording (blank = filtered away in the data).\n'); print('\n'.join(L)); print(f'  -> {out}')
