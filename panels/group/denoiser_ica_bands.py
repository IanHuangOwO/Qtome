"""denoiser_ica_bands (group): which bands does each denoiser take power from, on every dataset of the denoising analysis? -> denoise/removed_bands.png, from the pretrain panels denoiser_ica_events (TUAR and TUEV, per
annotation group) and denoiser_ica_bands (the datasets without annotations, one row 'all'). Share of the raw power removed per band (1 - power after / before), mean over recordings and seeds. Muscle should lose 30-45 Hz, eye
movement the low bands, brain activity nothing; backbone64 (the reconstruction alone) is the reference of the atom column."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.groups import describe, load_all

PRESETS = {'standard'}
BAND_METHODS = ('ICLabel', 'ASR 5', 'backbone64', 'atoms -artifacts', 'atoms -artifacts keep eye')
SPARE = ('spsw', 'gped', 'pled')


def compute(ctx):
    pass


def collect(groups, name):
    """-> {dataset: (group names, [seeds] arrays [recordings, methods, groups, 6])}, methods, bands."""
    data = {r: v for r, v in load_all(groups, load_npz, name).items() if v}
    if not data:
        return {}, None, None
    v = next(iter(data.values())); out = {}
    for ds in map(str, v[0]['datasets']):
        key = f'{ds}__removed'; gk = f'{ds}__groups'
        names = [str(g) for g in v[0][gk]] if gk in v[0] else ['all']
        out[ds] = (names, [s[key] for s in v if len(s[key])])
    return out, [str(m) for m in v[0]['methods']], [str(b) for b in v[0]['bands']]


def draw(ctx):
    ev, methods, bands = collect(ctx.groups, 'denoiser_ica_events.npz'); bd, m2, b2 = collect(ctx.groups, 'denoiser_ica_bands.npz')
    sets = {**ev, **bd}
    if not sets:
        print('  no denoiser_ica_events / denoiser_ica_bands numbers'); return
    methods = methods or m2; bands = bands or b2; ds_list = [d for d in sets if sets[d][1]]
    fig, ax = plt.subplots(len(ds_list), len(BAND_METHODS), figsize=(3.9 * len(BAND_METHODS), 1.2 * sum(max(len(sets[d][0]), 1.6) for d in ds_list) + 2.2), squeeze=False,
                           gridspec_kw=dict(height_ratios=[max(len(sets[d][0]), 1.6) for d in ds_list]))
    for r, ds in enumerate(ds_list):
        names, seeds = sets[ds]
        with np.errstate(all='ignore'):
            M = np.nanmean([np.nanmean(a, 0) for a in seeds], 0)                                    # [methods, groups, 6]
        for c, m in enumerate(BAND_METHODS):
            a = ax[r, c]; i = methods.index(m); im = a.imshow(M[i, :, :5], cmap='viridis', vmin=0, vmax=1, aspect='auto'); a.set_xticks(range(5)); a.set_xticklabels(bands[:5] if r == len(ds_list) - 1 else [], fontsize=8)
            a.set_yticks(range(len(names))); a.set_yticklabels(names if c == 0 else [], fontsize=8); a.set_title(m if r == 0 else '', fontsize=9)
            if c == 0:
                a.set_ylabel(ds, fontsize=9, fontweight='bold')
                for k, g in enumerate(names):
                    if g in SPARE:
                        a.get_yticklabels()[k].set_color('#1d7a42'); a.get_yticklabels()[k].set_fontweight('bold')
            for k in range(len(names)):
                for b in range(5):
                    if np.isfinite(M[i, k, b]):
                        a.text(b, k, f'{M[i, k, b]:.2f}', ha='center', va='center', fontsize=7, color='w' if M[i, k, b] < .6 else 'k')
    fig.suptitle('Share of raw power removed per band (Hz) on every dataset of the denoising analysis (TUAR and TUEV: per annotation group; the others: all windows). Brain activity should lose nothing, muscle 30-45 Hz,\n'
                 'eye movement the low bands; green = clinical events, to be spared; backbone64 = the reconstruction alone, the reference of the atom column', fontsize=9)
    fig.tight_layout(rect=describe(fig, [m for m in BAND_METHODS], top=0.1)); out = ctx.figure('denoise', 'removed_bands.png'); fig.savefig(out, dpi=110); plt.close(fig); print(f'  -> {out}')
