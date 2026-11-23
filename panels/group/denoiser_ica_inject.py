"""denoiser_ica_inject (group): noise we add ourselves, so the clean signal and the noise are known -> denoise/injected/inject_denoise_<dataset>.png and denoise/denoiser_ica_inject.md, from the pretrain
panel denoiser_ica_inject on each backbone (one numbers file per dataset). Per method: signal kept s and noise left a (regression of the output on the clean windows and the added noise; raw = 1 / 1), noise removed 1 - a,
SNR change 20 log10(s / a) in dB. Mean over recordings per seed, SE over seeds (0 with one seed)."""
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.methods import current
from panels.shared.groups import align_methods, describe, load_all, mean_se
from panels.shared.noise import COLORS
from panels.shared.synth import NOISE, SHOW, TITLE

PRESETS = {'standard'}
DATASETS = ('PhysionetMI', 'CHB_MIT')
MARK = {'ICLabel': 'D', 'ASR 5': '*'}
HOW = ('How the noise is made and added. Clean windows x are the dataset\'s own windows (one scale each). eye = a blink (Hann bump, 0.16 s wide at half height) on the measured blink map plus a horizontal saccade (tanh step, 0.25 of the blink, random side) on the measured saccade map, both high-passed at 0.5 Hz like the cached data (measured on SPIS eyes-open EEG without ICA, card 2026-11-20-eye-injection), in 20% of the windows, blink and saccade also scored apart; '
       'muscle = measured on TUAR muscle annotations without ICA (card 2026-11-22-muscle-injection): one of 76 recordings\' excess-power maps per recording, flat 20-90 Hz noise with the measured shared part (channel correlation 0.37), over a measured event duration (median 4.2 s); electrode = the textbook pop on one random channel, decaying over 0.3 s, random sign; '
       'line = one measured strong-line recording\'s per-channel amplitude and phase at its 50 or 60 Hz per recording, without its common mode (average referencing cancels it), with its measured slow drift. n is scaled per window so that the scored quantity (frontal 1-10 Hz power, 20-90 Hz power, squared peak of the popped channel against its nearest neighbour) is the stated dB over the clean window\'s; '
       'line: its power is the stated dB minus 18 relative to the clean window\'s total power (about 0.02 / 0.03 / 0.05 / 0.09 / 0.20 of the noisy window at 1 / 3 / 5 / 8 / 12 dB). Every method runs on x + n only; since x and n are known, the output c is regressed on them (c ~ s x + a n): s = signal kept, a = noise left. '
       'eye_edn / muscle_edn = EEGdenoiseNet\'s held-out EOG / EMG segments (3000-3399; the noise DeepSeparator and 1D-ResCNN were trained on), 2 s at 256 Hz resampled and overlap-added to the window: EOG on the measured blink map in the same 20% of windows, EMG on a measured TUAR muscle map with the measured channel correlation, the whole window; scored like eye / muscle. '
       'SNR change = 20 log10(s / a): 0 = no change, higher = cleaner. notch 50/60 = the line-noise reference (this panel only). Caveat: x carries the dataset\'s own noise, which counts as signal.')


def compute(ctx):
    pass


def snr(s, a):
    return 20 * np.log10(np.maximum(s, 1e-2) / np.maximum(a, 1e-2))


def save(fig, ctx, ds, shown, right=1.0):
    fig.tight_layout(rect=describe(fig, shown, top=0.2)[:2] + (right, 0.9)); out = ctx.figure('denoise', 'injected', f'inject_denoise_{ds}.png'); fig.savefig(out, dpi=110); plt.close(fig); print(f'  -> {out}')


def draw(ctx):
    L = []
    for ds in DATASETS:
        v = [x for x in load_all(ctx.groups, load_npz, f'denoiser_ica_inject_{ds}.npz').values()]
        v = [s for seeds in v for s in seeds]
        v = align_methods(v, ('signal', 'left', 'rrmse', 'blink_left', 'step_left')) if v else v
        if not v:
            print(f'  no denoiser_ica_inject_{ds} numbers'); continue
        methods = [str(m) for m in v[0]['methods']]; levels = [float(x) for x in v[0]['levels']]; shown = [m for m in current(methods) if m != 'raw']; nrec = len(v[0][f'{NOISE[0]}__{levels[0]:g}__signal'])
        get = lambda kind, db_, k: np.array([np.nanmean(s[f'{kind}__{db_:g}__{k}'], 0) for s in v])           # [seeds, methods]
        col = lambda m: COLORS.get(m, '#888888'); mid = levels[len(levels) // 2]
        kinds = [k for k in SHOW if all(f'{k}__{levels[0]:g}__signal' in s for s in v)]     # kinds every seed has (the EEGdenoiseNet ones since 2026-11-23)
        L += [f'### {ds} ({len(v)} seeds, {nrec} recordings): signal kept | noise left | SNR change (dB, 0 = no change, higher = cleaner) | rrmse', '']
        for kind in kinds:
            for db_ in levels:
                s_, a_, rm = get(kind, db_, 'signal'), get(kind, db_, 'left'), get(kind, db_, 'rrmse'); d = np.array([snr(s_[k], a_[k]) for k in range(len(s_))]); m_, se_ = mean_se(d)
                parts = f'{kind}__{db_:g}__blink_left' in v[0]; pb, ps = (get(kind, db_, 'blink_left'), get(kind, db_, 'step_left')) if parts else (None, None)
                L += [f'#### {kind} at {db_:g} dB over clean', '', '| method | signal kept | noise left | SNR change (dB) | rrmse |' + (' blink left | step left |' if parts else ''), '|---|---|---|---|---|' + ('---|---|' if parts else '')]
                L += [f'| {m} | {s_[:, methods.index(m)].mean():.2f} | {a_[:, methods.index(m)].mean():.2f} | {m_[methods.index(m)]:+.1f} ({se_[methods.index(m)]:.1f}) | {rm[:, methods.index(m)].mean():.2f} |' + (f' {pb[:, methods.index(m)].mean():.2f} | {ps[:, methods.index(m)].mean():.2f} |' if parts else '') for m in shown] + ['']
        # one figure per dataset, a column per noise kind: SNR change, and the trade-off over the strengths
        fig, ax = plt.subplots(3, len(kinds), figsize=(4.2 * len(kinds) + 2, 11.6), squeeze=False)
        for c, kind in enumerate(kinds):
            for m in shown:
                i = methods.index(m); sg = [get(kind, d, 'signal')[:, i].mean() for d in levels]; lf = [get(kind, d, 'left')[:, i].mean() for d in levels]
                ax[0, c].plot(levels, [np.mean([snr(get(kind, d, 'signal')[k, i], get(kind, d, 'left')[k, i]) for k in range(len(v))]) for d in levels], marker=MARK.get(m, 'o'), color=col(m), lw=1.4, ms=6, label=m)
                x_ = [1 - a for a in lf]; ax[1, c].plot(x_, sg, color=col(m), lw=.8, alpha=.6); ax[1, c].scatter(x_, sg, color=col(m), marker=MARK.get(m, 'o'), s=[20 + 12 * k for k in range(len(levels))], zorder=3)
            ax[1, c].scatter([0], [1], color='k', marker='s', s=50, label='raw (input)'); ax[1, c].scatter([1], [1], color='none', edgecolor='k', marker='*', s=120, label='ideal'); ax[1, c].plot([0, 1], [1, 0], color='#bbbbbb', lw=1, ls='--', zorder=0)
            ax[1, c].axvline(1, color='k', lw=.4, ls=':'); ax[1, c].axhline(1, color='k', lw=.4, ls=':'); ax[1, c].set_xlabel('noise removed (1 - noise left)')
            ax[0, c].axhline(0, color='k', lw=.6)
            ax[0, c].set_title(TITLE[kind], fontsize=8, fontweight='bold'); ax[0, c].set_xlabel('injected noise (dB over the clean window)'); ax[0, c].set_xticks(levels)
            if c == 0:
                for r, t in enumerate(('SNR change (dB)', 'signal kept (1 = all)')):
                    ax[r, c].set_ylabel(t)
        for c, kind in enumerate(kinds):
            m_, se_ = mean_se(get(kind, mid, 'left')); ax[2, c].bar(range(len(shown)), [m_[methods.index(m)] for m in shown], color=[col(m) for m in shown], yerr=[se_[methods.index(m)] for m in shown], error_kw=dict(lw=.7))
            ax[2, c].axhline(1, color='k', lw=.6, ls=':'); ax[2, c].axhline(0, color='k', lw=.5); ax[2, c].set_xticks(range(len(shown))); ax[2, c].set_xticklabels(shown, rotation=45, ha='right', fontsize=7)
            if c == 0:
                ax[2, c].set_ylabel(f'noise left at {mid:g} dB (1 = raw)')
        fig.suptitle(textwrap.fill(f'{ds}, injected noise. Top: SNR change, 20 log10(signal kept / noise left), higher is better, 0 = the input; bottom: trade-off, signal kept against noise removed (ideal = top right, raw = top left, dashed = removing at random; '
                     f'a path over the strengths {", ".join(f"{d:g}" for d in levels)} dB, bigger dot = stronger noise); third row: noise left at the middle strength (lower is better; the dotted line is the input)', 230) + '\n' + textwrap.fill(HOW, 230), fontsize=8)
        h0, l0 = ax[0, 0].get_legend_handles_labels(); h1, l1 = ax[1, 0].get_legend_handles_labels(); fig.legend(h0 + h1, l0 + l1, fontsize=8, loc='center right'); save(fig, ctx, ds, shown, 0.88)
    if L:
        open(ctx.numbers('denoise', 'denoiser_ica_inject.md'), 'w').write('\n'.join(L) + '\n')
