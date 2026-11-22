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
from panels.shared.synth import NOISE, TITLE

PRESETS = {'standard'}
DATASETS = ('PhysionetMI', 'CHB_MIT')
MARK = {'ICLabel': 'D', 'backbone64': '^', 'ASR 5': '*'}
HOW = ('How the noise is made and added. Clean windows x are the dataset\'s own windows (one scale each). One noise shape n is drawn per window: eye = a blink (Hann bump, 0.16 s wide at half height) on the measured blink map plus a horizontal saccade (tanh step, 0.25 of the blink, random side) on the measured saccade map, both high-passed at 0.5 Hz like the cached data (maps, width and size measured on SPIS eyes-open EEG without ICA, card 2026-11-20-eye-injection), in 20% of the windows only, blink and saccade also scored apart (before 2026-11-20: 0.4 s Fpz bump plus an unfiltered half-size step, in every window); '
       'muscle = measured on TUAR muscle annotations without ICA (card 2026-11-22-muscle-injection): per window one of 76 recordings\' excess-power maps, flat 20-90 Hz noise with the measured shared part (channel correlation 0.37), over a measured event duration (median 4.2 s; before 2026-11-22: white 30-90 Hz noise on one temporal side under a 1 s bump); electrode = a pop on one random channel that decays over 0.3 s, random sign (the textbook electrode pop; a TUAR-measured shape was dropped 2026-11-22: its excess is mostly on every channel); '
       'line = a measured line noise (since 2026-11-20): per window a template recording\'s per-channel amplitude and phase at its 50 or 60 Hz, with its measured slow amplitude drift (card 2026-11-20-line-noise-map; before: a 60 Hz sine with random per-channel gain and phase). n is then scaled per window so that the quantity the noise is scored on (frontal 1-10 Hz power, 20-90 Hz power, squared peak of the popped channel against its nearest neighbour, '
       '59-61 Hz power) is the stated dB over the same quantity of the clean window (line, since 2026-11-20: the power of the line noise is the stated dB minus 13 relative to the total power of the clean window, a share of the noisy window of about 0.06 / 0.09 / 0.14 / 0.24 / 0.44 at 1 / 3 / 5 / 8 / 12 dB); the noisy window is x + n. Every method runs on x + n only. Since x and n are known, the output c is regressed on them (c ~ s x + a n): s = signal kept, a = noise left. '
       'SNR change = 20 log10(s / a): 0 = no change, higher = cleaner. Caveat: x carries whatever real noise the dataset has, and counts as signal.')


def compute(ctx):
    pass


def snr(s, a):
    return 20 * np.log10(np.maximum(s, 1e-2) / np.maximum(a, 1e-2))


def save(fig, ctx, ds, name, shown, right=1.0):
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
        L += [f'### {ds} ({len(v)} seeds, {nrec} recordings): signal kept | noise left | SNR change (dB, 0 = no change, higher = cleaner) | rrmse', '']
        for kind in NOISE:
            for db_ in levels:
                s_, a_, rm = get(kind, db_, 'signal'), get(kind, db_, 'left'), get(kind, db_, 'rrmse'); d = np.array([snr(s_[k], a_[k]) for k in range(len(s_))]); m_, se_ = mean_se(d)
                parts = f'{kind}__{db_:g}__blink_left' in v[0]; pb, ps = (get(kind, db_, 'blink_left'), get(kind, db_, 'step_left')) if parts else (None, None)
                L += [f'#### {kind} at {db_:g} dB over clean', '', '| method | signal kept | noise left | SNR change (dB) | rrmse |' + (' blink left | step left |' if parts else ''), '|---|---|---|---|---|' + ('---|---|' if parts else '')]
                L += [f'| {m} | {s_[:, methods.index(m)].mean():.2f} | {a_[:, methods.index(m)].mean():.2f} | {m_[methods.index(m)]:+.1f} ({se_[methods.index(m)]:.1f}) | {rm[:, methods.index(m)].mean():.2f} |' + (f' {pb[:, methods.index(m)].mean():.2f} | {ps[:, methods.index(m)].mean():.2f} |' if parts else '') for m in shown] + ['']
        # one figure per dataset, a column per noise kind: SNR change, and the trade-off over the strengths
        fig, ax = plt.subplots(3, len(NOISE), figsize=(4.2 * len(NOISE) + 2, 11.6), squeeze=False)
        for c, kind in enumerate(NOISE):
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
        for c, kind in enumerate(NOISE):
            m_, se_ = mean_se(get(kind, mid, 'left')); ax[2, c].bar(range(len(shown)), [m_[methods.index(m)] for m in shown], color=[col(m) for m in shown], yerr=[se_[methods.index(m)] for m in shown], error_kw=dict(lw=.7))
            ax[2, c].axhline(1, color='k', lw=.6, ls=':'); ax[2, c].axhline(0, color='k', lw=.5); ax[2, c].set_xticks(range(len(shown))); ax[2, c].set_xticklabels(shown, rotation=45, ha='right', fontsize=7)
            if c == 0:
                ax[2, c].set_ylabel(f'noise left at {mid:g} dB (1 = raw)')
        fig.suptitle(textwrap.fill(f'{ds}, injected noise. Top: SNR change, 20 log10(signal kept / noise left), higher is better, 0 = the input; bottom: trade-off, signal kept against noise removed (ideal = top right, raw = top left, dashed = removing at random; '
                     f'a path over the strengths {", ".join(f"{d:g}" for d in levels)} dB, bigger dot = stronger noise); third row: noise left at the middle strength (lower is better; the dotted line is the input)', 230) + '\n' + textwrap.fill(HOW, 230), fontsize=8)
        h0, l0 = ax[0, 0].get_legend_handles_labels(); h1, l1 = ax[1, 0].get_legend_handles_labels(); fig.legend(h0 + h1, l0 + l1, fontsize=8, loc='center right'); save(fig, ctx, ds, 'all', shown, 0.88)
    if L:
        open(ctx.numbers('denoise', 'denoiser_ica_inject.md'), 'w').write('\n'.join(L) + '\n')
