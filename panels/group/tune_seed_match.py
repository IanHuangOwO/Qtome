"""tune_seed_match: do independently trained backbones learn the same tunes? A slot's wave changes per patch (prior + the wave network's output),
so the slots are compared on their real waves per recording (pretrain panel slot_waves on each backbone first; the same recordings and windows for
every backbone): per recording the mean spectrum (phase-free) and the dominant wave (sign-free) of every slot, averaged over the recordings, and every
pair of the --group backbones is matched one-to-one (Hungarian) on the spectral similarity (panels/shared/slot_match). Chance = the same match with
the slots of one backbone permuted independently in every recording. -> tune_seed_match.png (matching matrix, matched similarity against chance,
peak frequency of matched slots and, with the slot_labels numbers, their topography similarity and maps), tune_seed_match_gallery.png (spectra and dominant waves of every
slot, most reproducible first). Needs >= 2 groups; --head is not used. Numbers: tune_seed_match.npz."""
import itertools
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from IO.config import CHOIR_OUTPUT
from panels.core.numbers import load_npz, save_npz
from panels.shared.tune_dictionary import FS
from panels.shared.slot_match import load_waves, match, mean_spectrum, null_matched, per_recording

PRESETS = {'standard'}
COLORS = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#9a5fd0')   # one per group, in order


def add_args(flags):
    flags.add('--null-draws', type=int, default=100, help='tune_seed_match: per-recording slot permutations for the chance level')
    flags.add('--gallery', type=int, default=0, help='tune_seed_match: slots in the gallery (0 = all)')
    flags.add('--wave-datasets', nargs='+', default=['TUAR', 'TUEV', 'CHB_MIT', 'PhysionetMI'], help='tune_seed_match: the datasets of the slot_waves numbers')


def aligned_topographies(groups):
    """The tune topographies of the groups' backbones (their slot_labels numbers, run the panel on each first) on the channels all of them
    share, common-average referenced and unit length -> (topo [group, tune, channel], channels, coords), or None if one backbone has no
    slot_labels numbers."""
    zs = []
    for bb in groups.values():
        path = f'{CHOIR_OUTPUT}/{bb}/pretrain/analysis/slot_labels.npz'
        if not os.path.exists(path):
            return None
        zs.append(load_npz(path))
    common = [c for c in zs[0]['channels'] if all(c in z['channels'] for z in zs)]
    topo = []
    for z in zs:
        t = z['topo'][:, [list(z['channels']).index(c) for c in common]]
        t = t - t.mean(1, keepdims=True)
        topo.append(t / np.linalg.norm(t, axis=1, keepdims=True))
    coords = zs[0]['coords'][[list(zs[0]['channels']).index(c) for c in common]]
    return np.stack(topo), np.array(common), coords


def compute(ctx):
    names = list(ctx.groups)
    if len(names) < 2:
        print('tune_seed_match: skipped, it needs at least two --group backbones (seeds of one recipe)')
        return
    W = {g: load_waves(bb, ctx.args.wave_datasets) for g, bb in ctx.groups.items()}
    dsets = [d for d in ctx.args.wave_datasets if all(d in W[g] for g in names)]
    if not dsets:
        print('  no slot_waves numbers common to every backbone: run --panel slot_waves on each first'); return
    spec, freqs = zip(*[mean_spectrum(W[g], dsets) for g in names]); spec = np.stack(spec); freqs = freqs[0]
    shape = np.stack([np.concatenate([W[g][d]['shape'] for d in dsets]) for g in names])              # [group, R, K, L]
    rng = np.random.default_rng(0); n = spec.shape[1]
    out = dict(groups=np.array(names), datasets=np.array(dsets), spec=spec, freqs=freqs, freq=freqs[spec.argmax(-1)], shape=shape)
    nulls = []
    for a, b in itertools.combinations(range(len(names)), 2):
        sp, sh = per_recording(W[names[a]], W[names[b]], dsets)
        S, Sh = sp.mean(0), sh.mean(0); r, c, m = match(S)
        nulls.append(null_matched(sp, ctx.args.null_draws, rng))
        out.update({f'S_{a}_{b}': S, f'Sshape_{a}_{b}': Sh, f'rows_{a}_{b}': r, f'cols_{a}_{b}': c, f'matched_{a}_{b}': m,
                    f'matched_shape_{a}_{b}': Sh[r, c], f'rec_sd_{a}_{b}': sp[:, r, c].std(0)})
        print(f"  {names[a]} vs {names[b]} ({sp.shape[0]} recordings): matched spectral similarity mean {m.mean():.2f} (min {m.min():.2f}); shape |cos| of the same pairs mean {Sh[r, c].mean():.2f}; chance mean {nulls[-1].mean():.2f}, 99th percentile {np.percentile(nulls[-1], 99):.2f}")
    out['null'] = np.concatenate(nulls)
    topo = aligned_topographies(ctx.groups)
    if topo is None:
        print('  (no slot_labels numbers for every backbone: topographies not compared; run --panel slot_labels on each first)')
    else:
        out.update(topo=topo[0], topo_channels=topo[1], topo_coords=topo[2])
        for a, b in itertools.combinations(range(len(names)), 2):
            St = np.abs(topo[0][a] @ topo[0][b].T)                                     # sign-free topography similarity
            r, c = out[f'rows_{a}_{b}'], out[f'cols_{a}_{b}']
            out[f'topo_S_{a}_{b}'] = St
            other = St[~np.isin(np.arange(St.size).reshape(St.shape), r * St.shape[1] + c)]
            print(f"  {names[a]} vs {names[b]}: topography |cos| of matched slots mean {St[r, c].mean():.2f}; unmatched pairs: mean {other.mean():.2f}, "
                  f"95th percentile {np.percentile(other, 95):.2f}, {len(topo[1])} shared channels")
    out['gallery'] = np.array(ctx.args.gallery)
    save_npz(ctx.numbers('tune_seed_match.npz'), **out)


def draw(ctx):
    if not os.path.exists(ctx.numbers('tune_seed_match.npz')):
        return
    z = load_npz(ctx.numbers('tune_seed_match.npz'))
    names = [str(g) for g in z['groups']]
    pairs = list(itertools.combinations(range(len(names)), 2))
    null = z['null']
    n = z['spec'].shape[1]
    others = [g for g in range(1, len(names))]
    ref_match = {}
    for g in others:
        r, c = z[f'rows_0_{g}'], z[f'cols_0_{g}']
        ref_match[g] = (dict(zip(r.tolist(), c.tolist())), dict(zip(r.tolist(), z[f'matched_0_{g}'].tolist())))
    worst = np.array([min(ref_match[g][1][i] for g in others) for i in range(n)])
    order = np.argsort(-worst)                                            # most reproducible first
    topo = 'topo' in z
    ncol = max(len(pairs), 3); fig = plt.figure(figsize=(5.3 * ncol + (4.6 if topo else 0), 10.4))
    gs = fig.add_gridspec(2, ncol + (1 if topo else 0), width_ratios=[1] * ncol + ([0.85] if topo else []))
    for k, (a, b) in enumerate(pairs):                                   # (a) the matching matrix of every pair, reordered
        axk = fig.add_subplot(gs[0, k]); S, r, c = z[f'S_{a}_{b}'], z[f'rows_{a}_{b}'], z[f'cols_{a}_{b}']
        o = np.argsort(-z[f'matched_{a}_{b}'])
        im = axk.imshow(S[np.ix_(r[o], c[o])], vmin=0, vmax=1, cmap='magma')
        axk.set_xlabel(f'{names[b]} slots (matched order)'); axk.set_ylabel(f'{names[a]} slots (matched order)')
        axk.set_title(f'(a{k + 1}) spectral similarity, {names[a]} vs {names[b]}', fontsize=9, fontweight='bold'); fig.colorbar(im, ax=axk, fraction=0.046)
    ax2, ax3, ax4 = (fig.add_subplot(gs[1, k]) for k in range(3))
    ax2.axhspan(0, np.percentile(null, 99), color='#cccccc', alpha=0.6, label='chance: slots permuted per recording (99th percentile)')
    for k, (a, b) in enumerate(pairs):                                   # (b) sorted matched similarity per pair
        m = np.sort(z[f'matched_{a}_{b}'])[::-1]
        ax2.plot(range(1, n + 1), m, 'o-', ms=3, color=COLORS[k % len(COLORS)],
                 label=f'{names[a]} vs {names[b]}: mean {m.mean():.2f}, min {m.min():.2f}')
    ax2.set_xlabel('slot (most to least similar match)'); ax2.set_ylabel('matched spectral similarity'); ax2.set_ylim(0.5, 1.02)
    ax2.legend(fontsize=7, loc='lower left')
    ax2.set_title('(b) every slot against its one-to-one match', fontsize=9, fontweight='bold')
    for k, (a, b) in enumerate(pairs):                                   # (c) peak frequency of matched slots
        r, c = z[f'rows_{a}_{b}'], z[f'cols_{a}_{b}']
        ax3.scatter(z['freq'][a][r], z['freq'][b][c], s=18, color=COLORS[k % len(COLORS)], alpha=0.8,
                    label=f'{names[a]} vs {names[b]}')
    lim = max(float(z['freq'].max()), 1.0) * 1.05
    ax3.plot([0, lim], [0, lim], 'k:', lw=0.8)
    ax3.set_xlabel('peak frequency of a slot (Hz)'); ax3.set_ylabel('peak frequency of its match (Hz)')
    ax3.set_title('(c) matched slots sit at the same frequency', fontsize=9, fontweight='bold'); ax3.legend(fontsize=7)
    if topo:
        _topo_scatter(ax4, z, names, pairs)
        _topo_maps(fig, gs[:, ncol], z, names, order[:8])                # (e) on the right, both rows
    else:
        ax4.axis('off'); ax4.text(0.5, 0.5, 'no slot_labels numbers on every backbone:\ntopographies not compared', ha='center', va='center', fontsize=9)
    fig.suptitle('Do independently trained backbones learn the same tunes? (spectrum, frequency and scalp location of matched slots)', fontweight='bold')
    out = ctx.figure('tune_seed_match.png')
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)
    print(f'  -> {out}')

    # gallery: the reference group's slots matched best in every other group: mean spectrum (dB) and, per recording-averaged view, the dominant wave of the first recording
    top = order[:int(z['gallery']) or n]
    cols = 8; rows = int(np.ceil(len(top) / cols)); f = z['freqs']; t = np.arange(z['shape'].shape[-1]) / FS * 1000
    fig, axes = plt.subplots(2 * rows, cols, figsize=(3.4 * cols, 3.6 * rows), squeeze=False)
    for k, i in enumerate(top):
        axs, axw = axes[2 * (k // cols), k % cols], axes[2 * (k // cols) + 1, k % cols]
        idx = {0: i, **{g: ref_match[g][0][i] for g in others}}
        ref = z['shape'][0][0][i]
        for g, j in idx.items():
            sp = z['spec'][g][j]; axs.plot(f, 10 * np.log10(sp / sp.max() + 1e-6), color=COLORS[g % len(COLORS)], lw=1.2 if g else 1.6, label=names[g])
            w = z['shape'][g][0][j]; axw.plot(t, w * (1.0 if ref @ w >= 0 else -1.0), color=COLORS[g % len(COLORS)], lw=1.1 if g else 1.5)
        axs.set_ylim(-30, 2); axs.set_xlim(0, 100); axs.tick_params(labelsize=6)
        axs.set_title(f'slot {i}: {z["freq"][0][i]:.0f} Hz, worst match {worst[i]:.2f}', fontsize=8)
        axw.set_yticks([]); axw.tick_params(labelsize=6); axw.set_xlabel('ms (dominant wave, first recording)', fontsize=6)
    for k in range(len(top), rows * cols):
        axes[2 * (k // cols), k % cols].axis('off'); axes[2 * (k // cols) + 1, k % cols].axis('off')
    axes[0, 0].legend(fontsize=6, loc='upper right')
    fig.suptitle(f'Every slot of {names[0]} (most reproducible first) and its matches: mean spectrum over the recordings (dB, Hz) and dominant wave (sign-aligned)', fontweight='bold')
    out = ctx.figure('tune_seed_match_gallery.png')
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)
    print(f'  -> {out}')


def _topo_scatter(ax, z, names, pairs):
    """(d) spectral against topography similarity of every matched slot, against the unmatched pairs' topography similarity."""
    allnull = np.concatenate([z[f'topo_S_{a}_{b}'][~np.isin(np.arange(z[f'topo_S_{a}_{b}'].size).reshape(z[f'topo_S_{a}_{b}'].shape),
                              z[f'rows_{a}_{b}'] * z[f'topo_S_{a}_{b}'].shape[1] + z[f'cols_{a}_{b}'])] for a, b in pairs])
    ax.axhspan(0, float(np.mean(allnull)), color='#cccccc', alpha=0.6, label=f'unmatched slot pairs: mean {np.mean(allnull):.2f}')
    ax.axhline(np.percentile(allnull, 95), color='#888888', ls=':', lw=1, label=f'unmatched pairs, 95th percentile {np.percentile(allnull, 95):.2f}')
    hit = []
    for k, (a, b) in enumerate(pairs):
        r, c, St = z[f'rows_{a}_{b}'], z[f'cols_{a}_{b}'], z[f'topo_S_{a}_{b}']
        ax.scatter(z[f'matched_{a}_{b}'], St[r, c], s=22, color=COLORS[k % len(COLORS)], alpha=0.85, label=f'{names[a]} vs {names[b]}')
        rank = np.array([int((St[i] > St[i, j]).sum()) + 1 for i, j in zip(r, c)])   # is the matched slot also the closest topography?
        hit.append(f'{names[a]}-{names[b]} {int((rank == 1).sum())}/{len(rank)}')
    ax.set_xlabel('spectral similarity of the matched slots'); ax.set_ylabel('topography similarity (|cosine|, sign-free)')
    ax.set_xlim(0.5, 1.02); ax.set_ylim(0, 1.02); ax.legend(fontsize=7, loc='lower left')
    ax.set_title('(d) do matched slots sit at the same place on the scalp?\n'
                 f'matched slot = closest topography (chance 1/{z["spec"].shape[1]}):\n' + ', '.join(hit), fontsize=8, fontweight='bold')


def _topo_maps(fig, cell, z, names, top):
    """(e) the topographies of the most reproducible slots of the first group (rows) and of their matches (columns = groups)."""
    from panels.kit.topomap import build_triangulation, draw_topomap, project_coords_2d
    pos2d = project_coords_2d(z['topo_coords']); tri = build_triangulation(pos2d); G = len(names)
    sub = cell.subgridspec(len(top), G, hspace=0.25, wspace=0.05)
    for row, i in enumerate(top):
        idx = {0: i, **{g: int(z[f'cols_0_{g}'][list(z[f'rows_0_{g}']).index(i)]) for g in range(1, G)}}
        for g in range(G):
            axt = fig.add_subplot(sub[row, g]); v = z['topo'][g][idx[g]]
            if g and float(z['topo'][0][i] @ v) < 0:
                v = -v                                                    # sign for display only: as the reference slot
            draw_topomap(axt, pos2d, v, cmap='RdBu_r', vmin=-np.abs(v).max(), vmax=np.abs(v).max(), triang=tri)
            if row == 0:
                axt.set_title(f'(e) {names[g]}' if g == 0 else names[g], fontsize=8, fontweight='bold' if g == 0 else 'normal')
            if g == 0:
                axt.set_ylabel(f'slot {i}\n{z["freq"][0][i]:.0f} Hz', rotation=0, ha='right', va='center', fontsize=7)
            else:
                axt.text(0.5, -0.02, f'|cos| {abs(float(z["topo"][0][i] @ z["topo"][g][idx[g]])):.2f}', transform=axt.transAxes, ha='center', va='top', fontsize=6)
