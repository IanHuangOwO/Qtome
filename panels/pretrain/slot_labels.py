"""slot_labels: what is each slot, in the language of EEG? Per slot: peak frequency and classical band, scalp topography, power spectrum
and ICLabel class probabilities (brain, muscle, eye, heart, line noise, channel noise, other) -> analysis/pretrain/slot_labels.png.

An tune is read as an ICA-style component x_c(t) = w_c s(t) on held-out dense-cap windows (>= --label-min-channels real channels, the
channels real in all of them): its topography w is the leading spatial mode of the tune's signed per-patch topography (strength
weighted, sign-free), its source s(t) is the tune's decoded content projected on w and overlap-added over the window. ICLabel's own three
features (topography, spectrum, autocorrelation) are computed from w and s with mne_icalabel's functions and fed to its network.
Approximations: the data are z-scored per trial, so the source is scaled by 10 as a stand-in for microvolts (ICLabel's spectrum feature
depends on level); windows are 2.75 s and concatenated; the topography is re-referenced to the common average. Read the classes as
a guide, not a verdict. Numbers: slot_labels.npz."""
import os

import mne
import numpy as np
import torch

from IO.channels import get_standard_coords, resolve_canonical_channels
from model.Choir.patches import overlap_add_patches
from panels.core.numbers import load_npz, save_npz
from panels.shared.tune_dictionary import BANDS, FS, band_of
from panels.shared.tune_readout import _signed_topo
from panels.shared.eval_windows import batches, eval_windows

PRESETS = {'standard'}
RECORDING_OK = True      # the held-out pool is read through IO's dataset, which applies the backbone's own normalisation; --label-dataset is not (refused below)
CLASSES = ('brain', 'muscle', 'eye', 'heart', 'line noise', 'channel noise', 'other')   # mne_icalabel's column order
CLASS_COLORS = ('#1baf7a', '#eb6834', '#2a78d6', '#9a5fd0', '#eda100', '#888888', '#cccccc')   # one per class, CLASSES order (also the snapshot gallery's bars)
AGREE_LEVELS = ('window', 'recording', 'dataset', 'seeds')   # the levels of the gallery's agreement columns (across datasets is one pooled number: only in the group figure)
UV = 10.0                      # shortcut: stand-in for microvolts per z-score unit (a typical EEG standard deviation)


def add_args(flags):
    flags.add('--label-windows', type=int, default=300, help='slot_labels: held-out dense-cap windows to read the tunes on')
    flags.add('--label-dataset', nargs='+', default=None, help='slot_labels: read the tunes on windows of these finetune datasets (each with its own channels, one numbers file each) instead of the held-out pretrain pool; numbers to slot_labels_<dataset>.npz')
    flags.add('--label-recs', type=int, default=8, help='slot_labels --label-dataset: recordings (spread out)')
    flags.add('--label-dataset-windows', type=int, default=40, help='slot_labels --label-dataset: random windows per recording')
    flags.add('--label-agreement', action='store_true', default=False, help='slot_labels --label-dataset: also label every slot on halves of windows, single windows and each recording (numbers for the group panel slot_labels, the agreement figure)')
    flags.add('--label-agreement-windows', type=int, default=60, help='slot_labels --label-agreement: windows whose two halves are labelled')
    flags.add('--label-seed-figure', action='store_true', default=False, help='slot_labels: also draw this one backbone\'s figure (default: numbers only; the group panel slot_gallery draws it)')
    flags.add('--label-min-channels', type=int, default=56, help='slot_labels: a window needs this many real channels')
    flags.add('--label-example-window', type=int, default=-1, help='slot_labels: the window whose source time courses the gallery draws (-1: the one with the most source power below 4 Hz, likely a blink)')


def select_windows(ctx):
    """The first --label-windows held-out windows with enough real channels -> (their batch indices in eval order, common channel slots)."""
    ds, idx = eval_windows(ctx.config, 4000)
    keep, common = [], None
    for ids, x, c, t, v in batches(ds, idx, bs=64):
        for k in range(len(ids)):
            if int(v[k].sum()) >= ctx.args.label_min_channels and len(keep) < ctx.args.label_windows:
                keep.append(ids[k]); common = v[k].clone() if common is None else common & v[k]
        if len(keep) >= ctx.args.label_windows:
            break
    return ds, keep, common


def _gain_map(out):
    """[G, C, S] per-patch gain map. One-gain bank: a. Hilbert-pair bank ('hilbert' / 'spectrum': (a, b) per channel): the channels'
    (a, b) points projected on their principal phase axis per patch and tune (the map at the patch's dominant phase)."""
    if not hasattr(out, 'amp_b'):
        return out.amp
    ab = torch.stack([out.amp, out.amp_b], -1)                                                      # [G, C, S, 2]
    u = torch.linalg.eigh(torch.einsum('gcsi,gcsj->gsij', ab, ab))[1][..., -1]                      # [G, S, 2] principal phase axis
    return torch.einsum('gcsi,gsi->gcs', ab, u)


@torch.no_grad()
def read_tunes(model, make_batches, slots, device):
    """Two passes over the windows. Pass 1: per tune, the strength-weighted second moment of the signed patch topography over the
    chosen channel slots -> its leading eigenvector w (the topography). Pass 2: the tune's content projected on w, overlap-added ->
    sources [S, windows * T] and the mean strength per tune."""
    S = model.n_tunes
    slots = torch.as_tensor(slots)
    cov = torch.zeros(S, len(slots), len(slots), dtype=torch.float64)
    strength, count = torch.zeros(S, dtype=torch.float64), 0
    for ids, x, coords, t, valid in make_batches():
        out = model.encode_tunes(x.to(device), coords.to(device), t.to(device), valid.to(device))
        topo = _signed_topo(_gain_map(out).transpose(1, 2))[..., slots.to(device)].double().cpu()      # [G, S, C*]
        h = out.h.double().cpu()                                                                    # [G, S]
        cov += torch.einsum('gs,gsc,gsd->scd', h ** 2, topo, topo)
        strength += h.sum(0); count += len(h)
    w = torch.linalg.eigh(cov)[1][..., -1]                                                          # [S, C*], unit
    w = (w * torch.sign(w[torch.arange(S), w.abs().argmax(1)])[:, None]).float()                    # sign: the largest entry positive
    sources = []                                                                                  # per window, so the agreement tests can cut them (halves, windows, recordings)
    for ids, x, coords, t, valid in make_batches():
        B, C, N, L = x.shape
        out = model.encode_tunes(x.to(device), coords.to(device), t.to(device), valid.to(device))
        contrib = model.tunes.decode(out.amp, out.waves)
        if hasattr(out, 'amp_b'):                                                                   # Hilbert-pair bank: a w + b H(w)
            contrib = contrib + out.amp_b[..., None] * out.waves_sin[:, None]
        contrib = contrib[:, slots.to(device)]                                                      # [G, C*, S, L]
        src = torch.einsum('gcsl,sc->gsl', contrib, w.to(device)).reshape(B, N, S, L).permute(0, 2, 1, 3)   # [B, S, N, L]
        sources.append(overlap_add_patches(src, model.patch_stride).cpu())                          # [B, S, T]
    return w.numpy(), torch.cat(sources).numpy(), (strength / count).float().numpy()                 # sources [windows, S, T]


def finetune_batches(bb, ds, n_rec, n_win, bs=32):
    """Windows of a finetune dataset as (chans, make_batches): n_rec recordings (spread out), n_win random windows each, cut to the first 5 s, every window z-scored, placed on the dataset's own slots of the 64
    (missing slots zero, not valid), patch-sliced like the pretrain windows; make_batches() yields (ids, x [B, 64, N, L], coords, time index, valid) as panels.shared.eval_windows.batches does."""
    from IO.preprocessing import slice_patches
    from panels.shared import ica_def as D
    from panels.shared.task_filter.cells import CHANNELS, layout
    valid0, coords, pp = layout(bb, ds); chans, idx = D.channels(ds); slots = [CHANNELS.index(n) for n in chans]; xs = []
    for f in D.recordings(ds):
        if len(xs) >= n_rec:
            break
        z = np.load(f); T = min(int(z['valid_end'][0]), 1000)
        if len(z['data']) < 8 or T < 200:
            continue
        sel = np.sort(np.random.default_rng(int(os.path.basename(f).split('_')[0])).permutation(len(z['data']))[:n_win])
        xs.append(z['data'].astype(np.float32)[sel][:, idx, :T])
    rec_of = np.concatenate([np.full(len(x), i) for i, x in enumerate(xs)])
    T = min(x.shape[-1] for x in xs); X = torch.from_numpy(np.concatenate([x[..., :T] for x in xs])); mu, sd = X.mean((1, 2), keepdim=True), X.std((1, 2), keepdim=True).clamp_min(1e-8)
    full = torch.zeros(len(X), len(CHANNELS), T); full[:, slots] = (X - mu) / sd; valid = torch.zeros(len(CHANNELS), dtype=torch.bool); valid[slots] = True

    def make_batches():
        for i in range(0, len(full), bs):
            xp, _ = slice_patches(full[i:i + bs], pp['patch_length'], pp['patch_stride']); b, P = xp.shape[0], xp.shape[2]
            yield None, xp, coords[None].expand(b, -1, -1), torch.arange(P)[None].expand(b, P), valid[None].expand(b, -1)
    return slots, len(X), make_batches, rec_of


def agreement_labels(names, w, src, rec_of, n_half):
    """Top ICLabel class (index into CLASSES) of every slot read on parts of the data of one dataset, the slot's topography w fixed (the dataset-level one: only the slot's source changes), for the agreement
    figure: the two halves of up to n_half windows (within a window), every window (within a recording), every recording's windows pooled (within the dataset's recordings). -> {name: array}: lab_* = the
    top class [.., S], p_* = the 7 ICLabel probabilities [.., S, 7] of the same parts"""
    lab = lambda x: iclabel_probabilities(names, w.T, x * UV)[1]                                    # x [S, n_times] -> [S, 7]
    W, S, T = src.shape; h = T // 2; pick = np.unique(np.linspace(0, W - 1, min(n_half, W)).astype(int))
    half = np.array([[lab(src[i, :, :h]), lab(src[i, :, h:2 * h])] for i in pick])                  # [n, 2, S]
    win = np.array([lab(src[i]) for i in range(W)])                                                 # [W, S]
    recs = np.unique(rec_of); rec = np.array([lab(src[rec_of == r].transpose(1, 0, 2).reshape(S, -1)) for r in recs])
    return {'lab_half': half.argmax(-1), 'lab_win': win.argmax(-1), 'win_rec': rec_of, 'lab_rec': rec.argmax(-1), 'lab_ds': np.array(0),
            'p_half': half.astype(np.float32), 'p_win': win.astype(np.float32), 'p_rec': rec.astype(np.float32)}


def iclabel_probabilities(names, topo, sources):
    """ICLabel on pseudo-components: topo [C*, S] (columns = topographies), sources [S, n_times] in microvolts (200 Hz) -> psd [S, 100],
    probabilities [S, 7]. Uses mne_icalabel's feature functions directly (no ICA object: its decomposition is what the tunes replace)."""
    from types import SimpleNamespace
    from mne_icalabel.iclabel.features import _eeg_autocorr_welch, _eeg_rpsd, _eeg_topoplot
    from mne_icalabel.iclabel.network import run_iclabel
    mne.set_log_level('ERROR')
    raw = mne.io.RawArray(np.zeros((len(names), sources.shape[1])), mne.create_info(names, FS, 'eeg'), verbose=False)
    raw.set_montage('standard_1005')
    ica = SimpleNamespace(n_components_=sources.shape[0])
    icawinv = topo - topo.mean(0, keepdims=True)                                                    # common-average reference
    t = _eeg_topoplot(raw, icawinv, names) * 0.99
    psd = _eeg_rpsd(raw, ica, sources) * 0.99
    ac = _eeg_autocorr_welch(raw, ica, sources) * 0.99
    return psd[0, :, 0, :].T, run_iclabel(t, psd, ac, backend=None)


def compute(ctx):
    for dsname in (ctx.args.label_dataset or [None]):                                   # one numbers file per finetune dataset; no --label-dataset: the held-out pretrain pool
        _read(ctx, dsname)


def _read(ctx, dsname):
    device = ctx.device; model = ctx.model.to(device)                      # backbone_eval leaves the shared model on the CPU
    names64 = resolve_canonical_channels(ctx.config['preprocess_params']['canonical_channels'])
    if dsname:                                                                          # windows of one finetune dataset, its own channels
        if ctx.config.get('preprocess_params', {}).get('normalization', 'trial') != 'trial':
            raise NotImplementedError('--label-dataset z-scores each window: not adapted to per-recording backbones (2026-12-02)')
        bb = os.path.dirname(os.path.dirname(os.path.dirname(ctx.checkpoint)))
        slots, n_win, make_batches, rec_of = finetune_batches(bb, dsname, ctx.args.label_recs, ctx.args.label_dataset_windows)
        slots = [i for i in slots if get_standard_coords(names64[i]) is not None]; keep = range(n_win)
    else:
        ds, keep, common = select_windows(ctx)
        if not keep:
            raise RuntimeError(f'no held-out window has >= {ctx.args.label_min_channels} real channels')
        slots = [i for i in torch.nonzero(common).flatten().tolist() if i < len(names64) and get_standard_coords(names64[i]) is not None]
        make_batches = lambda: batches(ds, keep, 32); rec_of = None
    names = [names64[i] for i in slots]
    print(f'  {len(keep)} windows, {len(slots)} channels' + (f' of {dsname}' if dsname else ' common to all of them'))
    w, src, strength = read_tunes(model, make_batches, slots, device)
    sources = src.transpose(1, 0, 2).reshape(src.shape[1], -1)                                      # [S, windows * T]
    psd_feature, probs = iclabel_probabilities(names, w.T, sources * UV)
    extra = agreement_labels(names, w, src, rec_of, ctx.args.label_agreement_windows) if ctx.args.label_agreement and rec_of is not None else {}
    save_npz(ctx.numbers(f'slot_labels_{dsname}.npz' if dsname else 'slot_labels.npz'), dataset=np.array(dsname or ''), topo=w, channels=np.array(names), coords=np.stack([get_standard_coords(n) for n in names]),
             probs=probs, classes=np.array(CLASSES), peak=np.arange(1, 101)[psd_feature.argmax(1)].astype(float), strength=strength, psd_feature=psd_feature,
             n_windows=np.array(len(keep)), **({**extra, 'lab_ds': probs.argmax(1), 'p_ds': probs} if extra else {}))
    best = probs.argmax(1)
    ex = ctx.args.label_example_window
    if ex < 0:                                                                                      # the window with the most slow (< 4 Hz) source power: the likeliest blink
        F = np.abs(np.fft.rfft(src, axis=-1)) ** 2; fr = np.fft.rfftfreq(src.shape[-1], 1 / FS)
        ex = int(F[..., (fr > 0.5) & (fr < 4)].sum((1, 2)).argmax())
    save_npz(ctx.numbers(f'slot_labels_{dsname}_wave.npz' if dsname else 'slot_labels_wave.npz'), example=src[ex].astype(np.float32), example_window=np.array(ex))
    print('  ICLabel class of the tunes: ' + ', '.join(f'{c} {int((best == i).sum())}' for i, c in enumerate(CLASSES) if (best == i).any()))


def render_gallery(zs, out, titles=None, name='', agree=None):
    """The slot_labels figure from the saved numbers: for each z in zs (one backbone each) a block of topography, spectrum (ICLabel's feature) and ICLabel class probabilities of every tune, tunes of a block
    ordered by its own peak frequency, the blocks side by side (tunes are not matched across seeds). Also used by the group panel slot_gallery. agree: per block {'class': [S, L], 'prob': [S, L]} (the slot's label agreement
    at L levels, the group panel slot_labels) -> two more columns of small heatmaps."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from panels.kit.topomap import build_triangulation, draw_topomap, project_coords_2d
    zs = [zs] if isinstance(zs, dict) else list(zs); n = len(zs); dn = str(zs[0].get('dataset', '')) if 'dataset' in zs[0] else ''
    windows = f'{int(zs[0]["n_windows"])} windows of {dn}' if dn else f'{int(zs[0]["n_windows"])} held-out dense-cap windows'
    S = max(len(z['peak']) for z in zs); titles = titles or [''] * n
    colors = CLASS_COLORS; freqs = np.arange(1, 101)
    wv = all(z.get('example') is not None for z in zs)                                                 # the example window's source per slot (one more column)
    base = [1.0, 1.5, 2.0] + ([3.0] if wv else [])
    m = len(base) + (0 if agree is None else 2)                                                        # columns per block
    fig, axes = plt.subplots(S, m * n, figsize=((11.5 + 4.5 * wv + (0 if agree is None else 3.6)) * n, 0.72 * S + 1.4), gridspec_kw={'width_ratios': (base if agree is None else base + [0.8, 0.8]) * n}, squeeze=False)
    for b, z in enumerate(zs):
        pk = np.arange(1, 101)[z['psd_feature'].argmax(1)]               # peak of the source spectrum (old files saved the prior's peak)
        order = np.argsort(pk, kind='stable'); pos2d = project_coords_2d(z['coords']); tri = build_triangulation(pos2d)
        for r, a in enumerate(order):
            ax_t, ax_p, ax_c = axes[r, m * b:m * b + 3]
            v = z['topo'][a]
            draw_topomap(ax_t, pos2d, v - v.mean(), cmap='RdBu_r', vmin=-np.abs(v - v.mean()).max(), vmax=np.abs(v - v.mean()).max(), triang=tri)
            ax_t.set_ylabel(f'#{a}\n{pk[a]:.0f} Hz\n{band_of(pk[a])}', rotation=0, ha='right', va='center', fontsize=7)
            ax_p.plot(freqs, z['psd_feature'][a], color='k', lw=0.9)
            for _, lo, hi in BANDS[1::2]:
                ax_p.axvspan(lo, hi, color='#dddddd', alpha=0.6, lw=0)
            ax_p.set_xlim(1, 100); ax_p.set_yticks([]); ax_p.tick_params(labelsize=6)
            ax_p.axvline(pk[a], color='crimson', lw=0.8, ls=':')
            ax_c.barh([0], [1], color='#f4f4f4')
            left = 0.0
            for k, p in enumerate(z['probs'][a]):
                ax_c.barh([0], [p], left=left, color=colors[k]); left += p
            k = int(z['probs'][a].argmax())
            ax_c.text(1.02, 0, f'{CLASSES[k]} {z["probs"][a][k]:.2f}', va='center', fontsize=7, transform=ax_c.get_yaxis_transform())
            ax_c.set_xlim(0, 1); ax_c.set_yticks([]); ax_c.set_xticks([])
            if wv:
                ax_w = axes[r, m * b + 3]; e = z['example'][a]; tt = np.arange(len(e)) / FS
                ax_w.plot(tt, e / (np.abs(e).max() + 1e-12), color='k', lw=0.5); ax_w.set_xlim(0, tt[-1]); ax_w.set_ylim(-1.05, 1.05); ax_w.set_yticks([])
                ax_w.text(0.995, 0.92, f'peak {np.abs(e).max():.2g}', transform=ax_w.transAxes, ha='right', va='top', fontsize=6)
                ax_w.tick_params(labelsize=6)
                if r < len(order) - 1:
                    ax_w.set_xticklabels([])
            for ax in (ax_p, ax_c):
                for sp in ('top', 'right'):
                    ax.spines[sp].set_visible(False)
            if agree is not None and agree[b] is not None:
                for q, key in enumerate(('class', 'prob')):
                    ax_a = axes[r, m * b + len(base) + q]; row = agree[b][key][a]; ax_a.imshow(row[None], aspect='auto', cmap='viridis', vmin=0, vmax=1)
                    for j, v in enumerate(row):
                        ax_a.text(j, 0, f'{v:.2f}' if np.isfinite(v) else '', ha='center', va='center', fontsize=6, color='w' if v < 0.6 else 'k')
                    ax_a.set_yticks([]); ax_a.set_xticks(range(len(row)) if r == len(order) - 1 else []); ax_a.set_xticklabels(AGREE_LEVELS if r == len(order) - 1 else [], fontsize=6, rotation=45, ha='right')
            if r < len(order) - 1:
                ax_p.set_xticklabels([])
        axes[0, m * b].set_title(f'{titles[b]}\ntopography', fontsize=8, fontweight='bold'); axes[0, m * b + 1].set_title('\nspectrum (ICLabel feature, dB)', fontsize=8)
        axes[0, m * b + 2].set_title('\nICLabel class probabilities', fontsize=8); axes[-1, m * b + 1].set_xlabel('Hz', fontsize=7)
        if wv:
            axes[0, m * b + 3].set_title(f'\nsource, window {int(z["example_window"])} (own scale)', fontsize=8); axes[-1, m * b + 3].set_xlabel('s', fontsize=7)
        if agree is not None:
            axes[0, m * b + len(base)].set_title('\nlabel agreement:\nclass', fontsize=8); axes[0, m * b + len(base) + 1].set_title('\nlabel agreement:\nprobability', fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, CLASSES, ncol=7, loc='lower center', fontsize=7, frameon=False)
    fig.suptitle(f'Choir slots as EEG components (slots of each backbone ordered by peak frequency; {windows}){name}', fontweight='bold')
    fig.tight_layout(rect=(0, 0.02, 1 - 0.07 / n, 0.98)); fig.savefig(out, dpi=100 if n > 1 else 130); plt.close(fig)
    print(f'  -> {out}')


def draw(ctx):
    if not ctx.args.label_seed_figure:
        return                                                                           # the group panel slot_gallery draws the figure for each backbone of a group
    render_gallery(load_npz(ctx.numbers('slot_labels.npz')), ctx.figure('slot_labels.png'))
