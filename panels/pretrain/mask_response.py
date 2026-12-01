"""mask_response: how the reconstruction responds to the masking strategy, on held-out pretrain windows -> pretrain/analysis/mask_response.npz and the figure
mask_snapshot.png (the group panel mask_response draws the curves across seeds).

Sweeps (every one beside the model-free references of panels/shared/mask_baselines.py: zero, inverse-distance interpolation for hidden channels, linear
interpolation for tokens and time holes, AR(32) for time holes):
  ratio   masked MSE against the hidden fraction (0.1 .. 0.9) for each strategy: token runs (3 patches), random channels, channel clusters, time blocks.
  visible masked MSE against the number of visible electrodes (3 .. 22 kept at random positions, the rest hidden) on windows with 32 or more real channels.
  hole    masked MSE on the samples no visible patch covers, against the length of one time hole (2 .. 10 patches).
Bands: per frequency band, the power of the error and of the reconstruction against the truth on the hidden samples, for the model and its reference (inverse-distance for the
channel masks, AR(32) for time blocks, AR(32) and per-patch inverse-distance for token runs), on the six standard test masks.
Snapshot: one real window under nine test masks (three strategies; time holes big to small; cap filling hard to easy, SNAP_ROWS), the hidden samples as the truth (grey) and the reconstruction (red).
Scores are the plain patch MSE on the masked tokens (the same score as backbone_eval); the hole sweep scores the hidden samples only."""
import os

import numpy as np
import torch
import zlib

from IO.channels import load_montage_channels
from IO.masking import ChannelClusterMask, RandomChannelMask, TimeBlockMask, random_token_mask
from model.Choir.patches import overlap_add_patches
from panels.pretrain.backbone_eval import SPEC_BANDS
from panels.shared.eval_windows import batches, eval_windows, make_mask
from panels.shared.mask_baselines import ar_time_predict, idw_patch_predict, idw_predict, run_model
from panels.shared.ref_cache import code_hash, data_fingerprint, lookup, store

PRESETS = set()
STRATS = ('token_runs', 'random_channel', 'channel_cluster', 'time_block')
BAND_KINDS = STRATS + ('motor3_to_bci22', 'bci22_to_64')                   # the standard test masks; the reference is inverse-distance for the channel kinds, AR(32) for the time ones
RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
VISIBLE = (3, 5, 8, 13, 22)
HOLES = (2, 3, 4, 6, 8, 10)


def add_args(flags):
    flags.add('--mask-windows', type=int, default=128, help='held-out windows for the mask_response sweeps')
    flags.add('--snapshot-only', action='store_true', default=False, help='mask_response: redo only the snapshot window in the saved numbers (the sweeps stay)')


def _seed(wid, tag):
    torch.manual_seed(1_000_003 * int(wid) + zlib.crc32(tag.encode()) % 997)


def _ratio_mask(kind, r, valid_tok, coords, wid):
    _seed(wid, f'{kind}{r}')
    C, N = valid_tok.shape
    if kind == 'token_runs':
        return random_token_mask(C, N, r, valid_tok.flatten(), time_run=3).view(C, N)
    gen = {'random_channel': RandomChannelMask, 'channel_cluster': ChannelClusterMask, 'time_block': TimeBlockMask}[kind]()
    return gen.generate(valid_tok, coords, r)


class Acc:
    """Sum and count of squared errors per predictor."""
    def __init__(self):
        self.s, self.n = {}, {}

    def add(self, name, err, sel):
        self.s[name] = self.s.get(name, 0.0) + float(err[sel].sum()); self.n[name] = self.n.get(name, 0) + int(sel.sum())

    def mean(self, name):
        return self.s[name] / self.n[name] if self.n.get(name) else float('nan')


def _hidden_samples(mp, N, L, stride):
    """[C, N, L] bool: the samples no visible patch covers (a masked patch at a hole's edge shares half its samples with a visible neighbour)."""
    C = mp.shape[0]
    cover = overlap_add_patches((~mp)[None, :, :, None].float().expand(1, C, N, L), stride)[0] > 1e-6
    return (~cover)[:, torch.arange(N)[:, None] * stride + torch.arange(L)[None, :]]


def _signal(p, stride):
    """patches [N, L] -> the signal [T] (the first patch, then each patch's last `stride` samples)."""
    L = p.shape[-1]
    return torch.cat([p[0]] + [p[n][L - stride:] for n in range(1, len(p))])


@torch.no_grad()
def sweeps(model, config, device, max_windows, refs=True):
    """refs False: the model-free references (zero, idw, ar) are skipped (they come from the reference cache)."""
    stride = config['preprocess_params'].get('patch_stride', config['preprocess_params']['patch_length'])
    ds, idx = eval_windows(config, max_windows)
    ratio = {k: {r: Acc() for r in RATIOS} for k in STRATS}
    vis = {n: Acc() for n in VISIBLE}
    hole = {k: Acc() for k in HOLES}
    n_dense = 0
    for wids, x, coords, t, valid in batches(ds, idx):
        B, C, N, L = x.shape
        valid_tok = torch.stack([ds._valid_masks[w].view(C, N) for w in wids])
        # ---- hidden fraction
        for kind in STRATS:
            for r in RATIOS:
                mp = torch.stack([_ratio_mask(kind, r, valid_tok[b], coords[b], wids[b]) for b in range(B)])
                if not mp.any():
                    continue
                rec = run_model(model, device, x, coords, t, bool_masked_pos=mp, valid_channels=valid).recon.float()
                for b in range(B):
                    if not mp[b].any():
                        continue
                    a = ratio[kind][r]; sc = mp[b]
                    if kind in ('random_channel', 'channel_cluster'):
                        a.add('model', (rec[b] - x[b]).pow(2).mean(-1), sc)
                        if refs:
                            a.add('zero', x[b].pow(2).mean(-1), sc)
                            a.add('idw', (idw_predict(x[b], coords[b], valid[b] & ~mp[b].any(1)) - x[b]).pow(2).mean(-1), sc)
                    else:                                   # only the samples no visible patch covers: the reference returns the visible ones unchanged
                        hid = _hidden_samples(mp[b], N, L, stride) & sc[:, :, None]
                        if hid.any():
                            a.add('model', (rec[b] - x[b]).pow(2), hid)
                            if refs:
                                a.add('zero', x[b].pow(2), hid); a.add('ar', (ar_time_predict(x[b], mp[b], stride) - x[b]).pow(2), hid)
        # ---- visible electrodes
        dense = valid.sum(1) >= 32
        n_dense += int(dense.sum())
        if dense.any():
            for n in VISIBLE:
                mp = torch.zeros(B, C, N, dtype=torch.bool); visch = torch.zeros(B, C, dtype=torch.bool)
                for b in range(B):
                    if not dense[b]:
                        continue
                    _seed(wids[b], f'vis{n}')
                    real = valid[b].nonzero().flatten(); keep = real[torch.randperm(len(real))[:n]]
                    visch[b, keep] = True; mp[b] = valid_tok[b] & ~visch[b][:, None]
                rec = run_model(model, device, x, coords, t, bool_masked_pos=mp, valid_channels=valid).recon.float()
                for b in range(B):
                    if not dense[b]:
                        continue
                    a = vis[n]; sc = mp[b]
                    a.add('model', (rec[b] - x[b]).pow(2).mean(-1), sc)
                    if refs:
                        a.add('zero', x[b].pow(2).mean(-1), sc); a.add('idw', (idw_predict(x[b], coords[b], visch[b]) - x[b]).pow(2).mean(-1), sc)
        # ---- time hole length
        for k in HOLES:
            if k + 1 >= N:
                continue
            mp = torch.stack([TimeBlockMask(run_patches=(k, k)).generate(valid_tok[b], coords[b], k / N) for b in range(B)])
            rec = run_model(model, device, x, coords, t, bool_masked_pos=mp, valid_channels=valid).recon.float()
            for b in range(B):
                if not mp[b].any():
                    continue
                hid = _hidden_samples(mp[b], N, L, stride) & mp[b][:, :, None]
                if not hid.any():
                    continue
                a = hole[k]
                a.add('model', (rec[b] - x[b]).pow(2), hid)
                if refs:
                    a.add('zero', x[b].pow(2), hid); a.add('ar', (ar_time_predict(x[b], mp[b], stride) - x[b]).pow(2), hid)
    out = {'ratios': np.array(RATIOS), 'visible': np.array(VISIBLE), 'holes': np.array(HOLES), 'stride': np.array(stride), 'n_windows': np.array(len(idx)),
           'n_dense_windows': np.array(n_dense), 'strategies': np.array(STRATS)}
    for kind in STRATS:
        for p in ('model', 'zero', 'idw', 'ar'):
            if any(p in ratio[kind][r].n for r in RATIOS):
                out[f'ratio__{kind}__{p}'] = np.array([ratio[kind][r].mean(p) for r in RATIOS])
    for p in ('model', 'zero', 'idw')[:None if refs else 1]:
        out[f'visible__{p}'] = np.array([vis[n].mean(p) for n in VISIBLE])
    for p in ('model', 'zero', 'ar')[:None if refs else 1]:
        out[f'hole__{p}'] = np.array([hole[k].mean(p) for k in HOLES])
    return out, (ds, idx, stride)


@torch.no_grad()
def band_power(rec, x, w, stride, fs):
    """rec, x [B, C, N, L], w [B, C, N, L] bool (the scored samples) -> {band: power} of the reconstruction, the truth and the error on the scored samples. Time domain: each
    band is cut out of the whole overlap-added trial with an FFT mask, so a hole is never mixed with its visible neighbours in a frame (the STFT of masked_spectrum was)."""
    r_t, x_t, w_t = (overlap_add_patches(v.float(), stride) for v in (rec, x, w))
    f = torch.fft.rfftfreq(x_t.shape[-1], 1 / fs)
    out = ({}, {}, {})
    for k, (lo, hi) in SPEC_BANDS.items():
        keep = ((f >= lo) & (f < hi)).float()
        for o, y in zip(out, (r_t, x_t, r_t - x_t)):
            o[k] = float((torch.fft.irfft(torch.fft.rfft(y, dim=-1) * keep, n=y.shape[-1], dim=-1).pow(2) * w_t).sum())
    return out


def bands(model, config, device, max_windows, refs=True):
    """Per frequency band, the model and its model-free reference on the six standard test masks: power of the error, of the reconstruction and of the truth
    (summed over the windows) on the hidden samples. Time-type masks keep the visible samples as they are for both, and weight only the samples no visible patch covers."""
    stride = config['preprocess_params'].get('patch_stride', config['preprocess_params']['patch_length']); fs = float(config['preprocess_params']['sample_freq'])
    ds, idx = eval_windows(config, max_windows); bd = ds.base_dataset; norm = bd._normalize_label
    n2i = {norm(n): i for i, n in enumerate(bd.channel_names)}
    names_idx = {m: [n2i[norm(n)] for n in load_montage_channels(m) if norm(n) in n2i] for m in ('motor-3', 'bci-22')}
    names = list(SPEC_BANDS)
    tot = {(k, p, q): dict.fromkeys(names, 0.0) for k in BAND_KINDS for p in ('model', 'ref', 'idw') for q in ('pred', 'err')}   # idw: token runs' second reference
    tru = {k: dict.fromkeys(names, 0.0) for k in BAND_KINDS}
    for wids, x, coords, t, valid in batches(ds, idx, bs=16):
        B, C, N, L = x.shape
        vt = torch.stack([ds._valid_masks[w].view(C, N) for w in wids])
        for kind in BAND_KINDS:
            ms, ss = [], []
            for b in range(B):
                m, s = make_mask(kind, vt[b], coords[b], wids[b], names_idx, bd.all_named_slots[bd.trial_to_coords_idx[wids[b]]])
                ms.append(torch.zeros(C, N, dtype=torch.bool) if m is None else m); ss.append(torch.zeros(C, N, dtype=torch.bool) if s is None else s)
            mp, sc = torch.stack(ms), torch.stack(ss)
            if not sc.any():
                continue
            rec = run_model(model, device, x, coords, t, bool_masked_pos=mp, valid_channels=valid).recon.float()
            if kind in ('token_runs', 'time_block'):
                ref = torch.stack([ar_time_predict(x[b], mp[b], stride) if sc[b].any() else x[b] for b in range(B)]) if refs else None
                hid = torch.stack([_hidden_samples(mp[b], N, L, stride) for b in range(B)]) & sc[..., None]
                rec = torch.where(hid, rec, x)                                          # the visible samples are the truth for both
                ref = torch.where(hid, ref, x) if refs else None
                ref2 = torch.where(hid, torch.stack([idw_patch_predict(x[b], coords[b], valid[b], mp[b]) for b in range(B)]), x) \
                    if refs and kind == 'token_runs' else None       # per patch, from the channels visible in that patch
            else:
                ref2 = None
                ref = torch.stack([idw_predict(x[b], coords[b], valid[b] & ~mp[b].any(1)) if sc[b].any() else x[b] for b in range(B)]) if refs else None
                hid = sc[..., None].expand_as(x)
            for p_, r in [('model', rec)] + ([('ref', ref)] if refs else []) + ([('idw', ref2)] if ref2 is not None else []):
                pr, px, pe = band_power(r, x, hid, stride, fs)
                for b_ in names:
                    tot[(kind, p_, 'pred')][b_] += pr[b_]; tot[(kind, p_, 'err')][b_] += pe[b_]
                    if p_ == 'model':
                        tru[kind][b_] += px[b_]
    out = {'band_names': np.array(names)}
    for k in BAND_KINDS:
        out[f'band__{k}__true'] = np.array([tru[k][b] for b in names])
        for p_ in ('model', 'ref', 'idw')[:None if refs else 1]:
            if p_ == 'idw' and k != 'token_runs':
                continue
            for q in ('pred', 'err'):
                out[f'band__{k}__{q}__{p_}'] = np.array([tot[(k, p_, q)][b] for b in names])
    return out


SNAP_ROWS = (('token_runs', 'random_channel', 'channel_cluster'),
             ('time_block', 'time_block_short', 'time_block_2'),                   # time holes, big to small
             ('motor3_to_bci22', 'p300_8_to_64', 'bci22_to_64'))                     # cap filling, hard to easy (3, 8, 22 channels visible)
SNAP_KINDS = sum(SNAP_ROWS, ())
CAP_KINDS = ('motor3_to_bci22', 'p300_8_to_64', 'bci22_to_64')


def _clean(x, valid, stride):
    """A window worth showing: little 45 to 65 Hz power (line noise) and most of the power at 1 to 30 Hz."""
    sig = torch.stack([_signal(x[c], stride) for c in valid.nonzero().flatten().tolist()])
    P = torch.fft.rfft(sig, dim=-1).abs().pow(2).sum(0); f = torch.fft.rfftfreq(sig.shape[1], 1 / 200.0)
    return float(P[(f >= 45) & (f <= 65)].sum() / P.sum()) < 0.05 and float(P[(f >= 1) & (f <= 30)].sum() / P.sum()) > 0.6


@torch.no_grad()
def snapshot(model, config, device, ds, idx, stride, kinds=SNAP_KINDS, lo=32):
    """One clean window with `lo` to 64 real channels (32 or more so that the motor-3 and P300-8 caps exist), the fixed test masks of backbone_eval in SNAP_ROWS
    (strategies; time holes big to small; cap filling hard to easy); 8 channels each (hidden ones first for channel masks).
    Falls back to the four strategies on a 19 to 40 channel window when no window has the cap."""
    bd = ds.base_dataset; out = {}
    norm = bd._normalize_label; n2i = {norm(n): i for i, n in enumerate(bd.channel_names)}
    names_idx = {m: [n2i[norm(n)] for n in load_montage_channels(m) if norm(n) in n2i] for m in ('motor-3', 'bci-22', 'p300-8')}
    for wids, x, coords, t, valid in batches(ds, idx, bs=1):
        B, C, N, L = x.shape
        if not lo <= int(valid[0].sum()) <= (64 if lo >= 32 else 40):
            continue
        if not _clean(x[0], valid[0], stride):
            continue
        vt = ds._valid_masks[wids[0]].view(C, N)
        masks = {k: make_mask(k, vt, coords[0], wids[0], names_idx, bd.all_named_slots[bd.trial_to_coords_idx[wids[0]]])[0] for k in kinds}
        if any(m is None or not m.any() for m in masks.values()):
            continue
        std = x[0].reshape(C, -1).std(1) * valid[0]
        for kind, m in masks.items():
            rec = run_model(model, device, x, coords, t, bool_masked_pos=m[None], valid_channels=valid).recon.float()[0]
            real = valid[0].nonzero().flatten().tolist(); hidden_ch = m.any(1).nonzero().flatten().tolist()
            order = sorted(real, key=lambda c: -float(std[c]))
            if kind in ('random_channel', 'channel_cluster') + CAP_KINDS:                         # hidden channels first, then visible ones
                pick = sorted(hidden_ch, key=lambda c: -float(std[c]))[:5 if kind in CAP_KINDS else 4]
                pick += [c for c in order if c not in hidden_ch][:8 - len(pick)]
            else:
                pick = order[:8]
            rows = sorted(pick)
            hid = _hidden_samples(m, N, L, stride)
            out[f'snap__{kind}__truth'] = np.stack([_signal(x[0, c], stride).numpy() for c in rows])
            out[f'snap__{kind}__recon'] = np.stack([_signal(rec[c], stride).numpy() for c in rows])
            out[f'snap__{kind}__hidden'] = np.stack([_signal(hid[c].float(), stride).numpy() > 0.5 for c in rows])
        out['snap__window'] = np.array(int(wids[0]))
        return out
    return snapshot(model, config, device, ds, idx, stride, STRATS, 19) if kinds != STRATS else out


def compute(ctx):
    model = ctx.model.to(ctx.device).eval()
    if ctx.args.snapshot_only:
        z = dict(np.load(ctx.numbers('mask_response.npz')))
        z = {k: v for k, v in z.items() if not k.startswith('snap__')}
        stride = int(z['stride']); ds, idx = eval_windows(ctx.config, 400)
        z.update(snapshot(model, ctx.config, ctx.device, ds, idx, stride)); np.savez(ctx.numbers('mask_response.npz'), **z)
        print('  mask_response: snapshot redone, sweeps kept'); return
    # the model-free references (zero, idw, ar) depend on the windows and the seeded masks only: cached (panels/shared/ref_cache.py)
    parts = dict(windows=ctx.args.mask_windows, preprocess=ctx.config['preprocess_params'], data_params=ctx.config['dataset_params']['pretrain'],
                 split=ctx.config['training_params']['pretrain'].get('train_val_split', 0.9),
                 data=data_fingerprint([v['dataset_path'] for v in ctx.config['dataset_params']['pretrain'].values()]),
                 code=code_hash('panels/pretrain/mask_response.py', 'panels/shared/mask_baselines.py', 'panels/pretrain/backbone_eval.py', 'configs/montages.json'))
    ref = lookup('mask_response_refs', parts, 'npz')
    res, (ds, idx, stride) = sweeps(model, ctx.config, ctx.device, ctx.args.mask_windows, refs=ref is None)
    b = bands(model, ctx.config, ctx.device, ctx.args.mask_windows, refs=ref is None)
    if ref is None:
        ref = store('mask_response_refs', parts, {k: v for k, v in {**res, **b}.items() if k.split('__')[-1] in ('zero', 'idw', 'ar', 'ref')}, 'npz')
    res.update(b); res.update(ref)
    ds, idx = eval_windows(ctx.config, 400)                                   # the snapshot scans more windows than the sweeps for a clean one
    res.update(snapshot(model, ctx.config, ctx.device, ds, idx, stride))
    np.savez(ctx.numbers('mask_response.npz'), **res)
    print(f"  mask_response: {int(res['n_windows'])} windows ({int(res['n_dense_windows'])} with 32 or more channels)")
    for kind in STRATS:
        print(f'  {kind:15} masked MSE at ratio 0.1 / 0.5 / 0.9: ' + ' / '.join(f"{res[f'ratio__{kind}__model'][i]:.3f}" for i in (0, 4, 8)))


def draw(ctx):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    z = np.load(ctx.numbers('mask_response.npz'))
    if 'snap__window' not in z.files:
        print('  no snapshot window with 19 to 40 channels and all four masks'); return
    kinds = [k for k in SNAP_KINDS if f'snap__{k}__truth' in z.files]
    fig, axes = plt.subplots(len(SNAP_ROWS), 3, figsize=(15, 3.5 * len(SNAP_ROWS)))
    titles = {'token_runs': 'token runs (50% of tokens, runs of 3 patches)', 'random_channel': 'random channels (30%)', 'channel_cluster': 'channel cluster (30%)',
              'time_block': 'time holes, big: 30% of time (holes of 3-8 patches)', 'time_block_short': 'time hole, medium: 4 patches (0.75 s fully hidden)',
              'time_block_2': 'time hole, small: 2 patches (0.25 s fully hidden)',
              'motor3_to_bci22': 'cap filling, hard: motor-3 visible, the rest of BCI-22 hidden', 'p300_8_to_64': 'cap filling, medium: P300-8 visible, the rest hidden',
              'bci22_to_64': 'cap filling, easy: BCI-22 visible, the rest hidden'}
    for ax, kind in zip(axes.flat, SNAP_KINDS):
        if kind not in kinds:
            ax.axis('off'); continue
        tr, rc, hd = z[f'snap__{kind}__truth'], z[f'snap__{kind}__recon'], z[f'snap__{kind}__hidden']
        t = np.arange(tr.shape[1]) / 200.0
        for r in range(len(tr)):
            y0 = len(tr) - 1 - r
            sc = lambda v: 0.45 * v / (np.abs(tr[r]).max() + 1e-9)    # no clipping: the row's largest true sample reaches 0.45 of the row height (clipping drew flat tops on real peaks)
            ax.fill_between(t, y0 - 0.5, y0 + 0.5, where=hd[r], color='0.85', lw=0)
            ax.plot(t, np.where(hd[r], np.nan, y0 + sc(tr[r])), color='k', lw=0.5)
            ax.plot(t, np.where(hd[r], y0 + sc(tr[r]), np.nan), color='0.45', lw=0.6)
            ax.plot(t, np.where(hd[r], y0 + sc(rc[r]), np.nan), color='#c0392b', lw=0.8)
        lo_, hi_ = 0.0, t[-1]
        if kind in SNAP_ROWS[1]:                                    # time holes: zoom on the hidden span plus 0.5 s of context each side
            h = np.flatnonzero(hd.any(0))
            lo_, hi_ = max(0.0, t[h[0]] - 0.5), min(t[-1], t[h[-1]] + 0.5)
        ax.set_yticks([]); ax.set_xlabel('s'); ax.set_xlim(lo_, hi_); ax.set_title(titles[kind], fontsize=9)
    axes[0, 0].plot([], [], color='k', lw=0.8, label='visible'); axes[0, 0].plot([], [], color='0.45', lw=0.8, label='hidden: truth')
    axes[0, 0].plot([], [], color='#c0392b', lw=0.8, label='hidden: reconstruction'); axes[0, 0].legend(fontsize=7, loc='upper right', ncol=3)
    fig.tight_layout(); out = ctx.figure('mask_snapshot.png'); fig.savefig(out, dpi=140); plt.close(fig); print(f'  -> {out}')
