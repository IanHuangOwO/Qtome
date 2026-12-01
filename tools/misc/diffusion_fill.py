"""Conditional diffusion fill: the comparison to Choir's masked reconstruction (docs/notes/cards/2026-11-12-diffusion-fill.md).

One model fills what the masks hide -- time holes, hidden channels, cap filling -- by diffusion on the raw signal. The visible samples (the ones a visible patch covers, exactly
what the Choir loss calls unhidden) are given clean; only the hidden samples are noised and denoised. The denoiser is Choir's own encoder (TSABlocks, FoPE, coordinate embedding,
relative spatial bias; same width and depth as the backbone) with a timestep embedding and a linear output head; it predicts v (Salimans & Ho) on non-overlapping 100-sample tokens
of the 5 s signal. Masks, windows, train/val split and mask ramp are the Choir run's (the config of a Choir run is the config here).

  python -m tools.misc.diffusion_fill train --config configs/runs/<run>/pretrain.json --name diff_fill_s1 [--epochs 50] [--max-steps N]
  python -m tools.misc.diffusion_fill eval  --name diff_fill_s1 [--epoch 50] [--max-windows 512] [--samples 8] [--steps 32]

Output: output/diffusion_fill/<name>/ (checkpoint/, history.json, eval_<epoch>.json). eval scores every test mask like panels/pretrain/backbone_eval.py: 'all' = patch MSE on the scored
tokens, 'hidden' = the samples no visible patch covers (time masks); for one sample (s1) and the mean of n samples (mn); plus per band the error and reconstruction power over the true power
(panels/pretrain/mask_response.py's band_power)."""
import argparse
import copy
import json
import math
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from IO.dataset import build_dataset_from_config
from IO.masking import build_masking_strategy_from_config
from IO.splits import split_pretrain_subjects
from IO.wrappers import MontageBatchSampler
from model.pretrain_loop import unpack_batch
from model.Choir.embeddings import RelativeSpatialBias, SpatialTemporalEmbeddings
from model.Choir.encoder import TSAEncoder
from model.Choir.patches import overlap_add_patches

OUT = 'output/diffusion_fill'
TOK = 100          # tokens: non-overlapping 100-sample patches of the 5 s signal
EVAL_MASKS = ['token_runs', 'random_channel', 'channel_cluster', 'time_block', 'time_block_short', 'time_block_3', 'time_block_2', 'motor3_to_bci22', 'bci22_to_64']


def to_signal(x, stride):
    """patches [B, C, N, L] -> signal [B, C, T] (the first patch, then each patch's last `stride` samples)."""
    L = x.shape[-1]
    return torch.cat([x[:, :, 0]] + [x[:, :, n, L - stride:] for n in range(1, x.shape[2])], dim=-1)


def hidden_samples(mp, valid, x, L, stride):
    """mp [B, C, N] bool, valid [B, C], x [B, C, N, L] -> (h [B, C, T] bool: samples no visible patch covers, on real channels and real patches, the ones the loss and the scores count)."""
    cover = lambda m: overlap_add_patches(m[..., None].float().expand(*m.shape, L), stride) > 1e-6
    real = ((x.abs().amax(-1) > 0) & valid[:, :, None])                       # [B, C, N] real patches of real channels
    return (~cover(~mp)) & cover(real)


def sched(t):
    """cosine schedule: t in [0, 1] -> (alpha, sigma)."""
    ab = torch.cos((t + 0.008) / 1.008 * math.pi / 2).clamp(min=0).pow(2)
    return ab.sqrt(), (1 - ab).clamp(min=0).sqrt()


class FillDenoiser(nn.Module):
    def __init__(self, dim=100, depth=8, heads=5, dropout=0.1, n_tokens=10):
        super().__init__()
        self.embed = SpatialTemporalEmbeddings(3 * TOK, dim, spatial=True)        # [noisy hidden | visible | hidden flag] per token + the coordinate embedding
        self.embed.enable_spatial()
        self.encoder = TSAEncoder(dim, depth=depth, num_heads=heads, dropout=dropout, fope_train_len=n_tokens)
        self.encoder.enable_spatial(); self.encoder.enable_temporal()
        self.bias = RelativeSpatialBias(depth, heads)
        self.t_mlp = nn.Sequential(nn.Linear(64, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, TOK))

    def forward(self, xt, vis, h, coords, t, valid_channels):
        """xt, vis, h [B, C, T] (noisy signal on the hidden samples, clean signal on the visible ones, hidden flag), t [B] -> v [B, C, T]."""
        B, C, T = xt.shape
        tok = lambda a: a.reshape(B, C, T // TOK, TOK)
        inp = torch.cat([tok(xt * h), tok(vis * (1 - h)), tok(h)], dim=-1)        # [B, C, n, 300]
        z = self.embed(inp, coords=coords)
        f = torch.exp(-math.log(1000.0) * torch.arange(32, device=t.device) / 32)
        te = torch.cat([torch.sin(t[:, None] * 1000 * f), torch.cos(t[:, None] * 1000 * f)], -1)
        z = z + self.t_mlp(te.to(z.dtype))[:, None, None, :]
        valid_patches = torch.ones(B, T // TOK, dtype=torch.bool, device=xt.device)        # no zero-padded tail patches at 5 s non-overlapping tokens: the score ignores them
        z, _ = self.encoder(z, valid_channels, self.bias(coords), valid_patches)
        return self.out(z).reshape(B, C, T)


def v_loss(model, x, h, coords, valid, w):
    """x [B, C, T] true signal, h hidden flag [B, C, T] float, w [B, C, T] scored weight (the hidden real samples) -> weighted v-prediction error on them."""
    B = x.shape[0]
    t = torch.rand(B, device=x.device); a, s = (u.view(B, 1, 1) for u in sched(t))
    eps = torch.randn_like(x)
    xt = a * x + s * eps
    v = a * eps - s * x
    pred = model(xt, x, h, coords, t, valid)
    return ((pred.float() - v).pow(2) * w).sum() / w.sum().clamp(min=1)


def reg_loss(model, x, h, coords, valid, w):
    """The floor check (--regress): the same network predicts the hidden samples directly (no noise, t = 0), trained on the squared error of the scored samples = the MSE-optimal fill it can learn."""
    t = torch.zeros(x.shape[0], device=x.device)
    pred = model(torch.zeros_like(x), x, h, coords, t, valid)
    return ((pred.float() - x).pow(2) * w).sum() / w.sum().clamp(min=1)


@torch.no_grad()
def predict(model, x, h, coords, valid, n=1):
    """regress model -> [n, B, C, T] (the same deterministic fill n times)."""
    with torch.autocast('cuda', dtype=torch.bfloat16):
        p = model(torch.zeros_like(x), x, h, coords, torch.zeros(x.shape[0], device=x.device), valid)
    return (p.float() * h + x * (1 - h))[None].expand(n, *x.shape)


@torch.no_grad()
def sample(model, x, h, coords, valid, steps=32, n=1, generator=None):
    """x [B, C, T] (only its visible samples are read), h [B, C, T] float -> n filled signals [n, B, C, T] (visible samples exact)."""
    B, C, T = x.shape
    rep = lambda a: a.repeat(n, *[1] * (a.dim() - 1))
    xr, hr, cr, vr = rep(x), rep(h), rep(coords), rep(valid)
    xt = torch.randn(xr.shape, device=x.device, generator=generator) * hr
    ts = torch.linspace(1, 0, steps + 1, device=x.device)
    for i in range(steps):
        t, tn = ts[i].expand(n * B), ts[i + 1].expand(n * B)
        a, s = (u.view(-1, 1, 1) for u in sched(t)); an, sn = (u.view(-1, 1, 1) for u in sched(tn))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            v = model(xt, xr, hr, cr, t, vr)
        v = v.float()
        x0 = a * xt - s * v; eps = s * xt + a * v
        xt = (an * x0 + sn * eps) * hr
    return (xt * hr + xr * (1 - hr)).view(n, B, C, T)


def _loaders(config, mask_strategy, epoch, datasets, bs):
    for d in datasets:
        d.set_masking(mask_strategy)
    return [DataLoader(d, batch_sampler=MontageBatchSampler(d, bs, sh), num_workers=8, pin_memory=True, prefetch_factor=8) for d, sh in zip(datasets, (True, False))]


def train(a):
    config = json.load(open(a.config)); tp = config['training_params']['pretrain']
    torch.manual_seed(a.seed); device = 'cuda'
    out = os.path.join(OUT, a.name); os.makedirs(os.path.join(out, 'checkpoint'), exist_ok=True)
    json.dump(config, open(os.path.join(out, 'config.json'), 'w'), indent=2)
    tc, vc = copy.deepcopy(config), copy.deepcopy(config)
    for k, (tr, va) in split_pretrain_subjects(config['dataset_params']['pretrain'], tp.get('train_val_split', 0.9)).items():
        tc['dataset_params']['pretrain'][k]['subject_to_use'] = tr; vc['dataset_params']['pretrain'][k]['subject_to_use'] = va
    train_ds = build_dataset_from_config(tc, transform=None, mode='pretrain'); val_ds = build_dataset_from_config(vc, transform=None, mode='pretrain')
    if a.regress:                                                                # floor check: time holes only (the same time_block mode as the Choir mixture), ramp over 10 epochs
        config['preprocess_params']['mask']['mixture'] = {'start_ratio': 0.1, 'ramp_epochs': 10, 'modes': [{'type': 'time_block', 'prob': 1.0, 'max_ratio': 0.4, 'run_patches': [3, 8], 'max_blocks': 2}]}
    loss_fn = reg_loss if a.regress else v_loss
    strat = build_masking_strategy_from_config(config['preprocess_params']['mask'])
    mp = config['model_params']['Choir']['pretrain']
    model = FillDenoiser(mp['embed_dim'], mp['enc_depth'], mp['spatial_heads'], a.dropout).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    print(f'denoiser parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M')
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = 3
    sch = torch.optim.lr_scheduler.SequentialLR(opt, [torch.optim.lr_scheduler.LinearLR(opt, 0.01, total_iters=warm),
                                                      torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, a.epochs - warm), eta_min=a.lr / 30)], [warm])
    stride = config['preprocess_params'].get('patch_stride', config['preprocess_params']['patch_length'])
    hist = {'train': [], 'val': [], 'epoch_seconds': []}
    for epoch in range(1, a.epochs + 1):
        t0 = time.time(); strat.set_epoch(epoch)
        tl, vl = _loaders(config, strat, epoch, [train_ds, val_ds], tp['batch_size'])
        model.train(); tot = n = 0
        for i, batch in enumerate(tl):
            if a.max_steps and i >= a.max_steps:
                break
            x, coords, _, mpos, valid = unpack_batch(batch, device)
            L = x.shape[-1]; h = hidden_samples(mpos, valid, x, L, stride).float(); sig = to_signal(x, stride)
            w = h * valid[:, :, None].float()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = loss_fn(model, sig, h, coords, valid, w)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - a.ema)
            tot += loss.item(); n += 1
            if i % 50 == 0:
                print(f'  epoch {epoch} step {i}/{len(tl)} v-loss {tot / n:.4f}', flush=True)
        sch.step()
        ema.eval(); vt = vn = 0; torch.manual_seed(0)
        with torch.no_grad():
            for i, batch in enumerate(vl):
                if a.max_steps and i >= a.max_steps:
                    break
                x, coords, _, mpos, valid = unpack_batch(batch, device)
                L = x.shape[-1]; h = hidden_samples(mpos, valid, x, L, stride).float(); sig = to_signal(x, stride)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    vt += loss_fn(ema, sig, h, coords, valid, h * valid[:, :, None].float()).item()
                vn += 1
        hist['train'].append(tot / max(n, 1)); hist['val'].append(vt / max(vn, 1)); hist['epoch_seconds'].append(time.time() - t0)
        json.dump(hist, open(os.path.join(out, 'history.json'), 'w'))
        print(f'epoch {epoch}/{a.epochs}: train v-loss {hist["train"][-1]:.4f}  val v-loss (ema) {hist["val"][-1]:.4f}  {hist["epoch_seconds"][-1]:.0f} s', flush=True)
        state = {'ema': ema.state_dict(), 'model': model.state_dict(), 'epoch': epoch, 'args': vars(a)}
        torch.save(state, os.path.join(out, 'checkpoint', 'last.pth'))
        if epoch % a.checkpoint_every == 0:
            torch.save(state, os.path.join(out, 'checkpoint', f'epoch_{epoch:04d}.pth'))


@torch.no_grad()
def evaluate(a):
    import numpy as np
    from panels.pretrain.backbone_eval import SPEC_BANDS
    from panels.shared.eval_windows import batches, eval_windows, make_mask
    from IO.channels import load_montage_channels
    path = os.path.join(OUT, a.name)
    ck = torch.load(os.path.join(path, 'checkpoint', f'epoch_{a.epoch:04d}.pth' if a.epoch else 'last.pth'), map_location='cpu', weights_only=False)
    config = json.load(open(os.path.join(path, 'config.json'))); mp = config['model_params']['Choir']['pretrain']
    model = FillDenoiser(mp['embed_dim'], mp['enc_depth'], mp['spatial_heads'], ck['args']['dropout']).cuda().eval(); model.load_state_dict(ck['ema'])
    stride = config['preprocess_params'].get('patch_stride', config['preprocess_params']['patch_length']); fs = float(config['preprocess_params']['sample_freq'])
    ds, idx = eval_windows(config, a.max_windows); bd = ds.base_dataset
    norm = bd._normalize_label; n2i = {norm(n): i for i, n in enumerate(bd.channel_names)}
    names_idx = {m: [n2i[norm(n)] for n in load_montage_channels(m) if norm(n) in n2i] for m in ('motor-3', 'bci-22')}
    acc = {}; bands = {}
    def add(key, err, sel):
        s = acc.setdefault(key, [0.0, 0]); s[0] += float(err[sel].sum()); s[1] += int(sel.sum())
    g = torch.Generator(device='cuda').manual_seed(0)
    for wids, x, coords, t, valid in batches(ds, idx, bs=a.batch):
        B, C, N, L = x.shape; valid_tok = torch.stack([ds._valid_masks[w].view(C, N) for w in wids])
        for kind in (a.masks.split(',') if a.masks else EVAL_MASKS):
            masks, scores = [], []
            for b in range(B):
                m, s = make_mask(kind, valid_tok[b], coords[b], wids[b], names_idx, bd.all_named_slots[bd.trial_to_coords_idx[wids[b]]])
                masks.append(torch.zeros(C, N, dtype=torch.bool) if m is None else m); scores.append(torch.zeros(C, N, dtype=torch.bool) if s is None else s)
            mpos, sc = torch.stack(masks), torch.stack(scores)
            if not sc.any():
                continue
            xg, cg, vg, mg = x.cuda(), coords.cuda(), valid.cuda(), mpos.cuda()
            h = hidden_samples(mg, vg, xg, L, stride).float(); sig = to_signal(xg, stride)
            fills = predict(model, sig, h, cg, vg, a.samples) if ck['args'].get('regress') else sample(model, sig, h, cg, vg, steps=a.steps, n=a.samples, generator=g)            # [n, B, C, T]
            time_kind = kind.startswith('time_block') or kind == 'token_runs'
            for name, fill in (('s1', fills[0]), (f'm{a.samples}', fills.mean(0))):
                rec = fill.unfold(-1, L, stride).cpu()                                                  # [B, C, N, L]
                se = (rec - x).pow(2)
                for b in range(B):
                    if not sc[b].any():
                        continue
                    add((kind, 'all', name), se[b].mean(-1), sc[b])
                    if time_kind:
                        cover = overlap_add_patches((~mpos[b])[None, :, :, None].float().expand(1, C, N, L), stride)[0] > 1e-6
                        hid = (~cover)[:, torch.arange(N)[:, None] * stride + torch.arange(L)[None, :]] & sc[b][:, :, None]
                        add((kind, 'hidden', name), se[b], hid)
                if name == 's1':                                                                        # band power of the single-sample fill on the scored samples
                    w = torch.zeros(B, C, N, L, dtype=torch.bool)
                    for b in range(B):
                        if sc[b].any():
                            if time_kind:
                                cover = overlap_add_patches((~mpos[b])[None, :, :, None].float().expand(1, C, N, L), stride)[0] > 1e-6
                                w[b] = (~cover)[:, torch.arange(N)[:, None] * stride + torch.arange(L)[None, :]] & sc[b][:, :, None]
                            else:
                                w[b] = sc[b][:, :, None].expand(C, N, L)
                    f = torch.fft.rfftfreq(overlap_add_patches(x, stride).shape[-1], 1 / fs)
                    r_t, x_t, w_t = (overlap_add_patches(v.float(), stride) for v in (rec, x, w))
                    for bn, (lo, hi) in SPEC_BANDS.items():
                        keep = ((f >= lo) & (f < hi)).float(); d = bands.setdefault(kind, {}).setdefault(bn, [0.0, 0.0, 0.0])
                        for j, y in enumerate((r_t, x_t, r_t - x_t)):
                            d[j] += float((torch.fft.irfft(torch.fft.rfft(y, dim=-1) * keep, n=y.shape[-1], dim=-1).pow(2) * w_t).sum())
    res = {'epoch': ck['epoch'], 'windows': len(idx), 'samples': a.samples, 'steps': a.steps,
           'test_masks': {f'{k}|{g_}|{p}': v[0] / max(v[1], 1) for (k, g_, p), v in acc.items()},
           'band': {k: {b: {'recon_power_over_true': v[0] / max(v[1], 1e-12), 'error_power_over_true': v[2] / max(v[1], 1e-12)} for b, v in d.items()} for k, d in bands.items()}}
    json.dump(res, open(os.path.join(path, f'eval_{ck["epoch"]}.json'), 'w'), indent=2)
    for k in (a.masks.split(',') if a.masks else EVAL_MASKS):
        gname = 'hidden' if f'{k}|hidden|s1' in res['test_masks'] else 'all'
        if f'{k}|{gname}|s1' in res['test_masks']:
            print(f'  {k:18} {gname:6} one sample {res["test_masks"][f"{k}|{gname}|s1"]:.4f}   mean of {a.samples} {res["test_masks"][f"{k}|{gname}|m{a.samples}"]:.4f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train'); t.add_argument('--config', required=True); t.add_argument('--name', required=True)
    t.add_argument('--epochs', type=int, default=50); t.add_argument('--lr', type=float, default=3e-4); t.add_argument('--dropout', type=float, default=0.1)
    t.add_argument('--ema', type=float, default=0.999); t.add_argument('--seed', type=int, default=1); t.add_argument('--checkpoint-every', type=int, default=10)
    t.add_argument('--regress', action='store_true', help='floor check: train the same network to predict the hidden samples directly (MSE), on time holes only')
    t.add_argument('--max-steps', type=int, default=0, help='smoke test: stop each epoch after this many batches')
    e = sub.add_parser('eval'); e.add_argument('--name', required=True); e.add_argument('--epoch', type=int, default=0)
    e.add_argument('--max-windows', type=int, default=512); e.add_argument('--samples', type=int, default=8); e.add_argument('--steps', type=int, default=32); e.add_argument('--batch', type=int, default=16)
    e.add_argument('--masks', default='', help='comma list of test masks (default: all)')
    args = ap.parse_args()
    train(args) if args.cmd == 'train' else evaluate(args)
