"""Style-guided diffusion decoder on a frozen Split backbone (card docs/notes/cards/2026-12-12-split-diffusion.md).

The frozen backbone (encoder -> content z [B, C, N, D], style encoder -> s_ch [B, C, d_s], s_glob [B, d_s]) gives the condition; the decoder
generates the whole raw target window [B, C, T] from noise. Diffusion runs in sample space: noise is drawn per sample, the decoder reads x_t
sliced into the backbone's patches and its patch outputs are folded back by overlap-add, so overlapping patches never get two noises. It never
sees raw visible tokens. v-prediction (v = sqrt(ab) eps - sqrt(1 - ab) x0; epsilon-prediction made the x0 estimate blow up at the noisiest
steps, relative error ~100 at t = 990 in the self-check), cosine schedule, plain MSE on real samples; condition dropout to learned nulls (s p 0.15, z p
0.1) for classifier-free guidance on s.

Train:  python -m model.Split.diffusion train --config configs/runs/split_v6_tiny_s1/pretrain.json \
            --backbone output/Split/split_v6_tiny_s1/pretrain/checkpoint/last.pth --out output/Split/split_v6_tiny_s1/diffusion
Check:  python -m model.Split.diffusion check"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.Split.embeddings import FOURIER_DIM, fourier_features
from model.Split.patches import overlap_add_patches

T_STEPS = 1000


def alpha_bar(t):
    """Cosine schedule (Nichol and Dhariwal 2021): t [B] integer steps 0..T-1 -> signal share."""
    s = 0.008; f = lambda u: torch.cos((u / T_STEPS + s) / (1 + s) * math.pi / 2) ** 2
    return (f(t.float() + 1) / f(torch.zeros_like(t, dtype=torch.float))).clamp(1e-5, 1.0)


def sinusoid(x, dim):
    """x [...] -> [..., dim] sin / cos features."""
    half = dim // 2; fr = torch.exp(-math.log(10000) * torch.arange(half, device=x.device) / half)
    a = x.float()[..., None] * fr
    return torch.cat([a.sin(), a.cos()], -1)


def slice_patches_t(x, L, S):
    """x [..., T] -> [..., N, L], N = (T - L) // S + 1 (the inverse of overlap_add_patches on a consistent signal)."""
    return x.unfold(-1, L, S)


class AdaBlock(nn.Module):
    """Temporal attention over patches, spatial attention over channels, FFN; each with adaLN-Zero (scale, shift, gate) from c [B, C, D]."""
    def __init__(self, D, heads, z_cross=False):
        super().__init__()
        self.z_cross = z_cross                                                # card 2026-12-14-split-decoder-zcross: a 4th sub-layer, cross-attention to every z token
        self.n = nn.ModuleList(nn.LayerNorm(D, elementwise_affine=False) for _ in range(4 if z_cross else 3))
        self.ta = nn.MultiheadAttention(D, heads, batch_first=True)
        self.sa = nn.MultiheadAttention(D, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        if z_cross:
            dh = -(-D // heads // 8) * 8; I = heads * dh                      # head dim rounded up to a multiple of 8: the fused SDPA kernels need it
            self.heads, self.xq, self.xkv, self.xo = heads, nn.Linear(D, I), nn.Linear(D, 2 * I), nn.Linear(I, D)
        self.mod = nn.Linear(D, (12 if z_cross else 9) * D); nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)

    def forward(self, h, c, pad, bias=None, zkv=None):                       # zkv [B, C * N, D]: the z tokens (z_cross), padded channels' tokens masked                                 # h [B, C, N, D], c [B, C, D], pad [B, C] True = padding;
        B, C, N, D = h.shape                                                  # bias [B, H, C, C] added to the spatial attention logits
        m = self.mod(F.silu(c))[:, :, None].chunk(12 if self.z_cross else 9, -1)   # [B, C, 1, D] each
        a = (self.n[0](h) * (1 + m[0]) + m[1]).reshape(B * C, N, D)
        h = h + m[2] * self.ta(a, a, a, need_weights=False)[0].reshape(B, C, N, D)
        a = (self.n[1](h) * (1 + m[3]) + m[4]).permute(0, 2, 1, 3).reshape(B * N, C, D)
        kp = pad[:, None].expand(B, N, C).reshape(B * N, C)
        if bias is None:
            o = self.sa(a, a, a, key_padding_mask=kp, need_weights=False)[0]
        else:                                                                 # padding as -inf in the same float mask, row b * N + n, head-major per row
            H = bias.shape[1]; mk = bias.masked_fill(pad[:, None, None], float('-inf'))
            o = self.sa(a, a, a, attn_mask=mk[:, None].expand(B, N, H, C, C).reshape(B * N * H, C, C), need_weights=False)[0]
        h = h + m[5] * o.reshape(B, N, C, D).permute(0, 2, 1, 3)
        if self.z_cross:
            a = (self.n[3](h) * (1 + m[9]) + m[10]).reshape(B, C * N, D)
            H = self.heads; q = self.xq(a).view(B, C * N, H, -1).transpose(1, 2)
            k, v = self.xkv(zkv).view(B, C * N, 2, H, -1).permute(2, 0, 3, 1, 4)
            keep = (~pad)[:, None, None, :, None].expand(B, 1, 1, C, N).reshape(B, 1, 1, C * N)   # broadcast mask: never a [B H Q K] tensor
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=keep).transpose(1, 2).reshape(B, C, N, -1)
            h = h + m[11] * self.xo(o)
        return h + m[8] * self.ff(self.n[2](h) * (1 + m[6]) + m[7])


class DiffusionDecoder(nn.Module):
    def __init__(self, patch_len=100, patch_stride=50, d_z=100, d_s=32, D=100, depth=4, heads=4, style_mode='learned', z_cross=False):
        """style_mode 'learned': s_ch [B, C, d_s], s_glob [B, d_s] from a style encoder. 'raw' (card 2026-12-12-split-diffusion, test 1): s_ch =
        the recording's style features [B, C, d_s] themselves (d_s = 46 on v8), through Linear + LayerNorm, s_glob = their mean over real
        channels (the s_glob argument is ignored), and the channel correlation [B, C, C] as a learned per-block, per-head bias on the spatial
        attention; no style network."""
        super().__init__()
        assert style_mode in ('learned', 'raw'); self.style_mode = style_mode
        self.L, self.S, self.D = patch_len, patch_stride, D
        self.in_x, self.in_z, self.in_c = nn.Linear(patch_len, D), nn.Linear(d_z, D), nn.Linear(FOURIER_DIM, D)
        self.t_mlp = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D))
        self.s_glob, self.s_ch = nn.Linear(d_s, D), nn.Linear(d_s, D)
        self.null_glob, self.null_ch = nn.Parameter(0.02 * torch.randn(d_s)), nn.Parameter(0.02 * torch.randn(d_s))
        self.null_z = nn.Parameter(0.02 * torch.randn(d_z))
        if style_mode == 'raw':
            self.s_norm = nn.LayerNorm(D); self.corr_w = nn.Parameter(torch.zeros(depth, heads))
        self.z_cross = z_cross
        if z_cross:                                                           # keys / values: z + its channel position + its patch time, normed
            self.zk_z, self.zk_c, self.zk_n = nn.Linear(d_z, D), nn.Linear(FOURIER_DIM, D), nn.LayerNorm(D)
        self.blocks = nn.ModuleList(AdaBlock(D, heads, z_cross) for _ in range(depth))
        self.n_out = nn.LayerNorm(D, elementwise_affine=False)
        self.mod_out = nn.Linear(D, 2 * D); self.out = nn.Linear(D, patch_len)
        for l in (self.mod_out, self.out):
            nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)

    def forward(self, xt, z, s_ch, s_glob, t, coords, valid, drop_s=None, drop_z=None, corr=None):
        """xt [B, C, T] noisy window, z [B, C, N, d_z], s_ch [B, C, d_s], s_glob [B, d_s], t [B], coords [B, C, 3], valid [B, C] bool;
        drop_s / drop_z [B] bool: those windows get the learned null instead. -> v_hat [B, C, T]."""
        B, C, T = xt.shape
        if drop_s is not None:
            s_ch = torch.where(drop_s[:, None, None], self.null_ch.expand_as(s_ch), s_ch)
            if self.style_mode == 'learned':
                s_glob = torch.where(drop_s[:, None], self.null_glob.expand_as(s_glob), s_glob)
            else:                                                             # the null style has no correlation
                corr = torch.where(drop_s[:, None, None], torch.zeros_like(corr), corr)
        if drop_z is not None:
            z = torch.where(drop_z[:, None, None, None], self.null_z.expand_as(z), z)
        p = slice_patches_t(xt, self.L, self.S)                               # [B, C, N, L]
        N = p.shape[2]
        h = self.in_x(p) + self.in_z(z) + self.in_c(fourier_features(coords))[:, :, None] + sinusoid(torch.arange(N, device=xt.device), self.D)
        if self.style_mode == 'learned':
            c = self.t_mlp(sinusoid(t, self.D))[:, None] + self.s_glob(s_glob)[:, None] + self.s_ch(s_ch)   # [B, C, D]
        else:
            hs = self.s_norm(self.s_ch(s_ch)); vf = valid[..., None].float()
            c = self.t_mlp(sinusoid(t, self.D))[:, None] + (hs * vf).sum(1, keepdim=True) / vf.sum(1, keepdim=True).clamp_min(1) + hs
        pad = ~valid; zkv = None
        if self.z_cross:
            zkv = self.zk_n(self.zk_z(z) + self.zk_c(fourier_features(coords))[:, :, None] + sinusoid(torch.arange(N, device=xt.device), self.D)).reshape(B, C * N, self.D)
        for i, blk in enumerate(self.blocks):
            h = blk(h, c, pad, None if self.style_mode == 'learned' else self.corr_w[i][None, :, None, None] * corr[:, None], zkv)
        sh, sc = self.mod_out(F.silu(c))[:, :, None].chunk(2, -1)
        return overlap_add_patches(self.out(self.n_out(h) * (1 + sc) + sh), self.S)


@torch.no_grad()
def sample(dec, z, s_ch, s_glob, coords, valid, real, steps=50, w=1.0, gen=None, clip=10.0, x_start=None, t_start=T_STEPS - 1, drop_z=None, corr=None):
    """DDIM (eta 0) from noise; real [B, C, T] bool = real samples (the rest stays 0). Guidance on s: eps(null s) + w (eps(s) - eps(null s)).
    The x0 estimate is clipped to +-clip (targets are trial z-scores), a guard only.
    x_start [B, C, T] with t_start < T - 1: partial noising (SDEdit), x_start noised to t_start, then DDIM from there; drop_z [B] bool: null z."""
    B = z.shape[0]; x = torch.randn(real.shape, device=z.device, generator=gen) * real
    if x_start is not None:
        ab0 = alpha_bar(torch.full((B,), t_start, device=z.device))[:, None, None]; x = (ab0.sqrt() * x_start + (1 - ab0).sqrt() * x) * real
    ts = torch.linspace(t_start, 0, max(2, round(steps * (t_start + 1) / T_STEPS)), device=z.device).round().long()
    no, yes = torch.zeros(B, dtype=torch.bool, device=z.device), torch.ones(B, dtype=torch.bool, device=z.device)
    for i, t in enumerate(ts):
        tb = t.expand(B); ab = alpha_bar(tb)[:, None, None]
        v = dec(x, z, s_ch, s_glob, tb, coords, valid, drop_s=no, drop_z=drop_z, corr=corr)
        if w != 1.0:
            v0 = dec(x, z, s_ch, s_glob, tb, coords, valid, drop_s=yes, drop_z=drop_z, corr=corr); v = v0 + w * (v - v0)   # guidance on v = guidance on eps (linear in both)
        x0 = (ab.sqrt() * x - (1 - ab).sqrt() * v).clamp(-clip, clip)
        e = (x - ab.sqrt() * x0) / (1 - ab).sqrt().clamp_min(1e-4)
        ab_next = alpha_bar(ts[i + 1].expand(B))[:, None, None] if i + 1 < len(ts) else torch.ones_like(ab)
        x = (ab_next.sqrt() * x0 + (1 - ab_next).sqrt() * e) * real
    return x


def backbone_condition(M, x, coords, time_idx, mask, valid, style, corr, style_mode='learned'):
    """The frozen backbone's z and the style condition (no gradient) -> z, s_ch, s_glob, corr: learned = the backbone's style encoder (corr
    None); raw = the style features and correlation themselves (s_glob a placeholder the raw decoder ignores)."""
    with torch.no_grad():
        z, _ = M.stage_features(x, coords, time_idx=time_idx, bool_masked_pos=mask, valid_channels=valid)
        if style_mode == 'raw':
            return z.float(), style.float(), style.new_zeros(style.shape[0], 1).float(), corr.float()
        s_ch, s_glob = M.style_enc(style.float(), corr.float(), coords, valid)
    return z.float(), s_ch.float(), s_glob.float(), None


class _Items(torch.utils.data.Dataset):
    """A PretrainDataset's items plus the raw target window and its real span; a share of windows unmasked (z from the full input)."""
    def __init__(self, pd, unmasked=0.3):
        self.pd, self.unmasked = pd, unmasked

    def __len__(self):
        return len(self.pd)

    def __getattr__(self, k):                                                 # MontageBatchSampler reads base_dataset
        return getattr(self.__dict__['pd'], k)

    def __getitem__(self, i):
        from IO.dataset import visible_input
        x, coords, mask, t, y, valid = self.pd[i]; bd = self.pd.base_dataset
        span = (int(bd.row_valid_start[i]), int(bd.row_valid_end[i]))
        if random.random() < self.unmasked:
            vis = bd.all_vis[bd.trial_to_coords_idx[i]]
            x = visible_input(bd.data[i], None, vis, self.pd.patch_len, self.pd.patch_stride, span); mask = torch.zeros_like(mask)
        y = dict(y, window=bd.target[i], span=torch.tensor(span))
        return x, coords, mask, t, y, valid


def batch_tensors(batch, device):
    """-> x, coords, time_idx, mask, valid, style, corr, x0 [B, C, T], real [B, C, T] bool, the batch's padding channels dropped."""
    from model.pretrain_loop import unpack_batch
    x, coords, time_idx, mask, valid = unpack_batch(batch, device)
    y = batch[4]; keep = batch[5].any(0)
    x0 = y['window'][:, keep].to(device).float(); T = x0.shape[-1]
    ar = torch.arange(T, device=device); sp = y['span'].to(device)
    real = valid[:, :, None] & (ar >= sp[:, :1, None]) & (ar < sp[:, 1:, None])
    return x, coords, time_idx, mask, valid, y['style'][:, keep].to(device), y['style_corr'][:, keep][:, :, keep].to(device), x0 * real, real


def diffusion_loss(dec, x0, real, z, s_ch, s_glob, coords, valid, t=None, eps=None, p_s=0.15, p_z=0.1, corr=None):
    B = x0.shape[0]
    t = torch.randint(0, T_STEPS, (B,), device=x0.device) if t is None else t
    eps = torch.randn_like(x0) if eps is None else eps
    eps = eps * real; ab = alpha_bar(t)[:, None, None]
    xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
    ds = torch.rand(B, device=x0.device) < p_s; dz = torch.rand(B, device=x0.device) < p_z
    v = (ab.sqrt() * eps - (1 - ab).sqrt() * x0) * real
    vh = dec(xt, z, s_ch, s_glob, t, coords, valid, drop_s=ds, drop_z=dz, corr=corr)
    return ((vh - v) ** 2 * real).sum() / real.sum().clamp_min(1)


def train(args):
    from torch.utils.data import DataLoader
    from IO.config import load_config
    from IO.dataset import build_dataset_from_config
    from IO.masking import build_masking_strategy_from_config
    from IO.splits import split_pretrain_subjects
    from IO.wrappers import MontageBatchSampler
    from panels.core.context import load_model
    torch.manual_seed(args.seed); random.seed(args.seed)
    dev = 'cuda'; torch.set_num_threads(args.threads)
    cfg = load_config(args.config); tp = cfg['training_params']['pretrain']; os.makedirs(args.out, exist_ok=True)
    M = load_model(cfg, args.backbone, dev).eval()
    for p_ in M.parameters():
        p_.requires_grad_(False)
    tr_cfg, va_cfg = copy.deepcopy(cfg), copy.deepcopy(cfg)
    for ds_name, (a, b) in split_pretrain_subjects(cfg['dataset_params']['pretrain'], tp.get('train_val_split', 0.9)).items():
        tr_cfg['dataset_params']['pretrain'][ds_name]['subject_to_use'] = a; va_cfg['dataset_params']['pretrain'][ds_name]['subject_to_use'] = b
    tr, va = build_dataset_from_config(tr_cfg, mode='pretrain'), build_dataset_from_config(va_cfg, mode='pretrain')
    ms = build_masking_strategy_from_config(cfg['preprocess_params']['mask'])
    dec = DiffusionDecoder(tr.patch_len, tr.patch_stride, d_z=M.head_dim, d_s=M.style_enc.inp[0].in_features if args.style_mode == 'raw' else M.style_enc.out.out_features,
                           D=args.width, depth=args.depth, heads=args.heads, style_mode=args.style_mode, z_cross=args.z_cross).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    hist = {'train': [], 'val': [], 'seconds': []}
    print(f'decoder parameters {sum(p_.numel() for p_ in dec.parameters()) / 1e6:.2f} M; train {len(tr)}, val {len(va)} windows', flush=True)
    for ep in range(1, args.epochs + 1):
        t0 = time.time(); ms.set_epoch(ep + args.mask_epoch_offset); tr.set_masking(ms); va.set_masking(ms)
        mk = lambda d, sh, um: DataLoader(_Items(d, um), batch_sampler=MontageBatchSampler(d, tp['batch_size'], sh), num_workers=8, pin_memory=True)
        dec.train(); tot, n = 0.0, 0
        for batch in mk(tr, True, args.unmasked):
            x, coords, ti, mask, valid, st, sc, x0, real = batch_tensors(batch, dev)
            z, s_ch, s_glob, cr = backbone_condition(M, x, coords, ti, mask, valid, st, sc, args.style_mode)
            loss = diffusion_loss(dec, x0, real, z, s_ch, s_glob, coords, valid, corr=cr)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0); opt.step()
            tot += float(loss); n += 1
        sched.step(); dec.eval(); vt, vn = 0.0, 0; g = torch.Generator(device=dev)
        with torch.no_grad():                                                 # fixed t grid and seeded noise: comparable across epochs
            for bi, batch in enumerate(mk(va, False, 0.0)):
                x, coords, ti, mask, valid, st, sc, x0, real = batch_tensors(batch, dev)
                z, s_ch, s_glob, cr = backbone_condition(M, x, coords, ti, mask, valid, st, sc, args.style_mode)
                for tt in (100, 300, 500, 700, 900):
                    g.manual_seed(bi * 1000 + tt)
                    e = torch.randn(x0.shape, device=dev, generator=g)
                    vt += float(diffusion_loss(dec, x0, real, z, s_ch, s_glob, coords, valid, t=torch.full((x0.shape[0],), tt, device=dev), eps=e, p_s=0, p_z=0, corr=cr)); vn += 1
        hist['train'].append(tot / n); hist['val'].append(vt / vn); hist['seconds'].append(time.time() - t0)
        print(f'epoch {ep}: train {tot / n:.4f} val {vt / vn:.4f} ({time.time() - t0:.0f} s)', flush=True)
        json.dump(hist, open(os.path.join(args.out, 'history.json'), 'w'))
        torch.save({'decoder': dec.state_dict(), 'args': vars(args), 'dims': dict(patch_len=dec.L, patch_stride=dec.S, d_z=M.head_dim, D=dec.D, depth=args.depth, heads=args.heads, style_mode=args.style_mode, d_s=dec.s_ch.in_features, z_cross=args.z_cross)},
                   os.path.join(args.out, 'last.pth'))


def _selfcheck():
    torch.manual_seed(0); B, C, N, L, S = 2, 5, 9, 20, 10; T = (N - 1) * S + L
    dec = DiffusionDecoder(L, S, d_z=16, d_s=8, D=32, depth=2, heads=4)
    z, s_ch, s_glob = torch.randn(B, C, N, 16), torch.randn(B, C, 8), torch.randn(B, 8)
    coords, valid = torch.randn(B, C, 3) * 0.05, torch.ones(B, C, dtype=torch.bool); valid[1, 4] = False
    x = torch.randn(B, C, T); t = torch.tensor([10, 500])
    assert torch.equal(dec(x, z, s_ch, s_glob, t, coords, valid), torch.zeros(B, C, T))             # adaLN-Zero + zero output layer
    assert torch.allclose(overlap_add_patches(slice_patches_t(x, L, S), S), x, atol=1e-6)            # slice -> fold round trip
    real = valid[:, :, None].expand(B, C, T).clone(); real[0, :, -7:] = False
    x0 = torch.sin(torch.linspace(0, 12, T))[None, None] * torch.randn(B, C, 1) * real               # overfit one batch
    opt = torch.optim.Adam(dec.parameters(), 2e-3)
    for _ in range(1500):
        loss = diffusion_loss(dec, x0, real, z, s_ch, s_glob, coords, valid, p_s=0, p_z=0); opt.zero_grad(); loss.backward(); opt.step()
    dec.eval(); g = torch.Generator().manual_seed(0)
    xs = sample(dec, z, s_ch, s_glob, coords, valid, real, steps=50, gen=g)
    err = float(((xs - x0) ** 2 * real).sum() / (x0 ** 2 * real).sum())
    assert err < 0.2, err                                                                            # DDIM reproduces the overfit batch
    assert (xs[~real] == 0).all()
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    assert torch.allclose(sample(dec, z, s_ch, s_glob, coords, valid, real, steps=5, gen=g1),
                          sample(dec, z, s_ch, s_glob, coords, valid, real, steps=5, w=1.0, gen=g2))  # w = 1: the conditional pass
    dr = DiffusionDecoder(L, S, d_z=16, d_s=8, D=32, depth=2, heads=4, style_mode='raw'); corr = torch.rand(B, C, C)
    assert torch.equal(dr(x, z, s_ch, s_glob, t, coords, valid, corr=corr), torch.zeros(B, C, T))
    with torch.no_grad():
        dr.corr_w.fill_(1.0); dr.out.weight.normal_(); dr.mod_out.weight.normal_(); [b_.mod.weight.normal_() for b_ in dr.blocks]
    o1 = dr(x, z, s_ch, s_glob, t, coords, valid, corr=corr); o2 = dr(x, z, s_ch, s_glob, t, coords, valid, corr=torch.zeros_like(corr))
    assert torch.isfinite(o1).all() and not torch.allclose(o1, o2)                                    # the correlation reaches the output
    o3 = dr(x, z, s_ch, s_glob, t, coords, valid, corr=corr, drop_s=torch.ones(B, dtype=torch.bool))
    assert torch.allclose(o3, dr(x, z, torch.randn_like(s_ch), s_glob, t, coords, valid, corr=torch.rand_like(corr), drop_s=torch.ones(B, dtype=torch.bool)))   # null style ignores s and corr
    dx = DiffusionDecoder(L, S, d_z=16, d_s=8, D=32, depth=2, heads=4, z_cross=True)
    assert torch.equal(dx(x, z, s_ch, s_glob, t, coords, valid), torch.zeros(B, C, T))
    with torch.no_grad():
        dx.out.weight.normal_(); dx.mod_out.weight.normal_(); [b_.mod.weight.normal_() for b_ in dx.blocks]
    z2 = z.clone(); z2[0, 0, 0] += 1.0; z3 = z.clone(); z3[1, 4] += 1.0                               # z3: a padded channel's z
    o1 = dx(x, z, s_ch, s_glob, t, coords, valid)
    assert not torch.allclose(o1[0, 3], dx(x, z2, s_ch, s_glob, t, coords, valid)[0, 3])               # another channel's z reaches channel 3 (cross-attention)
    assert torch.allclose(o1[1, :4], dx(x, z3, s_ch, s_glob, t, coords, valid)[1, :4], atol=1e-6)       # ... a padded channel's z does not, apart from its own token
    print(f'diffusion selfcheck ok (overfit relative error {err:.3f})')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['train', 'check'])
    ap.add_argument('--config'); ap.add_argument('--backbone'); ap.add_argument('--out')
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--lr', type=float, default=2e-4); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--unmasked', type=float, default=0.3); ap.add_argument('--threads', type=int, default=12)
    ap.add_argument('--width', type=int, default=100); ap.add_argument('--depth', type=int, default=4); ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--style-mode', default='learned', choices=['learned', 'raw'])
    ap.add_argument('--z-cross', action='store_true', help='cross-attention from every token to all z tokens in each block')
    ap.add_argument('--mask-epoch-offset', type=int, default=40, help='mask curriculum epoch = epoch + offset (40: the end of the ramp, cap filling on)')
    a = ap.parse_args()
    _selfcheck() if a.cmd == 'check' else train(a)
