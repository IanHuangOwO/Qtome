"""slot_waves: each slot's real wave per recording -> pretrain/analysis/slot_waves_<dataset>.npz (numbers only; the group panels tune_seed_match and
slot_labels match the slots of different seeds on them). A slot's wave is the prior plus the wave network's output for the patch, so it changes per
patch; per recording it is summarised by the strength-weighted (slot strength h) leading eigenvector of the unit waves of all its patches (`shape`,
sign-free: a gain can flip a wave) and their mean power spectrum (`spec`, phase-free). Windows: those of slot_labels --label-dataset (the same
recordings and windows for every backbone: seeded per recording). Needs the BNCI2014009 impute64 loso cell of the backbone (its layout)."""
import os

import numpy as np
import torch
import torch.nn.functional as F

from panels.core.numbers import save_npz
from panels.pretrain.slot_labels import finetune_batches
from panels.shared.tune_dictionary import FS

PRESETS = set()


def add_args(flags):
    flags.add('--wave-datasets', nargs='+', default=['TUAR', 'TUEV', 'CHB_MIT', 'PhysionetMI'], help='slot_waves: the finetune datasets')
    flags.add('--wave-recs', type=int, default=8, help='slot_waves: recordings per dataset (spread out)')
    flags.add('--wave-windows', type=int, default=40, help='slot_waves: random windows per recording')


@torch.no_grad()
def read_waves(model, make_batches, rec_of, device):
    """-> shape [R, K, L], spec [R, K, L//2+1], strength [R, K] (mean h per patch) over the recordings R of rec_of."""
    K, L = model.n_tunes, model.tunes.B.shape[-1]; R = int(rec_of.max()) + 1
    M = torch.zeros(R, K, L, L, dtype=torch.float64); S = torch.zeros(R, K, L // 2 + 1, dtype=torch.float64)
    W = torch.zeros(R, K, dtype=torch.float64); cnt = torch.zeros(R, dtype=torch.float64); i0 = 0
    for _, x, coords, t, valid in make_batches():
        b, N = x.shape[0], x.shape[2]
        out = model.encode_tunes(x.to(device), coords.to(device), t.to(device), valid.to(device))
        w = F.normalize(out.waves.float(), dim=-1).double().cpu()                      # [b*N, K, L], row g = window g // N
        h = out.h.double().cpu()
        rec = torch.as_tensor(rec_of[i0:i0 + b]).repeat_interleave(N); i0 += b
        M.index_add_(0, rec, torch.einsum('gk,gki,gkj->gkij', h, w, w))
        S.index_add_(0, rec, h[..., None] * torch.fft.rfft(w, dim=-1).abs() ** 2)
        W.index_add_(0, rec, h); cnt.index_add_(0, rec, torch.ones(len(rec), dtype=torch.float64))
    vec = torch.linalg.eigh(M)[1][..., -1]                                               # [R, K, L]
    vec = vec * torch.sign(torch.gather(vec, -1, vec.abs().argmax(-1, keepdim=True)))
    return vec.float().numpy(), (S / W[..., None].clamp_min(1e-12)).float().numpy(), (W / cnt[:, None]).float().numpy()


def compute(ctx):
    model = ctx.model.to(ctx.device).eval(); bb = os.path.dirname(os.path.dirname(os.path.dirname(ctx.checkpoint)))
    for ds in ctx.args.wave_datasets:
        try:
            _, n_win, make_batches, rec_of = finetune_batches(bb, ds, ctx.args.wave_recs, ctx.args.wave_windows)
        except Exception as e:
            print(f'  {ds}: skipped ({type(e).__name__}: {e})'); continue
        shape, spec, strength = read_waves(model, make_batches, rec_of, ctx.device)
        save_npz(ctx.numbers(f'slot_waves_{ds}.npz'), shape=shape, spec=spec, strength=strength, freqs=np.fft.rfftfreq(shape.shape[-1], 1 / FS), n_windows=np.array(n_win))
        print(f'  {ds}: {shape.shape[0]} recordings, {n_win} windows')
