"""temporal_ablation: does each block's temporal attention do more than average the window? -> pretrain/analysis/temporal_ablation.json
(numbers only; the group panel representation draws). On the held-out pretrain windows (panels/shared/eval_windows.py, the fixed test
masks of backbone_eval), the reconstruction error with one block's temporal attention replaced at test time by a plain average over the
window's real patches (the same value and output projections, uniform weights: no content, no position), against the intact model.
Conditions: baseline, uniform_b<i> (one block), uniform_b1-5, uniform_b6-8, uniform_all, and time_off (FoPE given position 0 for every
patch: the attention keeps its content but loses order and distance; backbone_eval's ablation). Scores: masked MSE on the scored tokens
of each test mask (token_runs, random_channel, channel_cluster, time_block) and the unmasked reconstruction MSE.
A block whose uniform swap costs ~nothing uses its temporal attention as a window average; a large cost means it relies on where it
looks. Not a retrain: the rest of the network was trained with the real attention."""
import json

import torch
import torch.nn.functional as F

from panels.pretrain.backbone_eval import time_position
from panels.shared.eval_windows import batches, eval_windows, make_mask
from panels.shared.mask_baselines import run_model

PRESETS = set()
KINDS = ('token_runs', 'random_channel', 'channel_cluster', 'time_block')


def add_args(flags):
    flags.add('--ta-windows', type=int, default=256, help='temporal_ablation: held-out windows')


def _uniform(block):
    def f(x, kpm, temporal_rot, temporal_bias=None):
        mha = block.temporal_attn; D = x.shape[-1]
        v = F.linear(x, mha.in_proj_weight[2 * D:], mha.in_proj_bias[2 * D:])                   # [BC, N, D]
        w = torch.ones(x.shape[:2], device=x.device) if kpm is None else (~kpm).float()
        m = (v * w[..., None]).sum(1, keepdim=True) / w.sum(1, keepdim=True)[..., None].clamp_min(1)
        return mha.out_proj(m.expand_as(v))
    return f


class swapped:
    """While inside, the listed blocks' temporal attention is the uniform average."""
    def __init__(self, model, blocks):
        self.blocks = [model.encoder.blocks[i] for i in blocks]

    def __enter__(self):
        for b in self.blocks:
            b._temporal_attention = _uniform(b)

    def __exit__(self, *exc):
        for b in self.blocks:
            b.__dict__.pop('_temporal_attention', None)


@torch.no_grad()
def compute(ctx):
    model = ctx.model.to(ctx.device).eval(); n = len(model.encoder.blocks)
    conds = {'baseline': [], **{f'uniform_b{i + 1}': [i] for i in range(n)}, 'uniform_b1-5': list(range(5)), 'uniform_b6-8': list(range(5, n)),
             'uniform_all': list(range(n)), 'time_off': None}
    ds, idx = eval_windows(ctx.config, ctx.args.ta_windows); bd = ds.base_dataset
    acc = {c: {k: [0.0, 0] for k in ('unmasked',) + KINDS} for c in conds}
    for wids, x, coords, t, valid in batches(ds, idx):
        B, C, N, L = x.shape
        vt = torch.stack([ds._valid_masks[w].view(C, N) for w in wids])
        real = (x.abs().amax(-1) > 0) & valid[:, :, None]
        masks = {}
        for kind in KINDS:
            ms = [make_mask(kind, vt[b], coords[b], wids[b], {}, bd.all_named_slots[bd.trial_to_coords_idx[wids[b]]]) for b in range(B)]
            masks[kind] = (torch.stack([torch.zeros(C, N, dtype=torch.bool) if m is None else m for m, _ in ms]),
                           torch.stack([torch.zeros(C, N, dtype=torch.bool) if s is None else s for _, s in ms]))
        for c, blocks in conds.items():
            with (time_position(model, 'time_off') if blocks is None else swapped(model, blocks)):
                for kind, (mp, sc) in [('unmasked', (None, real))] + list(masks.items()):
                    if not sc.any():
                        continue
                    r = run_model(model, ctx.device, x, coords, t, bool_masked_pos=mp, valid_channels=valid).recon.float()
                    e = (r - x).pow(2).mean(-1)
                    acc[c][kind][0] += float(e[sc].sum()); acc[c][kind][1] += int(sc.sum())
    res = {c: {k: s / max(m, 1) for k, (s, m) in v.items()} for c, v in acc.items()}
    json.dump({'windows': len(idx), 'conditions': res}, open(ctx.numbers('temporal_ablation.json'), 'w'), indent=2)
    base = res['baseline']
    print(f"  {'condition':14s} " + ' '.join(f'{k:>15s}' for k in base))
    for c, v in res.items():
        print(f'  {c:14s} ' + ' '.join(f'{v[k]:8.4f} ({(v[k] / base[k] - 1) * 100:+5.1f}%)' for k in base), flush=True)
