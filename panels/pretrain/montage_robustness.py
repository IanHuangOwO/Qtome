"""montage_robustness: how much each layer of a kept channel changes when the other channels are removed -> pretrain/analysis/
montage_robustness.npz (numbers only; the group panel representation draws). Held-out pretrain windows (panels/shared/eval_windows.py)
with >= --mr-min-channels real channels; per window and --mr-keep fraction, a seeded random subset of its real channels is kept and the
rest removed as the deleted channel subsampler removed them (zero signal, not valid). Both inputs go through the backbone
(panels/shared/layers.py); on --rep-tokens sampled (kept channel, real patch) tokens per window, per layer:
  cka      linear CKA between the full-cap and the reduced-cap tokens (1 = the same up to a rotation and a global scale).
  rel_err  ||reduced - full||_F / ||full - mean(full)||_F: the change against the spread of the tokens (0 = unchanged; CKA forgives a
           rotation, this does not).
The embedding sees one token at a time, so it must stay unchanged (the wiring check). The tune waves are built from the channel-pooled z,
so the gains move by design. Random weights are measured too, but their blocks barely change their input (LayerScale starts near 0):
they only ground the embedding and the gains (cached per architecture in output/reference/montage_robustness_random/)."""
import numpy as np
import torch

from panels.core.numbers import save_npz
from panels.pretrain.representation import cka
from panels.shared.eval_windows import batches, eval_windows
from panels.shared.layers import layer_names, layer_outputs, random_like
from panels.shared.ref_cache import MODEL_CODE, arch, cached, code_hash, data_fingerprint

PRESETS = set()


def add_args(flags):
    flags.add('--rep-windows', type=int, default=1024, help='representation: held-out windows')
    flags.add('--rep-tokens', type=int, default=8, help='representation: tokens sampled per window')
    flags.add('--mr-min-channels', type=int, default=32, help='montage_robustness: real channels a window needs')
    flags.add('--mr-keep', type=float, nargs='+', default=[0.5, 0.25], help='montage_robustness: fractions of the real channels kept')


@torch.no_grad()
def collect(model, ds, idx, keep_frac, n_tok, device):
    """-> per layer (full tokens [M, F], reduced tokens [M, F]) on the same sampled kept tokens."""
    model = model.to(device).eval(); full, red = None, None
    for bidx, x, coords, _, valid in batches(ds, idx):
        vk = valid.clone()
        for b, w in enumerate(bidx):
            ch = valid[b].nonzero().flatten(); n = max(2, int(round(keep_frac * len(ch))))
            vk[b, ch[torch.from_numpy(np.random.default_rng(w).permutation(len(ch))[n:])]] = False
        xk = x * vk[:, :, None, None]
        of = layer_outputs(model, x.to(device), coords.to(device), valid.to(device))
        ok = layer_outputs(model, xk.to(device), coords.to(device), vk.to(device))
        real = vk[:, :, None] & (x.abs().amax(dim=(1, 3)) > 0)[:, None, :]                       # [B, C, N] kept channel, real patch
        sel = []
        for b, w in enumerate(bidx):
            cand = real[b].nonzero(); sel.append(cand[torch.from_numpy(np.random.default_rng(w + 1).permutation(len(cand))[:n_tok])])
        pick = lambda outs: [torch.cat([o[b, s[:, 0], s[:, 1]].cpu() for b, s in enumerate(sel)]) for o in outs]
        f, r = pick(of), pick(ok)
        full = f if full is None else [torch.cat(p) for p in zip(full, f)]
        red = r if red is None else [torch.cat(p) for p in zip(red, r)]
    return full, red


def compute(ctx):
    ds, idx = eval_windows(ctx.config, ctx.args.rep_windows); base = ds.base_dataset
    idx = [i for i in idx if int(base.all_valid_channels[base.trial_to_coords_idx[i]].sum()) >= ctx.args.mr_min_channels]
    print(f'  {len(idx)} windows with >= {ctx.args.mr_min_channels} real channels', flush=True)
    names = layer_names(ctx.model); res = {'n_windows': np.array(len(idx)), 'keep': np.array(ctx.args.mr_keep)}
    def run(model):
        out = {}
        for kf in ctx.args.mr_keep:
            full, red = collect(model, ds, idx, kf, ctx.args.rep_tokens, ctx.device)
            out[f'cka_keep{kf}'] = np.array([cka(f.double(), r.double()) for f, r in zip(full, red)])
            out[f'relerr_keep{kf}'] = np.array([float((r - f).norm() / (f - f.mean(0)).norm()) for f, r in zip(full, red)])
        return out
    parts = dict(arch=arch(ctx.checkpoint), windows=ctx.args.rep_windows, tokens=ctx.args.rep_tokens, min_channels=ctx.args.mr_min_channels,
                 keep=ctx.args.mr_keep, layers=names, preprocess=ctx.config['preprocess_params'], data_params=ctx.config['dataset_params']['pretrain'],
                 split=ctx.config['training_params']['pretrain'].get('train_val_split', 0.9),
                 data=data_fingerprint([v['dataset_path'] for v in ctx.config['dataset_params']['pretrain'].values()]),
                 code=code_hash(*MODEL_CODE, 'panels/pretrain/montage_robustness.py', 'panels/pretrain/representation.py'))
    for variant, out in (('trained', run(ctx.model)), ('random', cached('montage_robustness_random', parts, lambda: run(random_like(ctx.checkpoint)), ext='npz'))):
        for kf in ctx.args.mr_keep:
            c, e = out[f'cka_keep{kf}'], out[f'relerr_keep{kf}']
            res[f'{variant}_cka_keep{kf}'], res[f'{variant}_relerr_keep{kf}'] = c, e
            print(f'  {variant} keep {kf}: ' + ' '.join(f'{n} {ci:.2f}/{ei:.2f}' for n, ci, ei in zip(names, c, e)), flush=True)
    ctx.model.to(ctx.device)
    save_npz(ctx.numbers('montage_robustness.npz'), layers=np.array(names), **res)
