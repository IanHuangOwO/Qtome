"""layer_probe: the ridge_probe at every depth (embedding, each encoder block, tune gains and their log power) -> pretrain/analysis/layer_probe.json (numbers only;
the group panel representation draws). Same Compass loso cells, PCA (training trials, D -> --lp-pca), ridge and alpha choice as ridge_probe
(panels/shared/ridge.loso_scores); only the tokens change, read with panels/shared/layers.py on the GPU and stored in float16 like the
feature cache, so block8 (= z) reproduces ridge_probe's number (checked and printed when ridge_probe.json exists). Also run on the same
architecture with random weights (the grounding; cached per architecture in output/reference/layer_probe_random/, the seeds of a
recipe share it). Where in depth does the task class become linearly readable, and does it fall off
before z?"""
import json
import os

import numpy as np
import torch

from IO.dataset import build_dataset_from_config
from IO.preprocessing import slice_patches
from IO.splits import load_sessions
from panels.shared.layers import layer_names, layer_outputs, random_like, zscore
from panels.shared.ref_cache import MODEL_CODE, arch, cached, code_hash, data_fingerprint
from panels.shared.ridge import DATASETS, loso_cell, loso_scores

PRESETS = set()


def add_args(flags):
    flags.add('--lp-pca', type=int, default=8, help='layer_probe: PCA components per token (ridge_probe: 8)')


@torch.no_grad()
def layer_tokens(model, cfg, ds, subs, batch_size=64):
    """Every trial of the subjects -> per layer [T, N', Cv, F] float16, labels, subject per trial (as model/Choir/finetune/feature_cache.py
    builds the cache: one subject at a time, real channels only, no imputation)."""
    model = model.cuda().eval(); pp = cfg['preprocess_params']; L = pp.get('patch_length', 100); S = pp.get('patch_stride', L)
    assert not cfg['dataset_params']['finetune'][ds].get('impute_missing_channels') and not cfg['dataset_params']['finetune'][ds].get('coords_transform')
    per, ys, subj = None, [], []
    for s in subs:
        sc = json.loads(json.dumps(cfg)); sc['dataset_params']['finetune'] = {ds: {**cfg['dataset_params']['finetune'][ds], 'subject_to_use': [str(s)]}}
        base = build_dataset_from_config(sc, mode='finetune').base_dataset
        valid, coords = base.all_valid_channels[0], base.all_coords[0]; ci = torch.nonzero(valid).flatten().cuda()
        for i in range(0, len(base.data), batch_size):
            xp, _ = slice_patches(base.data[i:i + batch_size], L, S); b = len(xp)
            outs = layer_outputs(model, xp.cuda(), coords[None].expand(b, -1, -1).cuda(), valid[None].expand(b, -1).cuda())
            t = [o.permute(0, 2, 1, 3)[:, :, ci].half().cpu() for o in outs]                     # [b, N', Cv, F]
            per = [[x] for x in t] if per is None else [p + [x] for p, x in zip(per, t)]
        ys.append(base.labels.numpy()); subj.append(np.full(len(base.data), int(s)))
    return [torch.cat(p) for p in per], np.concatenate(ys), np.concatenate(subj)


def compute(ctx):
    names = layer_names(ctx.model); ref_path = ctx.numbers('ridge_probe.json')
    ref = json.load(open(ref_path)) if os.path.exists(ref_path) else {}
    res = {'layers': names}
    for ds, proto in DATASETS:
        cfg, ds_args, sessions, subs = loso_cell(ctx.config, ctx.checkpoint, ds, proto)
        res[ds] = {}
        def run(model):
            per, y, subj = layer_tokens(model, cfg, ds, subs)
            keep = np.isin(load_sessions(cfg, ds_args, subs, subj), sessions) if sessions is not None else np.ones(len(y), bool)
            means = []
            for n, z in zip(names, per):
                z = zscore(z.float()) if n == 'gains_both' else z.float()
                sc = loso_scores(z, y, subj, keep, subs, ctx.args.lp_pca); means.append(float(np.mean(list(sc.values()))))
            return means
        res[ds]['trained'] = run(ctx.model)
        parts = dict(arch=arch(ctx.checkpoint), cell=[ds, proto], preprocess=ctx.config['preprocess_params'], pca=ctx.args.lp_pca, layers=names,
                     data=data_fingerprint([f'datas/finetune/{ds}']), code=code_hash(*MODEL_CODE, 'panels/pretrain/layer_probe.py', 'configs/finetune_protocols.json', 'configs/Choir/protocol_heads.json', 'model/Choir/finetune/protocol.py'))
        res[ds]['random'] = cached('layer_probe_random', parts, lambda: run(random_like(ctx.checkpoint)))
        for variant in ('trained', 'random'):
            print(f'  {ds} {variant}: ' + ' '.join(f'{n} {m * 100:.1f}' for n, m in zip(names, res[ds][variant])), flush=True)
        if ds in ref and ctx.args.lp_pca == 8:
            last = f'block{len(ctx.model.encoder.blocks)}'; d = res[ds]['trained'][names.index(last)] - ref[ds]['mean']
            print(f'  {ds}: {last} - ridge_probe = {d * 100:+.2f} points ({"ok" if abs(d) < 1e-6 else "DIFFERS"})', flush=True)
    ctx.model.to(ctx.device)
    json.dump(res, open(ctx.numbers('layer_probe.json'), 'w'), indent=2)
