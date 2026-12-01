"""raw_probe: the layer_probe on the raw input, the floor every layer should beat -> pretrain/analysis/raw_probe.json (numbers only; the
group panel representation draws it as reference lines). Same Compass loso cells, trials, PCA (training trials, D -> --lp-pca), ridge
and alpha choice as layer_probe / ridge_probe (panels/shared/ridge.loso_scores); the token is the model's own input patch (per-trial
z-scored, real channels), read two ways:
  raw_wave  the patch waveform (patch_length samples): what a linear readout of the raw signal sees (phase-locked activity).
  raw_spec  the log Hann periodogram of the patch, every rfft bin: band power at the patch's resolution (induced activity).
It depends on the preprocessing and the data only, not on the backbone: cached in output/reference/raw_probe/ (panels/shared/ref_cache.py)
and copied to the backbone's analysis folder."""
import json

import numpy as np
import torch

from IO.dataset import build_dataset_from_config
from IO.preprocessing import slice_patches
from IO.splits import load_sessions
from panels.shared.ref_cache import cached, code_hash, data_fingerprint
from panels.shared.ridge import DATASETS, loso_cell, loso_scores

PRESETS = set()


def add_args(flags):
    flags.add('--lp-pca', type=int, default=8, help='layer_probe: PCA components per token (ridge_probe: 8)')


def raw_features(xp):
    """patches [..., L] -> (waveform [..., L], log Hann periodogram [..., L // 2 + 1])."""
    P = torch.fft.rfft(xp * torch.hann_window(xp.shape[-1], periodic=False, dtype=xp.dtype, device=xp.device), dim=-1).abs().square()
    return xp, torch.log(P + 1e-6)


def raw_tokens(cfg, ds, subs):
    """Every trial of the subjects -> {raw_wave, raw_spec: [T, N', Cv, F] float32}, labels, subject per trial (as layer_probe.layer_tokens:
    one subject at a time, real channels only)."""
    pp = cfg['preprocess_params']; L = pp.get('patch_length', 100); S = pp.get('patch_stride', L)
    out, ys, subj = {'raw_wave': [], 'raw_spec': []}, [], []
    for s in subs:
        sc = json.loads(json.dumps(cfg)); sc['dataset_params']['finetune'] = {ds: {**cfg['dataset_params']['finetune'][ds], 'subject_to_use': [str(s)]}}
        base = build_dataset_from_config(sc, mode='finetune').base_dataset
        ci = torch.nonzero(base.all_valid_channels[0]).flatten()
        xp, _ = slice_patches(base.data, L, S)                                                  # [T, C, N', L]
        for k, f in zip(('raw_wave', 'raw_spec'), raw_features(xp[:, ci].float())):
            out[k].append(f.permute(0, 2, 1, 3))                                                # [T, N', Cv, F]
        ys.append(base.labels.numpy()); subj.append(np.full(len(base.data), int(s)))
    return {k: torch.cat(v) for k, v in out.items()}, np.concatenate(ys), np.concatenate(subj)


def compute(ctx):
    parts = dict(preprocess=ctx.config['preprocess_params'], cells=DATASETS, pca=ctx.args.lp_pca,
                 data=data_fingerprint([f'datas/finetune/{ds}' for ds, _ in DATASETS]),
                 code=code_hash('panels/pretrain/raw_probe.py', 'configs/finetune_protocols.json', 'configs/Choir/protocol_heads.json', 'model/Choir/finetune/protocol.py'))
    res = cached('raw_probe', parts, lambda: _compute(ctx.config, ctx.checkpoint, ctx.args.lp_pca))
    json.dump(res, open(ctx.numbers('raw_probe.json'), 'w'), indent=2)


def _compute(config, checkpoint, n_pca):
    res = {}
    for ds, proto in DATASETS:
        cfg, ds_args, sessions, subs = loso_cell(config, checkpoint, ds, proto)
        feats, y, subj = raw_tokens(cfg, ds, subs)
        keep = np.isin(load_sessions(cfg, ds_args, subs, subj), sessions) if sessions is not None else np.ones(len(y), bool)
        res[ds] = {k: float(np.mean(list(loso_scores(z, y, subj, keep, subs, n_pca).values()))) for k, z in feats.items()}
        print(f'  {ds}: ' + ' '.join(f'{k} {v * 100:.1f}' for k, v in res[ds].items()), flush=True)
    return res
