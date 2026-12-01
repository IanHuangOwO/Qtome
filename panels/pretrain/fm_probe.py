"""fm_probe: the layer_probe on other EEG foundation models (LaBraM, CBraMod, EEGPT; panels/shared/fm.py) -> pretrain/analysis/fm_probe.json
(numbers only; the group panel representation draws them beside Choir's). Nothing here depends on the backbone being analysed: every number
is cached once per model, weights, adapter code, preprocessing and data (output/reference/fm_probe/, panels/shared/ref_cache.py), and the
panel only copies it to the run's analysis folder.

Same Compass loso cells, trials, subjects and ridge as layer_probe (panels/shared/ridge.loso_scores); the tokens are the model's own
(its patches, the channels it knows). Two PCA settings per layer:
  pca8     --lp-pca components per token, as Choir's probe (a model with fewer, longer tokens gets fewer features per second);
  matched  the same number of features per trial as Choir's probe gets on that cell: round(8 x Choir's tokens / the model's tokens),
           at most the token width.
Grounding per model: the same architecture with random weights, and the raw floor on the model's own grid (raw_probe.raw_features of
the model's input patches: waveform and log periodogram, in the model's unit and rate)."""
import json
import os

import numpy as np
import torch

from IO.dataset import build_dataset_from_config
from IO.preprocessing import slice_patches
from IO.splits import load_sessions
from panels.pretrain.raw_probe import raw_features
from panels.shared.fm import ADAPTERS, FM_ROOT, TYPICAL_UV
from panels.shared.ref_cache import cached, code_hash, data_fingerprint
from panels.shared.ridge import DATASETS, loso_cell, loso_scores

PRESETS = set()


def add_args(flags):
    flags.add('--lp-pca', type=int, default=8, help='layer_probe: PCA components per token (ridge_probe: 8)')
    flags.add('--fm-models', nargs='+', default=list(ADAPTERS), help='fm_probe: the other foundation models')


def _weights_id(name):
    """stat of the weight files the adapter loads (a new download gives a new cache key)."""
    files = {'CBraMod': ['weights/cbramod_pretrained_weights.pth'], 'LaBraM': ['LaBraM/checkpoints/labram-base.pth'],
             'EEGPT': ['weights/eegpt_braindecode.bin']}[name]
    return [(f, os.path.getsize(os.path.join(FM_ROOT, f))) for f in files]


@torch.no_grad()
def fm_tokens(adapter, model, cfg, ds, subs, batch_size=32):
    """Every trial of the subjects -> (layer names, per layer [T, N', C', F] float16, raw [waveform, periodogram] on the model's grid,
    labels, subject per trial, Choir's token count per trial)."""
    pp = cfg['preprocess_params']; L = pp.get('patch_length', 100); S = pp.get('patch_stride', L)
    per, raws, ys, subj, names_out, n_q = None, None, [], [], None, None
    for s in subs:
        sc = json.loads(json.dumps(cfg)); sc['dataset_params']['finetune'] = {ds: {**cfg['dataset_params']['finetune'][ds], 'subject_to_use': [str(s)]}}
        base = build_dataset_from_config(sc, mode='finetune').base_dataset
        slots = torch.nonzero(base.all_valid_channels[0]).flatten().tolist(); nm = base.all_named_slots[0]
        names = [base.channel_names[i] if nm[i] else None for i in slots]
        n_q = slice_patches(base.data[:1, slots], L, S)[0].shape[2] * len(slots)
        for i in range(0, len(base.data), batch_size):
            x = base.data[i:i + batch_size, slots].float().cuda()
            names_out, outs, keep = adapter.layers(model, x, names)
            xin, _ = adapter.prepare(x, names)                                                  # [b, C', T'] in the model's unit and rate
            xr = xin.reshape(*xin.shape[:2], -1, adapter.patch).permute(0, 2, 1, 3)              # [b, N', C', patch]
            r = [f.half().cpu() for f in raw_features(xr.float())]
            t = [o.half().cpu() for o in outs]
            per = [[v] for v in t] if per is None else [p + [v] for p, v in zip(per, t)]
            raws = [[v] for v in r] if raws is None else [p + [v] for p, v in zip(raws, r)]
        ys.append(base.labels.numpy()); subj.append(np.full(len(base.data), int(s)))
    return names_out, [torch.cat(p) for p in per], [torch.cat(p) for p in raws], np.concatenate(ys), np.concatenate(subj), n_q


def _probe(feats, y, subj, keep, subs, n_pca, n_q):
    out = {'pca8': [], 'matched': [], 'matched_k': []}
    for z in feats:
        T, N, C, D = z.shape; k = int(min(D, max(1, round(n_pca * n_q / (N * C)))))
        for key, kk in (('pca8', min(n_pca, D)), ('matched', k)):
            out[key].append(float(np.mean(list(loso_scores(z.float(), y, subj, keep, subs, kk).values()))))
        out['matched_k'].append(k)
    return out


def _compute(config, checkpoint, name, n_pca):
    a = ADAPTERS[name]; res = {}
    for ds, proto in DATASETS:
        cfg, ds_args, sessions, subs = loso_cell(config, checkpoint, ds, proto)
        res[ds] = {}
        for variant in ('trained', 'random'):
            model = a.load(random=variant == 'random').cuda()
            layers, per, raws, y, subj, n_q = fm_tokens(a, model, cfg, ds, subs)
            keep = np.isin(load_sessions(cfg, ds_args, subs, subj), sessions) if sessions is not None else np.ones(len(y), bool)
            res[ds][variant] = _probe(per, y, subj, keep, subs, n_pca, n_q)
            if variant == 'trained':
                rp = _probe(raws, y, subj, keep, subs, n_pca, n_q)
                res[ds]['layers'] = layers; res[ds]['raw'] = {'raw_wave': rp['pca8'][0], 'raw_spec': rp['pca8'][1]}
                res[ds]['grid'] = {'tokens_per_trial': int(per[0].shape[1] * per[0].shape[2]), 'tune_tokens_per_trial': int(n_q)}
            print(f"  {name} {ds} {variant}: " + ' '.join(f'{l} {v * 100:.1f}' for l, v in zip(layers, res[ds][variant]['pca8'])), flush=True)
            del per, model
        print(f"  {name} {ds} raw: " + ' '.join(f'{k} {v * 100:.1f}' for k, v in res[ds]['raw'].items()), flush=True)
    return res


def compute(ctx):
    out = {}
    for name in ctx.args.fm_models:
        parts = dict(model=name, weights=_weights_id(name), uv=TYPICAL_UV, pca=ctx.args.lp_pca, cells=DATASETS, preprocess=ctx.config['preprocess_params'],
                     data=data_fingerprint([f'datas/finetune/{ds}' for ds, _ in DATASETS]),
                     code=code_hash('panels/shared/fm.py', 'panels/pretrain/fm_probe.py', 'panels/pretrain/raw_probe.py', 'configs/finetune_protocols.json',
                                    os.path.join(FM_ROOT, 'EEG-FM-Benchmark', 'models', 'FM', name, '*.py')))
        out[name] = cached('fm_probe', parts, lambda: _compute(ctx.config, ctx.checkpoint, name, ctx.args.lp_pca))
    json.dump(out, open(ctx.numbers('fm_probe.json'), 'w'), indent=2)
