"""artifact_probe: can a linear readout of each layer tell an artifact window from background, and which artifact it is? -> pretrain/analysis/
artifact_probe.json (numbers only; the group panel representation draws). TUAR (not in the pretraining corpus): --ap-patients patients
spread over the corpus that have >= --ap-windows / 2 windows of both labels, up to --ap-windows / 2 of each (seeded by the patient), read as
the finetune cache gives them (per-trial z-scored, 5 s). Window type: panels/shared/tuar_types.py (bckg, eyem, musc, elec, chew; mixed left
out of the type probe). Per layer (panels/shared/layers.py) and on the raw input patch (raw_probe.raw_features: waveform, log periodogram):
PCA of the training folds' tokens (D -> --lp-pca), flatten over patches and channels (the channels every chosen patient has), standardise,
RidgeClassifierCV (alpha by efficient leave-one-out), GroupKFold by patient (5 folds) -> balanced accuracy:
  binary  artifact vs background.
  type    background and the artifact types with >= 5 patients.
Readable is good here (an artifact the code separates can be removed from it), the opposite of the dataset / recording probes. Annotations
are window-level (the bipolar montage's channel is ignored), so this says nothing about where on the scalp. Random weights too. Cached
(panels/shared/ref_cache.py): the raw rows per data and options (output/reference/artifact_probe_raw/), the random weights per architecture
(output/reference/artifact_probe_random/)."""
import copy
import json
import warnings

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from IO.dataset import build_dataset_from_config
from IO.preprocessing import slice_patches
from panels.pretrain.raw_probe import raw_features
from panels.shared.layers import layer_names, layer_outputs, random_like, zscore
from panels.shared.ref_cache import MODEL_CODE, arch, cached, code_hash, data_fingerprint
from panels.shared.ridge import _pca_axes
from panels.shared.tuar_types import TYPES, window_types

PRESETS = set()
ROOT = 'datas/finetune/TUAR'


def add_args(flags):
    flags.add('--lp-pca', type=int, default=8, help='layer_probe: PCA components per token (ridge_probe: 8)')
    flags.add('--ap-patients', type=int, default=40, help='artifact_probe: TUAR patients')
    flags.add('--ap-windows', type=int, default=30, help='artifact_probe: windows per patient (half artifact, half background)')


def load_windows(config, n_pat, n_win):
    """-> [(patient, data [n, C, T], valid [C], coords [C, 3], label [n], type [n])] for up to n_pat patients, spread over the corpus."""
    subs = list(json.load(open(f'{ROOT}/metadata.json'))['data_structure'])
    order = subs[::2] + subs[1::2]                                                                   # spread: every other patient first
    out = []
    for s in order:
        cfg = copy.deepcopy(config)
        cfg['dataset_params']['finetune'] = {'TUAR': {'dataset_path': ROOT, 'subject_to_use': [str(s)], 'channels_to_use': ['all']}}
        base = build_dataset_from_config(cfg, mode='finetune').base_dataset
        y = base.labels.numpy(); t = window_types(s, y)
        if t is None:
            continue
        rng = np.random.default_rng(int(s)); a, b = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        if min(len(a), len(b)) < n_win // 2:
            continue
        sel = np.sort(np.r_[rng.permutation(a)[:n_win // 2], rng.permutation(b)[:n_win // 2]])
        out.append((int(s), base.data[sel], base.all_valid_channels[0], base.all_coords[0], y[sel], t[sel]))
        if len(out) == n_pat:
            break
    return out


@torch.no_grad()
def tokens(model, wins, slots, L, S, device, batch_size=32):
    """-> per layer, then raw_wave, raw_spec: [W, N', len(slots), F] float16."""
    model = model.to(device).eval(); per = None
    for _, x, valid, coords, _, _ in wins:
        for i in range(0, len(x), batch_size):
            xp, _ = slice_patches(x[i:i + batch_size], L, S); b = len(xp)
            outs = layer_outputs(model, xp.to(device), coords[None].expand(b, -1, -1).to(device), valid[None].expand(b, -1).to(device))
            outs += list(raw_features(xp.float().to(device)))                                            # [b, C, N', F] like the layers
            t = [o.permute(0, 2, 1, 3)[:, :, slots].half().cpu() for o in outs]
            per = [[v] for v in t] if per is None else [p + [v] for p, v in zip(per, t)]
    return [torch.cat(p) for p in per]


def score(z, y, groups, n_pca, k=5):
    """GroupKFold balanced accuracy of the per-token-PCA ridge readout."""
    W, N, C, D = z.shape; out = []
    for tr, te in GroupKFold(k).split(y, y, groups):
        mu, A = _pca_axes(z[torch.from_numpy(tr)].reshape(-1, D), min(n_pca, D))
        f = ((z - mu) @ A).reshape(W, -1).numpy(); m, sd = f[tr].mean(0), f[tr].std(0) + 1e-6
        clf = RidgeClassifierCV(alphas=np.logspace(-2, 5, 8), class_weight='balanced').fit((f[tr] - m) / sd, y[tr])
        out.append(balanced_accuracy_score(y[te], clf.predict((f[te] - m) / sd)))
    return float(np.mean(out))


def compute(ctx):
    warnings.filterwarnings('ignore', module='sklearn')
    pp = ctx.config['preprocess_params']; L = pp.get('patch_length', 100); S = pp.get('patch_stride', L)
    wins = load_windows(ctx.config, ctx.args.ap_patients, ctx.args.ap_windows)
    slots = torch.nonzero(torch.stack([w[2] for w in wins]).all(0)).flatten()
    y = np.concatenate([w[4] for w in wins]); typ = np.concatenate([w[5] for w in wins]); pat = np.concatenate([np.full(len(w[4]), w[0]) for w in wins])
    keep_t = typ < TYPES.index('mixed')
    n_pat = {k: len(np.unique(pat[keep_t & (typ == k)])) for k in np.unique(typ[keep_t])}
    keep_t &= np.isin(typ, [k for k, n in n_pat.items() if n >= 5])
    names = layer_names(ctx.model) + ['raw_wave', 'raw_spec']
    res = {'layers': names, 'n_patients': len(wins), 'n_windows': int(len(y)), 'n_channels': int(len(slots)),
           'types': [TYPES[k] for k in np.unique(typ[keep_t])], 'type_windows': {TYPES[k]: int((typ[keep_t] == k).sum()) for k in np.unique(typ[keep_t])}}
    print(f"  {len(wins)} patients, {len(y)} windows, {len(slots)} channels; types {res['type_windows']}", flush=True)
    def run(model, rows):
        per = tokens(model, wins, slots, L, S, ctx.device); out = {'binary': [], 'type': []}
        for n, z in zip(names, per):
            if n not in rows:
                continue
            z = zscore(z.float()) if n == 'gains_both' else z.float()
            out['binary'].append(score(z, y, pat, ctx.args.lp_pca))
            out['type'].append(score(z[torch.from_numpy(keep_t)], typ[keep_t], pat[keep_t], ctx.args.lp_pca))
        return out
    model_rows, raw_rows = names[:-2], names[-2:]
    base = dict(patients=ctx.args.ap_patients, windows=ctx.args.ap_windows, pca=ctx.args.lp_pca, preprocess=ctx.config['preprocess_params'],
                data=data_fingerprint([ROOT]), code=code_hash('panels/pretrain/artifact_probe.py', 'panels/pretrain/raw_probe.py', 'panels/shared/tuar_types.py'))
    raw = cached('artifact_probe_raw', base, lambda: run(ctx.model, raw_rows))                      # the raw rows do not depend on the model
    rnd = cached('artifact_probe_random', dict(base, arch=arch(ctx.checkpoint), layers=model_rows, model_code=code_hash(*MODEL_CODE)),
                 lambda: run(random_like(ctx.checkpoint), model_rows))
    trained = run(ctx.model, model_rows)
    for variant, v in (('trained', trained), ('random', rnd)):
        res[variant] = {k: v[k] + raw[k] for k in ('binary', 'type')}
        for i, n in enumerate(names):
            print(f"  {variant} {n}: binary {res[variant]['binary'][i]:.3f} type {res[variant]['type'][i]:.3f}", flush=True)
    ctx.model.to(ctx.device)
    json.dump(res, open(ctx.numbers('artifact_probe.json'), 'w'), indent=2)
