"""representation: the geometry of the representation at every depth (embedding, each encoder block, qlet gains and their log power) on held-out pretrain windows
-> pretrain/analysis/representation.npz (numbers only; the group panel representation draws into representation/).

Windows: the held-out pretrain windows shared by the backbone checks (panels/shared/eval_windows.py; --rep-windows, unmasked input). Layers:
panels/shared/layers.py. Tokens = (real channel, real patch) pairs; --rep-tokens per window are sampled (seeded by the window's index, so
every backbone gets the same tokens and the group panel can compare seeds token by token).

Per layer, on the sampled tokens [M, F]:
  CKA         linear CKA between every pair of layers (Kornblith et al. 2019, as Raghu et al. 2021 for ViTs): columns centred,
              ||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F); 1 = the same up to a rotation and a global scale.
  erank       effective rank (Roy & Vetterli 2007): exp of the entropy of the normalised singular values of the centred features.
  twonn       intrinsic dimension by TwoNN (Facco et al. 2017): N / sum log(r2 / r1) over the 2 nearest neighbours (on --rep-id-tokens).
  anisotropy  mean cosine between random pairs of uncentred tokens (0 = spread in every direction, 1 = all on one ray).
  probes      what a linear readout finds at that depth (ridge, alpha by inner leave-one-out). Folds never split a recording (except the
              recording probe, which splits by window): channel = the token's slot (balanced accuracy; slots with >= 30 tokens),
              time = the token's patch index (R^2; FoPE gives no absolute time, so this is what the content tells), band = the log power of
              the token's own input patch in the 5 bands (R^2, mean over bands), dataset = the window-mean features' dataset (balanced
              accuracy; datasets with >= 2 recordings), recording = which recording (subject) a window comes from (balanced accuracy;
              recordings with >= 3 windows). Chance levels are saved beside.
Each number is also computed on the same architecture with random weights (panels/shared/layers.random_like): the grounding, since
adjacent blocks of a residual network stay similar whatever they learned. The trained tokens' features are saved (float16) with their
window / slot / patch ids for the group panel's cross-seed CKA. The random-weight numbers are cached per architecture
(output/reference/representation_random/, panels/shared/ref_cache.py): the seeds of a recipe share them."""
import warnings

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifierCV, RidgeCV
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import GroupKFold

from panels.core.numbers import save_npz
from panels.shared.eval_windows import batches, eval_windows
from panels.shared.layers import layer_names, layer_outputs, random_like, zscore
from panels.shared.ref_cache import MODEL_CODE, arch, cached, code_hash, data_fingerprint

PRESETS = set()
BANDS = (('delta', 1, 4), ('theta', 4, 8), ('alpha', 8, 13), ('beta', 13, 30), ('gamma', 30, 45))
ALPHAS = np.logspace(-2, 4, 7)
PROBES = ('channel', 'time', 'band', 'dataset', 'recording')


def add_args(flags):
    flags.add('--rep-windows', type=int, default=1024, help='representation: held-out windows')
    flags.add('--rep-tokens', type=int, default=8, help='representation: tokens sampled per window')
    flags.add('--rep-id-tokens', type=int, default=4000, help='representation: tokens for the TwoNN intrinsic dimension')


def cka(X, Y):
    """Linear CKA of [M, F1] and [M, F2] (float64 torch), feature-space form."""
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float((Y.T @ X).square().sum() / ((X.T @ X).norm() * (Y.T @ Y).norm()))


def erank(X):
    s = torch.linalg.svdvals(X - X.mean(0)); p = s / s.sum(); p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def twonn(X):
    d = torch.cdist(X, X); d.fill_diagonal_(float('inf')); r = d.topk(2, largest=False).values
    mu = r[:, 1] / r[:, 0]; mu = mu[torch.isfinite(mu) & (r[:, 0] > 0)]
    return float(len(mu) / mu.log().sum())


def anisotropy(X, rng):
    i, j = rng.integers(0, len(X), (2, 20000)); keep = i != j
    Xn = torch.nn.functional.normalize(X, dim=1)
    return float((Xn[i[keep]] * Xn[j[keep]]).sum(1).mean())


def band_power(p, fs):
    """patches [M, L] -> log band power [M, 5] (Hann-windowed periodogram of each patch)."""
    f = np.fft.rfftfreq(p.shape[-1], 1 / fs); P = np.abs(np.fft.rfft(p * np.hanning(p.shape[-1]), axis=-1)) ** 2
    return np.log(np.stack([P[:, (f >= lo) & (f < hi)].mean(-1) for _, lo, hi in BANDS], -1) + 1e-12)


def _cv(make, X, y, groups, score, k=5):
    """Mean test score over GroupKFold folds (features standardised on the training fold)."""
    out = []
    for tr, te in GroupKFold(min(k, len(np.unique(groups)))).split(X, y, groups):
        m, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        out.append(score(y[te], make().fit((X[tr] - m) / sd, y[tr]).predict((X[te] - m) / sd)))
    return float(np.mean(out))


def _keep_classes(y, groups, min_n, by_groups):
    """Rows whose class has >= min_n distinct groups (by_groups) or rows."""
    u, inv = np.unique(y, return_inverse=True)
    n = np.array([len(np.unique(groups[inv == c])) if by_groups else int((inv == c).sum()) for c in range(len(u))])
    return n[inv] >= min_n


def probes(tok, win, meta):
    """tok [M, F], win [W, F] (numpy) -> {probe: score}."""
    warnings.filterwarnings('ignore', module='sklearn')                                     # many classes, few rows per fold: expected
    cls = lambda: RidgeClassifierCV(alphas=ALPHAS, class_weight='balanced')
    reg = lambda: RidgeCV(alphas=ALPHAS)
    bacc = balanced_accuracy_score
    out = {}
    k = meta['ch_keep']
    out['channel'] = _cv(cls, tok[k], meta['slot'][k], meta['tok_rec'][k], bacc)
    out['time'] = _cv(reg, tok, meta['patch'].astype(float), meta['tok_rec'], r2_score)
    out['band'] = _cv(reg, tok, meta['band'], meta['tok_rec'], lambda a, b: r2_score(a, b, multioutput='uniform_average'))
    k = meta['ds_keep']
    out['dataset'] = _cv(cls, win[k], meta['win_ds'][k], meta['win_rec'][k], bacc)
    k = meta['rec_keep']
    out['recording'] = _cv(cls, win[k], meta['win_rec'][k], meta['win_id'][k], bacc, k=3)
    return out


@torch.no_grad()
def collect(model, ds, idx, n_tok, device):
    """-> per layer tokens [M, F] and window means [W, F] (float32 CPU), token / window ids and the input patches of the tokens."""
    model = model.to(device).eval()
    toks, wins, ids, patches = None, None, [], []
    for bidx, x, coords, _, valid in batches(ds, idx):
        outs = layer_outputs(model, x.to(device), coords.to(device), valid.to(device))
        vp = x.abs().amax(dim=(1, 3)) > 0                                                     # [B, N] real patches
        real = (valid[:, :, None] & vp[:, None, :])                                           # [B, C, N]
        sel = []
        for b, w in enumerate(bidx):
            cand = real[b].nonzero()                                                          # [(c, n)]
            pick = cand[torch.from_numpy(np.random.default_rng(w).permutation(len(cand))[:n_tok])]
            sel.append(pick); ids += [(w, int(c), int(n)) for c, n in pick]
            patches.append(x[b, pick[:, 0], pick[:, 1]].numpy())
        rm = real.to(device).float()[..., None]
        t = [torch.cat([o[b, s[:, 0], s[:, 1]].cpu() for b, s in enumerate(sel)]) for o in outs]
        m = [((o * rm).sum((1, 2)) / rm.sum((1, 2))).cpu() for o in outs]
        toks = t if toks is None else [torch.cat([a, b]) for a, b in zip(toks, t)]
        wins = m if wins is None else [torch.cat([a, b]) for a, b in zip(wins, m)]
    return toks, wins, np.array(ids), np.concatenate(patches)


def stats(toks, wins, meta, n_id):
    rng = np.random.default_rng(0); sub = torch.from_numpy(rng.permutation(len(toks[0]))[:n_id])
    T = [t.double() for t in toks]
    L = len(T); C = np.eye(L)
    for i in range(L):
        for j in range(i + 1, L):
            C[i, j] = C[j, i] = cka(T[i], T[j])
    out = {'cka': C, 'erank': np.array([erank(t) for t in T]), 'twonn': np.array([twonn(t[sub].float()) for t in T]),
           'anisotropy': np.array([anisotropy(t, np.random.default_rng(1)) for t in T])}
    pr = [probes(t.numpy(), w.numpy(), meta) for t, w in zip(toks, wins)]
    for p in PROBES:
        out[f'probe_{p}'] = np.array([r[p] for r in pr])
    return out


def compute(ctx):
    ds, idx = eval_windows(ctx.config, ctx.args.rep_windows); base = ds.base_dataset
    fs = float(ctx.config['preprocess_params']['sample_freq']); names = layer_names(ctx.model)
    res = {}
    rparts = dict(arch=arch(ctx.checkpoint), windows=ctx.args.rep_windows, tokens=ctx.args.rep_tokens, id_tokens=ctx.args.rep_id_tokens, layers=names,
                  preprocess=ctx.config['preprocess_params'], data_params=ctx.config['dataset_params']['pretrain'],
                  split=ctx.config['training_params']['pretrain'].get('train_val_split', 0.9),
                  data=data_fingerprint([v['dataset_path'] for v in ctx.config['dataset_params']['pretrain'].values()]),
                  code=code_hash(*MODEL_CODE, 'panels/pretrain/representation.py'))
    for variant in ('trained', 'random'):
        def run(model):
            toks, wins, ids, patches = collect(model, ds, idx, ctx.args.rep_tokens, ctx.device)
            i = names.index('gains_both'); toks[i], wins[i] = zscore(toks[i]), zscore(wins[i])
            return toks, wins, ids, patches
        if variant == 'random':
            st = cached('representation_random', rparts, lambda: stats(*run(random_like(ctx.checkpoint))[:2], meta, ctx.args.rep_id_tokens), ext='npz')
        else:
            toks, wins, ids, patches = run(ctx.model)
            w = np.array(idx); rec = np.array([base.trial_to_coords_idx[i] for i in w]); dsn = np.array([base.dataset_names[i] for i in w])
            tok_rec = np.array([base.trial_to_coords_idx[i] for i in ids[:, 0]])
            band = band_power(patches.astype(np.float64), fs); band = (band - band.mean(0)) / band.std(0)
            meta = dict(slot=ids[:, 1], patch=ids[:, 2], tok_rec=tok_rec, band=band, win_ds=dsn, win_rec=rec, win_id=w)
            meta['ch_keep'] = _keep_classes(ids[:, 1], tok_rec, 30, False)
            meta['ds_keep'] = _keep_classes(dsn, rec, 2, True)
            meta['rec_keep'] = _keep_classes(rec, w, 3, True)
            n_ch = len(np.unique(ids[meta['ch_keep'], 1])); n_ds = len(np.unique(dsn[meta['ds_keep']])); n_rec = len(np.unique(rec[meta['rec_keep']]))
            res.update(chance_channel=np.array(1 / n_ch), chance_dataset=np.array(1 / n_ds), chance_recording=np.array(1 / max(n_rec, 1)),
                       chance_time=np.array(0.0), chance_band=np.array(0.0), n_classes=np.array([n_ch, n_ds, n_rec]),
                       token_ids=ids, **{f'feat_{n}': t.half().numpy() for n, t in zip(names, toks)})
            print(f'  {len(w)} windows, {len(ids)} tokens; probe classes: {n_ch} slots, {n_ds} datasets, {n_rec} recordings (>= 3 windows)', flush=True)
            st = stats(toks, wins, meta, ctx.args.rep_id_tokens)
        res.update({f'{variant}_{k}': v for k, v in st.items()})
        print(f'  {variant}:\n    layer      erank  twonn  aniso  ' + ' '.join(f'{p:>9s}' for p in PROBES))
        for i, n in enumerate(names):
            print(f'    {n:9s} {st["erank"][i]:6.1f} {st["twonn"][i]:6.1f} {st["anisotropy"][i]:6.2f}  '
                  + ' '.join(f'{st[f"probe_{p}"][i]:9.2f}' for p in PROBES), flush=True)
    save_npz(ctx.numbers('representation.npz'), layers=np.array(names), probes=np.array(PROBES), **res)
