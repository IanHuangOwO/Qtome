"""split_condition: how much of the recording stays in the content code z -> pretrain/analysis/split_condition.json + .md (numbers only).
Held-out pretrain windows (panels/shared/eval_windows.py), no mask; the input as finetuning reads it (visible_input: full-set whitening).
z = the encoder output, time-mean per channel (z_ch), pooled over real channels (z_pool). Port of docs/files/2026-12-12-split-metrics/condition2.py
(the numbers of the cards 2026-12-12-split-v8 .. 2026-12-13-split-v11 and the paper's Table 2):
  dataset share        between-dataset variance of z_pool / its total
  recording share      between-recording variance inside each dataset / the total
  recording 1-NN       leave-one-out nearest neighbour (cosine, standardised z_pool) inside a dataset finds the same recording; with its chance
  style leakage R2     ridge from z_ch to the channel's 11 v5 style features (IO/dataset.py style_features), 5 folds grouped by recording;
                       read against coord-only R2 (the same from the coordinate Fourier features: what position alone explains)
  z eff rank           exp(entropy) of z_pool's covariance eigenvalues (collapse check)
  s_glob               effective rank and spread over recordings of the style code
  swap ratio, val masked  from the run's history.json (the swap test in validation: masked MSE with another recording's style / own)
Recordings with >= 2 windows; the 1-NN on datasets with >= 2 such recordings."""
import json
import os

import numpy as np
import torch

PRESETS = {'standard'}
RECORDING_OK = True


def add_args(flags):
    flags.add('--sc-windows', type=int, default=100000, help='split_condition: at most this many held-out windows (default: all)')


def eff_rank(X):
    ev = np.clip(np.linalg.eigvalsh(np.cov(X.T)), 0, None); p = ev / ev.sum(); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def ridge_r2(X, Y, groups, lam=0.1):
    ug = np.unique(groups); rng = np.random.default_rng(0); fold = dict(zip(ug, rng.permutation(len(ug)) % 5)); f = np.array([fold[g] for g in groups])
    pred = np.zeros_like(Y)
    for k in range(5):
        tr, te = f != k, f == k; mx, my = X[tr].mean(0), Y[tr].mean(0); sx = X[tr].std(0) + 1e-8
        A = (X[tr] - mx) / sx; W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (Y[tr] - my))
        pred[te] = (X[te] - mx) / sx @ W + my
    return float(1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def shares(Z, G, DS):
    """z_pool [n, D], recording ids, dataset names -> dataset share, recording share (within dataset), 1-NN and its chance."""
    mu = Z.mean(0); tot = ((Z - mu) ** 2).sum()
    dsh = sum(((Z[DS == d].mean(0) - mu) ** 2).sum() * (DS == d).sum() for d in np.unique(DS)) / tot
    rsh = sum(((Z[G == g].mean(0) - Z[DS == DS[G == g][0]].mean(0)) ** 2).sum() * (G == g).sum() for g in np.unique(G)) / tot
    Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-8); Zs /= np.linalg.norm(Zs, axis=1, keepdims=True); hit, ch = [], []
    for d in np.unique(DS):
        i = np.flatnonzero(DS == d)
        if len(np.unique(G[i])) < 2:
            continue
        S = Zs[i] @ Zs[i].T; np.fill_diagonal(S, -np.inf); hit += list(G[i][S.argmax(1)] == G[i]); ch += [1 / len(np.unique(G[i]))] * len(i)
    return float(dsh), float(rsh), float(np.mean(hit)), float(np.mean(ch))


def _feat_cov(z):
    """z [C, N, D] one window -> the within-channel feature covariance over patches, averaged over channels, upper triangle [D (D + 1) / 2]:
    a recording reader that a per-feature mean and variance removal does not target (card 2026-12-15-split-v15-predicted-norm)."""
    z = z.float(); z = z - z.mean(1, keepdim=True)
    Cv = torch.einsum('cnd,cne->de', z, z) / (z.shape[0] * max(z.shape[1] - 1, 1))
    iu = torch.triu_indices(Cv.shape[0], Cv.shape[0])
    return Cv[iu[0], iu[1]].cpu().numpy()


def _selfcheck():
    rng = np.random.default_rng(0); G = np.repeat(np.arange(6), 5); DS = np.where(G < 3, 'a', 'b')
    Z = rng.normal(size=(30, 4)) * 0.01 + np.eye(6)[G][:, :4] * 5                          # recordings 0..3 separable, 4 and 5 not
    d, r, nn, c = shares(Z, G, DS)
    assert 0 <= d <= 1 and 0 <= r <= 1 and nn > c and abs(c - 1 / 3) < 1e-9, (d, r, nn, c)
    X = rng.normal(size=(200, 3)); g = np.repeat(np.arange(40), 5)
    assert ridge_r2(X, X @ np.ones((3, 2)), g) > 0.99 and ridge_r2(X, rng.normal(size=(200, 2)), g) < 0.1


_selfcheck()


def compute(ctx):
    from IO.dataset import visible_input
    from model.Split.embeddings import fourier_features
    from panels.shared.eval_windows import eval_windows
    ds, idx = eval_windows(ctx.config, ctx.args.sc_windows); b = ds.base_dataset; M = ctx.model
    zp, zc, fc, cc, gch, grec, sg, gds, zr, zcr, zcov, zcov0 = [], [], [], [], [], [], [], [], [], [], [], []
    with torch.no_grad():
        for i in idx:
            x, coords, _, t, y, valid = ds[i]; v = torch.as_tensor(valid).bool()
            if v.sum() < 2:
                continue
            vis = b.all_vis[b.trial_to_coords_idx[i]] if getattr(b, 'all_vis', None) else None
            if vis is not None:                                              # no mask -> full-set whitening (what finetune reads)
                x = visible_input(b.data[i], None, vis, ds.patch_len, ds.patch_stride, (b.row_valid_start[i], b.row_valid_end[i]))
            if getattr(M, 'distill_teacher', None):                          # card 2026-12-22-split-v10-distill: the student reads the raw window
                x = y['target']
            x, coords = torch.as_tensor(x).float()[None][:, v].to(ctx.device), torch.as_tensor(coords).float()[None][:, v].to(ctx.device)
            hook = None
            if getattr(M, 'style_encoder', None) == 'xspec_align':           # option 1b (card 2026-12-16-split-content-style-rethink): AlignNet from the recording's S
                S_, pos = b.all_xspec[b.trial_to_coords_idx[i]]; Nc = len(valid)
                Sf = torch.zeros(S_.shape[0], Nc, Nc); Sf[:, torch.as_tensor(pos)[:, None], torch.as_tensor(pos)] = torch.as_tensor(S_).float()
                Sv = Sf[:, v][:, :, v][None].to(ctx.device)
                x = M.align(x, Sv, torch.ones(1, x.shape[1], dtype=torch.bool, device=ctx.device), None)[0]
                if not (isinstance(y, dict) and 'style' in y):               # the 11 style features from S (as v15's, from the power on its diagonal)
                    from IO.dataset import style_features, SPEC_EDGES
                    P = np.einsum('fcc->cf', Sf[:, v][:, :, v].double().numpy())
                    Sb = np.stack([np.diag(P[:, lo:hi].sum(1)) for lo, hi in zip(SPEC_EDGES[:-1], SPEC_EDGES[1:])])
                    f_align = style_features(np.diag(P[:, 1:].sum(1)), Sb, np.ones(len(P), bool))[0]
            if getattr(M, 'style_encoder', None) == 'xspec':                 # v15: the FM normalised by the statistics predicted from S(f), unmasked read
                from IO.dataset import xspec_inputs
                from model.Split.plugin import _predicted_norm
                z0, _ = M.stage_features(x, coords, time_idx=torch.as_tensor(t)[None].to(ctx.device), valid_channels=None)
                zr.append(z0[0].mean(1).float().cpu().numpy().mean(0))        # the same FM without the normalisation
                xs = b.all_xspec[b.trial_to_coords_idx[i]]; keep = torch.ones(int(v.sum()), dtype=torch.bool)
                lp, coh = xspec_inputs(torch.as_tensor(xs[0])[v], torch.as_tensor(xs[1])[:, v][:, :, v], keep)
                ones = torch.ones(1, int(v.sum()), dtype=torch.bool, device=ctx.device)
                s_ch, s_g = M.style_enc(lp[None].to(ctx.device), coh[None].to(ctx.device), ones, coords, ones); sg.append(s_g[0].float().cpu().numpy())
                vis_t = ones[:, :, None].expand(1, int(v.sum()), x.shape[2])
                hook = lambda k, h: _predicted_norm(M.style_enc, s_ch, h, vis_t, ones, k, None)[0]
            z, _ = M.stage_features(x, coords, time_idx=torch.as_tensor(t)[None].to(ctx.device), valid_channels=None, block_hook=hook)   # [1, C, N, D], real channels only
            zt = z[0].mean(1).float().cpu().numpy(); rec = b.trial_to_coords_idx[i]
            zcov.append(_feat_cov(z[0]))
            if hook is not None:
                zcov0.append(_feat_cov(z0[0]))
            zp.append(zt.mean(0)); grec.append(rec); gds.append(b.dataset_names[i])
            if hook is not None:                                             # v15: the 11 raw style features from the recording's spectrum (no input step)
                from IO.dataset import style_features, SPEC_EDGES
                P = np.asarray(xs[0])[v.numpy()].astype(np.float64)               # [k, 96] power per 1 Hz bin
                Sb = np.stack([np.diag(P[:, lo:hi].sum(1)) for lo, hi in zip(SPEC_EDGES[:-1], SPEC_EDGES[1:])])
                # shortcut: level = 1-95 Hz power of the power-weighted cross-spectrum, not the time-domain variance v10's target uses; same scale-free form
                f11 = style_features(np.diag(P[:, 1:].sum(1)), Sb, np.ones(len(P), bool))[0]
                zc.append(zt); fc.append(f11); cc.append(fourier_features(coords[0]).cpu().numpy()); gch += [rec] * len(zt)
                zcr.append(z0[0].mean(1).float().cpu().numpy())
            if getattr(M, 'style_encoder', None) == 'xspec_align' and not (isinstance(y, dict) and 'style' in y):
                zc.append(zt); fc.append(f_align); cc.append(fourier_features(coords[0]).cpu().numpy()); gch += [rec] * len(zt)
            if isinstance(y, dict) and 'style' in y:
                zc.append(zt); fc.append(y['style'][v][:, :11].numpy()); cc.append(fourier_features(coords[0]).cpu().numpy()); gch += [rec] * len(zt)
                st, sc = y['style'][v][None].float().to(ctx.device), y['style_corr'][v][:, v][None].float().to(ctx.device)
                sg.append(M.style_enc(st, sc, coords, torch.ones(1, int(v.sum()), dtype=torch.bool, device=ctx.device))[1][0].float().cpu().numpy())
    zp, grec, gds = np.stack(zp), np.array(grec), np.array(gds)
    ug, cnt = np.unique(grec, return_counts=True); m2 = np.isin(grec, ug[cnt >= 2])
    dsh, rsh, nn, ch = shares(zp[m2], grec[m2], gds[m2])
    out = {'windows': len(zp), 'recordings (>= 2 windows)': int((cnt >= 2).sum()), 'z dataset share': dsh, 'z recording share (within dataset)': rsh,
           'z recording 1-NN': nn, 'z recording 1-NN chance': ch, 'z eff rank': eff_rank(zp)}
    out['z feature-cov recording 1-NN'] = shares(np.stack(zcov)[m2], grec[m2], gds[m2])[2]   # not a time-mean: what mean removal does not target
    if zcov0:
        out['z unnormalised feature-cov recording 1-NN'] = shares(np.stack(zcov0)[m2], grec[m2], gds[m2])[2]
    if zr:                                                                   # v15: the same numbers on z without the predicted normalisation
        d2, r2, n2, _ = shares(np.stack(zr)[m2], grec[m2], gds[m2])
        out.update({'z unnormalised dataset share': d2, 'z unnormalised recording share': r2, 'z unnormalised recording 1-NN': n2})
    if zc:
        out['z style leakage R2'] = ridge_r2(np.concatenate(zc), np.concatenate(fc), np.array(gch))
        out['coord-only R2'] = ridge_r2(np.concatenate(cc), np.concatenate(fc), np.array(gch))
        if zcr:
            out['z unnormalised style leakage R2'] = ridge_r2(np.concatenate(zcr), np.concatenate(fc), np.array(gch))
    if sg:
        sg = np.stack(sg); _, first = np.unique(grec, return_index=True)
        out['s_glob eff rank (per recording)'] = eff_rank(sg[first]); out['s_glob std over recordings'] = float(sg[first].std(0).mean())
    hp = os.path.join(os.path.dirname(os.path.dirname(ctx.checkpoint)), 'artifacts', 'history.json')
    if os.path.exists(hp):
        h = json.load(open(hp))['val']
        out['val masked (last epoch)'] = h['masked'][-1]
        if 'swap_ratio' in h:
            out['swap ratio (last epoch)'] = h['swap_ratio'][-1]
    json.dump(out, open(ctx.numbers('split_condition.json'), 'w'), indent=1)
    with open(ctx.numbers('split_condition.md'), 'w') as f:
        f.write('| measure | value |\n|---|---|\n' + ''.join(f'| {k} | {v:.4f} |\n' if isinstance(v, float) else f'| {k} | {v} |\n' for k, v in out.items()))
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}))
