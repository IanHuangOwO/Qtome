"""Task filter: a reconstruction that keeps only what classification heads use (analyze.py pretrain task_filter_* panels; history in
docs/notes/reports/2026-10-14-task-filter-report.md).

A trained all-atom head reads the qlet gains through spatial filters. Per qlet, its filters span a channel subspace;
split into components that are uncorrelated on the training gains, every component cell [patch, component, qlet]
is scored by its class information less chance, the top share of cells is kept whole and the rest removed, and the
kept components are mapped back to the channels with their patterns. The filter is one operator per qlet, time-free
(averaged over the patches), [S, 64, 64] on gains of all 64 canonical channels. It is applied to a recording encoded
with its missing channels imputed (mask tokens at template coordinates: imputed_encoder) and its real channels are
read out, so one filter serves any channel layout.

Two filters, both from loso heads trained on imputed 64-channel gains (finetune cell <dataset>_impute64_loso_seed1 under
the backbone's finetune/allatom):
  single-task one dataset's heads (one task). Per fold: components from the head's two filter banks on 3000 training trials,
              cells scored, hard cut; the filter = the mean over the folds and the patches.
  multi-task  several paradigms at once (default MI BNCI2014001, P300 BNCI2014009, SSVEP Nakanishi2015). Per fold
              index i (the first n folds of every source, n = the fewest): components from every source's fold-i filters
              stacked, on the mean of the sources' covariances (N_PER trials each, so each source weighs the same
              whatever its patches per trial); each source scores every cell on its own trials, and a cell is kept if it
              is in the top share of ANY source's cells. Two corrections:
                absolute    gains scored in each trial's own scale (x the trial's standard deviation, which the model
                            divided by, over the subject's median): with per-trial normalization a target trial's larger
                            P300 made every other band look smaller, a class difference at 50, 60 and 100 Hz
                power only  qlets above POWER_ONLY_HZ (their real peak, Backbone.freqs from slot_labels) are scored by their
                            log power alone (set on the old qlet bank, where a 100 Hz qlet's quadrature partner carried part
                            of the slow evoked response in its signed gain; kept for the source bank)
Importance (for the panel): the class information less chance of every channel cell, summed over patches, mean of the
folds [64, S] (multi: per source as a share of its total, the maximum over sources)."""
import glob
import json

import numpy as np
import torch

from panels.shared.task_filter.cells import cell_dir, gains, layout64, load_head

SHARES = (0.5, 0.25, 0.1)                                                 # shares of cells the filter keeps
SOURCES = ('BNCI2014001', 'BNCI2014009', 'Nakanishi2015')                 # the multi-task filter's paradigms: MI, P300, SSVEP
POWER_ONLY_HZ, N_PER, N_SINGLE = 45, 1000, 3000                           # multi: power-only above; training trials per source and fold; single-task filter


def components(W, amp, shrink=0.05, eps=1e-4):
    """W [M, C] stacked filters, training gains [B, N, C, S] (or a list of such, one per dataset) -> per qlet:
    unmix [S, M, C] (gains -> components that are uncorrelated with unit variance on the training gains), mix [S, M, M]
    (components -> filter outputs), pattern [S, C, M] (components -> channels); M is cut to the number of channels if
    there are fewer channels than filters. The filters themselves are far from orthogonal, and dropping one of two
    nearly parallel sources leaves a huge uncancelled waveform; uncorrelated components do not have that."""
    covs = []                                                             # a list of datasets: the mean of their covariances, so each
    for a in (amp if isinstance(amp, list) else [amp]):                   # weighs the same whatever its trials and patches per trial
        X = a.permute(3, 0, 1, 2).reshape(a.shape[3], -1, a.shape[2]).double()   # [S, rows, C]
        covs.append(X.transpose(1, 2) @ X / X.shape[1])
    cov = torch.stack(covs).mean(0)
    cov = (1 - shrink) * cov + shrink * torch.diag_embed(torch.diagonal(cov, dim1=1, dim2=2))
    Wd = W.double(); lam, U = torch.linalg.eigh(Wd @ cov @ Wd.T)         # [S, M], [S, M, M], ascending
    r = min(W.shape)                                                      # more filters than channels: only C components exist;
    lam, U = lam[:, -r:], U[:, :, -r:]                                    # the empty ones would fill the mask's share with zeros
    lam = lam.clamp_min(0) + eps * lam.mean(-1, keepdim=True)
    unmix = (U / lam.sqrt()[:, None]).transpose(1, 2) @ Wd
    mix = U * lam.sqrt()[:, None]
    return unmix.float(), mix.float(), (cov @ unmix.transpose(1, 2)).float()


def r2(X, y):
    """X [trials, ...], labels y -> share of variance explained by the class, per remaining axis (any number of classes)."""
    mu = X.mean(0); num = sum((y == k).sum() * (X[y == k].mean(0) - mu) ** 2 for k in np.unique(y))
    return num / (((X - mu) ** 2).sum(0) + 1e-20)


def class_info(u, y, chance=True, power_only=None):
    """[N, M, S] class information of every cell of u [B, N, M, S]: R2 of a + of log(a^2); chance: each
    less its chance level (k - 1) / (n - 1) for k classes and n trials, floored at 0. power_only [S] bool: those qlets
    are scored by their log power alone."""
    f = torch.stack([u, torch.log(u.pow(2) + 1e-12)], -1).double().numpy(); r = r2(f, y.numpy())
    if power_only is not None: r[..., np.asarray(power_only), :1] = 0          # [N, M, S, 2]: drop a of those qlets
    if chance: r = np.maximum(r - (len(np.unique(y.numpy())) - 1) / (len(y) - 1), 0)   # expected R2 of a feature unrelated to the class
    return torch.from_numpy(r.sum(-1)).float()


def hard(R, q):                                                           # 1 for the top share q of cells, 0 for the rest
    return (R >= torch.quantile(R.flatten(), 1 - q).clamp_min(1e-12)).float()   # a score with many exact zeros would keep them all


def single_task_filter(bb, ds, rng, shares=SHARES):
    """{share: [S, 64, 64]}, importance [64, S]."""
    cell = cell_dir(bb, ds); data, ops, imp = None, {q: [] for q in shares}, []
    for fold, info in json.load(open(f'{cell}/artifacts/group_eval.json')).items():
        hc, W = load_head(cell, fold)
        data = data or gains(bb, ds, hc['num_channels'], hc['num_patches'])
        tr = [data[s] for s in info['train_subjects']]                    # newest cache of that shape: it must hold this head's classes
        assert set(np.concatenate([t[1] for t in tr]).tolist()) == set(range(hc['num_classes'])), 'the gain cache does not hold the classes of this head'
        k = rng.permutation(sum(len(t[1]) for t in tr))[:N_SINGLE]
        atr, ytr = torch.cat([t[0] for t in tr])[k], torch.from_numpy(np.concatenate([t[1] for t in tr])[k])
        imp.append(class_info(atr, ytr).sum(0))
        unmix, mix, A = components(W, atr)
        R = class_info(torch.einsum('smc,bncs->bnms', unmix, atr), ytr)
        for q in shares: ops[q].append(torch.einsum('scm,nms,smd->nscd', A, hard(R, q), unmix))
    return {q: torch.stack(v).mean(0).mean(0) for q, v in ops.items()}, torch.stack(imp).mean(0)   # folds, then patches


def absolute(ds, data):
    """{subject: (gains in each trial's own scale relative to the subject's median trial, labels)}."""
    out = {}
    for s, (amp, y) in data.items():
        z = np.load(sorted(glob.glob(f'datas/finetune/{ds}/cache/{s}_fs200*.npz'))[0]); assert np.array_equal(z['labels'], y)
        sd = z['data'].astype(np.float64).std((1, 2)); out[s] = (amp * torch.from_numpy(sd / np.median(sd)).float()[:, None, None, None], y)
    return out


def multi_filter(bb, sources, freqs, rng, shares=SHARES, log=print):
    """{share: [S, 64, 64]}, importance [64, S]; freqs [S] the qlets' dominant frequencies."""
    cells = {s: cell_dir(bb, s) for s in sources}
    ge = {s: list(json.load(open(f'{c}/artifacts/group_eval.json')).items()) for s, c in cells.items()}
    n = min(len(v) for v in ge.values()); data, ops, imp = {}, {q: [] for q in shares}, []; po = torch.from_numpy(freqs > POWER_ONLY_HZ)
    for i in range(n):
        Ws, tr = [], {}
        for s in sources:
            fold, info = ge[s][i]; hc, W = load_head(cells[s], fold)
            if s not in data: data[s] = absolute(s, gains(bb, s, 64, hc['num_patches']))
            t = [data[s][x] for x in info['train_subjects']]; k = rng.permutation(sum(len(a[1]) for a in t))[:N_PER]
            tr[s] = (torch.cat([a[0] for a in t])[k], torch.from_numpy(np.concatenate([a[1] for a in t])[k]))
            assert set(tr[s][1].tolist()) == set(range(hc['num_classes'])), f'{s}: the gain cache does not hold the classes of this head'
            Ws.append(W)
        unmix, mix, A = components(torch.cat(Ws), [a for a, _ in tr.values()])
        keep = {q: torch.zeros(unmix.shape[1], unmix.shape[0], dtype=torch.bool) for q in shares}   # [M, S]
        for s, (a, y) in tr.items():
            R = class_info(torch.einsum('smc,bncs->bnms', unmix, a), y, power_only=po).mean(0)   # [M, S]
            for q in shares: keep[q] |= hard(R, q).bool()
        for q in shares: ops[q].append(torch.einsum('scm,ms,smd->scd', A, keep[q].float(), unmix))
        per = [class_info(a, y, power_only=po).sum(0) for a, y in tr.values()]   # [64, S] per source
        imp.append(torch.stack([p / p.sum().clamp_min(1e-12) for p in per]).max(0).values)
        log(f'  multi-task filter, fold index {i}: {unmix.shape[1]} components; kept share of cells ' +
            ', '.join(f'{q:g}: {keep[q].float().mean():.2f}' for q in shares))
    return {q: torch.stack(v).mean(0) for q, v in ops.items()}, torch.stack(imp).mean(0)


def build(bb, source, backbone, sources=SOURCES, seed=0, log=print):
    """The filter of source ('multi' or a dataset name) as a dict saved by the task_filter panels: filters {share: [S, 64, 64]},
    importance [64, S], coords64 [64, 3]."""
    rng = np.random.default_rng(seed)
    if source == 'multi':
        filters, imp = multi_filter(bb, list(sources), backbone.freqs, rng, log=log)
    else:
        filters, imp = single_task_filter(bb, source, rng)
    _, coords64, _ = layout64(bb, sources[0] if source == 'multi' else source)
    return {'source': source, 'sources': list(sources) if source == 'multi' else [source], 'shares': list(SHARES),
            'filters': filters, 'importance': imp, 'coords64': coords64}


def _selfcheck():
    """Components are uncorrelated with unit variance, mix gives back the filter outputs, keeping every component
    leaves the filter outputs unchanged; class information finds the one cell that depends on the class."""
    g = torch.Generator().manual_seed(0); W, amp = torch.randn(6, 10, generator=g), torch.randn(400, 4, 10, 3, generator=g)
    unmix, mix, A = components(W, amp, shrink=0.0, eps=1e-9)
    u = torch.einsum('smc,bncs->bnms', unmix, amp)
    assert torch.allclose(torch.einsum('bnms,bnks->smk', u, u) / (400 * 4), torch.eye(6).expand(3, -1, -1), atol=1e-2)
    assert torch.allclose(torch.einsum('skm,bnms->bnks', mix, u), torch.einsum('kc,bncs->bnks', W, amp), atol=1e-3)
    assert torch.allclose(W @ A @ unmix, W.expand(3, -1, -1), atol=1e-2)
    y = torch.arange(4000) % 2; x = torch.randn(4000, 1, 2, 1, generator=g); x[:, :, 0, :] += 3 * y[:, None, None]
    ci = class_info(x, y); assert ci[0, 0, 0] > 0.5 and ci[0, 1, 0] < 0.01
    assert hard(torch.tensor([0.0, 1, 2, 3]), 0.5).tolist() == [0, 0, 1, 1]
