"""split_swap: style swap of a diffusion decoder at several guidance weights -> pretrain/analysis/split_swap_<decoder>.json + .md (numbers only).
Port of docs/files/2026-12-12-split-diffusion/test1_eval.py (card 2026-12-12-split-diffusion test 1; the paper's Table 3). For w in --swap-w:
  style   zswap protocol on held-out windows: content z + a donor's s (another recording, same dataset and channels); share of pairs whose
          output is closer to another window of the donor's recording than to another window of the content's, with two readers: the style
          vector (level, band shape, slope, correlation) and an independent time-domain one (Hjorth mobility / complexity, kurtosis, skewness
          of the first difference). References: the real donor window and the real content window.
  class   EEGMAT_workload band-power logistic probe (trained on real trials of the other subjects) on trials generated with the next subject's s,
          balanced accuracy; the real trials' score is the reference.
The decoder: output/Split/<run>/<--decoder>/last.pth (trained by model/Split/diffusion.py on this backbone)."""
import copy
import json
import os

import numpy as np
import torch

PRESETS = set()
RECORDING_OK = True


def add_args(flags):
    flags.add('--decoder', default='diffusion_6M_learned', help='split_swap / split_regen: the decoder folder under output/Split/<run>/')
    flags.add('--swap-windows', type=int, default=391, help='split_swap: held-out windows for the style pairs')
    flags.add('--swap-w', type=float, nargs='+', default=[1.0, 2.0, 3.0, 5.0, 8.0], help='split_swap: guidance weights')
    flags.add('--swap-subjects', type=int, default=0, help='split_swap: EEGMAT subjects for the class test (0 = all; smoke tests)')


def _class_test(W, cfg, run, WS, n_subjects, dev):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from IO.dataset import SPEC_EDGES, build_dataset_from_config, visible_input
    from model.Split.diffusion import sample
    fcfg = copy.deepcopy(cfg)
    fcfg['dataset_params'] = {'pretrain': json.load(open(f'configs/runs/{run}/finetune/zfilter/EEGMAT_workload_loso_seed1.json'))['dataset_params']['finetune']}
    fcfg['preprocess_params'].pop('continuous_seconds', None); fcfg['preprocess_params']['vis_trials'] = True
    fb = build_dataset_from_config(fcfg, mode='base', assemble_trials=False)
    subj = fb.subject_data.numpy(); lab = fb.labels.numpy(); S_ = sorted(set(subj))[:n_subjects or None]
    task_of = {s: fb.trial_to_coords_idx[int(np.flatnonzero(subj == s)[0])] for s in S_}
    vv = fb.all_valid_channels[task_of[S_[0]]].bool(); Cv = int(vv.sum()); co = fb.all_coords[task_of[S_[0]]].float()[vv][None].to(dev)
    span = (int(fb.row_valid_start[0]), int(fb.row_valid_end[0]))

    def feats(x):
        a, e = span; X = np.fft.rfft(x[..., a:e] * np.hanning(e - a), axis=-1); f = np.fft.rfftfreq(e - a, 1 / 200)
        return np.log(np.stack([(np.abs(X[..., (f >= lo) & (f < hi)]) ** 2).sum(-1) for lo, hi in zip(SPEC_EDGES[:-1], SPEC_EDGES[1:])], -1) + 1e-12).reshape(len(x), -1)

    F = {'real': {}}; F.update({w: {} for w in WS})
    for si, s in enumerate(S_):
        idx = np.flatnonzero(subj == s); donor = S_[(si + 1) % len(S_)]; n = len(idx)
        x = torch.stack([visible_input(fb.data[i], None, fb.all_vis[task_of[s]], W.PL, W.PS, span) for i in idx])[:, vv].to(dev)
        with torch.no_grad():
            z, _ = W.M.stage_features(x, co.expand(n, -1, -1), time_idx=torch.arange(x.shape[2], device=dev)[None].expand(n, -1), bool_masked_pos=None, valid_channels=None)
            sf, sc = fb.all_style[task_of[donor]]; st = sf[vv][None].float().to(dev); cr = sc[vv][:, vv][None].float().to(dev)
            if W.raw:
                s_ch, s_glob, corr = st, None, cr
            else:
                s_ch, s_glob = W.M.style_enc(st, cr, co, torch.ones(1, Cv, dtype=torch.bool, device=dev)); corr = None
        F['real'][s] = feats(fb.target[idx][:, vv].numpy())
        real = torch.zeros(n, Cv, fb.target.shape[-1], dtype=torch.bool, device=dev); real[..., span[0]:span[1]] = True
        for w in WS:
            g = torch.Generator(device=dev).manual_seed(si)
            xs = sample(W.dec, z.float(), s_ch.expand(n, -1, -1).float(), (torch.zeros(n, 1, device=dev) if W.raw else s_glob.expand(n, -1).float()), co.expand(n, -1, -1),
                        torch.ones(n, Cv, dtype=torch.bool, device=dev), real, w=w, gen=g, corr=corr.expand(n, -1, -1) if W.raw else None)
            F[w][s] = feats(xs.cpu().numpy())
    cls = {k: [] for k in F}
    for s in S_:
        tr = [t for t in S_ if t != s]; Xtr = np.concatenate([F['real'][t] for t in tr]); ytr = np.concatenate([lab[subj == t] for t in tr])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8; clf = LogisticRegression(C=0.1, max_iter=2000).fit((Xtr - mu) / sd, ytr)
        for k in F:
            cls[k].append(balanced_accuracy_score(lab[subj == s], clf.predict((F[k][s] - mu) / sd)))
    return {k: 100 * float(np.mean(v)) for k, v in cls.items()}


def compute(ctx):
    from panels.shared.split_diffusion import Windows, load_decoder, time_style, win_style
    a, dev = ctx.args, ctx.device; WS = tuple(a.swap_w)
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(ctx.checkpoint))), a.decoder, 'last.pth')
    dec, ck, M, cfg, raw = load_decoder(path, dev)
    W = Windows(dec, M, cfg, raw, dev, a.swap_windows); ws = W.ids[:a.swap_windows]
    acc = {(r, w): [] for r in ('style vector', 'time domain') for w in WS}; ref = {r: [[], []] for r in ('style vector', 'time domain')}
    for c, u, u2 in W.donors(ws):
        c2 = [q for q in ws if q != c and W.item(q)['rec'] == W.item(c)['rec']]
        if u2 is None or not c2:
            continue
        I, U = W.item(c), W.item(u); v = I['valid']
        for rd, f in (('style vector', win_style), ('time domain', time_style)):
            su2, sc2 = f(W.item(u2)['win'][v], W.item(u2)['span']), f(W.item(c2[0])['win'][v], W.item(c2[0])['span'])
            closer = lambda x, span: float(np.linalg.norm(f(x, span) - su2) < np.linalg.norm(f(x, span) - sc2))
            ref[rd][0].append(closer(U['win'][v], U['span'])); ref[rd][1].append(closer(I['win'][v], I['span']))
            if rd == 'style vector':
                z, s_ch, s_glob, co = W.cond(I, I['x_un'], None, U['style'], U['corr'])
                gens = {w: W.gen(I, z, s_ch, s_glob, co, n=1, w=w, seed=c)[0] for w in WS}
            for w in WS:
                acc[(rd, w)].append(closer(gens[w], I['span']))
    cls = _class_test(W, cfg, ck['args']['config'].split('/')[2], WS, a.swap_subjects, dev)
    out = {'decoder': path, 'style_mode': 'raw' if raw else 'learned', 'pairs': len(ref['style vector'][0]), 'class real': cls['real'],
           'rows': [{'w': w, 'style vector': float(np.mean(acc[('style vector', w)])), 'time domain': float(np.mean(acc[('time domain', w)])), 'class': cls[w]} for w in WS],
           'real donor window': {r: float(np.mean(ref[r][0])) for r in ref}, 'real content window': {r: float(np.mean(ref[r][1])) for r in ref}}
    name = f'split_swap_{a.decoder}'
    json.dump(out, open(ctx.numbers(f'{name}.json'), 'w'), indent=1)
    md = [f"{out['pairs']} style pairs; EEGMAT_workload class with the donor's s (real trials {cls['real']:.1f})", '',
          '| w | style share, style vector | style share, time domain | class |', '|---|---|---|---|']
    md += [f"| {r['w']:g} | {r['style vector']:.2f} | {r['time domain']:.2f} | {r['class']:.1f} |" for r in out['rows']]
    md += [f"| real donor window | {out['real donor window']['style vector']:.2f} | {out['real donor window']['time domain']:.2f} | |",
           f"| real content window | {out['real content window']['style vector']:.2f} | {out['real content window']['time domain']:.2f} | |"]
    open(ctx.numbers(f'{name}.md'), 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
