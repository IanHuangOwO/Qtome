"""split_regen: does a diffusion decoder keep the task? -> pretrain/analysis/split_regen_<decoder>.json + .md (numbers only).
Port of docs/files/2026-12-13-split-augment/gen_trials.py + head_regen.py (cards 2026-12-13-split-augment, 2026-12-14-split-decoder-*;
the paper's Table 5). Per cell (--regen-cells), session-0 trials:
  generate  every trial regenerated from its own z with its own recording's s (own) and with the s of another subject of the cell (swap; one
            donor per trial, seeded), guidance --regen-w; saved to output/Split/<run>/<decoder>/aug/<cell>.npz (reused when present)
  score     the backbone's z-filter loso heads (output/Split/<run>/finetune/zfilter/<cell>_loso_seed1, trained on real trials) score the held-out
            subject's real, own and swap trials. A generated trial is written into the subject's compiled file in memory (native channels,
            volts by a per-trial fit to the real trial), so it passes the same input step; the recording statistics stay the real file's.
Mean +- SE over held-out subjects of own - real and swap - real."""
import copy
import glob
import json
import os
import shutil
import tempfile

import numpy as np
import torch

PRESETS = set()
RECORDING_OK = True


def add_args(flags):
    flags.add('--decoder', default='diffusion_6M_learned', help='split_swap / split_regen: the decoder folder under output/Split/<run>/')
    flags.add('--regen-cells', nargs='+', default=['BNCI2014004_impute64', 'BNCI2014008_impute64'], help='split_regen: finetune cells')
    flags.add('--regen-w', type=float, default=3.0, help='split_regen: guidance weight')


def generate(dec, M, cfg, run, cell, w, dev, out_path, bs=64):
    from IO.dataset import build_dataset_from_config, visible_input
    from IO.splits import load_sessions
    from model.Split.diffusion import sample
    fcfg = copy.deepcopy(cfg)
    fcfg['dataset_params'] = {'pretrain': json.load(open(f'configs/runs/{run}/finetune/zfilter/{cell}_loso_seed1.json'))['dataset_params']['finetune']}
    fcfg['preprocess_params'].pop('continuous_seconds', None); fcfg['preprocess_params']['vis_trials'] = True
    fb = build_dataset_from_config(fcfg, mode='base', assemble_trials=False)
    PL, PS = cfg['model_params']['Split']['pretrain']['patch_len'], cfg['preprocess_params']['patch_stride']
    subj = fb.subject_data.numpy(); lab = fb.labels.numpy(); S_ = sorted(set(subj.tolist()))
    rng = np.random.default_rng(0)
    donor = np.array([rng.choice([t for t in S_ if t != s]) for s in subj])  # one donor subject per trial, never the trial's own
    (_, ds_args), = fcfg['dataset_params']['pretrain'].items()
    sess = load_sessions(fcfg, ds_args, S_, subj); sess = np.zeros(len(subj), dtype=np.int64) if sess is None else sess
    idx = np.flatnonzero(sess == 0)                                          # the loso protocols use session 0 only
    sty = {}

    def style_of(s, v):                                                    # s_ch, s_glob of subject s's first recording, on the content's channels v
        key = (s, tuple(v.tolist()))
        if key not in sty:
            r = fb.trial_to_coords_idx[int(np.flatnonzero(subj == s)[0])]; co = fb.all_coords[r].float()[v][None].to(dev); sf, sc = fb.all_style[r]
            with torch.no_grad():
                sty[key] = M.style_enc(sf[v][None].float().to(dev), sc[v][:, v][None].float().to(dev), co, torch.ones(1, int(v.sum()), dtype=torch.bool, device=dev))
        return sty[key]

    real, own, swp = [], [], []
    for s in S_:                                                           # one subject at a time: one montage per batch
        ii = idx[subj[idx] == s]
        if not len(ii):
            continue
        r = fb.trial_to_coords_idx[int(ii[0])]; v = fb.all_valid_channels[r].bool(); Cv = int(v.sum()); co = fb.all_coords[r].float()[v][None].to(dev)
        for b0 in range(0, len(ii), bs):
            bi = ii[b0:b0 + bs]; n = len(bi)
            span = (int(fb.row_valid_start[bi[0]]), int(fb.row_valid_end[bi[0]]))
            assert all(int(fb.row_valid_start[i]) == span[0] and int(fb.row_valid_end[i]) == span[1] for i in bi), 'one span per batch'
            x = torch.stack([visible_input(fb.data[i], None, fb.all_vis[r], PL, PS, span) for i in bi])[:, v].to(dev)
            with torch.no_grad():
                z, _ = M.stage_features(x, co.expand(n, -1, -1), time_idx=torch.arange(x.shape[2], device=dev)[None].expand(n, -1), bool_masked_pos=None, valid_channels=None)
            real_m = torch.zeros(n, Cv, fb.target.shape[-1], dtype=torch.bool, device=dev); real_m[..., span[0]:span[1]] = True
            ones, outs = torch.ones(n, Cv, dtype=torch.bool, device=dev), []
            for kind in ('own', 'swap'):
                st = [style_of(s if kind == 'own' else donor[i], v) for i in bi]
                g = torch.Generator(device=dev).manual_seed(int(bi[0]) * 2 + (kind == 'swap'))
                outs.append(sample(dec, z.float(), torch.cat([a for a, _ in st]).float(), torch.cat([b for _, b in st]).float(), co.expand(n, -1, -1), ones, real_m,
                                   w=w, gen=g).cpu().numpy()[..., span[0]:span[1]])
            real.append(fb.target[bi][:, v].numpy()[..., span[0]:span[1]]); own.append(outs[0]); swp.append(outs[1])
    order = np.concatenate([idx[subj[idx] == s] for s in S_])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, real=np.concatenate(real).astype(np.float32), own=np.concatenate(own).astype(np.float32), swap=np.concatenate(swp).astype(np.float32),
             labels=lab[order], subject=subj[order], session=sess[order], donor=donor[order], trial=order, w=w)


def score(cell_dir, npz, dev):
    """-> {kind: {subject: balanced accuracy}} of the cell's loso heads on real / own / swap trials (head_regen.py)."""
    from sklearn.metrics import balanced_accuracy_score
    import IO.dataset as D
    from IO.config import legacy_ckpt
    from IO.preprocessing import cache_suffix
    from model.factory import build_from_checkpoint
    from model.Split.finetune.feature_cache import CachedTuneDataset, _build_subject, follow_backbone_normalization
    from model.Split.head.config import needs_latent
    from model.Split.head.feature_head import FeatureHead
    cfg = json.load(open(f'{cell_dir}/artifacts/config.json')); cfg.pop('env', None)
    (ds, ds_args), = cfg['dataset_params']['finetune'].items()
    ck = legacy_ckpt(torch.load(cfg['training_params']['finetune']['pretrained_checkpoint'], map_location='cpu', weights_only=False))
    follow_backbone_normalization(cfg, ck['build_config'])
    bb = build_from_checkpoint(ck).to(dev).eval()
    mp = cfg['model_params']; latent = needs_latent(mp.get('Split', mp.get('Choir'))['finetune'])
    pp = cfg['preprocess_params']
    suf = cache_suffix(pp['sample_freq'], pp['bandpass_filter'], pp.get('pre_event_seconds', 0.0), pp.get('post_event_seconds', 0.0))
    g = np.load(npz); subj, trial = g['subject'], g['trial']
    first, off = {}, 0                                                     # the npz's trial index is global over the subjects in order
    for s in sorted(set(subj.tolist())):
        first[s] = off; off += np.load(f"{ds_args['dataset_path']}/cache/{s}_{suf}.npz")['data'].shape[0]

    class Patched:                                                         # a compiled file whose 'data' rows are replaced
        def __init__(self, m, data):
            self.m, self.d = m, data

        def __getitem__(self, k):
            return self.d if k == 'data' else self.m[k]

        def __contains__(self, k):
            return k in self.m

    patch, orig = {}, D.EEGDataset._read_cache

    def _read(ds_config, subject_id, suffix):
        p, f = orig(ds_config, subject_id, suffix)
        return (p, Patched(f, patch[str(subject_id)])) if str(subject_id) in patch else (p, f)

    def native(s, kind):
        """The subject's compiled data with its generated trials written in: slot -> native channel by correlation with the real trial, volts by a
        per-trial least-squares scale and offset of the real native trial on its z-scored copy."""
        raw = np.load(f"{ds_args['dataset_path']}/cache/{s}_{suf}.npz")['data'].astype(np.float32).copy()
        m = subj == s; rows = trial[m] - first[s]; Z, G = g['real'][m], g[kind][m]; L = Z.shape[-1]
        cc = np.corrcoef(np.concatenate([Z[0], raw[rows[0], :, :L]]))[:len(Z[0]), len(Z[0]):]
        ch = cc.argmax(1); assert (cc.max(1) > 0.999).all() and len(set(ch)) == len(ch), cc.max(1).min()
        for r, z, gg in zip(rows, Z, G):
            y = raw[r][ch, :L]; a, b = np.linalg.lstsq(np.stack([z.ravel(), np.ones(z.size)], 1), y.ravel(), rcond=None)[0]
            assert np.abs(a * z + b - y).max() < 1e-3 * np.abs(y).max() + 1e-12, 'real trial does not map back'
            raw[r][ch, :L] = a * gg + b
        return raw, rows

    res = {k: {} for k in ('real', 'own', 'swap')}; tmp = tempfile.mkdtemp()
    D.EEGDataset._read_cache = staticmethod(_read)
    try:
        for fold, fv in json.load(open(f'{cell_dir}/artifacts/group_eval.json')).items():
            (h,) = fv['groups']['heldout']['subjects'].keys(); h = int(h)
            hc = legacy_ckpt(torch.load(f'{cell_dir}/finetune/run_{fold}/head.pth', map_location='cpu', weights_only=False))
            head = FeatureHead({k: v for k, v in hc['head_config'].items() if k != 'channel_idx'}).to(dev).eval(); head.load_state_dict(hc['model_state_dict'])
            for kind in res:
                patch.clear()
                if kind == 'real':
                    rows = trial[subj == h] - first[h]
                else:
                    data, rows = native(h, kind); patch[str(h)] = data
                _build_subject(cfg, ds, str(h), bb, dev, 64, f'{tmp}/{h}_x.npz', latent); os.replace(f'{tmp}/{h}_x.npz', f'{tmp}/{h}.npz')
                c = CachedTuneDataset(tmp, [str(h)])
                with torch.no_grad():
                    x = {'tune': c.amp[rows].float().to(dev)}
                    if latent:
                        x['latent'] = c.z[rows].float().to(dev)
                    pred = torch.cat([head({k: v[i:i + 256] for k, v in x.items()}).argmax(1) for i in range(0, len(rows), 256)]).cpu().numpy()
                res[kind][h] = 100 * balanced_accuracy_score(c.labels[rows].numpy(), pred)
    finally:
        D.EEGDataset._read_cache = staticmethod(orig); shutil.rmtree(tmp, ignore_errors=True)
    return res


def compute(ctx):
    from panels.shared.split_diffusion import load_decoder
    a, dev = ctx.args, ctx.device
    root = os.path.dirname(os.path.dirname(os.path.dirname(ctx.checkpoint))); run = os.path.basename(root)
    dec, ck, M, cfg, raw = load_decoder(os.path.join(root, a.decoder, 'last.pth'), dev)
    assert not raw, 'split_regen: a learned-style decoder'
    rows, md = {}, ['| cell | real | own | swap | own - real | swap - real |', '|---|---|---|---|---|---|']
    for cell in a.regen_cells:
        npz = os.path.join(root, a.decoder, 'aug', f'{cell}.npz')
        if not os.path.exists(npz) or float(np.load(npz)['w']) != a.regen_w:
            generate(dec, M, cfg, run, cell, a.regen_w, dev, npz)
        cell_dir = glob.glob(f'output/*/{run}/finetune/zfilter/{cell}_loso_seed1')
        assert len(cell_dir) == 1, f'{cell}: zfilter loso cell not found ({cell_dir})'
        r = score(cell_dir[0], npz, dev); S = sorted(r['real'])
        d = {k: np.array([r[k][s] - r['real'][s] for s in S]) for k in ('own', 'swap')}
        rows[cell] = {'subjects': S, **{k: [r[k][s] for s in S] for k in r},
                      **{f'{k} - real': [float(d[k].mean()), float(d[k].std(ddof=1) / np.sqrt(len(S)))] for k in d}}
        md.append(f"| {cell} | {np.mean(rows[cell]['real']):.1f} | {np.mean(rows[cell]['own']):.1f} | {np.mean(rows[cell]['swap']):.1f} | "
                  + ' | '.join(f"{rows[cell][f'{k} - real'][0]:+.1f} +- {rows[cell][f'{k} - real'][1]:.1f}" for k in ('own', 'swap')) + ' |')
    name = f'split_regen_{a.decoder}'
    json.dump({'decoder': a.decoder, 'w': a.regen_w, 'cells': rows}, open(ctx.numbers(f'{name}.json'), 'w'), indent=1)
    open(ctx.numbers(f'{name}.md'), 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
