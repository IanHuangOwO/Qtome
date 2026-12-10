"""ICA + ICLabel anchor cache for the class slots (docs/notes/cards/2026-11-24-class-slots-iclabel-critic.md): one file per subject with
the subject's ICA in the training's own channel layout, so that the power anchor (each class's share of a window's variance) and,
if that fails, the part anchor (each class's part of the window, channel x time) are both computed at train time from it.

Per subject (a seeded --fraction of every dataset of the run config's pretrain corpus whose metadata lists >= --min-channels channels):
  1. the subject's windows built exactly as training builds them (IO/dataset.py, mode 'base': same 64-slot layout, flat channels as
     padding, per-trial z-score), all of its cached windows up to --max-windows (not the tiny subset: ICA needs the data);
  2. extended-infomax ICA (ICLabel's method) on the average-referenced valid channels, as many components as the data's rank (C - 1 at most); ICLabel on the same data;
  3. saved to <out>/<dataset>/<subject>.npz:
       slots [C] int    the 64-slot index of each valid channel        xyz [C, 3]  their template positions (training's coords)
       mixing [C, n]    x_car = mixing @ sources                       unmix [n, C] sources = unmix @ x_car (both least squares on the fit data)
       probs [n, 7]     ICLabel (brain, muscle, eye, heart, line_noise, channel_noise, other)
       n_windows, seconds, ch_names
     A class part of a window x (slot layout, valid channels) is mixing[:, k] @ unmix[k] @ (x - mean_c x) over that class's components.
Resumable (existing files are skipped); failures go to <out>/failed.txt.

    /home/mamechin/anaconda3/envs/qtome/bin/python -m tools.misc.build_ica_anchor configs/runs/choir_tiny_cls_a_s1/pretrain.json \
        --out output/anchor_cache/ica_iclabel --fraction 0.1 --workers 8
"""
import argparse
import contextlib
import copy
import io
import json
import os
import random
import time
import warnings
from multiprocessing import Pool

import numpy as np


def subjects(config, fraction, min_channels):
    out = []
    for ds, a in config['dataset_params']['pretrain'].items():
        meta = json.load(open(os.path.join(a['dataset_path'], 'metadata.json')))['data_metadata']
        if meta['channels']['count'] < min_channels:
            continue
        subs = sorted(a['subject_to_use'], key=lambda s: (len(str(s)), str(s)))
        pick = random.Random(f'anchor/{ds}').sample(subs, max(1, round(fraction * len(subs))))
        out += [(ds, str(s)) for s in sorted(pick, key=lambda s: (len(str(s)), str(s)))]
    return out


def fit_one(job):
    cfg_path, out_dir, ds, sub, max_windows, min_channels = job
    dst = os.path.join(out_dir, ds, f'{sub}.npz')
    if os.path.exists(dst):
        return ds, sub, 'exists'
    import torch
    torch.set_num_threads(2)
    import mne
    from mne_icalabel.iclabel import iclabel_label_components
    from IO.dataset import build_dataset_from_config
    from IO.channels import resolve_target_channels  # noqa: F401  (imported by the dataset builder; keeps the worker's import order)
    mne.set_log_level('ERROR'); warnings.filterwarnings('ignore')
    t0 = time.time()
    cfg = json.load(open(cfg_path))
    c = copy.deepcopy(cfg)
    a = dict(cfg['dataset_params']['pretrain'][ds]); a.pop('max_windows_per_subject', None); a['subject_to_use'] = [sub]
    c['dataset_params']['pretrain'] = {ds: a}
    c['preprocess_params']['window_fraction'] = 1.0
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            bd = build_dataset_from_config(c, transform=None, mode='base')
        valid = bd.all_valid_channels[0].numpy().astype(bool)
        if valid.sum() < min_channels:
            return ds, sub, f'skip: {int(valid.sum())} valid channels'
        slots = np.nonzero(valid)[0]
        x = bd.data[:max_windows][:, slots].numpy().astype(np.float64)        # [W, C, T], z-scored per trial as in training
        names = [f's{s}' for s in slots]
        xyz = bd.all_coords[0][slots].numpy().astype(np.float64)
        info = mne.create_info(names, 200, 'eeg')
        raw = mne.io.RawArray(np.concatenate(list(x), -1) * 1e-5, info)       # z units -> ~10 microvolt scale (ICLabel reads microvolts)
        raw.set_montage(mne.channels.make_dig_montage(dict(zip(names, xyz)), coord_frame='head'))
        raw.set_eeg_reference('average', projection=False)
        ev = np.linalg.eigvalsh(np.cov(raw.get_data())); rank = int((ev > 1e-9 * ev[-1]).sum())   # below C - 1 when channels are interpolated or derived (PURSUE 29 of 39, LSE 10-16 of 60): more components than the rank come out correlated
        ica = mne.preprocessing.ICA(n_components=min(len(slots) - 1, rank), method='infomax', fit_params=dict(extended=True), random_state=0).fit(raw)
        probs = iclabel_label_components(raw, ica)
        X = raw.get_data(); S = ica.get_sources(raw).get_data()
        unmix = np.linalg.lstsq(X.T, S.T, rcond=None)[0].T                         # [n, C]: S = unmix @ X
        mixing = np.linalg.lstsq(S.T, X.T, rcond=None)[0].T                        # [C, n]: X = mixing @ S (data units; get_components() is pre-whitened)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst[:-4] + '.tmp.npz'
        np.savez(tmp, slots=slots, xyz=xyz.astype(np.float32), mixing=mixing.astype(np.float32), unmix=unmix.astype(np.float32),
                 probs=np.asarray(probs, np.float32), n_windows=len(x), seconds=time.time() - t0, ch_names=np.array(names))
        os.replace(tmp, dst)
        return ds, sub, f'ok {len(slots)} ch, {len(x)} windows, {time.time() - t0:.0f} s'
    except Exception as e:  # noqa: BLE001 -- one subject's failure must not stop the build
        return ds, sub, f'FAILED {type(e).__name__}: {e}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config'); p.add_argument('--out', default='output/anchor_cache/ica_iclabel')
    p.add_argument('--fraction', type=float, default=0.1); p.add_argument('--min-channels', type=int, default=19)
    p.add_argument('--max-windows', type=int, default=120); p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit', type=int, default=0, help='first N subjects only (a test)')
    p.add_argument('--datasets', nargs='+', help='only these datasets')
    a = p.parse_args()
    cfg = json.load(open(a.config))
    jobs = subjects(cfg, a.fraction, a.min_channels)
    if a.datasets:
        jobs = [j for j in jobs if j[0] in a.datasets]
    if a.limit:
        jobs = jobs[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    print(f'{len(jobs)} subjects -> {a.out}', flush=True)
    t0, n = time.time(), 0
    with Pool(a.workers) as pool:
        for ds, sub, msg in pool.imap_unordered(fit_one, [(a.config, a.out, ds, s, a.max_windows, a.min_channels) for ds, s in jobs]):
            n += 1
            print(f'[{n}/{len(jobs)} {time.time() - t0:6.0f} s] {ds} {sub}: {msg}', flush=True)
            if msg.startswith('FAILED'):
                with open(os.path.join(a.out, 'failed.txt'), 'a') as f:
                    f.write(f'{ds}\t{sub}\t{msg}\n')


if __name__ == '__main__':
    main()
