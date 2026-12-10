"""Targets for the noise tunes (docs/notes/cards/2026-12-04-noise-tunes.md): per pretraining recording one matrix per noise class (eye, muscle) that turns a window into that class's signal,
target = P[class] @ window, in the window's own units and reference. preprocess_params.noise_targets points at the output folder; IO/wrappers.py applies the matrices.

Per recording (every subject of the run config's corpus): its windows exactly as training builds them (slots, dead channels, per-recording z-score), up to --max-windows spread over the recording;
ICA (FastICA, 2 to 8 times faster than extended infomax here and the class signals agree, r 0.94 to 0.99 where they hold more than 1% of the energy) on the average-referenced real channels with
n = min(rank, sqrt(samples / 20)) components; skipped below --min-components. ICLabel; a class = the components with its probability >= 0.5. Their time courses go back on the channels by regression
on the windows in their OWN reference, so the part the average reference removes comes along. Windows are scaled to the same energy for the fit only (the matrices are linear, they apply to the unscaled window). A class without such a component is unguided (guided 0), not zero: ICA may have missed it.
Output <out>/<dataset>/<subject>.npz: slots [C], P [2, C, C], guided [2], share [2] (energy of the class / all, every window scaled to the same energy), n, rank. Skips and failures: <out>/skipped.txt. Resumable.

    python -m tools.misc.build_noise_targets configs/runs/<backbone>/pretrain.json --out output/noise_targets/fastica --workers 5"""
import argparse
import contextlib
import copy
import io
import json
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np

CLASSES = {'eye': 2, 'muscle': 1}                       # ICLabel columns, in the order of P's first axis


def projectors(x, xyz, min_components=18):
    """x [W, C, T] (training units), xyz [C, 3] -> dict(P, guided, share, n, rank) or a reason to skip (str)."""
    import mne
    from mne_icalabel.iclabel import iclabel_label_components
    C = x.shape[1]
    x = x / np.sqrt((x ** 2).mean((1, 2), keepdims=True)).clip(1e-6)                             # every window counts the same in the fit: in clinical recordings 5% of the windows hold up to 90% of the energy
    raw = x.transpose(1, 0, 2).reshape(C, -1)                                                     # [C, W*T]: windows and time are adjacent after the transpose
    car = raw - raw.mean(0)
    ev = np.linalg.eigvalsh(np.cov(car)); rank = int((ev > 1e-9 * ev[-1]).sum()); n = min(rank, int((car.shape[1] / 20) ** 0.5))
    if n < min_components:
        return f'{n} components (rank {rank}, {car.shape[1] / 200:.0f} s)'
    names = [f's{i}' for i in range(C)]
    r = mne.io.RawArray(car * 1e-5, mne.create_info(names, 200, 'eeg'))                           # z units -> ~10 microvolt scale (ICLabel reads microvolts)
    r.set_montage(mne.channels.make_dig_montage(dict(zip(names, xyz)), coord_frame='head')); r.set_eeg_reference('average', projection=False)
    ica = mne.preprocessing.ICA(n_components=n, method='fastica', random_state=0).fit(r)
    p = np.asarray(iclabel_label_components(r, ica)); s = ica.get_sources(r).get_data(); s = s - s.mean(1, keepdims=True)
    ss = s @ s.T
    M = np.linalg.solve(ss, s @ raw.T).T                                                          # [C, n]: maps in the windows' own reference
    U = np.linalg.lstsq(car @ car.T, car @ s.T, rcond=1e-9)[0].T                                  # [n, C]: s = U @ car
    avg = np.eye(C) - 1 / C
    P = np.stack([M[:, p[:, c] >= 0.5] @ U[p[:, c] >= 0.5] @ avg for c in CLASSES.values()])
    return dict(P=P.astype(np.float32), guided=np.array([(p[:, c] >= 0.5).any() for c in CLASSES.values()]), n=n, rank=rank,
                share=np.array([((q @ raw) ** 2).sum() / (raw ** 2).sum() for q in P]))


def one(job):
    cfg, out, ds, sub, max_windows, min_components = job
    dst = os.path.join(out, ds, f'{sub}.npz')
    if os.path.exists(dst):
        return ds, sub, 'exists'
    import torch
    torch.set_num_threads(2)
    import mne
    from IO.dataset import build_dataset_from_config
    mne.set_log_level('ERROR'); warnings.filterwarnings('ignore'); t0 = time.time()
    c = copy.deepcopy({k: v for k, v in cfg.items() if k != 'dataset_params'})
    a = dict(cfg['dataset_params']['pretrain'][ds]); a.pop('max_windows_per_subject', None); a['subject_to_use'] = [sub]
    c['dataset_params'] = {'pretrain': {ds: a}}; c['preprocess_params']['window_fraction'] = 1.0
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            bd = build_dataset_from_config(c, mode='base', assemble_trials=True)
        v = bd.all_valid_channels[0].numpy().astype(bool); slots = np.nonzero(v)[0]
        full = np.flatnonzero((bd.row_valid_start.numpy() == 0) & (bd.row_valid_end.numpy() == bd.data.shape[-1]))
        if len(full) < 2:
            return ds, sub, 'skip: no full windows'
        rows = full[np.unique(np.linspace(0, len(full) - 1, min(max_windows, len(full))).astype(int))]
        r = projectors(bd.data[rows][:, slots].numpy().astype(np.float64), bd.all_coords[0][slots].numpy().astype(np.float64), min_components)
        if isinstance(r, str):
            return ds, sub, f'skip: {r}'
        os.makedirs(os.path.dirname(dst), exist_ok=True); np.savez(dst[:-4] + '.tmp.npz', slots=slots, **r); os.replace(dst[:-4] + '.tmp.npz', dst)
        return ds, sub, f"ok n {r['n']} of {len(slots)} ch, eye {r['share'][0]:.3f} muscle {r['share'][1]:.3f}, {time.time() - t0:.0f} s"
    except Exception as e:  # noqa: BLE001 -- one recording's failure must not stop the build
        return ds, sub, f'FAILED {type(e).__name__}: {e}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config'); p.add_argument('--out', default='output/noise_targets/fastica'); p.add_argument('--workers', type=int, default=5)
    p.add_argument('--max-windows', type=int, default=120); p.add_argument('--min-components', type=int, default=18)
    p.add_argument('--exclude', nargs='*', default=['Neonatal_Helsinki'], help='datasets left unguided (ICLabel was trained on adults)')
    a = p.parse_args()
    cfg = json.load(open(a.config))
    jobs = [(cfg, a.out, ds, str(s), a.max_windows, a.min_components) for ds, d in cfg['dataset_params']['pretrain'].items() if ds not in a.exclude for s in d['subject_to_use']]
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); print(f'{len(jobs)} recordings -> {a.out}', flush=True)
    with Pool(a.workers) as pool, open(os.path.join(a.out, 'skipped.txt'), 'w') as log:
        for i, (ds, sub, msg) in enumerate(pool.imap_unordered(one, jobs, chunksize=4), 1):
            if not msg.startswith(('ok', 'exists')):
                log.write(f'{ds}\t{sub}\t{msg}\n'); log.flush()
            if i % 50 == 0 or msg.startswith('FAILED'):
                print(f'[{i}/{len(jobs)} {time.time() - t0:6.0f} s] {ds} {sub}: {msg}', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
