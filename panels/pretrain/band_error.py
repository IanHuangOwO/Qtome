"""band_error: how well the backbone reconstructs each frequency band of real recordings, per finetune dataset -> pretrain/analysis/band_error.npz (numbers only; the group panel band_error draws
the figure and table). Per dataset (--be-datasets), --be-recs recordings (spread out) and --be-windows random windows each, cut to the first 5 s (200 Hz), every window z-scored; the backbone encodes the
dataset's own channels (no imputation, no mask) and decodes them again. Per recording and band (STFT, 128 samples, hop 32; delta 1-4 Hz because the data are cut at 1 Hz in preprocessing, theta 4-8, alpha 8-13,
beta 13-30, low gamma 30-70, high gamma 70-100; 100 Hz is the cut of the preprocessing, and the 50 / 60 Hz line falls in low gamma): relative error = sum |X^ - X|^2 / sum |X|^2 over the band (0 = exact, 1 = as bad as predicting nothing), predicted / true power (1 = right, under 1 = damped) and the
band's share of the recording's power (where the information is). The qlet code is the same code the downstream heads read; a masked version (channels or time hidden) is not run here."""
import os

import numpy as np
import torch

from panels.core.numbers import save_npz
from panels.shared import ica_def as D
from panels.shared.task_filter.backbone import Backbone, imputed_encoder
from panels.shared.task_filter.cells import layout64

PRESETS = set()
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'low gamma': (30, 70), 'high gamma': (70, 100)}
DATASETS = ['BNCI2014001', 'BNCI2014009', 'Nakanishi2015', 'PhysionetMI', 'TUAB', 'TUEV', 'TUAR', 'CHB_MIT', 'Sleep_EDFx', 'SEED', 'ADFTD', 'EEGMAT_workload']
FS, N_FFT, HOP, CROP = 200.0, 128, 32, 1000


def add_args(flags):
    flags.add('--be-datasets', nargs='+', default=DATASETS, help='band_error: the finetune datasets')
    flags.add('--be-recs', type=int, default=8, help='band_error: recordings per dataset (spread out)')
    flags.add('--be-windows', type=int, default=40, help='band_error: random windows per recording')


def band_powers(x, rec):
    """x, rec [B, C, T] -> per band (true power, predicted power, error power), summed over windows, channels and frames."""
    win = torch.hann_window(N_FFT); f = torch.fft.rfftfreq(N_FFT, 1 / FS); B, C, T = x.shape
    stft = lambda s: torch.stft(torch.from_numpy(s.reshape(B * C, T)).float(), n_fft=N_FFT, hop_length=HOP, window=win, center=False, return_complex=True)
    Xx, Xr = stft(x), stft(rec); P = [(Xx.abs() ** 2), (Xr.abs() ** 2), ((Xr - Xx).abs() ** 2)]
    return np.array([[float(p[:, (f >= lo) & (f < hi)].sum()) for lo, hi in BANDS.values()] for p in P])      # [3, bands]


def compute(ctx):
    bb = os.path.dirname(os.path.dirname(os.path.dirname(ctx.checkpoint))); bk = Backbone(bb); coords64 = layout64(bb, 'BNCI2014009')[1]; arrays = {}; done = []
    for ds in ctx.args.be_datasets:
        try:
            chans, idx = D.channels(ds); encode = imputed_encoder(bb, ds, bk.model, coords64)
        except Exception as e:
            print(f'  {ds}: skipped ({type(e).__name__}: {e})'); continue
        err, pw, share = [], [], []
        for f in D.recordings(ds):
            if len(err) >= ctx.args.be_recs:
                break
            z = np.load(f); T = min(int(z['valid_end'][0]), CROP); name = os.path.basename(f).split('_')[0]
            if len(z['data']) < 8 or T < N_FFT:
                continue
            rng = np.random.default_rng(int(name)); sel = np.sort(rng.permutation(len(z['data']))[:ctx.args.be_windows])
            x = z['data'].astype(np.float64)[sel][:, idx, :T]; x = x / np.maximum(x.std((1, 2), keepdims=True), 1e-12)
            try:
                rec = np.concatenate([bk.decode(encode(x[i:i + 64], False))[..., :T] for i in range(0, len(x), 64)])
                p = band_powers(x[..., :rec.shape[-1]], rec)
            except Exception as e:
                print(f'  {ds} {name}: skipped ({type(e).__name__}: {e})'); continue
            err.append(p[2] / p[0]); pw.append(p[1] / p[0]); share.append(p[0] / p[0].sum())
        if not err:
            print(f'  {ds}: no recording'); continue
        arrays[f'{ds}__err'], arrays[f'{ds}__pow'], arrays[f'{ds}__share'] = np.array(err), np.array(pw), np.array(share); done.append(ds)
        print(f'  {ds}: {len(err)} recordings, error ' + ' '.join(f'{b} {v:.2f}' for b, v in zip(BANDS, np.mean(err, 0))), flush=True)
    save_npz(ctx.numbers('band_error.npz'), datasets=np.array(done), bands=np.array(list(BANDS)), **arrays)
