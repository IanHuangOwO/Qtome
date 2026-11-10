"""denoiser_ica_bands: which bands does each denoiser take power from, on every dataset of the denoising analysis? -> pretrain/analysis/denoiser_ica_bands.npz (numbers only; the group panel denoiser_ica_bands draws,
together with the TUAR / TUEV annotation groups of denoiser_ica_events). The datasets without annotations (--bands-datasets: CHB_MIT, PhysionetMI, the two task datasets BNCI2014001 / BNCI2014009 and the two SSVEP ones)
get --bands-windows random windows per recording, every method of panels/shared/denoise_methods.py applied, and the share of the raw power each took away per band (1-4, 4-8, 8-13, 13-30, 30-45 Hz and 1-45 Hz), one
group 'all'. Same read as the `removed` array of denoiser_ica_events: [recordings, methods, 1, 6]."""
import os

import numpy as np

from panels.core.numbers import save_npz
from panels.pretrain.denoiser_ica_events import BANDS, METHODS, band_power, removed
from panels.shared import ica_def as D
from panels.shared.denoise_methods import build
from panels.shared.task_filter.context import filter_context

PRESETS = set()


def add_args(flags):
    flags.add('--filter-source', default='multi', help="'multi' or a dataset name")
    flags.add('--filter-sources', nargs='+', help='the datasets whose heads build the multi filter (default: task_filter/fit.py SOURCES)')
    flags.add('--nr-thr', type=float, default=0.5, help='denoiser_ica: ICLabel probability for the ICLabel method')
    flags.add('--task-draws', type=int, default=3, help='denoiser_ica_task / _events / _bands: random component draws for the control rows')
    flags.add('--bands-datasets', nargs='+', default=['CHB_MIT', 'PhysionetMI', 'BNCI2014001', 'BNCI2014009', 'Nakanishi2015', 'Wang2016_dev'], help='denoiser_ica_bands: the datasets without annotations')
    flags.add('--bands-recs', type=int, default=6, help='denoiser_ica_bands: recordings per dataset (spread out)')
    flags.add('--bands-windows', type=int, default=60, help='denoiser_ica_bands: windows per recording')


def compute(ctx):
    _, tf = filter_context(ctx, ctx.args.filter_source); thr, rng = ctx.args.nr_thr, np.random.default_rng(0); arrays = {}
    for ds in ctx.args.bands_datasets:
        chans, apply = build(tf, ds, thr); _, idx = D.channels(ds); R = []
        for f in D.recordings(ds):
            if len(R) >= ctx.args.bands_recs:
                break
            s = D.sample(ds, f, idx, ctx.args.bands_windows)
            if s is None:
                continue
            x = s[0]; grp = np.zeros(len(x), int); name = os.path.basename(f).split('_')[0]
            try:
                keep = {}; sig = apply(x, keep); art = np.flatnonzero(D.artifact_mask(keep)); n = keep['ica'].n_components_
                rsig = [x - D.remove(x.astype(np.float32) * 1e-5, chans, keep['ica'], rng.choice(n, len(art), replace=False)).astype(np.float64) * 1e5 for _ in range(ctx.args.task_draws)] if len(art) else [x]
                outs = {m: [sig[m]] for m in METHODS if m in sig}; outs['random-removed'] = rsig; raw_p = band_power(x)
                R.append([np.mean([removed(raw_p, band_power(w), grp, 1) for w in outs[m]], 0) for m in METHODS])
            except Exception as e:
                print(f'  {ds} {name}: skipped ({type(e).__name__}: {e})'); continue
            print(f'  {ds} {name}: {len(art)} artifact components, 1-45 Hz removed ' + ' '.join(f'{m} {R[-1][j][0, 5]:.2f}' for j, m in enumerate(METHODS) if m in ('ICLabel', 'atoms -artifacts', 'ASR 5')), flush=True)
        arrays[f'{ds}__removed'] = np.array(R, float)
    save_npz(ctx.numbers('denoiser_ica_bands.npz'), methods=np.array(METHODS), datasets=np.array(ctx.args.bands_datasets), bands=np.array([f'{lo}-{hi}' for lo, hi in BANDS] + ['1-45']), **arrays)
