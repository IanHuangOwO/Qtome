"""denoiser_ica_task: does a denoiser keep the task information? -> pretrain/analysis/denoiser_ica_task.npz (numbers only; the group panel denoiser_ica reads them). Labelled datasets only: BNCI2014001 (4-class MI)
and BNCI2014009 (P300). Per subject, every method is applied to the subject's trials (panels/shared/denoise_methods.py), then the same cross-validated shrinkage LDA as panels/pretrain/ica_def_task.py (balanced accuracy).
Rows: raw, ICLabel (the artifact components removed), random-removed (as many randomly chosen ICA components removed as ICLabel removed, mean of draws: the dimension control), backbone64, multi-task 0.5, atoms -artifacts, ASR, shuffled labels (raw trials, labels permuted, mean of draws: the chance level of this probe).
Read: method minus raw (does it cost task information?) and method minus random-removed (is the loss specific?). The ICA behind ICLabel is the one of ica_def_task (shared cache); subjects without an artifact component have no random row."""
import os

import numpy as np

from panels.core.numbers import load_npz, save_npz
from panels.pretrain.ica_def_task import TASKS, score
from panels.shared import ica_def as D
from panels.shared.denoise_methods import COMBOS, build
from panels.shared.noise import ATOM_GROUPS
from panels.shared.task_filter.context import filter_context

PRESETS = set()
METHODS = ('raw', 'ICLabel', 'random-removed', 'backbone64', 'multi-task 0.5', 'atoms -artifacts', 'atoms -artifacts keep eye', 'atoms -artifacts (per recording)', 'atoms -artifacts keep eye (per recording)', 'ASR', 'ASR 5') + COMBOS + ('shuffled labels',)


def add_args(flags):
    flags.add('--filter-source', default='multi', help="'multi' or a dataset name")
    flags.add('--filter-sources', nargs='+', help='the datasets whose heads build the multi filter (default: task_filter/fit.py SOURCES)')
    flags.add('--nr-thr', type=float, default=0.5, help='denoiser_ica: ICLabel probability for the ICLabel method')
    flags.add('--nrt-datasets', nargs='+', default=['BNCI2014001', 'BNCI2014009'], help='denoiser_ica_task: the labelled datasets')
    flags.add('--task-draws', type=int, default=3, help='ica_def_task / denoiser_ica_task: random component draws for the control rows')


def compute(ctx):
    _, tf = filter_context(ctx, ctx.args.filter_source); thr, rng = ctx.args.nr_thr, np.random.default_rng(0)
    atom_keep = {}
    if os.path.exists(ctx.numbers('slot_labels.npz')):
        import torch
        zl = load_npz(ctx.numbers('slot_labels.npz')); top = [str(zl['classes'][i]) for i in zl['probs'].argmax(1)]
        atom_keep = {n: torch.tensor([t not in g for t in top], dtype=torch.float32) for n, g in ATOM_GROUPS.items()}
    shares = [q for q in tf.filt['filters'] if abs(q - 0.5) < 1e-9]; arrays = {}
    for ds in ctx.args.nrt_datasets:
        chans, apply = build(tf, ds, atom_keep, shares, thr, per_rec=True); _, idx = D.channels(ds); kind = TASKS[ds]; res = []
        for f in D.recordings(ds):
            z = np.load(f); T = int(z['valid_end'][0]); y = np.unique(z['labels'], return_inverse=True)[1]; x = z['data'].astype(np.float64)[:, idx, :T]; x = x / x.std()
            try:
                keep = {}; sig = apply(x, keep); row = {m: score(sig[m], y, kind) for m in METHODS if m in sig}
                art = np.flatnonzero(D.artifact_mask(keep)); n = keep['ica'].n_components_
                row['shuffled labels'] = tuple(np.mean([score(x, rng.permutation(y), kind) for _ in range(ctx.args.task_draws)], 0))      # chance control: raw trials, labels permuted
                if len(art):
                    rr = [score(x - D.remove(x.astype(np.float32) * 1e-5, chans, keep['ica'], rng.choice(n, len(art), replace=False)).astype(np.float64) * 1e5, y, kind) for _ in range(ctx.args.task_draws)]
                    row['random-removed'] = tuple(np.mean(rr, 0))
            except Exception as e:
                print(f'  {ds} {f}: skipped ({type(e).__name__}: {e})'); continue
            res.append([row.get(m, (np.nan, np.nan)) for m in METHODS])
            print(f'  {ds} {len(res)}: {len(art)} artifact components, balanced accuracy ' + ' '.join(f'{m} {r[0]:.2f}' for m, r in zip(METHODS, res[-1])), flush=True)
        arrays[ds] = np.array(res, float)
    save_npz(ctx.numbers('denoiser_ica_task.npz'), methods=np.array(METHODS), datasets=np.array(ctx.args.nrt_datasets), **arrays)
