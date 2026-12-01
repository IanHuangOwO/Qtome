"""snapshot: one real trial per target, original vs reconstruction (band-filtered grid) and the tune gallery -> analysis/pretrain/snapshot/.
Targets: training_params.visualize_params.pretrain.targets ({dataset, subject, trial} list), or --datasets (trial 0 of the first subject
loaded). Only a few subjects per dataset are loaded (shared/trials.cap_subjects)."""
import copy
import glob
import os
import random

from IO.dataset import build_dataset_from_config
from panels.core.numbers import load_npz, save_npz
from panels.pretrain.slot_labels import CLASS_COLORS
from panels.shared.snapshot import build_pretrain_bundle, draw_gallery, draw_recon, load_snapshot, snapshot_numbers
from panels.shared.trials import cap_subjects, pick_trial

PRESETS = {'standard'}


def add_args(flags):
    flags.add('--datasets', nargs='+', help='these pretrain datasets (default: every one)')


def compute(ctx):
    ds_params = ctx.config['dataset_params']['pretrain']
    targets = ([{'dataset': d, 'subject': None, 'trial': 0} for d in ctx.args.datasets] if ctx.args.datasets else
               ctx.config['training_params'].get('visualize_params', {}).get('pretrain', {}).get('targets')
               or [{'dataset': next(iter(ds_params)), 'subject': None, 'trial': 0}])
    for old in glob.glob(ctx.numbers('snapshot', '*.npz')):
        os.remove(old)
    rng, built = random.Random(1), {}
    for t in targets:
        name = t['dataset']
        if name not in built:
            cfg = copy.deepcopy(ctx.config)
            subjects = [str(t['subject'])] if t.get('subject') is not None else \
                cap_subjects(cfg, ds_params[name], 50, rng, min_subjects=1)
            cfg['dataset_params']['pretrain'] = {name: {**ds_params[name], 'subject_to_use': subjects}}
            built[name] = build_dataset_from_config(cfg, mode='pretrain', assemble_trials=False)
        ds = built[name]
        subject = t.get('subject') if t.get('subject') is not None else ds.base_dataset.subject_data[0].item()
        idx, subject = pick_trial(ds, subject, trial=t.get('trial'), dataset_name=name)
        bundle, metrics = build_pretrain_bundle(ctx.model, ds, idx, ctx.config, ctx.device, subject_id=subject)
        bundle.filename_tag = f'_{name}'
        save_npz(ctx.numbers('snapshot', f'{name}_sub{subject}_trial{idx}.npz'), **snapshot_numbers(bundle, ctx.config))
        print(f"  {name} subject {subject} trial {idx}: " + '  '.join(f"{k}={v:.4f}" for k, v in metrics.items()))


def draw(ctx):
    out_dir = ctx.figure('snapshot', '')
    iclabel = None                                                   # the slots' ICLabel bars, when the panel slot_labels has run (it runs first in the preset)
    if os.path.exists(ctx.numbers('slot_labels.npz')):
        sl = load_npz(ctx.numbers('slot_labels.npz'))
        iclabel = dict(probs=sl['probs'], classes=[str(c) for c in sl['classes']], colors=CLASS_COLORS)
    for path in sorted(glob.glob(ctx.numbers('snapshot', '*.npz'))):
        snap = load_snapshot(load_npz(path))
        draw_recon(snap, snap.cfg, out_dir)
        draw_gallery(snap, snap.cfg, out_dir, cmap=ctx.cmap, iclabel=iclabel)
