"""slot_gallery (group): every tune of each backbone of the group as an EEG component, all together: scalp topography, power spectrum (ICLabel's feature) and ICLabel class probabilities, the tunes of each backbone
ordered by peak frequency, the backbones (seeds) side by side in one figure -> slot_label.png (group folder root) (slots are not matched across seeds, so nothing is averaged; the seed-agreement summary is the group panel
slot_labels). Needs the pretrain panel slot_labels on each backbone (numbers only: it draws no figure of its own unless --label-seed-figure)."""
import os

import numpy as np

from panels.core.numbers import load_npz
from panels.group.slot_labels import LEVELS, load_agreement
from panels.pretrain.slot_labels import render_gallery
from panels.shared.groups import numbers_path

PRESETS = {'standard'}


def add_args(flags):
    flags.add('--label-dataset', nargs='+', default=['TUAR', 'TUEV', 'CHB_MIT', 'PhysionetMI'], help='slot_gallery: the finetune datasets the tunes were read on (numbers slot_labels_<dataset>.npz), one figure each; \'pool\' = the held-out pretrain pool')


def compute(ctx):
    pass


def draw(ctx):
    got = load_agreement(ctx) if any(d != 'pool' for d in ctx.args.label_dataset) else None                  # the slots' label agreement per level, per seed
    by_group = {} if got is None else {g: (res, resp) for (g, _, _), res, resp in zip(*got)}
    keep = [l for l in LEVELS if l != 'across datasets']
    for ds in ctx.args.label_dataset:
        pool = ds == 'pool'; zs, titles, agree = [], [], []
        for g, bb in ctx.groups.items():
            path = numbers_path(bb, 'slot_labels.npz' if pool else f'slot_labels_{ds}.npz')
            if not os.path.exists(path):
                print(f'  {g} ({bb}): no slot_labels numbers for {ds}; left out'); continue
            wpath = path.replace('.npz', '_wave.npz')                                                     # the example window's sources (slot_labels since 2026-11-29); older numbers: no wave column
            zs.append({**load_npz(path), **(load_npz(wpath) if os.path.exists(wpath) else {})}); titles.append(f'{g} = {os.path.basename(bb)}')
            r = by_group.get(g)
            agree.append(None if pool or r is None or ds not in r[0][0][LEVELS[0]] else {key: np.stack([rs[0][l][ds] for l in keep], -1) for key, rs in (('class', r[0]), ('prob', r[1]))})
        if zs:
            render_gallery(zs, ctx.figure('slot_label.png' if pool else f'slot_label_{ds}.png'), titles, agree=None if all(x is None for x in agree) else agree)
