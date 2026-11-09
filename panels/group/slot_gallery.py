"""slot_gallery (group): every qlet of each backbone of the group as an EEG component, all together: scalp topography, power spectrum (ICLabel's feature) and ICLabel class probabilities, the atoms of each backbone
ordered by peak frequency, the backbones (seeds) side by side in one figure -> denoise/slot_label.png (slots are not matched across seeds, so nothing is averaged; the seed-agreement summary is the group panel
slot_labels). Needs the pretrain panel slot_labels on each backbone (numbers only: it draws no figure of its own unless --label-seed-figure)."""
import os

from panels.core.numbers import load_npz
from panels.pretrain.slot_labels import render_gallery
from panels.shared.groups import numbers_path

PRESETS = {'standard'}


def add_args(flags):
    flags.add('--label-dataset', nargs='+', default=['TUAR', 'TUEV', 'CHB_MIT', 'PhysionetMI'], help='slot_gallery: the finetune datasets the atoms were read on (numbers slot_labels_<dataset>.npz), one figure each; \'pool\' = the held-out pretrain pool')


def compute(ctx):
    pass


def draw(ctx):
    for ds in ctx.args.label_dataset:
        pool = ds == 'pool'; zs, titles = [], []
        for g, bb in ctx.groups.items():
            path = numbers_path(bb, 'slot_labels.npz' if pool else f'slot_labels_{ds}.npz')
            if not os.path.exists(path):
                print(f'  {g} ({bb}): no slot_labels numbers for {ds}; left out'); continue
            zs.append(load_npz(path)); titles.append(f'{g} = {os.path.basename(bb)}')
        if zs:
            render_gallery(zs, ctx.figure('denoise', 'slot_label.png' if pool else f'slot_label_{ds}.png'), titles)
