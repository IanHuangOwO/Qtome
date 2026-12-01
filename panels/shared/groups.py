"""Groups of backbones for the group stage: a group name is '<recipe>_s<seed>' (free_s1, fixed_s2) or a bare 's1'; the recipe is the name without its seed,
so several recipes can be compared in one run (--group free_s1=bb --group free_s2=bb --group fixed_s1=bb ...). The new group panels read the numbers the
pretrain panels saved under each backbone (output/Choir/<backbone>/pretrain/analysis/...) and give mean +- SE over the seeds of each recipe."""
import os
import re

import textwrap

import numpy as np

from IO.config import CHOIR_OUTPUT
from panels.core.context import backbone_figures

PALETTE = ('#2a78d6', '#eb6834', '#1baf7a', '#9a5fd0', '#eda100', '#888888')


def recipe_of(name):
    m = re.match(r'^(.*?)[_-]?s\d+$', name)
    return name if not m else (m.group(1) or 'seeds')


def recipes(groups):
    """{group: backbone} -> {recipe: [(group, backbone), ...]} in the order given."""
    out = {}
    for g, bb in groups.items():
        out.setdefault(recipe_of(g), []).append((g, bb))
    return out


def numbers_path(bb, *parts):
    return os.path.join(CHOIR_OUTPUT, bb, 'pretrain', 'analysis', *parts)


def align_methods(seeds, keys):
    """Seeds' saved numbers -> the same seeds holding only the methods all of them have, in the first seed's order, so seeds run with different
    method sets (a method added or removed between runs) stack without a misaligned column: arrays whose last key part is in `keys` carry the
    methods on axis 1 and are taken on it; every other array is kept as is."""
    common = [m for m in map(str, seeds[0]['methods']) if all(m in [str(x) for x in s['methods']] for s in seeds)]
    out = []
    for s in seeds:
        ms = [str(m) for m in s['methods']]; ix = [ms.index(m) for m in common]
        d = {k: (np.take(s[k], ix, axis=1) if k.split('__')[-1] in keys else s[k]) for k in s.keys()}
        d['methods'] = np.array(common); out.append(d)
    return out


def load_all(groups, loader, *parts):
    """{recipe: [loader(path) of every seed whose numbers exist]}; a seed without them is reported and left out."""
    out = {}
    for r, members in recipes(groups).items():
        out[r] = []
        for g, bb in members:
            p = numbers_path(bb, *parts)
            if os.path.exists(p):
                out[r].append(loader(p))
            else:
                print(f'  {g} ({bb}): no {os.path.join(*parts)}; left out')
    return {r: v for r, v in out.items() if v}


def mean_se(rows):
    """rows [seeds, ...] -> (mean, SE over seeds); SE is 0 with one seed."""
    a = np.asarray(rows, dtype=float)
    return np.nanmean(a, 0), (np.nanstd(a, 0, ddof=1) / np.sqrt(len(a)) if len(a) > 1 else np.zeros(a.shape[1:]))


def db(r, floor=-40.0):
    return np.maximum(10 * np.log10(np.maximum(r, 1e-12)), floor)


def color_of(recipe_names):
    return {r: PALETTE[i % len(PALETTE)] for i, r in enumerate(recipe_names)}


def own_numbers(ctx, group, name):
    """A single backbone's finetune-side numbers, kept with the backbone: output/Choir/<backbone>/finetune/_analysis/<head>/<name>
    (not inside finetune/<head>/, whose subfolders are the finetune cells)."""
    path = os.path.join(CHOIR_OUTPUT, ctx.groups[group], 'finetune', '_analysis', ctx.head, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def own_figure(ctx, group, name):
    """A single backbone's finetune-side figure: backbone_figures(<backbone>)/finetune/<head>/<name> (next to its training dashboards)."""
    path = os.path.join(backbone_figures(ctx.groups[group]), 'finetune', ctx.head, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


from panels.shared.methods import TEXT as METHOD_TEXT  # noqa: E402  (panels/shared/methods.py)


def describe(fig, methods, top=0.14):
    """Method legend at the bottom of a figure (call before tight_layout, which then keeps `top` of the height free)."""
    lines = [f'{m}: {METHOD_TEXT[m]}' for m in methods if m in METHOD_TEXT]
    half = (len(lines) + 1) // 2
    for k, chunk in enumerate((lines[:half], lines[half:])):
        fig.text(0.01 + 0.5 * k, 0.005, '\n'.join(textwrap.fill(t, 95, subsequent_indent='    ') for t in chunk), fontsize=7.5, va='bottom', ha='left')
    return (0, top, 1, 0.97)
