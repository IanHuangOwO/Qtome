"""ica_components: what ICA and ICLabel find in each annotated label of a dataset, and what a second ICA finds after the artifact components are removed -> output/ica_components/<dataset>.npz,
<dataset>.md (the table) and docs/figures/ica_components/<dataset>.png (the paired figure). No backbone needed (run with --panel ica_components and no --run).

Per recording and label (that label's windows only, at least --ilc-min-windows, up to 120, scaled to unit spread per window; --ilc-recs recordings per label, spread out), extended infomax ICA with channels - 1
components, ICLabel (a component takes its top class above --ilc-thr, else 'uncertain'). Then the artifact components (eye, muscle, heart, line noise, channel noise) are removed and the ICA is fitted again with the same number of components (channels - 1): the cleaned windows have fewer independent
dimensions than that, so the extra components are filler (ICLabel calls them brain or other) and the brain count rises; the fit with as many components as the rank left (brain count flat, total shrinking) was dropped from this panel
(2026-11-07, the user did not need it; it is in the report).
Per class: the mean number of components (and the ratio of the total, a mean over recordings) and the share of the label windows' power the class's components carry. 'all' = the recording's windows of every label.
Fits are cached in datas/finetune/<dataset>/ica_cache (iclabel_clean). TUEV labels: spsw gped pled eyem artf bckg; TUAR: the annotation type of each window (bckg eyem musc elec chew mixed, read back from the annotation files: panels/shared/tuar_types.py; recordings whose windows do not match give the 'all' row only); PhysionetMI, CHB_MIT, Lee2019_ERP (P300) and Siena (epilepsy) have no noise labels: the 'all' row only. docs/notes/reports/2026-11-07-ica-label-check-report.md."""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.context import FIGURES
from panels.shared.noise import CLASS_COLORS, CLASSES
from panels.shared.task_filter.cells import CHANNELS, names
from panels.shared.task_filter.tests import ic_power, iclabel_clean

PRESETS = set()
NEEDS_CHECKPOINT = False
LABELS = {'TUEV': {'spsw': 0, 'gped': 1, 'pled': 2, 'eyem': 3, 'artf': 4, 'bckg': 5}, 'TUAR': {'bckg': 0, 'eyem': 1, 'musc': 2, 'elec': 3, 'chew': 4, 'mixed': 5}, 'PhysionetMI': {}, 'CHB_MIT': {}, 'Lee2019_ERP': {}, 'Siena': {}}   # no label rows without annotation: 'all' only
ORDER = {'TUEV': ['all', 'gped', 'pled', 'eyem', 'artf', 'bckg', 'spsw'], 'TUAR': ['all', 'bckg', 'eyem', 'musc', 'elec', 'chew', 'mixed'], 'PhysionetMI': ['all'], 'CHB_MIT': ['all'], 'Lee2019_ERP': ['all'], 'Siena': ['all']}
SHORT = dict(zip(CLASSES, ('brain', 'other', 'unc', 'eye', 'musc', 'heart', 'line', 'chan')))
COND = ('before', 'after')
NW, K = 120, len(CLASSES)                                                  # a result row: 2 conditions x [brain, total, 8 counts, 8 powers] + windows


def add_args(flags):
    flags.add('--ilc-dataset', default='TUEV', choices=sorted(LABELS), help='ica_components: the dataset')
    flags.add('--ilc-thr', type=float, default=0.5, help='ica_components: ICLabel probability a component needs to take its class')
    flags.add('--ilc-recs', type=int, default=30, help='ica_components: recordings per label (spread out)')
    flags.add('--ilc-min-windows', type=int, default=15, help='ica_components: windows a label needs in a recording')
    flags.add('--ilc-seed-figure', action='store_true', default=False, help='ica_components --ilc-methods: also draw this one backbone\'s figure (default: numbers only; the group panel draws the figure)')
    flags.add('--ilc-methods', action='store_true', default=False, help='ica_components: with --run, the "after" bar becomes one bar per denoising method (a fresh ICA + ICLabel fitted on each output)')
    flags.add('--filter-source', default='multi', help="'multi' or a dataset name")
    flags.add('--filter-sources', nargs='+', help='the datasets whose heads build the multi filter (default: task_filter/fit.py SOURCES)')


def _out(ds, ext):
    path = os.path.join('output', 'ica_components', f'{ds}.{ext}') if ext != 'png' else os.path.join(FIGURES, 'ica_components', f'{ds}.png')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def _labels(ds, name, y):
    """The label of every window of a cache file: its stored label, for TUAR the annotation type (-1 everywhere when the windows do not match the annotations)."""
    if ds != 'TUAR':
        return y
    from panels.shared.tuar_types import window_types
    t = window_types(int(name), y)
    return np.full(len(y), -1) if t is None else t


def _stats(w, keep, chans):                                                # [brain, total, K counts, K powers]
    c = np.array(keep['classes']); p = ic_power(w.astype(np.float32) * 1e-5, chans, keep); p = p / p.sum()
    return [(c == 'brain').sum(), len(c)] + [(c == k).sum() for k in CLASSES] + [p[c == k].sum() for k in CLASSES]


def _rel_power(y, x):                                                      # mean power of y (average reference) over that of x
    y = y - y.mean(1, keepdims=True); x = x - x.mean(1, keepdims=True)
    return float((y ** 2).mean() / (x ** 2).mean())


def compute_plain(ctx):
    ds, thr = ctx.args.ilc_dataset, ctx.args.ilc_thr
    dst_r, chans = names(ds); chans = [n for n in chans if n in CHANNELS]; idx = [dst_r.index(n) for n in chans]; cache = f'datas/finetune/{ds}/ica_cache'
    files = sorted(glob.glob(f'datas/finetune/{ds}/cache/*_fs200*.npz')); files = [files[i] for i in np.argsort((np.arange(len(files)) * 0.6180339887) % 1)]
    res = {l: [] for l in ORDER[ds]}

    def one(x):
        k1 = {}; xc, nrem = iclabel_clean(x.astype(np.float32) * 1e-5, chans, thr, k1, None, cache); xc = xc.astype(np.float64) * 1e5
        k2 = {}
        iclabel_clean(xc.astype(np.float32) * 1e-5, chans, thr, k2, len(chans) - 1, cache)
        return _stats(x, k1, chans) + _stats(xc, k2, chans) + [len(x)]

    for f in files:
        if all(len(v) >= ctx.args.ilc_recs for v in res.values()):
            break
        z = np.load(f); T = int(z['valid_end'][0]); name = os.path.basename(f).split('_')[0]; y = _labels(ds, name, z['labels'])
        X = z['data'].astype(np.float64)[:, idx, :T]; rng = np.random.default_rng(int(name))
        for lab in ORDER[ds]:
            m = np.ones(len(y), bool) if lab == 'all' else y == LABELS[ds][lab]
            if m.sum() < (30 if lab == 'all' else ctx.args.ilc_min_windows) or len(res[lab]) >= ctx.args.ilc_recs:
                continue
            x = X[rng.permutation(np.flatnonzero(m))[:NW]]; x = x / x.std((1, 2), keepdims=True)
            try:
                res[lab].append(one(x))
            except Exception as e:                                             # ICA on a degenerate recording
                print(f'  {ds} {name} {lab}: skipped ({type(e).__name__}: {e})')
        print(f'  {ds} {name}: ' + ' '.join(f'{k}={len(v)}' for k, v in res.items()), flush=True)
    np.savez(_out(ds, 'npz'), thr=np.array(thr), labels=np.array(ORDER[ds]), **{l: np.array(v, float) for l, v in res.items()})


W = 2 + 2 * K                                                              # width of one condition's block


def _cond(r, i):                                                           # the arrays of condition i of r [recs, ...]: total, counts, powers
    o = i * W
    return r[:, o + 1], r[:, o + 2:o + 2 + K], r[:, o + 2 + K:o + 2 + 2 * K]


def draw_plain(ctx):
    ds = ctx.args.ilc_dataset; z = np.load(_out(ds, 'npz')); labs = [str(l) for l in z['labels'] if len(z[str(l)])]
    sg = lambda v, d=1: f'{v:+.{d}f}'
    L = [f'{ds}, ICLabel threshold {float(z["thr"]):g}, one ICA per recording and label (that label\'s windows only); mean over recordings; ratio = class / total ICs, a mean over recordings; power = share of the label windows\' power. '
         f'after = artifact components removed and the ICA fitted again with as many components as the first one.', '',
         '| label (recs, windows) | condition | total ICs | IC number (ratio of total) | IC power | change in IC number (ratio) vs before | change in IC power (points) vs before |', '|---|---|---|---|---|---|---|']
    for lab in labs:
        r = z[lab]; tot0, cnt0, pw0 = _cond(r, 0)
        for i, name in enumerate(COND):
            tot, cnt, pw = _cond(r, i)
            show = lambda j: SHORT[CLASSES[j]] not in ('heart', 'chan')
            cells = ' / '.join(f'{SHORT[c]} {cnt[:, j].mean():.1f} ({np.mean(cnt[:, j] / tot):.2f})' for j, c in enumerate(CLASSES) if show(j))
            pws = ' / '.join(f'{SHORT[c]} {pw[:, j].mean():.2f}' for j, c in enumerate(CLASSES) if show(j))
            if i:
                dn = f'total {sg(tot.mean() - tot0.mean())} / ' + ' / '.join(f'{SHORT[c]} {sg(cnt[:, j].mean() - cnt0[:, j].mean())} ({sg(np.mean(cnt[:, j] / tot) - np.mean(cnt0[:, j] / tot0), 2)})' for j, c in enumerate(CLASSES) if show(j))
                dp = ' / '.join(f'{SHORT[c]} {sg(100 * (pw[:, j].mean() - pw0[:, j].mean()), 0)}' for j, c in enumerate(CLASSES) if show(j))
            else:
                dn = dp = ''
            L.append(f'| {f"{lab} ({len(r)}, {r[:, -1].mean():.0f})" if i == 0 else ""} | {name} | {tot.mean():.1f} | {cells} | {pws} | {dn} | {dp} |')
    L += ['', 'heart and channel noise are left out of the cells (about 0 everywhere).']
    open(_out(ds, 'md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    fig, ax = plt.subplots(1, 2, figsize=(16, 0.55 * 2 * len(labs) + 2)); ypos = {}; y = 0
    for lab in labs:
        for i in range(2):
            ypos[(lab, i)] = y; y += 1
        y += 0.6
    for a, (what, title) in zip(ax, ((1, 'mean number of ICs per class'), (2, 'share of the label windows\' power per class'))):
        for lab in labs:
            r = z[lab]
            for i in range(2):
                tot, cnt, pw = _cond(r, i); v = (cnt if what == 1 else pw).mean(0); left = 0
                for j, c in enumerate(CLASSES):
                    a.barh(ypos[(lab, i)], v[j], 0.85, left=left, color=CLASS_COLORS[c], label=c if (lab, i) == (labs[0], 0) else None, linewidth=0); left += v[j]
        a.set_yticks(list(ypos.values())); a.set_yticklabels([f'{lab if i == 0 else ""}  {COND[i]}' for (lab, i) in ypos], fontsize=8); a.invert_yaxis(); a.set_title(title, fontsize=10)
    ax[1].set_yticklabels([]); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=8, fontsize=8, frameon=False)
    fig.suptitle(f'{ds}: ICLabel classes of the ICA components per label, before the cleaning and after it (the ICA fitted again with the same number of components); threshold {float(z["thr"]):g}', fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96)); out = _out(ds, 'png'); fig.savefig(out, dpi=110); plt.close(fig); print(f'  -> {out}')


METHODS = ('ICLabel', 'ASR 5', 'refill surprise', 'blink removal +pole', 'blink map')   # backbone64 / atom removals until 2026-11-20   # "after" bars of the methods mode (the first is the plain mode's 'after')


def compute_methods(ctx):
    """--ilc-methods: per recording and label, the fresh ICA + ICLabel (channels - 1 components) on the windows ('before') and on each method's output (an ICA fitted on that output alone). Row of a recording: (1 + methods) blocks of W values, then the window count."""
    from panels.shared import ica_def as D
    from panels.shared.denoise_methods import build
    from panels.shared.task_filter.context import filter_context
    ds, thr = ctx.args.ilc_dataset, ctx.args.ilc_thr; cache = f'datas/finetune/{ds}/ica_cache'
    _, tf = filter_context(ctx, ctx.args.filter_source)
    chans, idx = D.channels(ds); chans_b, apply = build(tf, ds, thr); assert chans_b == chans
    res = {l: [] for l in ORDER[ds]}
    for f in D.recordings(ds):
        if all(len(v) >= ctx.args.ilc_recs for v in res.values()):
            break
        z = np.load(f); T = int(z['valid_end'][0]); name = os.path.basename(f).split('_')[0]; y = _labels(ds, name, z['labels'])
        X = z['data'].astype(np.float64)[:, idx, :T]; rng = np.random.default_rng(int(name))
        for lab in ORDER[ds]:
            m = np.ones(len(y), bool) if lab == 'all' else y == LABELS[ds][lab]
            if m.sum() < (30 if lab == 'all' else ctx.args.ilc_min_windows) or len(res[lab]) >= ctx.args.ilc_recs:
                continue
            x = X[rng.permutation(np.flatnonzero(m))[:NW]]; ws = x.std((1, 2)); x = x / ws[:, None, None]
            try:
                keep = {}; sig = apply(x, keep, scale=ws); row = _stats(x, keep, chans)                # scale: the registered methods see one recording scale
                for mt in METHODS:
                    k = {}; iclabel_clean(sig[mt].astype(np.float32) * 1e-5, chans, thr, k, len(chans) - 1, cache); st = _stats(sig[mt], k, chans)
                    st[2 + K:] = [v * _rel_power(sig[mt], x) for v in st[2 + K:]]                  # class power shares of the output's own power x (output power / before power): the bar shrinks with the power a method removes
                    row += st
                res[lab].append(row + [len(x)])
            except Exception as e:
                print(f'  {ds} {name} {lab}: skipped ({type(e).__name__}: {e})')
        print(f'  {ds} {name}: ' + ' '.join(f'{k}={len(v)}' for k, v in res.items()), flush=True)
    np.savez(ctx.numbers(f'ica_components_{ds}.npz'), thr=np.array(thr), labels=np.array(ORDER[ds]), methods=np.array(METHODS), **{l: np.array(v, float) for l, v in res.items()})


def draw_methods(ctx):
    if not ctx.args.ilc_seed_figure:
        return                                                                           # the group panel ica_components draws the figure (averaged over the seeds it is given)
    ds = ctx.args.ilc_dataset; z = np.load(ctx.numbers(f'ica_components_{ds}.npz'))
    who = f'backbone {os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(ctx.checkpoint))))}'
    render_methods(ds, z, who, ctx.numbers(f'ica_components_{ds}.md'), ctx.figure(f'ica_components_{ds}.png'))


def render_methods(ds, z, who, md_path, fig_path):
    """Table and stacked-bar figure of the methods mode from one set of numbers z (also used by the group panel, with the recordings of every seed stacked)."""
    labs = [str(l) for l in z['labels'] if len(z[str(l)])]; ms = ['before'] + [str(m) for m in z['methods']]; n = len(ms)
    blk = lambda r, i: (r[:, i * W + 1], r[:, i * W + 2:i * W + 2 + K], r[:, i * W + 2 + K:i * W + 2 + 2 * K])
    ypos = {}; y = 0
    for lab in labs:
        for i in range(n):
            ypos[(lab, i)] = y; y += 1
        y += 0.7
    L = [f'{ds} ({who}), ICLabel threshold {float(z["thr"]):g}; mean over recordings; one ICA per recording and label; every row after "before" = a fresh ICA with channels - 1 components on that method\'s output (IC power = the class\'s share of the before windows\' power: a bar shorter than 1 = power a method removed).', '',
         '| label (recs) | windows read | total ICs | IC number | IC power |', '|---|---|---|---|---|']
    for lab in labs:
        r = z[lab]
        for i in range(n):
            tot, cnt, pw = blk(r, i); sh = [j for j, c in enumerate(CLASSES) if SHORT[c] not in ('heart', 'chan')]
            L.append(f'| {f"{lab} ({len(r)})" if i == 0 else ""} | {ms[i]} | {tot.mean():.1f} | ' + ' / '.join(f'{SHORT[CLASSES[j]]} {cnt[:, j].mean():.1f}' for j in sh) + ' | ' + ' / '.join(f'{SHORT[CLASSES[j]]} {pw[:, j].mean():.2f}' for j in sh) + ' |')
    open(md_path, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    fig, ax = plt.subplots(1, 2, figsize=(17, 0.26 * (n + 0.7) * len(labs) + 2.2))
    for a, (what, title) in zip(ax, ((1, 'ICs per class (a fresh ICA on each row\'s windows)'), (2, 'power per class, as a share of the before windows\' power (shorter = power removed)'))):
        for lab in labs:
            r = z[lab]
            for i in range(n):
                tot, cnt, pw = blk(r, i); v = (cnt if what == 1 else pw).mean(0); left = 0
                for j, c in enumerate(CLASSES):
                    a.barh(ypos[(lab, i)], v[j], 0.85, left=left, color=CLASS_COLORS[c], label=c if (lab, i) == (labs[0], 0) else None, linewidth=0); left += v[j]
        a.set_yticks(list(ypos.values())); a.set_yticklabels([f'{lab if i == 0 else ""}  {"before" if i == 0 else "after " + ms[i]}' for (lab, i) in ypos], fontsize=7); a.invert_yaxis(); a.set_title(title, fontsize=10)
    ax[1].set_yticklabels([]); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=8, fontsize=8, frameon=False)
    fig.suptitle(f'{ds}: ICLabel classes of the ICA components before, and after each denoising method (a fresh ICA with the same number of components on each output); threshold {float(z["thr"]):g}', fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97)); fig.savefig(fig_path, dpi=110); plt.close(fig); print(f'  -> {fig_path}')


def compute(ctx):
    (compute_methods if ctx.args.ilc_methods else compute_plain)(ctx)


def draw(ctx):
    (draw_methods if ctx.args.ilc_methods else draw_plain)(ctx)
