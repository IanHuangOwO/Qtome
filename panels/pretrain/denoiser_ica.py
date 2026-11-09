"""denoiser_ica: how much of the noise do the denoising methods take out, with the noise defined by ICA and ICLabel (soft, no class cut-off) -> pretrain/analysis/denoiser_ica.npz (numbers only; the group
panel denoiser_ica draws the tables and figures). Needs the slot_labels panel (atom removal) and the multi-task filter (task_filter_build). The definition was tested in docs/notes/reports/2026-11-08-ica-definition-tests-report.md.

Definition. Per recording (panels/shared/ica_def.py windows: --nr-windows, one scale per recording; TUAR and TUEV samples are half annotated-artifact windows by design), one extended infomax ICA with channels - 1 components on the
raw windows (fit A) and ICLabel's probabilities for its components. Every method's output is read through that one unmixing (fixed unmixing): the main scores. The double-ICLabel rows ('after': a fresh ICA fitted on each method's output) are a side check; they also store the hard artifact / brain power as a share of the raw windows' total and, per fifth of the windows, the artifact power left. Soft scores: a component's power in a window counts as artifact power with weight = ICLabel's probability
of the five artifact classes (eye, muscle, heart, line noise, channel noise), as brain power with weight = its brain probability; no cut-off. (The hard version, class above 0.5, is saved too.) Power is a share of the raw
windows' total power over all components.
Every window is scaled to unit spread before the ICA and the methods (equal weight: a few blow-up windows would otherwise dominate the pooled power, and a fresh ICA on a rank-deficient output is numerically unstable when its windows are rescaled afterwards). The definition tests used one scale per recording; this panel does not. Scores per method (main = the hard classes, class above --nr-thr, so that ICLabel reads exactly 0; the soft version is saved as a sensitivity read; the soft score ranks the windows for targeting): noise left = soft artifact power / that of raw; brain kept likewise; noise removed (share of ICLabel's) = (1 - noise left) / (1 - noise left of ICLabel) per recording; targeting = the share of the artifact
power removed in each fifth of the windows ranked by raw soft artifact share (low to high). Double ICLabel ('after'): the method's output gets a fresh ICA with the same number of components (channels - 1, the same rule for every
method) and ICLabel; read the soft artifact power left, the soft brain power, the artifact share of the output, and the hard counts of brain and artifact components (class above 0.5). raw's after row is the fit A itself.
Grounding: raw must read noise left 1 and brain kept 1; ICLabel's hard artifact power is 0 by construction (printed GROUNDING ok / FAIL). ICLabel is the reference, so it cannot be beaten; the question is how near each other
method gets without ICA."""
import os

import numpy as np

from panels.core.numbers import load_npz, save_npz
from panels.shared import ica_def as D
from panels.shared.denoise_methods import COMBOS, build
from panels.shared.noise import ATOM_GROUPS
from panels.shared.task_filter.context import filter_context

PRESETS = set()
AFTER = ('ICLabel', 'backbone64', 'multi-task 0.5', 'atoms -artifacts', 'atoms -artifacts keep eye', 'atoms -artifacts (per recording)', 'atoms -artifacts keep eye (per recording)', 'ASR', 'ASR 5', 'ASR atoms 1.5 + atoms -line') + COMBOS      # methods that get the double-ICLabel row (a fresh ICA each)
AFTER_FIELDS = ('art_soft', 'brain_soft', 'art_share', 'brain_share', 'art_n', 'brain_n', 'art_hard', 'brain_hard', *(f'bin{b}' for b in range(5)), 'art_abs', 'brain_abs', 'total_abs')      # bin<b>: the hard artifact power a fresh ICA finds in the b-th fifth of the windows (ranked by raw's soft artifact share), as a share of raw's in that fifth
NB = 5


def add_args(flags):
    flags.add('--filter-source', default='multi', help="'multi' or a dataset name")
    flags.add('--filter-sources', nargs='+', help='the datasets whose heads build the multi filter (default: task_filter/fit.py SOURCES)')
    flags.add('--nr-datasets', nargs='+', default=['TUAR', 'TUEV', 'CHB_MIT', 'PhysionetMI'], help='denoiser_ica: the datasets (real artifacts, clinical, a mostly clean dense-montage one)')
    flags.add('--nr-patients', type=int, default=8, help='denoiser_ica: recordings per dataset (spread out)')
    flags.add('--nr-windows', type=int, default=120, help='denoiser_ica: windows per recording (120 shares the ICA cache of the ica_def panels)')
    flags.add('--nr-thr', type=float, default=0.5, help='denoiser_ica: ICLabel probability for the hard counts and for the ICLabel method')
    flags.add('--nr-after-recs', type=int, default=8, help='denoiser_ica: recordings (of --nr-patients) that also get the double-ICLabel rows (a fresh ICA per method)')


def _rel_power(y, x):                                                                      # mean power of y over that of x, both average-referenced
    y = y - y.mean(1, keepdims=True); x = x - x.mean(1, keepdims=True)
    return float((y ** 2).mean() / (x ** 2).mean())


def _after(y, x, chans, ds, thr, total, scale, bin_of, ha0, keep=None, proba=None):
    """double ICLabel on windows y (a fresh ICA fitted on y, channels - 1 components, or the given fit) -> AFTER_FIELDS; the power is read on y itself."""
    if keep is None:
        keep = D.fit(y, chans, thr, ds); proba = D.soft_proba(y, chans, keep, ds)
    p = D.win_power(y / scale, chans, keep); art, brain, share = D.soft_scores(p, proba); cl = np.array(keep['classes']); a = D.artifact_mask(keep)
    f = 1.0 if y is x else _rel_power(y, x)                                               # the fit's component power is in its own whitened units (a share): scale it to the output's real power, as a share of raw's
    pr = p * (f / p.sum()); pa = pr[a].sum(0)                                             # absolute power (share of raw's total power), hard artifact power per window
    return ([art.sum() / total, brain.sum() / total, art.sum() / p.sum(), brain.sum() / p.sum(), a.sum(), (cl == 'brain').sum(), p[a].sum() / total, p[cl == 'brain'].sum() / total]
            + [pa[bin_of == b].sum() / (ha0[bin_of == b].sum() / total) for b in range(NB)] + [pr[a].sum(), pr[cl == 'brain'].sum(), f])


def compute(ctx):
    from panels.shared.task_filter.cells import FS  # noqa: F401  (kept for the filter context import side effects)
    _, tf = filter_context(ctx, ctx.args.filter_source); thr = ctx.args.nr_thr
    atom_keep = {}
    if os.path.exists(ctx.numbers('slot_labels.npz')):
        import torch
        zl = load_npz(ctx.numbers('slot_labels.npz')); top = [str(zl['classes'][i]) for i in zl['probs'].argmax(1)]
        atom_keep = {n: torch.tensor([t not in g for t in top], dtype=torch.float32) for n, g in ATOM_GROUPS.items()}
    else:
        print('  atom removal skipped: run the slot_labels panel first')
    shares = [q for q in tf.filt['filters'] if any(abs(q - a) < 1e-9 for a in (0.5, 0.1))]
    arrays, methods, after_methods = {}, None, None
    for ds in ctx.args.nr_datasets:
        chans, apply = build(tf, ds, atom_keep, shares, thr, per_rec=True); _, idx = D.channels(ds); assert chans == D.channels(ds)[0]
        res = {k: [] for k in ('sart', 'sbrain', 'hart', 'hbrain', 'bins', 'after', 'ok')}
        for f in D.recordings(ds):
            if len(res['ok']) >= ctx.args.nr_patients:
                break
            s = D.sample(ds, f, idx, ctx.args.nr_windows)
            if s is None:
                continue
            x, _ = s; x = x / x.std((1, 2), keepdims=True); name = os.path.basename(f).split('_')[0]      # each window to unit spread before anything (equal weight; the backbone sees it z-scored anyway)
            try:
                keep = {}; sig = apply(x, keep); proba = D.soft_proba(x, chans, keep, ds); sc = 1.0
                pA = D.win_power(x / sc, chans, keep); total = pA.sum()
                ma, mb = D.artifact_mask(keep), np.array([c == 'brain' for c in keep['classes']]); ha0 = pA[ma].sum(0)
                rank = np.argsort(np.argsort(D.soft_scores(pA, proba)[2])); bin_of = np.minimum(rank * NB // len(rank), NB - 1)      # windows ranked by the soft artifact share (no cut-off)
                methods = [m for m in sig] if methods is None else methods
                if set(methods) - set(sig):
                    print(f'  {ds} {name}: methods differ from the first recording, skipped'); continue
                row = {k: [] for k in ('sart', 'sbrain', 'hart', 'hbrain', 'bins')}
                for m in methods:
                    p = D.win_power(sig[m] / sc, chans, keep); art, brain, _ = D.soft_scores(p, proba)
                    row['sart'].append(art.sum() / total); row['sbrain'].append(brain.sum() / total); row['hart'].append(p[ma].sum() / total); row['hbrain'].append(p[mb].sum() / total)
                    row['bins'].append([1 - p[ma].sum(0)[bin_of == b].sum() / ha0[bin_of == b].sum() for b in range(NB)])      # removal measured on the hard artifact components (ICLabel = 1 by definition)
                after = []
                do_after = len(res['ok']) < ctx.args.nr_after_recs
                if do_after:
                    after_methods = ['raw', *AFTER] if after_methods is None else after_methods
                    for m in after_methods:
                        after.append(_after(x, x, chans, ds, thr, total, sc, bin_of, ha0, keep, proba) if m == 'raw' else _after(sig[m], x, chans, ds, thr, total, sc, bin_of, ha0))
            except Exception as e:                                                             # ICA / ASR on a short, degenerate or rank-deficient recording
                print(f'  {ds} {name}: skipped ({type(e).__name__}: {e})'); continue
            i_raw, i_icl = methods.index('raw'), methods.index('ICLabel')
            ok = abs(row['hart'][i_icl]) < 1e-3 and abs(row['hbrain'][i_icl] / row['hbrain'][i_raw] - 1) < 0.05 if row['hbrain'][i_raw] > 0 else False
            for k in row:
                res[k].append(row[k])
            res['after'].append(after if do_after else np.full((len(after_methods or []), len(AFTER_FIELDS)), np.nan)); res['ok'].append(ok)
            print(f'  {ds} {name}: {int(ma.sum())} artifact / {int(mb.sum())} brain of {len(ma)} components, soft artifact share of raw {row["sart"][i_raw]:.2f}, GROUNDING {"ok" if ok else "FAIL"}', flush=True)
        for k, v in res.items():
            arrays[f'{ds}__{k}'] = np.array(v, float)
    save_npz(ctx.numbers('denoiser_ica.npz'), methods=np.array(methods), after_methods=np.array(after_methods or []), after_fields=np.array(AFTER_FIELDS), datasets=np.array(ctx.args.nr_datasets), thr=np.array(thr), **arrays)
    for ds in ctx.args.nr_datasets:
        a = arrays[f'{ds}__sart']
        if len(a):
            print(f'\n  {ds}: {len(a)} recordings; soft noise left | brain kept (mean over recordings)')
            for j, m in enumerate(methods):
                print(f'    {m:28s} {np.nanmean(a[:, j] / a[:, 0]):5.2f} | {np.nanmean(arrays[f"{ds}__sbrain"][:, j] / arrays[f"{ds}__sbrain"][:, 0]):5.2f}')
