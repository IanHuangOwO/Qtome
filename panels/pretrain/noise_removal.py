"""noise_removal: how much of the noise do the removal methods take out, with the noise defined by ICA and ICLabel -> pretrain/analysis/noise_removal.npz (numbers only; the group panel
noise_removal draws the figure). Needs the atom_labels panel (atom removal) and the multi-task filter (built first if it is not saved).

Definition. Per recording (--nr-patients of each dataset, --nr-windows random windows each, nothing added), extended infomax ICA on the windows and ICLabel on its components: a component
is eye, muscle, heart, line noise or channel noise when ICLabel's top class says so with probability > --nr-thr (0.5: at 0.8 a third to a half of the power sits in 'uncertain' components), brain / other likewise, 'uncertain' under it. The noise is what the
artifact components carry. This is a convention (ICLabel is itself uncertain, and the ICA is fitted on the very windows it labels), chosen over band definitions such as 'muscle = 30-90 Hz'.
Scores. Every method's output is projected on that one fitted unmixing and read per class:
  share      power the class's components put into the channels, as a share of the raw windows' total over all components (raw: the shares add to 1)
  noise left Sum of the artifact classes' shares / the same of raw (1 = untouched, 0 = all gone); brain kept: the brain class likewise
  RRMSE, CC  temporal and spectral RRMSE and correlation of the output with the brain-only signal, i.e. the raw windows minus their artifact components (what ICLabel returns), per window then mean
ICA cache: every fitted ICA and ICLabel output is kept in datas/finetune/<dataset>/ica_cache/ (named by a hash of the windows, channels, n_components and the mne / mne-icalabel versions; any threshold reuses it; delete the folder to refit).
Control (keys ctl_*): the same methods run again on the windows after the ICLabel cleaning (clean by the ICA's own definition, fewer dimensions: the ICA is refitted on the rank left), scored through the same unmixing against those windows; anything a method removes there is damage, so brain kept should stay near 1.
Grounding rows, which check the pipeline: raw must read noise left 1, brain kept 1; ICLabel must read noise left 0, brain kept 1 and RRMSE 0, CC 1 (printed as GROUNDING ok / FAIL per recording).
ICLabel is the reference by construction, so it cannot be beaten; the question is how near each other method gets without ICA. Methods: raw, ICLabel, backbone64 (the reconstruction, nothing removed),
the multi-task filter, atom removal by each qlet's ICLabel class, ASR (cutoff 20 and 5) and ASR in the qlet space (cutoff 1.5), both calibrated on the recording's own windows (no clean copy exists).
Datasets: TUAR / TUEV (real artifacts), PhysionetMI (a mostly clean, dense-montage contrast) and CHB_MIT (clinical, more real noise)."""
import os

import numpy as np
import torch
from scipy.signal import welch

from panels.core.numbers import load_npz, save_npz
from panels.shared.noise import ARTIFACT, ATOM_GROUPS, CLASSES
from panels.shared.task_filter.atom_asr import atom_asr
from panels.shared.task_filter.cells import FS
from panels.shared.task_filter.context import filter_context
from panels.shared.task_filter.tests import _setup, asr_clean, ic_power, iclabel_clean, subjects

PRESETS = set()


def add_args(flags):
    flags.add('--filter-source', default='multi', help="'multi' or a dataset name")
    flags.add('--filter-sources', nargs='+', help='the datasets whose heads build the multi filter (default: task_filter/fit.py SOURCES)')
    flags.add('--nr-datasets', nargs='+', default=['TUAR', 'TUEV', 'PhysionetMI', 'CHB_MIT'], help='noise_removal: the datasets (recordings with real artifacts, a mostly clean one, a clinical one)')
    flags.add('--nr-patients', type=int, default=8, help='noise_removal: recordings per dataset (spread out)')
    flags.add('--nr-windows', type=int, default=80, help='noise_removal: windows per recording the ICA is fitted on and every method is scored on')
    flags.add('--nr-thr', type=float, default=0.5, help='noise_removal: ICLabel probability a component needs to count as its class')


def fidelity(w, x):
    """Temporal RRMSE rms(w - x) / rms(x), spectral RRMSE of the Welch spectra and correlation of w [N, C, T] with x, each per window then averaged."""
    rms = lambda a, ax: np.sqrt((a ** 2).mean(ax))
    pw, px = welch(w, fs=FS, nperseg=200, axis=-1)[1], welch(x, fs=FS, nperseg=200, axis=-1)[1]
    cc = [np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(w, x)]
    return float((rms(w - x, (1, 2)) / rms(x, (1, 2))).mean()), float((rms(pw - px, (1, 2)) / rms(px, (1, 2))).mean()), float(np.mean(cc))


def class_power(w, chans, keep):                                           # [n components] -> [len(CLASSES)] power per ICLabel class
    p = ic_power(w.astype(np.float32) * 1e-5, chans, keep)
    return np.array([p[[c == k for c in keep['classes']]].sum() for k in CLASSES])


def compute(ctx):
    _, tf = filter_context(ctx, ctx.args.filter_source)
    atom_keep = {}
    if os.path.exists(ctx.numbers('atom_labels.npz')):
        zl = load_npz(ctx.numbers('atom_labels.npz')); top = [str(zl['classes'][i]) for i in zl['probs'].argmax(1)]
        atom_keep = {n: torch.tensor([t not in g for t in top], dtype=torch.float32) for n, g in ATOM_GROUPS.items()}
    else:
        print('  atom removal skipped: run the atom_labels panel first')
    shares = [q for q in tf.filt['filters'] if any(abs(q - a) < 1e-9 for a in (0.5, 0.1))]
    arrays, methods = {}, None
    for ds in ctx.args.nr_datasets:
        dst_r, dst_c, sel, encode, ops = _setup(tf, ds); dec = tf.backbone.decode
        files = subjects(ds); order = np.argsort((np.arange(len(files)) * 0.6180339887) % 1)    # spread-out order; recordings that fail or are too short are skipped
        res = {'share': [], 'nics': [], 'rrmse_t': [], 'rrmse_f': [], 'cc': [], 'patient': [], 'ctl_share': [], 'ctl_rrmse_t': [], 'ctl_rrmse_f': [], 'ctl_cc': []}
        for f in (files[i] for i in order):
            if len(res['patient']) >= ctx.args.nr_patients:
                break
            z = np.load(f); T = int(z['valid_end'][0]); name = os.path.basename(f).split('_')[0]
            data = z['data'].astype(np.float64)[:, [dst_r.index(n) for n in dst_c], :T]
            if len(data) < ctx.args.nr_windows:
                continue
            x = data[np.random.default_rng(int(name) if name.isdigit() else 0).permutation(len(data))[:ctx.args.nr_windows]]; x = x / x.std((1, 2), keepdims=True)
            def run_methods(xin, keep=None, lost=0):                                           # lost: dimensions an earlier ICA cleaning removed from xin
                x32 = xin.astype(np.float32) * 1e-5                                           # volts the mne tools expect
                clean, nrem = iclabel_clean(x32, dst_c, ctx.args.nr_thr, keep, len(dst_c) - 1 - lost, f'datas/finetune/{ds}/ica_cache'); sig = {'raw': xin, 'ICLabel': clean.astype(np.float64) * 1e5}
                g = encode(xin, True); sig['backbone64'] = dec(g[:, :, sel])[..., :T]
                for q in shares:
                    sig[f'multi-task {q:g}'] = dec(torch.einsum('scd,bndsx->bncsx', tf.filt['filters'][q][:, sel], g))[..., :T]
                for n, m in atom_keep.items():
                    sig[n] = dec(g[:, :, sel] * m.view(1, 1, 1, -1, 1))[..., :T]
                for c in (20, 5):
                    sig['ASR' if c == 20 else f'ASR {c}'] = asr_clean(x32, x32, dst_c, c).astype(np.float64) * 1e5
                if 'atoms -line' in atom_keep:
                    ga, _ = atom_asr(g[:, :, sel], torch.arange(len(xin)), 1.5)
                    sig['ASR atoms 1.5'] = dec(ga)[..., :T]; sig['ASR atoms 1.5 + atoms -line'] = dec(ga * atom_keep['atoms -line'].view(1, 1, 1, -1, 1))[..., :T]
                return sig, nrem
            try:
                keep = {}; sig, nrem = run_methods(x, keep)
                sigc, _ = run_methods(sig['ICLabel'], None, nrem)                              # control: the windows after ICA cleaning, every method run again
            except Exception as e:                                                             # ICA / ASR on a short or degenerate recording
                print(f'  {ds} {name}: skipped ({type(e).__name__}: {e})'); continue
            methods = [m for m in sig if m != 'raw'] if methods is None else methods; methods = ['raw', *[m for m in methods if m != 'raw']]
            if set(methods) - set(sig):
                print(f'  {ds} {name}: methods differ from the first recording, skipped'); continue
            pw = {m: class_power(sig[m], dst_c, keep) for m in methods}; tot = pw['raw'].sum()
            fid = {m: fidelity(sig[m], sig['ICLabel']) for m in methods}
            art = lambda m: sum(pw[m][CLASSES.index(k)] for k in ARTIFACT)
            ok = abs(art('ICLabel')) < 1e-3 * tot and abs(pw['ICLabel'][0] / pw['raw'][0] - 1) < 0.05 if pw['raw'][0] > 0 else False
            print(f'  {ds} {name}: {sum(c in ARTIFACT for c in keep["classes"])} artifact / {sum(c == "brain" for c in keep["classes"])} brain of {len(keep["classes"])} components, '
                  f'raw noise share {art("raw") / tot:.2f}, GROUNDING {"ok" if ok else "FAIL"}', flush=True)
            res['share'].append(np.stack([pw[m] / tot for m in methods])); res['nics'].append([sum(c == k for c in keep['classes']) for k in CLASSES]); res['patient'].append(int(name) if name.isdigit() else -1)
            for i, k in enumerate(('rrmse_t', 'rrmse_f', 'cc')):
                res[k].append([fid[m][i] for m in methods])
            pwc = {m: class_power(sigc[m], dst_c, keep) for m in methods}; fidc = {m: fidelity(sigc[m], sigc['raw']) for m in methods}      # control, read through the same unmixing
            res['ctl_share'].append(np.stack([pwc[m] / pwc['raw'].sum() for m in methods]))
            for i, k in enumerate(('ctl_rrmse_t', 'ctl_rrmse_f', 'ctl_cc')):
                res[k].append([fidc[m][i] for m in methods])
        for k, v in res.items():
            arrays[f'{ds}__{k}'] = np.array(v)
    save_npz(ctx.numbers('noise_removal.npz'), methods=np.array(methods), classes=np.array(CLASSES), datasets=np.array(ctx.args.nr_datasets), thr=np.array(ctx.args.nr_thr), **arrays)
    for ds in ctx.args.nr_datasets:
        sh = arrays[f'{ds}__share']
        if not len(sh):
            continue
        a = [CLASSES.index(k) for k in ARTIFACT]; left = sh[:, :, a].sum(-1) / sh[:, :1, a].sum(-1); kept = sh[:, :, 0] / sh[:, :1, 0]
        print(f'\n  {ds}: {len(sh)} recordings; noise left | brain kept | RRMSE_t | RRMSE_f | CC (mean over recordings)')
        for j, m in enumerate(methods):
            print(f'    {m:28s} {np.nanmean(left[:, j]):5.2f} | {np.nanmean(kept[:, j]):5.2f} | {arrays[f"{ds}__rrmse_t"][:, j].mean():5.2f} | {arrays[f"{ds}__rrmse_f"][:, j].mean():5.2f} | {arrays[f"{ds}__cc"][:, j].mean():5.2f}')
