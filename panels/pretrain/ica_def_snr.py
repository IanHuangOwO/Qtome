"""ica_def_snr: a label-free per-window noise score from the ICA + ICLabel components, and how it lines up with expert annotation. A test of the definition (not of a denoiser) -> output/ica_def/snr_<dataset>.npz,
snr.md, docs/figures/analysis/ica_def/snr.png.
Per recording (panels/shared/ica_def.py windows; one scale per recording, so power is comparable across its windows), one ICA (cached fit A) read per window: artifact power = what the components ICLabel calls eye, muscle,
heart, line noise or channel noise put into the channels, brain power = what the brain components do; artifact share = artifact / all components' power, SNR = 10 log10(brain / artifact) in dB.
Per dataset: median share and SNR, the fraction of windows with share > 0.5 (SNR under 0 dB is the same statement against brain only); on TUAR and TUEV (annotated artifact windows against background, up to half of the
windows from each group) also the AUC per recording, mean over recordings, of share and of absolute artifact power against the annotation, a shuffled-label control, and precision / recall of the rule 'share > 0.5'.
The labelled windows are an enriched sample (half artifact), so the flagged fractions of a labelled dataset are per group, not a population rate. The ICA is fitted on the windows it scores (in sample)."""
import numpy as np

from panels.shared import ica_def as D

PRESETS = set()
NEEDS_CHECKPOINT = False
add_args = D.add_args


def auc(score, pos):                                                    # Mann-Whitney AUC of score for the positive windows
    from scipy.stats import rankdata
    r = rankdata(score); n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def compute(ctx):
    thr = ctx.args.def_thr
    for ds in ctx.args.def_datasets:
        chans, idx = D.channels(ds); res = {k: [] for k in ('share', 'snr', 'abs', 'group', 'rec')}; n = 0
        for f in D.recordings(ds):
            if n >= ctx.args.def_recs:
                break
            s = D.sample(ds, f, idx, ctx.args.def_windows)
            if s is None:
                continue
            x, group = s
            try:
                keep = D.fit(x, chans, thr, ds); p = D.win_power(x, chans, keep)
            except Exception as e:
                print(f'  {ds} {f}: skipped ({type(e).__name__}: {e})'); continue
            art = D.artifact_mask(keep); brain = np.array([c == 'brain' for c in keep['classes']]); a, b = p[art].sum(0), p[brain].sum(0)
            res['share'].append(a / p.sum(0)); res['snr'].append(10 * np.log10((b + 1e-12) / (a + 1e-12))); res['abs'].append(a / np.median(p.sum(0))); res['group'].append(group); res['rec'].append(np.full(len(a), n)); n += 1
            print(f'  {ds} {n}/{ctx.args.def_recs}: median share {np.median(res["share"][-1]):.2f}, flagged {np.mean(res["share"][-1] > 0.5):.2f}', flush=True)
        np.savez(D.out('snr', ds, 'npz'), thr=np.array(thr), **{k: np.concatenate(v) if v else np.array([]) for k, v in res.items()})


def draw(ctx):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = {}
    for ds in ctx.args.def_datasets:
        z = np.load(D.out('snr', ds, 'npz'))
        if len(z['share']):
            data[ds] = {k: z[k] for k in ('share', 'snr', 'abs', 'group', 'rec')}
    L = [f'Per-window noise score from ICA + ICLabel components, threshold {ctx.args.def_thr:g}. share = artifact power / all components; SNR = 10 log10(brain / artifact) dB; flagged = share > 0.5. '
         'AUC = per recording, mean over recordings, annotated artifact against background windows (shuffle = labels shuffled inside each recording).', '',
         '| dataset | group | recs | windows | median share | median SNR dB | flagged (share > 0.5) |', '|---|---|---|---|---|---|---|']
    aucs = {}
    for ds, d in data.items():
        for g, name in ((-1, 'all'), (0, 'background'), (1, 'artifact')):
            m = d['group'] == g
            if m.any():
                L.append(f'| {ds} | {name} | {len(np.unique(d["rec"][m]))} | {m.sum()} | {np.median(d["share"][m]):.2f} | {np.median(d["snr"][m]):.1f} | {np.mean(d["share"][m] > 0.5):.2f} |')
        if (d['group'] >= 0).any():
            rng = np.random.default_rng(0); v = {'share': [], 'abs': [], 'shuffle': [], 'prec': [], 'rec': []}
            for r in np.unique(d['rec']):
                m = d['rec'] == r; pos = d['group'][m] == 1; sh = d['share'][m]
                v['share'].append(auc(sh, pos)); v['abs'].append(auc(d['abs'][m], pos)); v['shuffle'].append(auc(sh, rng.permutation(pos)))
                fl = sh > 0.5; v['prec'].append(pos[fl].mean() if fl.any() else np.nan); v['rec'].append(fl[pos].mean())
            aucs[ds] = {k: np.nanmean(x) for k, x in v.items()}
    L += ['', '| dataset | AUC share | AUC absolute artifact power | AUC shuffled | precision (share > 0.5) | recall (share > 0.5) |', '|---|---|---|---|---|---|']
    L += [f'| {ds} | ' + ' | '.join(f'{a[k]:.2f}' for k in ('share', 'abs', 'shuffle', 'prec', 'rec')) + ' |' for ds, a in aucs.items()]
    L += ['', 'artifact share = the window\'s artifact power / the window\'s power over all components (how much of the window is artifact, whatever its loudness; 0 to 1; a quiet window with one eye component scores high). absolute artifact power = the window\'s artifact power / the recording\'s median window total power (how loud the artifact is, in units of a typical window of that recording; 1 = as loud as a typical whole window; a loud brain-only window scores 0). The AUC is the chance that a random annotated artifact window scores higher than a random background window of the same recording (0.5 = no better than chance).']
    open(D.out('snr', 'all', 'md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5)); pos, lab, col = [], [], []
    for i, (ds, d) in enumerate(data.items()):
        for g, c in ((-1, '#888888'), (0, '#2d8a4e'), (1, '#d62728')):
            m = d['group'] == g
            if m.any():
                bp = ax[0].boxplot(d['snr'][m], positions=[len(pos)], widths=0.7, showfliers=False, patch_artist=True); bp['boxes'][0].set_facecolor(c); pos.append(len(pos)); lab.append(f'{ds}\n{"all" if g < 0 else ("bg" if g == 0 else "artifact")}')
    ax[0].axhline(0, color='k', lw=.8, ls='--'); ax[0].set_xticks(pos); ax[0].set_xticklabels(lab, fontsize=6, rotation=60, ha='right'); ax[0].set_ylabel('SNR dB (brain / artifact components)'); ax[0].set_title('per-window SNR')
    if aucs:
        x = np.arange(len(aucs))
        for i, k in enumerate(('share', 'abs', 'shuffle')):
            ax[1].bar(x + (i - 1) * 0.27, [a[k] for a in aucs.values()], 0.25, label={'share': 'artifact share', 'abs': 'absolute artifact power', 'shuffle': 'shuffled labels'}[k])
        ax[1].axhline(0.5, color='k', lw=.8, ls='--'); ax[1].set_xticks(x); ax[1].set_xticklabels(list(aucs)); ax[1].set_ylim(0.3, 1); ax[1].set_title('AUC of the window score against the annotation'); ax[1].legend(fontsize=8)
    fig.text(0.5, 0.005, 'artifact share = artifact power / all components\' power in the window (how much of it is artifact).  absolute artifact power = artifact power / the median window\'s total power of the recording (how loud the artifact is).', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(D.out('snr', '', 'png'), dpi=110); plt.close(fig); print('  -> ' + D.out('snr', '', 'png'))
