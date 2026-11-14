"""slot_labels (group): do the ICLabel classes of the slots agree, at four scales? -> denoise/slot_label_agreement.png and slot_labels.md (numbers of the pretrain panel slot_labels run with --label-dataset <datasets>
--label-agreement on each backbone). Per slot the top ICLabel class is read on parts of the data with the slot's topography fixed (the dataset-level one; only the slot's source changes). Agreement = the share of
pairs of parts that give the slot the same top class, mean over the slots, against chance = the probability two random labels of the same level are equal (sum of squared class frequencies):
  within a window: the two halves (2.5 s) of one 5 s window;
  within a recording: two different windows of one recording;
  within a dataset: two different recordings (each one's windows pooled);
  across datasets: the same slot read on two datasets (each with its own channels and topography);
  across seeds: the slots of two backbones matched one-to-one on the spectral similarity of their real waves per recording (slot_waves numbers), the matched slots' dataset-level labels compared.
Two measures: class = the top class of the two parts is the same (chance = sum of squared class frequencies); probability = overlap of the two 7-class ICLabel probability vectors, sum of min(p_a, p_b) (1 = identical, chance = the same overlap between different slots).
Left: bars (blue class, orange probability; mean over slots; dots = datasets; error bars = SE over seeds); then per-slot agreement by class and by probability (mean over the datasets; the per-dataset agreement is in slot_label_<dataset>.png) and the average spectrum of each slot, slots in the order of their number (first seed); the spectrum sits in front of the heatmaps."""
import itertools
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panels.core.numbers import load_npz
from panels.shared.slot_match import load_waves, match, per_recording
from panels.shared.groups import mean_se, numbers_path, recipes
from panels.shared.noise import CLASS_COLORS

PRESETS = {'standard'}
LEVELS = ('within window', 'within recording', 'within dataset', 'across datasets', 'across seeds')
CLS = ('brain', 'muscle', 'eye', 'heart', 'line noise', 'channel noise', 'other')                  # panels.pretrain.slot_labels.CLASSES


def add_args(flags):
    flags.add('--label-dataset', nargs='+', default=['TUAR', 'TUEV', 'CHB_MIT', 'PhysionetMI'], help='slot_labels/slot_gallery: the finetune datasets the slots were read on')


def compute(ctx):
    pass


def _pair_agree(lab):
    """lab [U, S] labels of U parts -> ([S] share of pairs of parts with the same label, chance), nan if fewer than 2 parts."""
    U = len(lab)
    if U < 2:
        return np.full(lab.shape[1], np.nan), np.nan
    eq = np.mean([lab[i] == lab[j] for i, j in itertools.combinations(range(U), 2)], 0)
    p = np.bincount(lab.ravel(), minlength=len(CLS)) / lab.size
    return eq, float((p ** 2).sum())


def seed_levels(zs):
    """{dataset: npz dict with the agreement labels} of one backbone -> ({level: {dataset or 'all': [S]}}, chance per level)."""
    out = {l: {} for l in LEVELS}; chance = {l: [] for l in LEVELS}
    for d, z in zs.items():
        h = z['lab_half']; eq = (h[:, 0] == h[:, 1]).mean(0); p = np.bincount(h.ravel(), minlength=len(CLS)) / h.size; out[LEVELS[0]][d] = eq; chance[LEVELS[0]].append(float((p ** 2).sum()))
        win, rec_of = z['lab_win'], z['win_rec']; pr, ws = [], []
        for r in np.unique(rec_of):
            m = rec_of == r; sub = win[m][np.linspace(0, m.sum() - 1, min(m.sum(), 12)).astype(int)]; e, c = _pair_agree(sub); pr.append(e); ws.append(len(sub) * (len(sub) - 1) / 2)
        out[LEVELS[1]][d] = np.average(pr, axis=0, weights=ws); p = np.bincount(win.ravel(), minlength=len(CLS)) / win.size; chance[LEVELS[1]].append(float((p ** 2).sum()))
        e, c = _pair_agree(z['lab_rec']); out[LEVELS[2]][d] = e; chance[LEVELS[2]].append(c)
    labs = np.stack([z['lab_ds'] for z in zs.values()])
    if len(labs) > 1:
        e, c = _pair_agree(labs); out[LEVELS[3]]['all'] = e; chance[LEVELS[3]].append(c)
    return out, {l: float(np.mean(v)) if v else np.nan for l, v in chance.items()}


def _sim(a, b):
    """overlap of ICLabel probability vectors [..., S, 7] -> [..., S] (1 = identical)"""
    return np.minimum(a, b).sum(-1)


def seed_levels_prob(zs):
    """like seed_levels, from the probabilities p_*: agreement = overlap of the two parts' probability vectors; chance = the overlap with another slot's vector (slots rolled by half)"""
    out = {l: {} for l in LEVELS}; chance = {l: [] for l in LEVELS}; rollc = lambda a, b: float(_sim(a, np.roll(b, a.shape[-2] // 2, axis=-2)).mean())
    for d, z in zs.items():
        h = z['p_half']; out[LEVELS[0]][d] = _sim(h[:, 0], h[:, 1]).mean(0); chance[LEVELS[0]].append(rollc(h[:, 0], h[:, 1]))
        win, rec_of = z['p_win'], z['win_rec']; pr, ws, cs = [], [], []
        for r in np.unique(rec_of):
            m = rec_of == r; sub = win[m][np.linspace(0, m.sum() - 1, min(m.sum(), 12)).astype(int)]
            if len(sub) < 2:
                continue
            pairs = list(itertools.combinations(range(len(sub)), 2)); pr.append(np.mean([_sim(sub[i], sub[j]) for i, j in pairs], 0)); ws.append(len(pairs)); cs.append(np.mean([rollc(sub[i], sub[j]) for i, j in pairs]))
        out[LEVELS[1]][d] = np.average(pr, axis=0, weights=ws); chance[LEVELS[1]].append(float(np.average(cs, weights=ws)))
        rec = z['p_rec']; pairs = list(itertools.combinations(range(len(rec)), 2)); out[LEVELS[2]][d] = np.mean([_sim(rec[i], rec[j]) for i, j in pairs], 0); chance[LEVELS[2]].append(float(np.mean([rollc(rec[i], rec[j]) for i, j in pairs])))
    ps = np.stack([z['p_ds'] for z in zs.values()])
    if len(ps) > 1:
        pairs = list(itertools.combinations(range(len(ps)), 2)); out[LEVELS[3]]['all'] = np.mean([_sim(ps[i], ps[j]) for i, j in pairs], 0); chance[LEVELS[3]].append(float(np.mean([rollc(ps[i], ps[j]) for i, j in pairs])))
    return out, {l: float(np.mean(v)) if v else np.nan for l, v in chance.items()}


def add_across_seeds(ctx, seeds, res, resp):
    """fifth level: slots of two backbones (seeds) matched one-to-one on the spectral similarity of their real waves per recording (panels/shared/slot_match, the slot_waves numbers; the same match as atom_seed_match); the matched slots' dataset-level labels (class) / probability vectors are compared, per dataset.
    Filled into res / resp (per seed: the slots of that seed, mean over the other seeds); chance = the same comparison between unmatched slots (class: sum of squared class frequencies, probability: slots rolled by half)."""
    Wv = [load_waves(bb, seeds[0][2]) for _, bb, _ in seeds]; wd = [d for d in seeds[0][2] if all(d in w for w in Wv)]
    if not wd:
        print('  across seeds: no slot_waves numbers common to every seed (run --panel slot_waves on each); level left empty'); return
    dsets = [d for d in seeds[0][2] if all(d in z for _, _, z in seeds)]
    lab = {d: np.stack([z[d]['lab_ds'] for _, _, z in seeds]) for d in dsets}; pro = {d: np.stack([z[d]['p_ds'] for _, _, z in seeds]) for d in dsets}
    cls = np.concatenate([lab[d].ravel() for d in dsets]); chance_c = float(((np.bincount(cls, minlength=len(CLS)) / cls.size) ** 2).sum()); cp = []
    for a in range(len(seeds)):
        ec = {d: [] for d in dsets}; ep = {d: [] for d in dsets}
        for b in range(len(seeds)):
            if a == b:
                continue
            r, c, _ = match(per_recording(Wv[a], Wv[b], wd)[0].mean(0))
            for d in dsets:
                e = np.full(len(r), np.nan); e[r] = lab[d][a][r] == lab[d][b][c]; ec[d].append(e)
                q = np.full(len(r), np.nan); q[r] = _sim(pro[d][a][r], pro[d][b][c]); ep[d].append(q)
                cp.append(float(_sim(pro[d][a], np.roll(pro[d][b], len(r) // 2, axis=0)).mean()))
        for d in dsets:
            res[a][0][LEVELS[4]][d] = np.nanmean(ec[d], 0); resp[a][0][LEVELS[4]][d] = np.nanmean(ep[d], 0)
        res[a][1][LEVELS[4]] = chance_c; resp[a][1][LEVELS[4]] = float(np.mean(cp))


def load_agreement(ctx):
    """-> (seeds [(group, backbone, {dataset: numbers})], res, resp) = the agreement of every slot at the five levels per seed (class and probability), or None without numbers."""
    dsets = ctx.args.label_dataset; seeds = []
    for r, members in recipes(ctx.groups).items():
        for g, bb in members:
            zs = {}
            for d in dsets:
                p = numbers_path(bb, f'slot_labels_{d}.npz')
                if os.path.exists(p) and 'p_half' in np.load(p).files:
                    zs[d] = load_npz(p)
            if zs:
                seeds.append((g, bb, zs))
            else:
                print(f'  {g} ({bb}): no slot_labels numbers with --label-agreement; left out')
    if not seeds:
        print('  run the pretrain panel: slot_labels --label-dataset <datasets> --label-agreement'); return None
    res = [seed_levels(zs) for _, _, zs in seeds]; resp = [seed_levels_prob(zs) for _, _, zs in seeds]
    if len(seeds) > 1:
        add_across_seeds(ctx, seeds, res, resp)
    return seeds, res, resp


def draw(ctx):
    got = load_agreement(ctx)
    if got is None:
        return
    seeds, res, resp = got; dsets = ctx.args.label_dataset
    fig, ax = plt.subplots(1, 4, figsize=(26, 8.5), gridspec_kw={'width_ratios': [1.3, 1.1, 0.75, 0.75], 'wspace': 0.25}); a = ax[0]
    COL = ('#2a78d6', '#f28e2b'); NAME = ('class', 'probability'); allres = (res, resp); mean_slots = []
    for k, rs in enumerate(allres):
        ms = {l: [np.nanmean(np.mean(list(r[0][l].values()), 0)) for r in rs] for l in LEVELS}; mean_slots.append(ms)               # per seed: mean over datasets and slots
        mu = [np.nanmean(ms[l]) for l in LEVELS]; se = [mean_se(np.array(ms[l])[:, None])[1][0] if len(rs) > 1 else 0 for l in LEVELS]; off = (k - 0.5) * 0.36
        a.bar(np.arange(len(LEVELS)) + off, mu, 0.34, yerr=se, color=COL[k], capsize=3, label=NAME[k])
        for i, l in enumerate(LEVELS):
            for d in dsets:
                v = [np.nanmean(r[0][l][d]) for r in rs if d in r[0][l]]
                if v:
                    a.scatter([i + off + (dsets.index(d) - (len(dsets) - 1) / 2) * 0.05] * len(v), v, s=16, color='k', zorder=3)
            a.plot([i + off - 0.17, i + off + 0.17], [np.nanmean([r[1][l] for r in rs])] * 2, color='#d62728', lw=2)
    a.set_xticks(range(len(LEVELS))); a.set_xticklabels(LEVELS, fontsize=9); a.set_ylim(0, 1.02); a.set_ylabel('agreement (mean over slots)'); a.legend(fontsize=8, loc='upper right')
    a.set_title('Do the labels of a slot agree? (bars = mean, dots = datasets, red = chance)', fontsize=10)
    g0, bb0, zs0 = seeds[0]; freqs = np.arange(1, 101)
    psd = np.mean([zs0[d]['psd_feature'] for d in zs0], 0)                                           # [S, 100] ICLabel's spectrum feature of every slot's source, mean over the datasets
    order = np.arange(len(psd)); ylab = [f'#{s}  {freqs[psd[s].argmax()]:.0f} Hz' for s in order]            # rows = the slot number and the peak of its average spectrum
    a = ax[1]; sp = (psd - psd.min(1, keepdims=True)) / np.maximum(np.ptp(psd, 1, keepdims=True), 1e-9)
    im = a.imshow(sp, aspect='auto', cmap='magma', extent=(0.5, 100.5, len(order) - 0.5, -0.5), vmin=0, vmax=1)
    a.set_yticks(range(len(order))); a.set_yticklabels(ylab, fontsize=7); a.set_xlabel('Hz'); a.set_title('average spectrum of each slot\n(ICLabel feature of its source, mean over the datasets; rows scaled 0 to 1)', fontsize=8)
    fig.colorbar(im, ax=a, location='bottom', fraction=0.04, pad=0.14)
    for k, rs in enumerate(allres):
        a = ax[k + 2]; mat = np.array([[np.nanmean([rs[0][0][l][d][s] for d in rs[0][0][l]]) for l in LEVELS] for s in order]); im = a.imshow(mat, aspect='auto', cmap='viridis', vmin=0, vmax=1)
        for i in range(mat.shape[0]):
            for j in range(len(LEVELS)):
                a.text(j, i, f'{mat[i, j]:.2f}' if np.isfinite(mat[i, j]) else '', ha='center', va='center', fontsize=6, color='w' if mat[i, j] < 0.6 else 'k')
        a.set_xticks(range(len(LEVELS))); a.set_xticklabels(LEVELS, fontsize=8, rotation=25, ha='right'); a.set_yticks(range(len(order))); a.set_yticklabels([])
        a.set_title(f'per slot, {NAME[k]}\n(mean over the datasets, {g0})', fontsize=9); fig.colorbar(im, ax=a, location='bottom', fraction=0.04, pad=0.14)
    note = ('Per slot, ICLabel is read on parts of the data with the slot\'s topography fixed (the dataset-level one). Class agreement = share of pairs of parts giving the slot the same top class (chance = sum of squared class frequencies of that level). '
            'Probability agreement = overlap of the two 7-class probability vectors, sum of min (1 = identical; chance = the overlap between different slots).\nWithin window: the two 2.5 s halves of one 5 s window (60 windows per dataset). Within recording: two windows of one recording (up to 12 windows). '
            'Within dataset: two recordings (each one\'s windows pooled, 8 recordings).\nAcross datasets: the same slot read on two datasets, each with its own channels and topography. Across seeds: slots of two backbones matched one-to-one on waveform similarity, labels of the matched slots compared (dataset-level, per dataset). Datasets: ' + ', '.join(zs0) + f'. {len(seeds)} seed(s).')
    fig.text(0.01, 0.005, note, fontsize=7.5, va='bottom'); fig.suptitle('Slot label agreement: window, recording, dataset, across datasets, across seeds', fontsize=11); fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    out = ctx.figure('denoise', 'slot_label_agreement.png'); fig.savefig(out, dpi=120); plt.close(fig)
    L = ['| measure | level | ' + ' | '.join(dsets) + ' | mean | chance |', '|---|---|' + '---|' * (len(dsets) + 2)]
    for k, rs in enumerate(allres):
        for l in LEVELS:
            cells = [f'{np.nanmean([np.nanmean(r[0][l][d]) for r in rs if d in r[0][l]]):.2f}' if any(d in r[0][l] for r in rs) else '' for d in dsets]
            L.append(f'| {NAME[k]} | {l} | ' + ' | '.join(cells) + f' | {np.nanmean(mean_slots[k][l]):.2f} | {np.nanmean([r[1][l] for r in rs]):.2f} |')
    open(ctx.numbers('denoise', 'slot_labels.md'), 'w').write('\n'.join(L) + '\n\nclass = share of pairs of parts giving a slot the same top ICLabel class (chance = sum of squared class frequencies); probability = overlap sum(min(p_a, p_b)) of the two parts\' ICLabel probability vectors (chance = overlap between different slots). Mean over slots and seeds.\n'); print('\n'.join(L)); print(f'  -> {out}')
