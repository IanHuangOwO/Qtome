"""The denoising methods of the evaluation, in one place: names, order, colours, one-line descriptions, and the hook to add a new method. Every denoiser_ica panel reads its method list from here
(`names()`), the figures read colours (`COLORS`) and the legend text (`TEXT`), and panels/shared/denoise_methods.py runs the registered methods.

Built in (order = the order of the figures): raw (nothing), ICLabel (ICA artifact components removed), random-removed (as many random components: the control, not a method), ASR 5.
Registered (since 2026-11-20 the only model methods, user): refill surprise, blink removal +pole, blink map. backbone64 and the atom removals by ICLabel class were dropped then.

Add a method: write a function and decorate it, nothing else (colour and text show in every figure's legend, every panel's numbers get a column on the next run):

    @method('ASR 20', color='#6fbf9a', text='ASR at cutoff 20')
    def asr20(x, env):                      # x [N, C, T] float64, one recording on one scale -> windows in x's units
        return asr_clean(env.x32, env.x32, env.chans, 20).astype(np.float64) * 1e5

env (panels/shared/denoise_methods.py): chans (channel names), x32 (x in volts, float32), enc (the backbone's encoded windows: [(window chunk, its scale, gains)]), sel (channel slots), dec (the decoder),
keep (the ICLabel fit and slot classes of this recording), sig (the outputs of the methods before this one), encode (encode(w, impute, mask=None): the backbone on unit-scaled windows, mask [B, 64, N] = tokens fed
as the mask token; encode.inputs(w) = the model input it builds), top (each qlet's ICLabel class on this recording), model (the backbone), bb (its output folder), thr (the ICLabel threshold), cache (the dataset's ICA cache folder), tf (the filter context: backbone, coordinates; for building from other datasets). Methods run on a single recording's windows; one function = one new column everywhere. The methods you add
are always run by the panels (they raise the cost of each panel by about one method); `names(without=...)` drops the ones a panel does not need (random-removed in the injected-noise panels)."""
import numpy as np  # noqa: F401  (the example above)
import os

ORDER = ('raw', 'ICLabel', 'random-removed', 'ASR 5')        # backbone64 and the atom removals dropped 2026-11-20 (user): the evaluated denoisers are the three refill methods
EXTRA = {}                                                                                    # name -> function(x, env), the added methods in the order they were added
COLORS = {'raw': '#222222', 'ICLabel': '#eda100', 'ASR 5': '#0f7a52', 'random-removed': '#b08d57'}

TEXT = {
    'raw': 'the windows untouched (grounding: noise left 1, brain kept 1)',
    'ASR 5': 'artifact subspace reconstruction on the channels at cutoff 5 (standard deviations of the window rms), calibrated on the recording\'s own windows: the cutoff that removes a useful share of the noise',
    'ICLabel': 'ICA, then components labelled as artifact by ICLabel are removed (the reference: noise left 0, brain kept 1 by construction)',
    'random-removed': 'as many randomly chosen ICA components removed as ICLabel removed (mean of draws): the control for removing any components (dimension), not for chance',
    'shuffled labels': 'raw trials with the labels permuted (mean of draws): the chance level of the probe',
}


def method(name, color='#777777', text=''):
    """Decorator: register `fn(x, env)` as the denoising method `name` (see the module docstring)."""
    def add(fn):
        EXTRA[name] = fn; COLORS[name] = color; TEXT[name] = text or name
        return fn
    return add


def names(without=()):
    """The methods the panels run, in figure order: ORDER then the added ones, minus `without`."""
    return tuple(m for m in (*ORDER, *EXTRA) if m not in without)


_GPU = {}                                            # id(CPU backbone) -> its GPU copy for the surprise passes


def refill(x, env):
    """Token refill (card 2026-11-18-token-refill-denoiser): a token (channel, patch) is flagged when its model surprise (panels/shared/surprise.py:
    the error of the backbone's prediction of the masked token from its context) is over the backbone's global cutoff (99th percentile on held-out
    pretraining windows); the flagged tokens are fed to the backbone as the mask token and replaced by its refill: raw elsewhere, cross-faded by
    the overlap-added flag."""
    import json
    import torch
    from model.Qlet.patches import overlap_add_patches
    from panels.shared.surprise import cutoff, token_surprise
    model = env.model
    if torch.cuda.is_available():                    # the surprise passes on a GPU copy (the panels keep the backbone on the CPU; the cutoff was calibrated on the GPU)
        if id(model) not in _GPU:
            import copy
            _GPU[id(model)] = copy.deepcopy(model).cuda().eval()
        model = _GPU[id(model)]
    cut = cutoff(model, json.load(open(f'{env.bb}/pretrain/artifacts/config.json')), f'{env.bb}/pretrain/analysis')
    out, T = [], x.shape[-1]
    for xc, sd, g in env.enc:
        xp, coords, valid = env.encode.inputs(xc / sd)
        f = token_surprise(model, xp, coords, valid)[:, env.sel] > cut                                                       # [B, C, N], NaN -> False
        if not f.any():
            out.append(xc); continue
        B, N, C64, _ = g.shape
        m = torch.zeros(B, C64, N, dtype=torch.bool); m[:, env.sel] = f
        g2 = env.encode(xc / sd, True, mask=m.numpy()); L = g2.waves.shape[-1]
        rec = np.asarray(env.dec(g2[:, :, env.sel]), dtype=np.float64)[..., :T] * sd
        w = overlap_add_patches(f[..., None].float().expand(B, len(env.sel), N, L), L // 2).numpy()[..., :T]
        out.append((1 - w) * xc + w * rec)
    return np.concatenate(out)


method('refill surprise', color='#d6604d', text='tokens the backbone predicts badly from their context (masked-prediction error over its 99th percentile on held-out pretraining windows) masked and refilled by the backbone; raw elsewhere')(refill)


def _eye(env):
    from panels.shared.eye_template import load
    return load(env.tf, os.path.join(env.bb, 'pretrain', 'analysis', 'eye_template.npz'))


def frontal_mask(sel):
    """Real slots `sel` -> bool [C]: frontal channels (Fp*, AF*, F*, not FC* / FT*)."""
    from panels.shared.task_filter.cells import CHANNELS
    return np.array([CHANNELS[k].startswith(('Fp', 'AF', 'F')) and not CHANNELS[k].startswith(('FC', 'FT')) for k in sel])


def slow_patches(y, encode, sel, chosen, all64=False):
    """Card docs/notes/cards/2026-11-19-frontal-blink-removal.md: one recording's windows y [B, C, T] -> (G: the encoded chunks, A [B, N, C, Kq]
    the slow qlets' gains on the real slots in recording-relative units (z-unit gains x s_window / s_rec, s_rec = 25th percentile of the window
    stds), r [B], frontal share [B, N]: the slow-qlet energy on the frontal real slots over all real slots)."""
    import torch
    s = y.std((1, 2), keepdims=True); r = (s / np.percentile(s, 25)).ravel()
    G = [encode(y[i:i + 96] / s[i:i + 96], True) for i in range(0, len(y), 96)]
    slots = list(range(64)) if all64 else sel                                                    # all64: the imputed 64-slot map (card 2026-11-20-recording-blink-map)
    A = torch.cat([g.as_subclass(torch.Tensor) for g in G]).double().numpy()[:, :, slots][..., chosen] * r[:, None, None, None]
    e = A ** 2
    return G, A, r, e[:, :, frontal_mask(slots)].sum((2, 3)) / np.maximum(e.sum((2, 3)), 1e-12)


def pole_share(A, sel):
    """Card docs/notes/cards/2026-11-19-frontal-blink-fixes.md: slow-qlet energy on the real Fp* / AF* slots over that on all real frontal slots -> [B, N]."""
    from panels.shared.task_filter.cells import CHANNELS
    e = (A ** 2).sum(-1); fr = frontal_mask(sel); pole = np.array([CHANNELS[k].startswith(('Fp', 'AF')) for k in sel])
    return e[:, :, pole].sum(-1) / np.maximum(e[:, :, fr].sum(-1), 1e-12)


def blink_flags(A, r, fs, thr, K=5, ps=None, pthr=None):
    """Large AND frontal: slow-qlet energy over mu + K sd of the recording's quieter half of windows, and frontal share >= thr (and, when given,
    pole share ps >= pthr) -> [B, N] bool."""
    E = (A ** 2).sum((2, 3)); cal = E[r <= np.median(r)].ravel()
    hit = (E > cal.mean() + K * cal.std()) & (fs >= thr)
    return hit if ps is None else hit & (ps >= pthr)


def recording_blink_map(A, r, fs, ps, th, K=5, n_min=5):
    """Card docs/notes/cards/2026-11-20-recording-blink-map.md. A [B, N, 64, Kq] slow-qlet gains on the 64 slots (recording-relative), fs / ps
    their frontal / pole shares, th the template thresholds (`blink_map.json`). Pass 1: confident blinks (size K 5 AND frontal AND pole);
    the recording map u [64] = the top left singular vector of their gain matrices side by side; pass 2: size gate K AND map match
    ||u^T A||^2 / ||A||^2 >= th['match'] -> (flags [B, N] bool, u or None)."""
    E = (A ** 2).sum((2, 3)); cal = E[r <= np.median(r)].ravel(); big5 = E > cal.mean() + 5 * cal.std()
    conf = big5 & (fs >= th['frontal']) & (ps >= th['pole'])
    if conf.sum() < n_min:
        return np.zeros(E.shape, bool), None
    u = np.linalg.svd(np.concatenate(list(A[conf]), 1), full_matrices=False)[0][:, 0]           # [64]
    match = (np.einsum('c,bnck->bnk', u, A) ** 2).sum(-1) / np.maximum(E, 1e-12)
    return (E > cal.mean() + K * cal.std()) & (match >= th['match']), u


def blink_map_removal(x, env, K=5):
    """Card docs/notes/cards/2026-11-20-recording-blink-map.md: on the surprise refill's output, patches matching the recording's own blink
    map (`recording_blink_map`) lose their projection on it, u u^T A on the slow qlets; decoded on the real channels and subtracted."""
    import json
    import torch
    ch = _eye(env)['chosen'].tolist(); th = json.load(open(os.path.join(env.bb, 'pretrain', 'analysis', 'blink_map.json')))
    y = env.sig['refill surprise'] if 'refill surprise' in env.sig else refill(x, env)
    G, A, r, fs = slow_patches(y, env.encode, env.sel, ch, all64=True)
    hit, u = recording_blink_map(A, r, fs, pole_share(A, list(range(64))), th, K)
    if u is None or not hit.any():
        return y
    R = np.einsum('c,d,bndk->bnck', u, u, A) * hit[:, :, None, None] / r[:, None, None, None]   # z units, all 64 slots
    out, T, i, s = [], y.shape[-1], 0, y.std((1, 2), keepdims=True)
    for g in G:
        d = g[:, :, env.sel] * 0; dd = d.as_subclass(torch.Tensor)
        dd[..., ch] = torch.as_tensor(R[i:i + len(g)][:, :, env.sel], dtype=dd.dtype)
        out.append(np.asarray(env.dec(d), dtype=np.float64)[..., :T]); i += len(g)
    return y - np.concatenate(out) * s


def frontal_blink_removal(x, env, K=5, pole=False):
    """Card docs/notes/cards/2026-11-19-frontal-blink-removal.md: on the surprise refill's output, on patches that are large AND frontal
    (`blink_flags`, threshold from `blink_frontal.json`), the patch's own slow map (top left singular vector u of the slow qlets' gains on the
    real slots) is removed: u u^T A; only the removed part is decoded and subtracted."""
    import json
    import torch
    t = _eye(env); ch = t['chosen'].tolist()
    th = json.load(open(os.path.join(env.bb, 'pretrain', 'analysis', 'blink_frontal.json')))
    y = env.sig['refill surprise'] if 'refill surprise' in env.sig else refill(x, env)
    G, A, r, fs = slow_patches(y, env.encode, env.sel, ch)
    hit = blink_flags(A, r, fs, th['threshold'], K, *((pole_share(A, env.sel), th['pole_threshold']) if pole else ()))
    if not hit.any():
        return y
    R = np.zeros_like(A); b, n = np.nonzero(hit)
    U = np.linalg.svd(A[b, n], full_matrices=False)[0][..., :1]                                  # [m, C, 1] each patch's own slow map
    R[b, n] = U @ (U.transpose(0, 2, 1) @ A[b, n])
    R = R / r[:, None, None, None]                                                               # back to the z units the decoder reads
    out, T, i, s = [], y.shape[-1], 0, y.std((1, 2), keepdims=True)
    for g in G:
        d = g[:, :, env.sel] * 0; dd = d.as_subclass(torch.Tensor)
        dd[..., ch] = torch.as_tensor(R[i:i + len(g)], dtype=dd.dtype)
        out.append(np.asarray(env.dec(d), dtype=np.float64)[..., :T]); i += len(g)
    return y - np.concatenate(out) * s


method('blink removal +pole', color='#35978f', text='as refill + frontal blink removal, and the slow energy must peak at the frontal pole (Fp / AF over all frontal, card 2026-11-19-frontal-blink-fixes)')(lambda x, env: frontal_blink_removal(x, env, 5, pole=True))
method('blink map', color='#8c510a', text='the surprise refill, then patches matching the recording\'s own blink map (learned from its clear frontal blinks on the 64-slot slow qlets) lose that map')(blink_map_removal)




def _saccade_geometry():
    """(mirror slot index [64], lateral frontal-temporal slots, measured saccade map on the 64 slots, unit norm): card 2026-11-21-saccade-map."""
    import re
    from panels.shared.synth import POS, eog_map
    from panels.shared.task_filter.cells import CHANNELS

    def mirror(n):
        m = re.fullmatch(r'([A-Za-z]+?)(\d+)', n)
        return n if not m else f'{m.group(1)}{int(m.group(2)) + 1 if int(m.group(2)) % 2 else int(m.group(2)) - 1}'
    mir = np.array([CHANNELS.index(mirror(c)) if mirror(c) in CHANNELS else i for i, c in enumerate(CHANNELS)])
    lat = [CHANNELS.index(c) for c in ('AF7', 'AF8', 'F7', 'F8', 'F5', 'F6', 'FT7', 'FT8', 'FC5', 'FC6', 'T7', 'T8') if c in CHANNELS]
    v = eog_map('saccade', np.array([POS[c.upper()] for c in CHANNELS]))
    return mir, lat, v / np.linalg.norm(v)


def saccade_map_removal(x, env, K=5):
    """Card docs/notes/cards/2026-11-21-saccade-map.md: on the blink map's output, each recording's own saccade map in the 64-slot slow-qlet
    gains. Pass 1: confident saccades (size K AND left-right antisymmetric share on the lateral slots AND measured-saccade-map share, thresholds
    from the templates, `saccade_map[_K<k>].json`), at least 5 -> the map u (top left singular vector of their gains); pass 2: size K AND match
    share to u >= the template median; on those patches u u^T A is removed from the slow qlets, decoded on the real channels and subtracted."""
    import json
    import torch
    ch = _eye(env)['chosen'].tolist()
    th = json.load(open(os.path.join(env.bb, 'pretrain', 'analysis', 'saccade_map.json' if K == 5 else f'saccade_map_K{K}.json')))
    y = env.sig['blink map'] if 'blink map' in env.sig else blink_map_removal(x, env)
    G, A, r, _ = slow_patches(y, env.encode, env.sel, ch, all64=True)
    mir, lat, v = _saccade_geometry()
    E = (A ** 2).sum((2, 3)); Em = np.maximum(E, 1e-12)
    anti = ((((A - A[:, :, mir]) / 2)[:, :, lat]) ** 2).sum((2, 3)) / Em
    smap = (np.einsum('c,bnck->bnk', v, A) ** 2).sum(-1) / Em
    cal = E[r <= np.median(r)].ravel(); big = E > cal.mean() + K * cal.std()
    conf = big & (anti >= th['anti']) & (smap >= th['smap'])
    if conf.sum() < 5:
        return y
    u = np.linalg.svd(np.concatenate(list(A[conf]), 1), full_matrices=False)[0][:, 0]                               # [64]
    hit = big & ((np.einsum('c,bnck->bnk', u, A) ** 2).sum(-1) / Em >= th['match'])
    if not hit.any():
        return y
    R = np.einsum('c,d,bndk->bnck', u, u, A) * hit[:, :, None, None] / r[:, None, None, None]                       # z units, all 64 slots
    out, T, i, s = [], y.shape[-1], 0, y.std((1, 2), keepdims=True)
    for g in G:
        d = g[:, :, env.sel] * 0; dd = d.as_subclass(torch.Tensor)
        dd[..., ch] = torch.as_tensor(R[i:i + len(g)][:, :, env.sel], dtype=dd.dtype)
        out.append(np.asarray(env.dec(d), dtype=np.float64)[..., :T]); i += len(g)
    return y - np.concatenate(out) * s


# characterised on s1 (card 2026-11-21-saccade-map: safe, removes only large saccades), not registered: method('blink map + saccade', color='#01665e', text='blink map, then the recording\'s own saccade map (left-right antisymmetric slow pattern, learned from its clear saccades) removed from matching large patches (size gate mean + 5 SD)')(saccade_map_removal)
# safe but removes only large saccades (card 2026-11-21-saccade-map), not registered: method('blink map + saccade K3', color='#5ab4ac', text='as blink map + saccade, size gate mean + 3 SD')(lambda x, env: saccade_map_removal(x, env, 3))
# safe but removes only large saccades (card 2026-11-21-saccade-map), not registered: method('blink map + saccade K2', color='#003c30', text='as blink map + saccade, size gate mean + 2 SD')(lambda x, env: saccade_map_removal(x, env, 2))
