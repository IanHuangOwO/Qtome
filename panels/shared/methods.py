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
COLORS = {'raw': '#222222', 'ICLabel': '#eda100', 'backbone64': '#888888', 'atoms -eye': '#2a78d6', 'atoms -muscle': '#7fb0ea',
          'atoms -line': '#0b3d7a', 'atoms -artifacts': '#9a5fd0', 'atoms -artifacts keep eye': '#c9a0e8', 'atoms brain only': '#8c2d6b', 'ASR 5': '#0f7a52', 'random-removed': '#b08d57'}

TEXT = {
    'raw': 'the windows untouched (grounding: noise left 1, brain kept 1)',
    'backbone64': 'reconstruction through the encoder and all qlets, nothing removed (the cost of the model itself)',
    'atoms -eye': 'reconstruction without the qlets whose top ICLabel class on that recording is eye (class read per recording: topography and source from the slot\'s gains on the recording\'s own windows, ICLabel on them)',
    'atoms -muscle': 'without the qlets labelled muscle',
    'atoms -line': 'without the qlets labelled line noise or channel noise',
    'atoms -artifacts': 'without every qlet labelled eye, muscle, heart, line noise or channel noise',
    'atoms -artifacts keep eye': 'without the qlets labelled muscle, heart, line noise or channel noise (the eye ones stay)',
    'atoms -brain': 'without the qlets labelled brain (negative control: it should damage the brain signal)',
    'atoms brain only': 'keeps only the qlets labelled brain',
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


GAIN_ASR_K = 20


def refill_gain_asr(x, env, K=GAIN_ASR_K):
    """Card docs/notes/cards/2026-11-18-refill-then-gain-asr.md: the surprise refill, then ASR inside each qlet's gain space on the refill output.
    Gains of the per-window z-scored input times s_window / s_rec (s_rec = 25th percentile of the recording's window stds: recording-relative
    size, which the z-score removes); calibration on the recording's own quieter half of windows, real channels only (per qlet: eigenvectors
    V, eigenvalues lam of the gains' second moment; mu, sd of each direction's smoothed RMS ratio); a direction is cut where its RMS ratio
    > mu + K sd, its part of the gain vector projected out; only the removed part is decoded and subtracted, so untouched tokens keep the refill."""
    import torch
    from panels.shared.gain_asr import direction_power
    y = env.sig['refill surprise'] if 'refill surprise' in env.sig else refill(x, env)
    s = y.std((1, 2), keepdims=True); r = torch.as_tensor((s / np.percentile(s, 25)).ravel())
    G = []
    for i in range(0, len(y), 96):
        g = env.encode(y[i:i + 96] / s[i:i + 96], True)[:, :, env.sel]; G.append(g)      # z units [b, N, C, S], waves attached
    a = torch.cat([g.as_subclass(torch.Tensor) for g in G]).double() * r[:, None, None, None]     # recording-relative
    cal = r <= r.median(); ac = a[cal]
    lam, V = torch.linalg.eigh(torch.einsum('bncs,bnds->scd', ac, ac) / (ac.shape[0] * ac.shape[1]))
    lam = lam.clamp(min=lam.amax(1, keepdim=True) * 1e-6)
    q = direction_power(a, V, lam).sqrt()                                                   # [B, S, N, I]
    qc = q[cal].permute(0, 2, 1, 3).flatten(0, 1); lim = qc.mean(0) + K * qc.std(0)
    cut = (q > lim[None, :, None]).double()                                                 # [B, S, N, I]
    if not cut.any():
        return y
    coef = torch.einsum('bncs,sci->bnsi', a, V) * cut.permute(0, 2, 1, 3)                  # [B, N, S, I]: the cut directions' coefficients
    removed = torch.einsum('bnsi,sci->bncs', coef, V) / r[:, None, None, None]               # back to z units
    out, T, i = [], y.shape[-1], 0
    for g in G:
        d = g * 0 + removed[i:i + len(g)].to(g.dtype)                                       # keeps the patches' waves
        out.append(np.asarray(env.dec(d), dtype=np.float64)[..., :T]); i += len(g)
    return y - np.concatenate(out) * s


# rejected (card 2026-11-18-refill-then-gain-asr), kept as code, not registered: method('refill + gain-ASR', color='#8c2d04', text='the surprise refill, then ASR in each qlet\'s gain space on recording-relative gains (calibrated on the recording\'s quieter half, cutoff 20 SD): removes large spread-out events such as blinks')(refill_gain_asr)


def refill_iclabel(x, env, remove=None):
    """Card docs/notes/cards/2026-11-18-refill-then-iclabel.md: the surprise refill, then ICA + ICLabel fitted on its output (as the ICLabel row:
    same threshold, reference, component count); remove = the classes taken out (None = every artifact class)."""
    from panels.shared.task_filter.tests import iclabel_clean
    y = env.sig['refill surprise'] if 'refill surprise' in env.sig else refill(x, env)
    clean, _ = iclabel_clean(y.astype(np.float32) * 1e-5, env.chans, env.thr, None, None, env.cache, remove=remove)
    return clean.astype(np.float64) * 1e5


# rejected (card 2026-11-18-refill-then-iclabel), kept as code, not registered: method('refill + ICLabel', color='#b35806', text='the surprise refill, then ICA + ICLabel on its output: eye, muscle, heart, line and channel-noise components removed')(refill_iclabel)
# rejected (same card): method('refill + ICLabel eye', color='#fdb863', text='the surprise refill, then ICA + ICLabel on its output: eye components only removed')(lambda x, env: refill_iclabel(x, env, remove=('eye',)))


def _eye(env):
    from panels.shared.eye_template import load
    return load(env.tf, os.path.join(env.bb, 'pretrain', 'analysis', 'eye_template.npz'))


def _r1(V):
    """[K, C, 1] directions -> zero mean over C, unit norm (card 2026-11-19-refill-eye-projection-r1: no common-mode part is removed)."""
    V = V - V.mean(1, keepdims=True)
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def refill_eye_projection(x, env, r1=False):
    """Card docs/notes/cards/2026-11-19-refill-eye-projection.md: the surprise refill, then on every patch the fixed eye pattern (panels/shared/eye_template.py)
    projected out of the chosen (slow) qlets' 64-slot gains; only the removed part is decoded on the real channels and subtracted, so the rest keeps the refill."""
    import torch
    from panels.shared.eye_template import project_out
    t = _eye(env); y = env.sig['refill surprise'] if 'refill surprise' in env.sig else refill(x, env)
    out, T = [], y.shape[-1]
    for i in range(0, len(y), 96):
        yc = y[i:i + 96]; s = yc.std((1, 2), keepdims=True); g = env.encode(yc / s, True)
        removed = project_out(g.as_subclass(torch.Tensor).double(), _r1(t['V'][..., -1:]) if r1 else t['V'], t['chosen'].tolist())
        d = g[:, :, env.sel] * 0 + removed[:, :, env.sel].to(g.dtype)                          # keeps the patches' waves
        out.append(np.asarray(env.dec(d), dtype=np.float64)[..., :T] * s)
    return y - np.concatenate(out)


def ssp_eye(x, env, r1=False):
    """The control of the same card: the template's top eye maps U (64 slots), restricted to the recording's slots and orthonormalised, projected out of the raw channels."""
    U = _r1(_eye(env)['U'][env.sel][None, :, -1:])[0] if r1 else np.linalg.qr(_eye(env)['U'][env.sel])[0]
    return x - np.einsum('cr,dr,bdt->bct', U, U, x)


# rejected (card 2026-11-19-refill-eye-projection), not registered: method('refill + eye projection', color='#2166ac', text='the surprise refill, then a fixed eye pattern (from ICLabel eye components on other datasets) projected out of the slow qlets\' gains on every patch')(refill_eye_projection)
# rejected (same card): method('SSP eye', color='#92c5de', text='control: the same eye pattern projected out of the raw channels (SSP), no backbone')(ssp_eye)
def blink_patches(y, encode, t, K=5):
    """Card docs/notes/cards/2026-11-19-frontal-blink-refill.md: one recording's windows y [B, C, T] -> [B, N] bool, the patches where any
    eye-template qlet's coefficient |v_k . a_k| x s_window / s_rec is over mu_k + K sd_k of the recording's quieter half of windows (the gate of
    `eye_projection_gated`). t = the eye template (`_eye`)."""
    import torch
    V = torch.as_tensor(_r1(t['V'][..., -1:])[..., 0]); ch = t['chosen'].tolist()
    s = y.std((1, 2), keepdims=True); r = torch.as_tensor((s / np.percentile(s, 25)).ravel()); coefs = []
    for i in range(0, len(y), 96):
        a = encode(y[i:i + 96] / s[i:i + 96], True).as_subclass(torch.Tensor).double()[..., ch]                 # [b, N, 64, Kq]
        coefs.append(torch.einsum('bnck,kc->bnk', a, V.to(a.dtype)).abs())
    c = torch.cat(coefs) * r[:, None, None]; cc = c[r <= r.median()].flatten(0, 1)
    return (c > (cc.mean(0) + K * cc.std(0))[None, None]).any(-1)


def frontal_blink_refill(x, env, K=5):
    """Card docs/notes/cards/2026-11-19-frontal-blink-refill.md: on the surprise refill's output, patches flagged by the eye-template gate of
    `eye_projection_gated` (any template qlet over mu_k + K sd_k of the recording's quieter half) and the patches on each side get every
    real frontal channel (Fp*, AF*, F*, not FC* / FT*) masked and refilled by the backbone, cross-faded as in `refill`; y elsewhere."""
    import torch
    from model.Qlet.patches import overlap_add_patches
    from panels.shared.task_filter.cells import CHANNELS
    y = env.sig['refill surprise'] if 'refill surprise' in env.sig else refill(x, env)
    s = y.std((1, 2), keepdims=True); out, T = [], y.shape[-1]
    hit = blink_patches(y, env.encode, _eye(env), K)
    hit = hit | torch.nn.functional.pad(hit, (1, 0))[:, :-1] | torch.nn.functional.pad(hit, (0, 1))[:, 1:]   # and their neighbours
    front = torch.tensor([CHANNELS[k].startswith(('Fp', 'AF', 'F')) and not CHANNELS[k].startswith(('FC', 'FT')) for k in env.sel])
    for i in range(0, len(y), 96):
        f = hit[i:i + 96, None, :] & front[None, :, None]                                                     # [b, C, N]
        yc = y[i:i + 96]
        if not f.any():
            out.append(yc); continue
        B, C, N = f.shape; m = torch.zeros(B, 64, N, dtype=torch.bool); m[:, env.sel] = f
        g2 = env.encode(yc / s[i:i + 96], True, mask=m.numpy()); L = g2.waves.shape[-1]
        rec = np.asarray(env.dec(g2[:, :, env.sel]), dtype=np.float64)[..., :T] * s[i:i + 96]
        w = overlap_add_patches(f[..., None].float().expand(B, C, N, L), L // 2).numpy()[..., :T]
        out.append((1 - w) * yc + w * rec)
    return np.concatenate(out)


# rejected (card 2026-11-19-frontal-blink-refill), not registered: method('refill + frontal blink refill', color='#1b7837', text='the surprise refill, then patches the eye template flags (mean + 5 SD of the recording\'s quieter half) and their neighbours refilled on the whole frontal row')(frontal_blink_refill)


def slow_asr(x, env, slow, K=5):
    """Card docs/notes/cards/2026-11-19-slow-band-asr.md: ASR (cutoff K, calibrated on the recording's own slow signal) on a slow band
    `slow` [N, C, T] (x's units); only what ASR takes out of that band is subtracted from x."""
    from panels.shared.task_filter.tests import asr_clean
    s32 = slow.astype(np.float32) * 1e-5
    return x - (slow - asr_clean(s32, s32, env.chans, K).astype(np.float64) * 1e5)


def slow_qlet_band(x, env):
    """x's slow band as the backbone decodes it: the eye-template qlets only (`eye_template.npz` chosen), per window in x's units."""
    import torch
    ch = _eye(env)['chosen'].tolist(); T = x.shape[-1]; out = []
    for xc, sd, g in env.enc:
        m = torch.zeros(g.shape[-1]); m[ch] = 1
        out.append(np.asarray(env.dec(g[:, :, env.sel] * m.view(1, 1, 1, -1)), dtype=np.float64)[..., :T] * sd)
    return np.concatenate(out)


def lowpass_band(x, hz=2.0):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, hz, fs=200, output='sos'), x, axis=-1)


# rejected (card 2026-11-19-slow-band-asr), not registered: method('slow-qlet ASR 5', color='#7b3294', text='ASR at cutoff 5 on the slow qlets\' channel output only (the eye-template qlets, 0-2 Hz); what it removes there is subtracted from the raw windows')(lambda x, env: slow_asr(x, env, slow_qlet_band(x, env)))
# rejected (same card): method('low-pass ASR 5', color='#c2a5cf', text='control: the same ASR on the raw windows low-passed at 2 Hz, no backbone')(lambda x, env: slow_asr(x, env, lowpass_band(x)))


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


# reported only (card 2026-11-20-recording-blink-map), not registered: method('blink map K3', color='#dfc27d', text='as blink map, the second pass at mean + 3 SD')(lambda x, env: blink_map_removal(x, env, 3))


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


# superseded by blink removal +pole (card 2026-11-19-frontal-blink-fixes), not registered: method('refill + frontal blink removal', color='#01665e', text='the surprise refill, then on patches whose slow qlets are large AND frontal (a blink, not a discharge) the patch\'s own slow map is removed')(frontal_blink_removal)
method('blink removal +pole', color='#35978f', text='as refill + frontal blink removal, and the slow energy must peak at the frontal pole (Fp / AF over all frontal, card 2026-11-19-frontal-blink-fixes)')(lambda x, env: frontal_blink_removal(x, env, 5, pole=True))
method('blink map', color='#8c510a', text='the surprise refill, then patches matching the recording\'s own blink map (learned from its clear frontal blinks on the 64-slot slow qlets) lose that map')(blink_map_removal)
# not adopted (same card): method('blink removal K3', color='#80cdc1', text='as refill + frontal blink removal with the size gate at mean + 3 SD')(lambda x, env: frontal_blink_removal(x, env, 3))
# not adopted (user prefers K 5, card 2026-11-19-frontal-blink-fixes): method('blink removal +pole K3', color='#003c30', text='both fixes: the frontal-pole test and the size gate at mean + 3 SD')(lambda x, env: frontal_blink_removal(x, env, 3, pole=True))


# rejected (card 2026-11-19-refill-eye-projection-r1), not registered: method('refill + eye projection r1', color='#2166ac', text='the surprise refill, then one zero-mean frontal-polar eye direction (from ICLabel eye components on other datasets) projected out of the slow qlets\' gains on every patch')(lambda x, env: refill_eye_projection(x, env, r1=True))
# rejected (same card): method('SSP eye r1', color='#92c5de', text='control: the same single zero-mean eye map projected out of the raw channels (SSP), no backbone')(lambda x, env: ssp_eye(x, env, r1=True))


def lateral_dirs(V, share=0.5):
    """Card docs/notes/cards/2026-11-19-eye-projection-lateral.md: V [Kq, 64, 2] (eigh order, last = top) -> [Kq, 2, 64]: d1 = r1 of the top
    direction; d2 = the second, zero-mean, orthogonal to d1, unit norm, kept only if >= share of its squared weight is on frontal slots
    (Fp*, AF*, F* but not FC* / FT*), else a zero row."""
    from panels.shared.task_filter.cells import CHANNELS
    front = np.array([c.startswith(('Fp', 'AF', 'F')) and not c.startswith(('FC', 'FT')) for c in CHANNELS])
    d1 = _r1(V[..., -1:])[..., 0]; d2 = V[..., -2] - V[..., -2].mean(1, keepdims=True)
    d2 = d2 - (d2 * d1).sum(1, keepdims=True) * d1; d2 /= np.linalg.norm(d2, axis=1, keepdims=True)
    keep = (d2 ** 2 * front).sum(1) >= share
    return np.stack([d1, d2 * keep[:, None]], 1)


def eye_projection_gated(x, env, K, lateral=False):
    """Card docs/notes/cards/2026-11-19-eye-projection-gated.md: the r1 eye projection after the refill, only on patches where the eye coefficient
    |v_k . a_k| (recording-relative gains: z-unit gains x s_window / s_rec, s_rec = 25th percentile of the window stds) is over mu_k + K sd_k of
    the recording's quieter half of windows; only the removed part is decoded and subtracted."""
    import torch
    t = _eye(env); ch = t['chosen'].tolist()
    V = torch.as_tensor(lateral_dirs(t['V']) if lateral else _r1(t['V'][..., -1:])[..., 0][:, None])                # [Kq, J, 64]; a zero row is never gated
    y = env.sig['refill surprise'] if 'refill surprise' in env.sig else refill(x, env)
    s = y.std((1, 2), keepdims=True); r = torch.as_tensor((s / np.percentile(s, 25)).ravel())
    G = [env.encode(y[i:i + 96] / s[i:i + 96], True) for i in range(0, len(y), 96)]
    a = torch.cat([g.as_subclass(torch.Tensor) for g in G]).double()[..., ch]                                  # [B, N, 64, Kq], z units
    coef = torch.einsum('bnck,kjc->bnkj', a, V.to(a.dtype))                                                    # [B, N, Kq, J]
    c = coef.abs() * r[:, None, None, None]; cal = (r <= r.median()); cc = c[cal].flatten(0, 1)
    gate = (c > (cc.mean(0) + K * cc.std(0))[None, None]).double()                       # each direction its own mu, sd
    if not gate.any():
        return y
    removed = torch.zeros(a.shape[:3] + (G[0].shape[-1],), dtype=torch.float64)
    removed[..., ch] = torch.einsum('bnkj,kjc->bnck', coef * gate, V.to(a.dtype))
    out, T, i = [], y.shape[-1], 0
    for g in G:
        d = g[:, :, env.sel] * 0 + removed[i:i + len(g)][:, :, env.sel].to(g.dtype)
        out.append(np.asarray(env.dec(d), dtype=np.float64)[..., :T]); i += len(g)
    return y - np.concatenate(out) * s


# rejected (card 2026-11-19-eye-projection-gated), not registered: method('eye projection gated 3', color='#053061', text='the surprise refill, then the zero-mean frontal-polar eye direction projected out of the slow qlets only on patches where its coefficient is over mean + 3 SD of the recording\'s quieter half')(lambda x, env: eye_projection_gated(x, env, 3))
# rejected (same card): method('eye projection gated 5', color='#4393c3', text='as eye projection gated 3, at mean + 5 SD')(lambda x, env: eye_projection_gated(x, env, 5))
# rejected (card 2026-11-19-eye-projection-lateral), not registered: method('eye projection lateral 5', color='#67001f', text='as eye projection gated 5, plus the zero-mean lateral frontal direction where it is frontal, each direction gated on its own')(lambda x, env: eye_projection_gated(x, env, 5, lateral=True))
# rejected (same card): method('eye projection lateral 3', color='#d6604d', text='as eye projection lateral 5, at mean + 3 SD')(lambda x, env: eye_projection_gated(x, env, 3, lateral=True))


_LINE = {}


def line_share(x, fs=200):
    """x [N, C, T] -> {50: share, 60: share}: power within +-1 Hz of the line frequency over 1-99 Hz power, mean over channels and windows
    (the same number docs/files/2026-11-20-line-noise-map/line_template.py sets the threshold with)."""
    P = np.abs(np.fft.rfft(x, axis=-1)) ** 2; fr = np.fft.rfftfreq(x.shape[-1], 1 / fs); tot = P[..., (fr >= 1) & (fr <= 99)].sum(-1)
    return {hz: float((P[..., np.abs(fr - hz) <= 1].sum(-1) / np.maximum(tot, 1e-30)).mean()) for hz in (50, 60)}


def line_removal(x, env, base='refill surprise'):
    """Card docs/notes/cards/2026-11-20-line-noise-map.md, on the output of `base`. Gate: the recording's raw line share (`line_share` of x, at 50 or
    60 Hz, the larger) >= the threshold of panels/shared/line_maps.json (5th percentile of template recordings with strong line noise); else
    nothing. Then the slots whose line purity (their energy at the line frequency over their energy, from the per-patch waves and the gains on
    the real channels) is >= 0.5; on each, the recording's top line maps (right singular vectors of its gains over patches, rank by 90% of the
    power, at most 3) are projected out of every patch; only the removed part is decoded and subtracted."""
    import json
    import torch
    from panels.shared.task_filter.cells import FS
    if not _LINE:
        _LINE.update(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'line_maps.json'))))
    y = env.sig[base] if base in env.sig else (refill(x, env) if base == 'refill surprise' else blink_map_removal(x, env))
    sh = line_share(x, FS); hz = max(sh, key=sh.get)
    if sh[hz] < _LINE['threshold']:
        return y
    s = y.std((1, 2), keepdims=True); G = [env.encode(y[i:i + 96] / s[i:i + 96], True) for i in range(0, len(y), 96)]
    A = np.concatenate([g.as_subclass(torch.Tensor).double().numpy()[:, :, env.sel] for g in G])                     # [B, N, C, S]
    W = np.concatenate([np.abs(np.fft.rfft(g.waves.double().numpy(), axis=-1)) ** 2 for g in G])                     # [B, N, S, L/2 + 1]
    b = int(round(hz * G[0].waves.shape[-1] / FS)); ac = (A ** 2).sum(2)                                               # [B, N, S]
    pure = (ac * W[..., b]).sum((0, 1)) / np.maximum((ac * W.sum(-1)).sum((0, 1)), 1e-30) >= _LINE['purity']
    if not pure.any():
        return y
    R = np.zeros_like(A)
    for k in np.flatnonzero(pure):
        M = A[..., k].reshape(-1, A.shape[2])                                                                           # [B*N, C] (adjacent axes)
        sv, Vt = np.linalg.svd(M, full_matrices=False)[1:]
        r = min(3, int(np.searchsorted(np.cumsum(sv ** 2) / (sv ** 2).sum(), 0.9) + 1)); V = Vt[:r].T
        R[..., k] = A[..., k] @ V @ V.T
    out, T, i = [], y.shape[-1], 0
    for g in G:
        d = g[:, :, env.sel] * 0; dd = d.as_subclass(torch.Tensor); dd[...] = torch.as_tensor(R[i:i + len(g)], dtype=dd.dtype)
        out.append(np.asarray(env.dec(d), dtype=np.float64)[..., :T]); i += len(g)
    return y - np.concatenate(out) * s


# rejected (card 2026-11-20-line-noise-map: on clean data the line lands in broad fast-band qlets, purity rule blocks it), not registered: method('line map', color='#5e3c99', text='the surprise refill, then, on recordings with line noise (50/60 Hz share over the template threshold), the recording\'s own line maps projected out of the qlets that are mostly line')(lambda x, env: line_removal(x, env, 'refill surprise'))
# rejected (same card): method('blink map + line', color='#3f007d', text='blink map, then the line step of line map')(lambda x, env: line_removal(x, env, 'blink map'))
