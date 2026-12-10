"""The denoising methods of the evaluation, in one place: names, order, colours, one-line descriptions, and the hook to add a new method. Every denoiser_ica panel reads its method list from here
(`names()`), the figures read colours (`COLORS`) and the legend text (`TEXT`), and panels/shared/denoise_methods.py runs the registered methods.

Built in (order = the order of the figures): raw (nothing), ICLabel (ICA artifact components removed), ASR 5 (random-removed and the notch 50/60 row: dropped 2026-11-24, user).
Registered: the model method refill surprise (blink map, refill + ICLabel and refill + ICLabel no eye removed 2026-11-24, user), refill + detector remove and
refill + detector recon (2026-12-01, only on a backbone with token_gate.pt: panels/shared/token_gate.py; refill + one gate / one gate recon removed
2026-12-01, user: the detector replaces them); outside
deep-learning denoisers (DeepSeparator, 1D-ResCNN; panels/shared/dl_denoisers.py). backbone64 and the tune removals by ICLabel class were dropped 2026-11-20.

Add a method: write a function and decorate it, nothing else (colour and text show in every figure's legend, every panel's numbers get a column on the next run):

    @method('ASR 20', color='#6fbf9a', text='ASR at cutoff 20')
    def asr20(x, env):                      # x [N, C, T] float64, one recording on one scale -> windows in x's units
        return asr_clean(env.x32, env.x32, env.chans, 20).astype(np.float64) * 1e5

env (panels/shared/denoise_methods.py): chans (channel names), x32 (x in volts, float32), enc (the backbone's encoded windows: [(window chunk, its scale, gains)]), sel (channel slots), dec (the decoder),
keep (the ICLabel fit and slot classes of this recording), sig (the outputs of the methods before this one), encode (encode(w, impute, mask=None): the backbone on unit-scaled windows, mask [B, 64, N] = tokens fed
as the mask token; encode.inputs(w) = the model input it builds), top (each tune's ICLabel class on this recording), model (the backbone), bb (its output folder), thr (the ICLabel threshold), cache (the dataset's ICA cache folder), tf (the filter context: backbone, coordinates; for building from other datasets). Methods run on a single recording's windows; one function = one new column everywhere. The methods you add
are always run by the panels (they raise the cost of each panel by about one method); `names(without=...)` drops the ones a panel does not need."""
import os

import numpy as np  # noqa: F401  (the example above)

ORDER = ('raw', 'ICLabel', 'ASR 5')        # backbone64 and the tune removals dropped 2026-11-20 (user); random-removed (the control) dropped 2026-11-24 (user: it has done its job)
EXTRA = {}                                                                                    # name -> function(x, env), the added methods in the order they were added
NO_BACKBONE = set()                                                                           # registered methods that do not read the backbone (no encoding needed)
ONLY = tuple(m for m in os.environ.get('QTOME_ONLY_METHODS', '').split(',') if m)              # run only these (+ raw, ICLabel, ASR 5: the grounding; ASR also so a recording ASR fails on is skipped as in the full run); merge: panels/shared/merge_methods.py
COLORS = {'raw': '#222222', 'ICLabel': '#eda100', 'ASR 5': '#0f7a52'}

TEXT = {
    'raw': 'the windows untouched (grounding: noise left 1, brain kept 1)',
    'ASR 5': 'artifact subspace reconstruction on the channels at cutoff 5 (standard deviations of the window rms), calibrated on the recording\'s own windows: the cutoff that removes a useful share of the noise',
    'ICLabel': 'ICA, then components labelled as artifact by ICLabel are removed (the reference: noise left 0, brain kept 1 by construction)',
    'shuffled labels': 'raw trials with the labels permuted (mean of draws): the chance level of the probe',
}


def method(name, color='#777777', text='', backbone=True):
    """Decorator: register `fn(x, env)` as the denoising method `name` (see the module docstring)."""
    def add(fn):
        EXTRA[name] = fn; COLORS[name] = color; TEXT[name] = text or name
        if not backbone:
            NO_BACKBONE.add(name)
        return fn
    return add


HIDDEN = {'refill surprise', 'refill + detector remove'}   # run but not drawn or tabled: refill surprise (the detector methods start from its output; user 2026-12-01), detector remove (user 2026-12-08: show recon only)


def current(ms):
    """The methods of saved numbers that are still built in or registered and not HIDDEN (a removed method's old column is not drawn)."""
    return [m for m in ms if m in (*ORDER, *EXTRA, 'shuffled labels') and m not in HIDDEN]


def names(without=()):
    """The methods the panels run, in figure order: ORDER then the added ones, minus `without`."""
    return tuple(m for m in (*ORDER, *EXTRA) if m not in without and (not ONLY or m in ('raw', 'ICLabel', 'ASR 5', *ONLY)))


_GPU = {}                                            # id(CPU backbone) -> its GPU copy for the surprise passes


def _gpu(model):
    import torch
    if not torch.cuda.is_available():
        return model
    if id(model) not in _GPU:
        import copy
        _GPU[id(model)] = copy.deepcopy(model).cuda().eval()
    return _GPU[id(model)]


def _direct(env):
    """env.enc is None (panels/shared/denoise_methods.py build, a per-recording or Hilbert backbone): -> (model on the GPU, the recording's mean and std from the raw
    windows, chunks(y) -> [(slice, model input x [b, 64, T], coords, valid)] of windows y on the raw windows' scale, real channels at env.sel, the rest imputed)."""
    import torch
    xr = env.sig['raw']; mu, sd = float(xr.mean()), float(xr.std())

    def chunks(y, bs=32):
        for i in range(0, len(y), bs):
            yb = y[i:i + bs]; b = len(yb)
            x = torch.zeros(b, 64, yb.shape[-1]); x[:, env.sel] = torch.from_numpy((yb - mu) / sd).float()
            valid = torch.zeros(b, 64, dtype=torch.bool); valid[:, env.sel] = True
            yield slice(i, i + b), x, torch.as_tensor(env.coords64).float()[None].expand(b, -1, -1).clone(), valid
    return _gpu(env.model), mu, sd, chunks


def refill(x, env):
    """Token refill (card 2026-11-18-token-refill-denoiser): a token (channel, patch) is flagged when its model surprise (panels/shared/surprise.py:
    the error of the backbone's prediction of the masked token from its context) is over the backbone's global cutoff (99th percentile on held-out
    pretraining windows); the flagged tokens are fed to the backbone as the mask token and replaced by its refill: raw elsewhere, cross-faded by
    the overlap-added flag."""
    import json
    import torch
    from model.Choir.patches import overlap_add_patches
    from panels.shared.surprise import cutoff, token_surprise
    if env.enc is None:                              # per-recording / Hilbert backbone: panels/shared/token_gate.py refill on the recording-scale model input
        from panels.shared import token_gate as TG
        model, mu, sd, chunks = _direct(env); cut = TG.surprise_cut(model, env.bb); out = np.empty_like(x)
        for sl, xx, coords, valid in chunks(x):
            out[sl] = TG.refill(model, xx, coords, valid, cut)[0].cpu().numpy()[:, env.sel].astype(np.float64) * sd + mu
        return out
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


def _refill_detector(repair):
    """refill + detector remove / recon (card 2026-11-30-token-gate): the token detector (panels/shared/token_gate.py) on the refill output. remove:
    min(lambda beta, 1) x each tune component (or lambda gamma x each wave) and min(lambda_r rho, 1) x each token's residual subtracted (the selection
    stores [lambda, lambda_r], or one lambda for both); recon (user 2026-12-01): the tune reconstruction of the refill output with the detector's
    noise gains taken out, sum_k (a - lambda gamma) x wave (the residual dropped; the rebuild repair, flagged tokens refilled, was removed the same
    day, user). lambda from <backbone>/pretrain/analysis/token_gate_select.json
    (docs/files/2026-11-30-token-gate/choose_strength.py, validation patients only). Without the detector, the selection or refill surprise: does not apply."""
    def run(x, env):
        import json
        import torch
        from model.Choir.patches import overlap_add_patches
        from panels.shared import token_gate as TG
        from IO.preprocessing import slice_patches
        det = os.environ.get('QTOME_DETECTOR', 'token_gate')                                            # another checkpoint (a screen), its <name>_select.json
        path = f"{env.bb}/pretrain/analysis/{os.environ.get('QTOME_DETECTOR_SELECT', det + '_select')}.json"; y = env.sig.get('refill surprise')
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'; net = TG.load(env.bb, dev, det)
        if net is None or y is None or not os.path.exists(path):
            return None
        p = json.load(open(path))['best'][repair]
        if p is None:
            return None
        if env.enc is None:                          # per-recording / Hilbert backbone: the refill output on the recording's scale, no per-window z-score
            model, mu, sd, chunks = _direct(env); out = np.empty_like(y); T = y.shape[-1]
            for sl, xx, coords, valid in chunks(y):
                xp = slice_patches(xx, model.patch_len, model.patch_stride)[0]; L = xp.shape[-1]
                f = TG.features(model, xp, coords, valid); tok, rho, beta = TG.predict(net, f)
                OA = lambda q: torch.nn.functional.pad(overlap_add_patches(q.cpu(), model.patch_stride), (0, T))[..., :T].numpy()[:, env.sel] * sd
                if repair == 'remove':
                    lam, lam_r = p if isinstance(p, list) else (p, p)
                    out[sl] = y[sl] - OA(TG.removed_patches(xp, f, beta, rho, lam, lam_r))
                else:
                    out[sl] = OA(torch.einsum('bcnk,bnkl->bcnl', f['amp'] - p * beta, f['waves'])) + mu
            return out
        model = env.model
        if dev == 'cuda':
            if id(model) not in _GPU:
                import copy
                _GPU[id(model)] = copy.deepcopy(model).cuda().eval()
            model = _GPU[id(model)]
        out, i, T = [], 0, x.shape[-1]
        for xc, sd, _ in env.enc:
            yc = y[i:i + len(xc)]; i += len(xc)
            s_ = (yc / sd).std((1, 2), keepdims=True); mu = (yc / sd).mean((1, 2), keepdims=True)                    # encode.inputs z-scores each window
            xp, coords, valid = env.encode.inputs(yc / sd); L = xp.shape[-1]
            f = TG.features(model, xp, coords, valid); tok, rho, beta = TG.predict(net, f)
            OA = lambda q: overlap_add_patches(q.cpu(), L // 2)[..., :T].numpy()[:, env.sel] * s_ * sd
            if repair == 'remove':
                lam, lam_r = p if isinstance(p, list) else (p, p)
                out.append(yc - OA(TG.removed_patches(xp, f, beta, rho, lam, lam_r))); continue
            out.append(OA(torch.einsum('bcnk,bnkl->bcnl', f['amp'] - p * beta, f['waves'])) + mu * sd)          # beta = gamma here
        return np.concatenate(out)
    return run


method('refill + detector remove', color='#762a83', text='refill surprise, then the token detector (trained on ICA-labelled and injected noise, clinical events protected): its noise share of each tune component and of each token\'s residual subtracted')(_refill_detector('remove'))
method('refill + detector recon', color='#c2a5cf', text='refill surprise, then its tune reconstruction with the noise gains the token detector predicts per channel and tune taken out (the part the tunes do not hold is dropped)')(_refill_detector('recon'))


# Removed 2026-11-24 (user: they meet no standard on the full evaluation): blink map (the recording's own blink map in tune-gain space,
# default 2026-11-20 to 11-23), refill + ICLabel / refill + ICLabel no eye (ICLabel on each tune, artifact tunes subtracted; before
# 2026-11-24 an ICA refit on the refill output), the unregistered saccade map, and the eye template (panels/shared/eye_template.py).
# Their code is in git history (commit before this removal); results: docs/notes/reports/2026-11-21-denoiser-report.md.


# Outside deep-learning denoisers (2026-11-23, user; not IC-U-Net / ART: the same laboratory). Trained here on EEGdenoiseNet (eye + muscle), single-channel,
# applied channel by channel: panels/shared/dl_denoisers.py.
def _dl(name):
    def run(x, env):
        from panels.shared.dl_denoisers import WEIGHTS, denoise
        from panels.shared.ref_cache import memo_array                  # backbone-free: the seeds share each recording's output
        w = os.path.join(WEIGHTS, f'{name}.pt')
        return memo_array('dl_denoisers', (x,), dict(net=name, weights=os.path.getmtime(w), size=os.path.getsize(w)), lambda: denoise(name, x))
    return run


method('DeepSeparator', color='#1f78b4', text='DeepSeparator (Yu et al. 2022), trained on EEGdenoiseNet eye + muscle, per channel', backbone=False)(_dl('DeepSeparator'))
method('1D-ResCNN', color='#e7298a', text='1D-ResCNN (Sun et al. 2020, EEGdenoiseNet benchmark), trained on EEGdenoiseNet eye + muscle, per channel', backbone=False)(_dl('1D-ResCNN'))


def _icunet(x, env):
    """IC-U-Net (panels/shared/icunet.py; user 2026-12-01, for the user's own comparison, not the submission). None when the montage does not fit."""
    from panels.shared.icunet import ROOT, denoise
    from panels.shared.ref_cache import memo_array
    w = os.path.join(ROOT, 'icunet_state_dict.pt')
    if denoise(x[:1], list(env.chans)) is None:
        return None
    return memo_array('icunet', (x,), dict(chans=list(env.chans), weights=os.path.getmtime(w), size=os.path.getsize(w), v=1), lambda: denoise(x, list(env.chans)))


method('IC-U-Net', color='#66a61e', text='IC-U-Net (Chuang et al. 2022), pretrained by its authors (30 channels, 256 Hz), missing channels interpolated, 1-50 Hz', backbone=False)(_icunet)
