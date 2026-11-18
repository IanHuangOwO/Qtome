"""The denoising methods of the evaluation, in one place: names, order, colours, one-line descriptions, and the hook to add a new method. Every denoiser_ica panel reads its method list from here
(`names()`), the figures read colours (`COLORS`) and the legend text (`TEXT`), and panels/shared/denoise_methods.py runs the registered methods.

Built in (order = the order of the figures): raw (nothing), ICLabel (ICA artifact components removed), random-removed (as many random components: the control, not a method), backbone64 (reconstruction only),
atoms -artifacts and atoms -artifacts keep eye (qlets removed by their ICLabel class), ASR 5. The atom removals of noise.ATOM_GROUPS that are not listed in ORDER are run but not shown by default.

Add a method: write a function and decorate it, nothing else (colour and text show in every figure's legend, every panel's numbers get a column on the next run):

    @method('ASR 20', color='#6fbf9a', text='ASR at cutoff 20')
    def asr20(x, env):                      # x [N, C, T] float64, one recording on one scale -> windows in x's units
        return asr_clean(env.x32, env.x32, env.chans, 20).astype(np.float64) * 1e5

env (panels/shared/denoise_methods.py): chans (channel names), x32 (x in volts, float32), enc (the backbone's encoded windows: [(window chunk, its scale, gains)]), sel (channel slots), dec (the decoder),
keep (the ICLabel fit and slot classes of this recording), sig (the outputs of the methods before this one), encode (encode(w, impute, mask=None): the backbone on unit-scaled windows, mask [B, 64, N] = tokens fed
as the mask token; encode.inputs(w) = the model input it builds), top (each qlet's ICLabel class on this recording), model (the backbone), bb (its output folder). Methods run on a single recording's windows; one function = one new column everywhere. The methods you add
are always run by the panels (they raise the cost of each panel by about one method); `names(without=...)` drops the ones a panel does not need (random-removed in the injected-noise panels)."""
import numpy as np  # noqa: F401  (the example above)

ORDER = ('raw', 'ICLabel', 'random-removed', 'backbone64', 'atoms -artifacts', 'atoms -artifacts keep eye', 'ASR 5')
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
