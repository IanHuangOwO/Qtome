"""The denoising methods of the evaluation, in one place: names, order, colours, one-line descriptions, and the hook to add a new method. Every denoiser_ica panel reads its method list from here
(`names()`), the figures read colours (`COLORS`) and the legend text (`TEXT`), and panels/shared/denoise_methods.py runs the registered methods.

Built in (order = the order of the figures): raw (nothing), ICLabel (ICA artifact components removed), random-removed (as many random components: the control, not a method), backbone64 (reconstruction only),
atoms -artifacts and atoms -artifacts keep eye (qlets removed by their ICLabel class), ASR 5. The atom removals of noise.ATOM_GROUPS that are not listed in ORDER are run but not shown by default.

Add a method: write a function and decorate it, nothing else (colour and text show in every figure's legend, every panel's numbers get a column on the next run):

    @method('ASR 20', color='#6fbf9a', text='ASR at cutoff 20')
    def asr20(x, env):                      # x [N, C, T] float64, one recording on one scale -> windows in x's units
        return asr_clean(env.x32, env.x32, env.chans, 20).astype(np.float64) * 1e5

env (panels/shared/denoise_methods.py): chans (channel names), x32 (x in volts, float32), enc (the backbone's encoded windows: [(window chunk, its scale, gains)]), sel (channel slots), dec (the decoder),
keep (the ICLabel fit and slot classes of this recording), sig (the outputs of the methods before this one). Methods run on a single recording's windows; one function = one new column everywhere. The methods you add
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
