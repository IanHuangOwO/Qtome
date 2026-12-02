"""Shared by the two denoiser_ica panels (pretrain: numbers of one backbone, group: figures across seeds): the ICLabel classes, the methods and their colours."""
CLASSES = ('brain', 'other', 'uncertain', 'eye', 'muscle', 'heart', 'line noise', 'channel noise')   # ICLabel class of an ICA component; 'uncertain' = its top class is under the threshold
ARTIFACT = CLASSES[3:]                                                                          # the classes that count as noise (and that the ICLabel baseline removes)
from panels.shared.methods import COLORS  # noqa: E402,F401  (the colours of the methods: panels/shared/methods.py)
CLASS_COLORS = {'brain': '#2d8a4e', 'other': '#b9b9b9', 'uncertain': '#e2e2e2', 'eye': '#2a78d6', 'muscle': '#d62728', 'heart': '#9a5fd0', 'line noise': '#eda100', 'channel noise': '#8c564b'}

# The report's palette and names (user 2026-12-01: the colours of report Figure 3, docs/files/2026-12-01-token-gate-progress/noise_summary.py),
# used by the report versions of the group figures (denoiser_ica mean, denoiser_ica_events *_report); the panel figures keep COLORS.
REPORT_COLORS = {'raw': '#d9d9d9', 'ICLabel': '#000000', 'ASR 5': '#8c8c8c', 'refill surprise': '#4393c3', 'refill + detector remove': '#762a83',
                 'refill + detector recon': '#c2a5cf', 'DeepSeparator': '#e08214', '1D-ResCNN': '#fdb863', 'IC-U-Net': '#1b9e77'}
REPORT_HIDE = ()      # methods left out of the report versions (Choir recon hidden and restored 2026-12-02, user)
REPORT_NAMES = {'refill + detector remove': 'Choir remove', 'refill + detector recon': 'Choir recon'}


def recolor(fig, order=None):
    """Repaint a drawn figure in REPORT_COLORS: every bar / errorbar container labelled with a method; unlabelled bar containers whose
    patch count equals len(order) are painted per patch in that method order. -> undo() that restores the old colours."""
    from matplotlib.container import BarContainer, ErrorbarContainer
    old = []
    def paint(artist, col, face=True):
        old.append((artist, artist.get_facecolor() if face else None, artist.get_edgecolor() if face else artist.get_color()))
        if face:
            artist.set_facecolor(col)
        else:
            artist.set_color(col)
    for ax in fig.axes:
        for c in ax.containers:
            lab = c.get_label(); col = REPORT_COLORS.get(lab)
            if isinstance(c, BarContainer):
                if col:
                    for p in c.patches:
                        paint(p, col)
                elif order and len(c.patches) == len(order):
                    for p, m in zip(c.patches, order):
                        if m in REPORT_COLORS:
                            paint(p, REPORT_COLORS[m])
            elif isinstance(c, ErrorbarContainer) and col:
                line, caps, bars = c.lines
                if line is not None:
                    old.append((line, line.get_markerfacecolor(), line.get_color())); line.set_color(col); line.set_markerfacecolor(col)
                for a in list(caps) + list(bars):
                    old.append((a, None, a.get_color())); a.set_color(col)
    def undo():
        for a, fc, ec in old:
            if hasattr(a, 'set_markerfacecolor') and fc is not None and not hasattr(a, 'get_height'):
                a.set_markerfacecolor(fc); a.set_color(ec)
            elif fc is not None:
                a.set_facecolor(fc); a.set_edgecolor(ec)
            else:
                a.set_color(ec)
    return undo
