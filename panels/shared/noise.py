"""Shared by the two denoiser_ica panels (pretrain: numbers of one backbone, group: figures across seeds): the ICLabel classes, the methods and their colours."""
CLASSES = ('brain', 'other', 'uncertain', 'eye', 'muscle', 'heart', 'line noise', 'channel noise')   # ICLabel class of an ICA component; 'uncertain' = its top class is under the threshold
ARTIFACT = CLASSES[3:]                                                                          # the classes that count as noise (and that the ICLabel baseline removes)
from panels.shared.methods import COLORS  # noqa: E402,F401  (the colours of the methods: panels/shared/methods.py)
CLASS_COLORS = {'brain': '#2d8a4e', 'other': '#b9b9b9', 'uncertain': '#e2e2e2', 'eye': '#2a78d6', 'muscle': '#d62728', 'heart': '#9a5fd0', 'line noise': '#eda100', 'channel noise': '#8c564b'}
