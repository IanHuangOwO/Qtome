"""Shared by the two noise_removal panels (pretrain: numbers of one backbone, group: figures across seeds): the ICLabel classes, the methods and their colours."""
CLASSES = ('brain', 'other', 'uncertain', 'eye', 'muscle', 'heart', 'line noise', 'channel noise')   # ICLabel class of an ICA component; 'uncertain' = its top class is under the threshold
ARTIFACT = CLASSES[3:]                                                                          # the classes that count as noise (and that the ICLabel baseline removes)
ATOM_GROUPS = {'atoms -eye': ('eye',), 'atoms -muscle': ('muscle',), 'atoms -line': ('line noise', 'channel noise'),
               'atoms -artifacts': ARTIFACT, 'atoms brain only': ('other', *ARTIFACT)}          # atom removal: drop the qlets whose top ICLabel class (atom_labels panel) is in the group
METHODS = ('raw', 'ICLabel', 'backbone64', 'multi-task 0.5', 'multi-task 0.1', *ATOM_GROUPS, 'ASR', 'ASR 5', 'ASR atoms 1.5', 'ASR atoms 1.5 + atoms -line')
COLORS = {'raw': '#222222', 'ICLabel': '#eda100', 'backbone64': '#888888', 'multi-task 0.5': '#eb6834', 'multi-task 0.1': '#b3410f', 'atoms -eye': '#2a78d6', 'atoms -muscle': '#7fb0ea',
          'atoms -line': '#0b3d7a', 'atoms -artifacts': '#9a5fd0', 'atoms brain only': '#8c2d6b', 'ASR': '#1baf7a', 'ASR 5': '#0f7a52', 'ASR atoms 1.5': '#e377c2', 'ASR atoms 1.5 + atoms -line': '#d62728'}
CLASS_COLORS = {'brain': '#2d8a4e', 'other': '#b9b9b9', 'uncertain': '#e2e2e2', 'eye': '#2a78d6', 'muscle': '#d62728', 'heart': '#9a5fd0', 'line noise': '#eda100', 'channel noise': '#8c564b'}
