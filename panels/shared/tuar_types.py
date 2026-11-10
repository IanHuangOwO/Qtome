"""TUAR window types: the annotation type behind each cache window (the cache label only says artifact / not). Windows are the 5 s cuts of each run in metadata order (datas/finetune/TUAR/loader.py), so the type of window i is read
from the run's annotation csv by the same rule: the annotation type covering most of the window, covered at least half (else background). Checked against the cache label; a recording whose windows do not line up gives None."""
import json
import os

import numpy as np

ROOT = 'datas/finetune/TUAR'
TYPES = ('bckg', 'eyem', 'musc', 'elec', 'chew', 'mixed')              # mixed: coupled labels (eyem_musc, musc_elec, ...) and shivers


def window_types(subject, labels, w=5.0):
    """-> array of TYPES indices [len(labels)] or None if the cache windows do not match the annotations."""
    runs = json.load(open(f'{ROOT}/metadata.json'))['data_structure'][str(subject)]['runs']; out = []
    for r in runs:
        ann = os.path.join(ROOT, r['ann'])
        if not os.path.exists(ann):
            continue
        rows = [l.strip().split(',') for l in open(ann) if not l.startswith('#')][1:]
        dur = float([l for l in open(ann) if l.startswith('# duration')][0].split('=')[1].split()[0]); n = int(dur // w)
        cover = np.zeros((len(TYPES), n))                               # seconds of each type per window (events of every channel counted once per type)
        for k, t in enumerate(TYPES[1:], 1):
            mask = np.zeros(int(n * w * 10), bool)                      # 0.1 s grid
            for p in rows:
                if len(p) >= 4 and p[3].lower() != 'null' and p[3].lower() != 'bckg' and _kind(p[3].lower()) == t:
                    mask[int(float(p[1]) * 10):int(float(p[2]) * 10)] = True
            cover[k] = mask.reshape(n, -1).mean(1)
        any_ = np.zeros(int(n * w * 10), bool)
        for p in rows:
            if len(p) >= 4 and p[3].lower() not in ('null', 'bckg') and _kind(p[3].lower()) is not None:
                any_[int(float(p[1]) * 10):int(float(p[2]) * 10)] = True
        a = any_.reshape(n, -1).mean(1)
        t = np.where(a >= 0.5, cover[1:].argmax(0) + 1, 0); out.append(t)
    t = np.concatenate(out) if out else np.zeros(0, int)
    return t if len(t) == len(labels) and np.array_equal(t > 0, np.asarray(labels) == 1) else None


def _kind(label):
    if label in TYPES[1:5]:
        return label
    return 'mixed' if label in ('eyem_musc', 'musc_elec', 'eyem_elec', 'eyem_chew', 'shiv', 'chew_musc', 'elec_musc') or '_' in label else None
