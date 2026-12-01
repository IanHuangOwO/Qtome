"""Numbers that do not depend on a backbone's trained weights -- the raw-input probes (preprocessing and data only) and the random-weight
grounding (architecture only: the seeds of one recipe share it) -- cached under output/reference/<panel>/<key>.<ext>, so a new seed or a
retrained backbone of the same architecture reuses them instead of recomputing. The key is a sha1 of everything they depend on: the parts
the caller names (preprocessing, panel options, build_config, ...), the contents of the code files that compute them, and the stat
(size, mtime) of every data file read. Any change gives a new key (a stale number is silently wrong; a recompute costs minutes); the parts
are saved beside each entry (<key>.key.json) to see what it was computed from. memo_array caches one array by the content of its inputs
(ASR's output). Delete output/reference/ to force a recompute."""
import glob
import hashlib
import json
import os

import numpy as np
import torch

from panels.core.numbers import load_npz, save_npz
from IO.config import legacy_ckpt

ROOT = 'output/reference'
BASE_CODE = ('IO/*.py', 'panels/shared/layers.py', 'panels/shared/ridge.py', 'panels/shared/eval_windows.py', 'panels/shared/ref_cache.py')
MODEL_CODE = ('model/Choir/*.py', 'model/factory.py')


def code_hash(*patterns):
    h = hashlib.sha1()
    for f in sorted({f for p in BASE_CODE + patterns for f in glob.glob(p)}):
        h.update(f.encode()); h.update(open(f, 'rb').read())
    return h.hexdigest()[:12]


def data_fingerprint(dataset_paths):
    """stat of metadata.json and every compiled cache file of the datasets."""
    h = hashlib.sha1()
    for d in sorted(set(dataset_paths)):
        for f in sorted(glob.glob(os.path.join(d, 'metadata.json')) + glob.glob(os.path.join(d, 'cache', '*'))):
            st = os.stat(f); h.update(f'{f}:{st.st_size}:{st.st_mtime_ns}'.encode())
    return h.hexdigest()[:12]


def arch(checkpoint):
    """The checkpoint's build_config (what random_like rebuilds): the seeds of one recipe share it."""
    bc = dict(legacy_ckpt(torch.load(checkpoint, map_location='cpu', weights_only=False))['build_config'])
    bc['model_type'] = 'Choir' if bc['model_type'] == 'Qtome' else bc['model_type']
    return bc


def memo_array(name, arrays, params, fn):
    """fn() -> one array, cached by the content of its inputs (output/reference/<name>/<sha1 of the arrays' bytes, shapes, dtypes and params>.npy):
    exact, so no stale entry is possible, whatever window selection or backbone led to the same inputs."""
    h = hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode())
    for a in arrays:
        a = np.ascontiguousarray(a); h.update(f'{a.shape}{a.dtype}'.encode()); h.update(a.tobytes())
    path = os.path.join(ROOT, name, h.hexdigest()[:16] + '.npy')
    if os.path.exists(path):
        return np.load(path)
    out = fn(); os.makedirs(os.path.dirname(path), exist_ok=True); np.save(path, out)
    return out


def _path(panel, parts, ext):
    return os.path.join(ROOT, panel, hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12] + '.' + ext)


def lookup(panel, parts, ext='json'):
    """The cached entry for these parts, or None."""
    path = _path(panel, parts, ext)
    if not os.path.exists(path):
        return None
    print(f'  {panel}: reusing {path}', flush=True)
    return json.load(open(path)) if ext == 'json' else dict(load_npz(path))


def store(panel, parts, out, ext='json'):
    path = _path(panel, parts, ext); os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(parts, open(path[:-len(ext)] + 'key.json', 'w'), indent=1, sort_keys=True, default=str)
    json.dump(out, open(path, 'w'), indent=1) if ext == 'json' else save_npz(path, **out)
    return out


def cached(panel, parts, fn, ext='json'):
    """fn() once per distinct parts (a json-able dict); ext 'json' (fn returns a json-able object) or 'npz' (a dict of arrays)."""
    out = lookup(panel, parts, ext)
    return out if out is not None else store(panel, parts, fn(), ext)
