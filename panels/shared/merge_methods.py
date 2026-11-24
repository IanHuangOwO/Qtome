"""Add methods to saved panel numbers without rerunning the old ones (2026-11-23, user: the two outside deep-learning denoisers).
A panel is run with QTOME_ONLY_METHODS=<new,...> (panels/shared/methods.py: raw, ICLabel, random-removed, ASR 5 and the new methods only) after its
numbers file was copied aside; merge(old, new) then writes old + the new methods' columns:
  - method lists (keys 'methods', 'after_methods', '<...>__methods', '<...>__acc_methods') get the new names appended;
  - an array whose shape differs from the old one along exactly one axis, where the old / new lengths are those of one method list, gets the
    new methods' entries appended along that axis; the entries of the methods in both runs (raw, ICLabel, ...) are compared (the check that
    the run saw the same windows) and the old ones kept;
  - an array of the same shape is compared and the old one kept; a key only in the new run (a per-method key) is added.
python -m panels.shared.merge_methods <old.npz> <new.npz> <out.npz> [--replace <name,...>]
--replace (2026-11-24, a method redefined under the same name): drop(old, names) first, so the new run's columns of those methods are added
instead of the old ones being kept."""
import sys

import numpy as np

from panels.core.numbers import load_npz, save_npz


def _is_list(k):
    return k in ('methods', 'after_methods') or k.endswith('__methods') or k.endswith('__acc_methods')


def merge(old, new, tol=1e-6):
    out, report = dict(old), []
    lists = {k: ([str(m) for m in old[k]], [str(m) for m in new[k]]) for k in new if _is_list(k) and k in old}
    for k, (o, n) in lists.items():
        if len(o) == len(n) and o != n:
            raise ValueError(f'{k}: old and new method lists differ but have the same length (the method axis cannot be told): {o} / {n}')
        out[k] = np.array(o + [m for m in n if m not in o])
    for k, v in new.items():
        if _is_list(k):
            continue
        if k not in old:
            out[k] = v; continue
        a, b = np.asarray(old[k]), np.asarray(v)
        if a.shape == b.shape:
            if a.dtype.kind in 'fc' and a.size and not np.allclose(a, b, atol=tol, rtol=1e-4, equal_nan=True):
                report.append(f'{k}: differs (max {np.nanmax(np.abs(a - b)):.3g}), old kept')
            continue
        ax = [i for i in range(a.ndim) if a.shape[i] != b.shape[i]] if a.ndim == b.ndim else []
        cand = [(lk, o, n) for lk, (o, n) in lists.items() if len(ax) == 1 and len(o) == a.shape[ax[0]] and len(n) == b.shape[ax[0]]]
        if len({(tuple(o), tuple(n)) for _, o, n in cand}) == 1:
            cand = cand[:1]                                              # e.g. 'methods' and 'after_methods' with the same names: one axis
        pref = [c for c in cand if c[0] != 'methods' and k.startswith(c[0].rsplit('__', 1)[0])] if len(cand) > 1 else cand
        if len(pref) != 1:
            raise ValueError(f'{k}: old {a.shape} new {b.shape}, no single method axis ({[c[0] for c in cand]})')
        _, o, n = pref[0]; i = ax[0]
        shared = [m for m in n if m in o]; add = [n.index(m) for m in n if m not in o]
        for m in shared:
            x, y = np.take(a, o.index(m), i), np.take(b, n.index(m), i)
            if x.dtype.kind in 'fc' and not np.allclose(x, y, atol=tol, rtol=1e-4, equal_nan=True):
                report.append(f'{k} [{m}]: differs from the saved run (max {np.nanmax(np.abs(x - y)):.3g})')
        out[k] = np.concatenate([a, np.take(b, add, i)], i)
    return out, report


def drop(old, names):
    """old without the methods `names`: their entries in every method list, their per-method keys ('<ds>__<name>__<...>'), their column of
    '<ds>__acc' [folds, methods] (by '<ds>__acc_methods'), and, for the unprefixed lists ('methods', 'after_methods'), their entries along the
    one axis of every other array whose length is the list's (each array once; the lists of one length must name the same methods)."""
    names = set(names); out = {k: v for k, v in old.items() if not any(f'__{m}__' in k for m in names)}
    lists = {k: [str(m) for m in v] for k, v in old.items() if _is_list(k)}
    keep = {k: [i for i, m in enumerate(o) if m not in names] for k, o in lists.items()}
    for k, o in lists.items():
        out[k] = np.array([o[i] for i in keep[k]])
    for k, o in lists.items():                                           # phenomena: '<ds>__acc' along its last axis
        if k.endswith('__acc_methods') and f'{k[:-len("_methods")]}' in out:
            ak = k[:-len('_methods')]; out[ak] = np.take(np.asarray(old[ak]), keep[k], -1)
    plain = {}
    for k in ('methods', 'after_methods'):
        if k in lists:
            plain.setdefault(len(lists[k]), []).append(k)
    for n, ks in plain.items():
        if len({tuple(lists[k]) for k in ks}) > 1:
            raise ValueError(f'{ks}: same length, different methods: cannot tell the axis')
    prefixed = tuple(k.rsplit('__', 1)[0] + '__' for k in lists if '__' in k)
    for k, v in old.items():
        if k in lists or k not in out or (prefixed and k.startswith(prefixed)) or not plain:
            continue
        a = np.asarray(v); ax = [i for i in range(a.ndim) if a.shape[i] in plain]
        if not ax:
            continue
        if len(ax) != 1:
            raise ValueError(f'{k}: shape {a.shape}, more than one axis of a method-list length {sorted(plain)}')
        out[k] = np.take(a, keep[plain[a.shape[ax[0]]][0]], ax[0])
    return out


if __name__ == '__main__':
    o, n, path = sys.argv[1:4]
    old = dict(load_npz(o))
    if '--replace' in sys.argv:
        old = drop(old, sys.argv[sys.argv.index('--replace') + 1].split(','))
    merged, rep = merge(old, dict(load_npz(n)))
    save_npz(path, **merged)
    print(f'merged -> {path}; ' + (f'{len(rep)} differences:\n  ' + '\n  '.join(rep[:20]) if rep else 'shared methods identical'))
