"""Whole-run pretrain caches (card 2026-12-14-whole-run-cache): a subject's continuous pieces stored whole, windows of any length cut at load.

A run file (<sub>_<suffix>_cont<s>_run.npz, uncompressed) holds
  run [C, T_total] float32       every continuous piece of the subject, each filtered alone (as the loaders do), end to end
  piece_start / piece_len / piece_session [P]
  the compile's own rows as a table on the pieces, so the old continuous_seconds windows come back bit-identical (legacy view):
    row_piece, row_off [N]       row i is run[:, piece_start + row_off + j] for j in [valid_start, valid_end), zero elsewhere
    valid_start, valid_end, session, labels [N], row_len (scalar T)   the kept rows, in the old cache's order and names
    drop_piece, drop_off, drop_vs, drop_ve   the rows the compile dropped as flat lines (dropout_keep)
The recording statistics (IO/dataset.py channel_stats, channel_cov, band / CMN spectra, CMN reference) read the legacy view, so they do not
depend on the window length. Windows of another length: a fixed grid from the start of each stretch of the pieces the kept rows cover."""
import numpy as np


def build_run(rows, valid_start, valid_end, session, labels, keep, pieces=None):
    """Compile side. rows [N, C, T] the compile's rows (filtered, re-zeroed outside [valid_start, valid_end), before dropping flat ones),
    keep [N] bool (dropout_keep), pieces = the loader's filtered continuous pieces in order (None: each row's real part is its own piece,
    a loader that returns unfiltered epochs) -> dict of arrays for np.savez. Every row is located in its piece and checked bit for bit."""
    N, C, T = rows.shape
    if pieces is None:
        pieces = [rows[i][:, valid_start[i]:valid_end[i]] for i in range(N)]
        loc = [(i, -int(valid_start[i])) for i in range(N)]
    else:
        pieces = [np.asarray(pc, np.float32) for pc in pieces]   # the old cache stored the rows as float32
        loc, p, last = [], 0, -1   # rows come in order: within a piece their starts never go back (a duplicated recording, PD_Rest
        for i in range(N):         # sub-152 ses-02 = ses-01, then lands in its own piece)
            a, b = int(valid_start[i]), int(valid_end[i]); real = rows[i][:, a:b]
            c, j = np.unravel_index(np.abs(real).argmax(), real.shape)   # the row's largest sample: few equal values in a piece
            for q in range(p, len(pieces)):
                cand = np.flatnonzero(pieces[q][c] == real[c, j]) - j    # candidate starts of the real part in piece q
                lo = last if q == p else 0
                hit = next((s for s in cand if lo <= s and s + (b - a) <= pieces[q].shape[1]
                            and np.array_equal(pieces[q][:, s:s + b - a], real)), None)
                if hit is not None:
                    loc.append((q, int(hit) - a)); p, last = q, int(hit)
                    break
            else:
                raise ValueError(f'row {i}: real part not found in pieces {p}..{len(pieces) - 1}')
    used = sorted({q for q, _ in loc}); new = {q: k for k, q in enumerate(used)}
    plen = np.array([pieces[q].shape[1] for q in used], np.int64); pstart = np.concatenate([[0], np.cumsum(plen)[:-1]]).astype(np.int64)
    psess = np.full(len(used), -1, np.int64)
    for (q, _), s in zip(loc, session):
        assert psess[new[q]] in (-1, s), f'piece {q}: rows from two sessions'
        psess[new[q]] = s
    rp = np.array([new[q] for q, _ in loc], np.int64); ro = np.array([o for _, o in loc], np.int64)
    k = np.asarray(keep, bool)
    return {'run': np.concatenate([pieces[q] for q in used], 1).astype(np.float32), 'piece_start': pstart, 'piece_len': plen,
            'piece_session': psess, 'row_piece': rp[k], 'row_off': ro[k], 'valid_start': np.asarray(valid_start, np.int64)[k],
            'valid_end': np.asarray(valid_end, np.int64)[k], 'session': np.asarray(session, np.int64)[k],
            'labels': np.asarray(labels, np.int64)[k], 'row_len': np.int64(T), 'drop_piece': rp[~k], 'drop_off': ro[~k],
            'drop_vs': np.asarray(valid_start, np.int64)[~k], 'drop_ve': np.asarray(valid_end, np.int64)[~k]}


class Rows:
    """Lazy [n, C, win] rows on a run array: row i = zeros with run[:, src[i] + j] at j in [a[i], b[i]). Indexing with an int, a slice, an
    index array, or a tuple starting with one of those reads only the rows asked for; np.asarray reads all of them."""
    def __init__(self, run, src, a, b, win):
        self.run, self.src, self.a, self.b, self.win = run, np.asarray(src, np.int64), np.asarray(a, np.int64), np.asarray(b, np.int64), int(win)
        self.shape = (len(self.src), run.shape[0], self.win); self.ndim, self.dtype = 3, np.dtype(np.float32)

    def __len__(self):
        return len(self.src)

    def _read(self, idx):
        idx = np.arange(len(self))[idx]
        if idx.ndim == 0:
            return self._read(idx[None])[0]
        out = np.zeros((len(idx), self.shape[1], self.win), np.float32)
        for k, i in enumerate(idx):
            a, b, s = self.a[i], self.b[i], self.src[i]
            out[k, :, a:b] = self.run[:, s + a:s + b]
        return out

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return self._read(key[0])[(slice(None),) + key[1:]] if not np.isscalar(key[0]) else self._read(key[0])[key[1:]]
        return self._read(key)

    def __array__(self, dtype=None, copy=None):
        out = self._read(slice(None))
        return out if dtype is None else out.astype(dtype)


def legacy_rows(z, run):
    """The compile's own rows (kept ones), bit-identical to the old continuous_seconds cache."""
    return Rows(run, z['piece_start'][z['row_piece']] + z['row_off'], z['valid_start'], z['valid_end'], int(z['row_len']))


def grid_windows(z, run, win, min_real=0.5):
    """Windows of win samples -> (Rows, valid_end, session). Per piece, the stretches covered by the kept rows' real parts are cut on a fixed
    grid from each stretch's start; a leftover of at least min_real of a window is kept, zero-padded (cut_windows' rule)."""
    src, ve, ses = [], [], []
    for p, (s0, L, sp) in enumerate(zip(z['piece_start'], z['piece_len'], z['piece_session'])):
        good = np.zeros(int(L) + 1, np.int8)
        m = z['row_piece'] == p
        for o, a, b in zip(z['row_off'][m], z['valid_start'][m], z['valid_end'][m]):
            good[max(o + a, 0):min(o + b, L)] = 1
        edges = np.flatnonzero(np.diff(np.r_[0, good]))                      # good[L] = 0 closes the last stretch
        for a, b in zip(edges[::2], edges[1::2]):
            n, rem = divmod(int(b - a), win)
            starts = [a + k * win for k in range(n)] + ([a + n * win] if rem and rem >= np.ceil(min_real * win) else [])
            for st in starts:
                src.append(s0 + st); ve.append(min(win, b - st)); ses.append(sp)
    src, ve = np.array(src, np.int64), np.array(ve, np.int64)
    return Rows(run, src, np.zeros_like(src), ve, win), ve, np.array(ses, np.int64)


def _selfcheck():
    rng = np.random.default_rng(0); C, T = 3, 10
    pieces = [rng.normal(size=(C, 37)).astype(np.float32), rng.normal(size=(C, 8)).astype(np.float32), rng.normal(size=(C, 25)).astype(np.float32)]
    rows, vs, ve, ses = [], [], [], []
    for q, pc in enumerate(pieces):                                          # cut_windows(keep_short=True) per piece, as the BIDS loader
        n, rem = divmod(pc.shape[1], T)
        for k in range(n):
            rows.append(pc[:, k * T:(k + 1) * T]); vs.append(0); ve.append(T); ses.append(q // 2)
        if rem and (rem >= 5 or n == 0):
            w = np.zeros((C, T), np.float32); w[:, :rem] = pc[:, n * T:]; rows.append(w); vs.append(0); ve.append(rem); ses.append(q // 2)
    rows = np.stack(rows); keep = np.ones(len(rows), bool); keep[1] = False
    z = build_run(rows, np.array(vs), np.array(ve), np.array(ses), np.zeros(len(rows)), keep, pieces)
    L = legacy_rows(z, z['run'])
    assert np.array_equal(np.asarray(L), rows[keep]) and np.array_equal(L[[0, 2]], rows[keep][[0, 2]]) and L[:, [0, 2], :].shape == (keep.sum(), 2, T)
    W, wve, wses = grid_windows(z, z['run'], 20)
    # piece 0: good = [0, 10) and [20, 37) (row 1 dropped) -> 10 (= half, kept) and 17; piece 1: 8 < 10 none; piece 2: [0, 25) -> 20, then 5 no
    assert wve.tolist() == [10, 17, 20] and wses.tolist() == [0, 0, 1], (wve, wses)
    assert np.array_equal(W[0][:, :10], pieces[0][:, :10]) and not W[0][:, 10:].any()
    assert np.array_equal(W[1][:, :17], pieces[0][:, 20:37]) and np.array_equal(W[2], pieces[2][:, :20])
    zd = build_run(np.concatenate([rows, rows]), np.array(vs * 2), np.array(ve * 2), np.array(ses + [s + 2 for s in ses]),
                   np.zeros(2 * len(rows)), np.ones(2 * len(rows), bool), pieces + pieces)                  # a recording stored twice
    assert (np.diff(zd['row_piece']) >= 0).all() and zd['row_piece'].max() == 5   # the copy's rows go to the copy's pieces
    z2 = build_run(rows, np.array(vs), np.array(ve), np.array(ses), np.zeros(len(rows)), keep)   # unfiltered epochs: each row its own piece
    assert np.array_equal(np.asarray(legacy_rows(z2, z2['run'])), rows[keep])


if __name__ == '__main__':
    _selfcheck(); print('runcache selfcheck ok')
