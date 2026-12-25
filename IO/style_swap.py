"""The full style swap (cards 2026-12-22-split-style-swap, 2026-12-22-split-v17-style-swap-training): a window moved to a donor recording's
per-band channel covariance (complex, so the lags between electrodes too) and 1 Hz spectrum, from the two recordings' complex cross-spectra."""
import numpy as np

from IO.channels import idw_matrix

BANDS = ((0.5, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45), (45, 95))   # = model/Split/finetune/feature_cache.py BAND_EDGES
N_BINS = 96                                                                     # 1 Hz bins 0-95, as IO/dataset.py channel_xspec
BAND_BINS = tuple(slice(int(np.ceil(lo)), int(np.ceil(hi))) for lo, hi in BANDS)
ROT_BANDS = ((1, 13), (13, 30), (30, 45))                                         # the burst covariance's bands (IO/dataset.py burst_xspec), Hz
SAME_M = 0.01                                                                    # an electrode within 1 cm is the same site


def _power(M, p):
    e, V = np.linalg.eigh(M); return (V * np.clip(e, 1e-10 * e.max(), None) ** p) @ V.conj().T


def _shrink(C, a=0.05):
    return (1 - a) * C + a * np.trace(C).real / len(C) * np.eye(len(C))


def _transport(Co, Cd):
    """The Hermitian A with A Co A = Cd (the optimal-transport map: the smallest change that gives the donor's covariance)."""
    a, b = _power(Co, 0.5), _power(Co, -0.5)
    return b @ _power(a @ Cd @ a, 0.5) @ b


def _transport_bins(So, Sd, shrink):
    """_transport for every 1 Hz bin at once [F, k, k], each covariance at mean power 1 (the electrode gain in swap_maps sets the power)."""
    k = So.shape[-1]; H = lambda A: A.conj().transpose(0, 2, 1)
    unit = lambda S: (1 - shrink) * S / np.maximum(np.einsum('fcc->f', S).real / k, 1e-30)[:, None, None] + shrink * np.eye(k)
    e, V = np.linalg.eigh(unit(So)); e = np.maximum(e, 1e-10 * e[:, -1:])[:, None] ** 0.5; F = V * e                       # F F^H = So
    w, U = np.linalg.eigh(H(F) @ unit(Sd) @ F); K = (V / e) @ (U * np.maximum(w, 1e-10 * w[:, -1:])[:, None] ** 0.25)       # F^-H (F^H Sd F)^1/2 F^-1, the same map in 4 products
    return K @ H(K)


def _turn_bins(M, So, Sd, Do, Dd, shrink, steps=20):
    """M (bins 1-94, from _transport_bins) plus the donor's rotation: in the white frame, the orthogonal matrix that turns the original's burst covariance Do [45, k, k] onto the
    donor's Dd, going up from the identity (as model/Split/band_map.py turn_onto). The covariance stays the donor's: W^-1 Q W M."""
    k = So.shape[-1]; H = lambda A: A.conj().transpose(0, 2, 1); p = lambda S: np.maximum(np.einsum('fcc->f', S).real / k, 1e-30)[:, None, None]
    e, V = np.linalg.eigh((1 - shrink) * Sd / p(Sd) + shrink * np.eye(k)); e = np.maximum(e, 1e-10 * e[:, -1:])[:, None] ** 0.5; W, back = (V / e) @ H(V), (V * e) @ H(V)

    def unit(A):                                                           # traceless, norm 1, shifted to be positive so that every step goes up
        A = np.stack([A[a - 1:b - 1].sum(0).real for a, b in ROT_BANDS]); A = (A + A.transpose(0, 2, 1)) / 2; A = A - np.einsum('bcc->b', A)[:, None, None] / k * np.eye(k)
        A = A / np.maximum(np.linalg.norm(A, axis=(1, 2)), 1e-12)[:, None, None]; return A + (1e-3 - np.linalg.eigvalsh(A)[:, :1, None]) * np.eye(k)
    T = W[:44] @ M[:44]; A, B = unit(T @ (Do[1:45] / p(So)[:44]) @ H(T)), unit(W[:44] @ (Dd[1:45] / p(Sd)[:44]) @ W[:44]); Q = np.eye(k)
    for _ in range(steps):
        U, _, Vh = np.linalg.svd((B @ Q @ A).sum(0)); Q = U @ Vh
    return back @ Q @ W @ M


def swap_maps(So, Sd, shrink=0.05, bins='band', burst=None):
    """So, Sd [96, k, k] complex -> M [96, k, k]: M_f x_f has the donor's band covariances, then its 1 Hz power per electrode.
    Directions weaker than `shrink` keep much of the original's pattern (card 2026-12-23-split-v20-shrinkage).
    bins '1hz': the donor's covariance in every 1 Hz bin (card 2026-12-24-split-v21-1hz-rotation); burst (Do, Dd): then also the donor's rotation, from the two burst covariances (v21g)."""
    assert burst is None or bins == '1hz', "the donor's rotation needs swap_bins '1hz'"
    M = np.empty_like(So)
    if bins == '1hz':
        M[1:95] = _transport_bins(So[1:95], Sd[1:95], shrink)
        if burst is not None:
            M[1:95] = _turn_bins(M[1:95], So[1:95], Sd[1:95], *burst, shrink)
    elif bins == 'band':
        for b in BAND_BINS:
            M[b] = _transport(_shrink(So[b].sum(0), shrink), _shrink(Sd[b].sum(0), shrink))
    else:
        raise ValueError(f"swap_bins {bins!r}: 'band' or '1hz'")
    M[0], M[95] = M[1], M[94]
    P = np.einsum('fij,fij->fi', M @ So, M.conj()).real
    g = np.sqrt(np.clip(np.einsum('fcc->fc', Sd).real / np.clip(P, 1e-30, None), 1e-3, 1e3)); g[0] = g[1]
    return g[..., None] * M


def bin_of(T, fs):
    return np.clip(np.round(np.fft.rfftfreq(T, 1 / fs)).astype(int), 0, N_BINS - 1)


def apply_maps(x, M, fs):
    """x [k, T] -> the same window through M, bin by bin."""
    T = x.shape[-1]
    return np.fft.irfft(np.einsum('fij,jf->if', M[bin_of(T, fs)], np.fft.rfft(x, axis=-1)), n=T, axis=-1)


def donor_on(Sd, co_d, co):
    """The donor's cross-spectrum at the original's electrodes co [k, 3]: its own electrode within 1 cm, else its inverse-distance mean."""
    D = np.linalg.norm(co[:, None] - co_d[None], axis=-1); G = idw_matrix(co_d, co); near = D.min(1) < SAME_M
    G[near] = np.eye(len(co_d))[D[near].argmin(1)]
    return G @ Sd @ G.T


def unit_power(S):
    """Mean electrode power 1 over 1-95 Hz, so recordings are on one scale."""
    return S / max(np.einsum('fcc->', S[1:]).real / S.shape[1], 1e-30)


def _selfcheck():
    rng = np.random.default_rng(0); k, fs, T = 5, 200, 1000
    def spec(seed):
        r = np.random.default_rng(seed); A = r.normal(size=(96, k, k + 2)) + 1j * r.normal(size=(96, k, k + 2)); return unit_power(A @ A.conj().transpose(0, 2, 1))
    So, Sd = spec(1), spec(2); M = swap_maps(So, Sd); S2 = M @ So @ M.conj().transpose(0, 2, 1)
    assert np.allclose(np.einsum('fcc->fc', S2).real[1:95], np.einsum('fcc->fc', Sd).real[1:95], rtol=1e-6)          # the donor's spectrum exactly
    M1 = swap_maps(So, Sd, 1e-6, '1hz'); S2 = M1 @ So @ M1.conj().transpose(0, 2, 1); assert np.allclose(S2[1:95], Sd[1:95], atol=1e-4) and np.allclose(swap_maps(So, So, 1e-3, '1hz'), np.eye(k), atol=1e-6)   # the donor's covariance in every bin
    r2 = np.random.default_rng(1); K = r2.normal(size=(k, k)) * 0.05; R = np.linalg.svd(np.eye(k) + K - K.T); R = R[0] @ R[2]; D = r2.normal(size=(3, k, k)); D = np.repeat(D + D.transpose(0, 2, 1), [13, 17, 15], 0)      # v21g: a white donor whose bursts are the original's, turned by R
    I_ = np.repeat(np.eye(k)[None] + 0j, 96, 0); M2 = swap_maps(I_, I_, 1e-6, '1hz', (D, R @ D @ R.T)); assert np.abs(M2[20] - R).max() < 0.3 * np.abs(R - np.eye(k)).max() and np.allclose(swap_maps(So, So, 1e-3, '1hz', (D, D)), np.eye(k), atol=1e-6)
    Do, Dd = (A @ A.conj().transpose(0, 2, 1) for A in (r2.normal(size=(2, 45, k, 3)) + 0j)); M2 = swap_maps(So, Sd, 1e-6, '1hz', (Do, Dd)); assert np.allclose((M2 @ So @ M2.conj().transpose(0, 2, 1))[1:95], Sd[1:95], atol=1e-4) and np.abs(M2 - M1).max() > 0.05   # still the donor's covariance
    Q = np.linalg.qr(rng.normal(size=(k, k)))[0]; q = Q[:, 0]; Co, Cd = (Q * [w, 1, 1, 1, 1] @ Q.T for w in (1e-3, 1e-2))   # one weak direction, 10x stronger in the donor
    got = [(lambda A: q @ A @ Co @ A.conj().T @ q)(_transport(_shrink(Co, a), _shrink(Cd, a))).real / 1e-2 for a in (0.05, 1e-3)]; assert got[0] < 0.2 and got[1] > 0.5   # 1 = the donor's: the shrinkage decides
    I = swap_maps(So, So); assert np.allclose(I, np.eye(k), atol=1e-6)                                             # donor = original: nothing changes
    x = rng.normal(size=(k, T)); assert np.allclose(apply_maps(x, I, fs), x, atol=1e-6)
    co = rng.normal(size=(7, 3)); p = np.array([3, 0, 6]); assert np.allclose(donor_on(spec(3)[:, :5, :5], co[:5], co[[3, 0]]), spec(3)[:, [3, 0]][:, :, [3, 0]])


if __name__ == '__main__':
    _selfcheck(); print('style swap OK')
