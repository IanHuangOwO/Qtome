"""Model-free references and the one-forward helper that backbone_eval and mask_response share: inverse-distance interpolation (hidden channels),
linear and least-squares AR interpolation (time holes), and run_model (one forward on a device, the reconstruction back on the CPU)."""
import numpy as np
import torch

from model.Choir.patches import overlap_add_patches


def idw_predict(x, coords, visible_ch, k=4):
    """x [C, N, L]; predict every channel from the k nearest visible channels (1/d^2)."""
    vis = visible_ch.nonzero().flatten()
    if len(vis) == 0:
        return torch.zeros_like(x)
    d = torch.cdist(coords, coords[vis]).clamp_min(1e-3)                 # [C, V]
    k = min(k, len(vis))
    dk, ik = d.topk(k, dim=1, largest=False)
    w = 1.0 / dk.pow(2); w = w / w.sum(1, keepdim=True)                   # [C, k]
    return torch.einsum('ck,cknl->cnl', w, x[vis][ik])


def idw_patch_predict(x, coords, valid, m, k=4):
    """Per patch, inverse-distance interpolation from the channels visible in that patch (token masks hide different channels
    in each patch). x [C, N, L], valid [C] bool, m [C, N] bool masked."""
    out = x.clone()
    for n in range(x.shape[1]):
        if m[:, n].any():
            out[:, n] = idw_predict(x[:, n:n + 1], coords, valid & ~m[:, n], k)[:, 0]
    return out


def linear_time_predict(x, m, stride):
    """Overlap-add the visible patches to a signal, linearly interpolate the samples no visible
    patch covers, slice back into patches. x, m: [C, N, L] / [C, N]."""
    C, N, L = x.shape
    sig = overlap_add_patches(x[None], stride)[0]                          # [C, T]
    cover = overlap_add_patches((~m)[None, :, :, None].float().expand(1, C, N, L), stride)[0] > 1e-6
    out = sig.clone()
    t = np.arange(sig.shape[1])
    for c in range(C):
        hid = ~cover[c]
        if hid.any() and (~hid).any():
            out[c, hid] = torch.from_numpy(np.interp(t[hid.numpy()], t[~hid.numpy()], sig[c, ~hid].numpy())).float()
    idx = torch.arange(N)[:, None] * stride + torch.arange(L)[None, :]
    return out[:, idx]                                                    # [C, N, L]


def ar_time_predict(x, m, stride, order=32):
    """The linear reference for a time hole: per channel, fit an AR(order) model on the visible samples
    of this window and fill the hidden ones with the values that minimise its prediction residual
    given both sides (least-squares AR interpolation, Janssen et al. 1986). Unlike the straight line it
    continues rhythms. Falls back to the straight line where too few samples are visible to fit.
    x, m: [C, N, L] / [C, N]."""
    C, N, L = x.shape
    sig = overlap_add_patches(x[None], stride)[0].double().numpy()         # [C, T]
    cover = (overlap_add_patches((~m)[None, :, :, None].float().expand(1, C, N, L), stride)[0] > 1e-6).numpy()
    out = overlap_add_patches(linear_time_predict(x, m, stride)[None], stride)[0].double().numpy()
    T, p = sig.shape[1], order
    lag = np.arange(p + 1)
    for c in range(C):
        hid = ~cover[c]
        if not hid.any() or not sig[c].any():
            continue
        rows = np.arange(p, T)
        touch = hid[rows[:, None] - lag[None, :]]                          # [T - p, p + 1]: sample t - k hidden
        fit = rows[~touch.any(1)]
        var = sig[c][cover[c]].var()
        if len(fit) < 4 * p or var < 1e-10:                                 # too little to fit, or a flat channel
            continue
        X = sig[c][fit[:, None] - lag[None, 1:]]
        coef = np.linalg.lstsq(X.T @ X + 1e-3 * len(fit) * var * np.eye(p), X.T @ sig[c][fit], rcond=None)[0]
        use = rows[touch.any(1)]
        A = np.zeros((len(use), T))
        A[np.arange(len(use))[:, None], use[:, None] - lag[None, :]] = np.concatenate([[1.0], -coef])[None, :]
        # Residuals alone leave a hole at the window edge to an unstable backward recursion; the weak prior
        # x ~ N(0, var) (rows scaled by the innovation std) bounds it and shrinks unpredictable samples to 0.
        Ah = A[:, hid]
        innov = max(float(np.mean((sig[c][fit] - X @ coef) ** 2)), 1e-6 * var)
        out[c, hid] = np.linalg.solve(Ah.T @ Ah + innov / var * np.eye(Ah.shape[1]), -Ah.T @ (A[:, ~hid] @ sig[c, ~hid]))
    idx = torch.arange(N)[:, None] * stride + torch.arange(L)[None, :]
    return torch.from_numpy(out).float()[:, idx]                           # [C, N, L]


def run_model(model, device, x, coords, t, **kw):
    """One forward on `device`; the output's recon comes back on the CPU, where the scoring runs."""
    kw = {k: v.to(device) if torch.is_tensor(v) else v for k, v in kw.items()}
    out = model(x.to(device), coords.to(device), None if t is None else t.to(device), **kw)
    out.recon = out.recon.cpu()
    return out
