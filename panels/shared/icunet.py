"""IC-U-Net (Chuang et al., NeuroImage 2022; github.com/roseDwayane/AIEEG, no licence stated) as a denoising method, for the user's own comparison
(user 2026-12-01: not for the official submission). The network takes 30 fixed channels at 256 Hz in 1024-sample (4 s) chunks, each chunk
divided by one standard deviation over all its channels and samples.
Adapter: the window's channels are matched to the 30 by name (T3/T4/T5/T6 = T7/T8/P7/P8); a missing one of the 30 is the inverse-squared-
distance mean of its 4 nearest present channels (10-10 template positions); fewer than 15 of the 30 present (e.g. CHB-MIT's bipolar
derivations) -> the method does not apply (None). Each 5 s window: 200 -> 256 Hz, two chunks (start 0 and the last 1024 samples) cross-faded
linearly over their overlap, each scaled back by its own standard deviation (the published code drops a tail shorter than 1024 and multiplies
by int(std), which is 0 under 1), back to 200 Hz. Output: the present channels among the 30 are replaced by the network's output, every other
channel passes through unchanged. The published 1-50 Hz band-pass (a causal FIR) is kept as part of the method, zero-phase here (4th-order
Butterworth, sosfiltfilt) so nothing shifts in time: the output has no power above 50 Hz. Checked on the repo's sampledata.csv: the network keeps
0.22 of the (filtered) power with correlation 0.90 after the filter, 0.78 without it, so the shrinkage is the network's, not the adapter's.
Weights: output/reference/icunet/icunet_state_dict.pt (the repo's model/ICUNet/modelsave/checkpoint.pth.tar, state dict only, loaded with
weights_only); the network class: output/reference/icunet/repo/model/cumbersome_model2.py UNet1(30, 30)."""
import importlib.util
import os

import numpy as np
import torch

ROOT = 'output/reference/icunet'
ORDER = ('FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'FT7', 'FC3', 'FCZ', 'FC4', 'FT8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'TP7', 'CP3', 'CPZ', 'CP4', 'TP8',
         'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'OZ', 'O2')                    # repo image/channel_location.JPG
ALIAS = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6'}
POS_NAME = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}            # 10-10 names for the template positions
SEG = 1024
_NET = {}


def net():
    if 'n' not in _NET:
        spec = importlib.util.spec_from_file_location('icunet_model', os.path.join(ROOT, 'repo/model/cumbersome_model2.py'))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        n = mod.UNet1(n_channels=30, n_classes=30); n.load_state_dict(torch.load(os.path.join(ROOT, 'icunet_state_dict.pt'), map_location='cpu', weights_only=True))
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'; _NET['n'] = (n.to(dev).eval(), dev)
    return _NET['n']


def mapping(chans):
    """-> (M [30, C] that builds the 30 channels from the window's, idx [30] the window channel of each of the 30 or -1), or None."""
    from panels.shared.synth import POS
    up = [ALIAS.get(c.upper(), c.upper()) for c in chans]; idx = np.array([up.index(o) if o in up else -1 for o in ORDER])
    if (idx >= 0).sum() < 15:
        return None
    M = np.zeros((30, len(chans))); have = np.flatnonzero(idx >= 0)
    for i in have:
        M[i, idx[i]] = 1
    hp = np.array([POS[POS_NAME.get(ORDER[i], ORDER[i])] for i in have])
    for i in np.flatnonzero(idx < 0):
        d = np.linalg.norm(hp - np.array(POS[POS_NAME.get(ORDER[i], ORDER[i])]), axis=1); j = np.argsort(d)[:4]; w = 1 / np.maximum(d[j], 1e-9) ** 2
        M[i, idx[have[j]]] = w / w.sum()
    return M, idx


def denoise(x, chans):
    """x [N, C, T] at 200 Hz, channel names -> the denoised windows, or None when the montage does not fit."""
    from scipy.signal import butter, resample_poly, sosfiltfilt
    mp = mapping(chans)
    if mp is None:
        return None
    M, idx = mp; n, dev = net(); N, C, T = x.shape
    bp = butter(4, [1, 50], btype='band', fs=200, output='sos')
    u = resample_poly(sosfiltfilt(bp, np.einsum('oc,nct->not', M, x), axis=-1), 32, 25, axis=-1); L = u.shape[-1]
    starts = [0] if L <= SEG else [0, L - SEG]; u = np.pad(u, ((0, 0), (0, 0), (0, max(SEG - L, 0))))
    acc = np.zeros_like(u); wt = np.zeros(u.shape[-1])
    for s in starts:
        seg = u[..., s:s + SEG]; mu = seg.mean((1, 2), keepdims=True); sd = seg.std((1, 2), keepdims=True) + 1e-12
        with torch.no_grad():
            o = np.concatenate([n(torch.from_numpy(((seg[k:k + 64] - mu[k:k + 64]) / sd[k:k + 64]).astype(np.float32)).to(dev)).cpu().numpy() for k in range(0, N, 64)])
        o = o * sd + mu
        w = np.ones(SEG)
        if len(starts) == 2:                                             # linear cross-fade over the overlap of the two chunks
            ov = SEG - (L - SEG)
            if s == 0:
                w[SEG - ov:] = np.linspace(1, 0, ov)
            else:
                w[:ov] = np.linspace(0, 1, ov)
        acc[..., s:s + SEG] += o * w; wt[s:s + SEG] += w
    y = resample_poly((acc / np.maximum(wt, 1e-12))[..., :L], 25, 32, axis=-1)[..., :T]
    out = x.astype(np.float64).copy()
    for i in np.flatnonzero(idx >= 0):
        out[:, idx[i]] = y[:, i]
    return out


if __name__ == '__main__':                                               # self-check: shapes, a passthrough channel, a montage that does not fit
    rng = np.random.default_rng(0); ch = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 'Fz', 'Cz', 'Pz', 'X1']
    x = rng.standard_normal((3, len(ch), 1000)); y = denoise(x, ch)
    assert y.shape == x.shape and np.allclose(y[:, -1], x[:, -1]) and not np.allclose(y[:, 0], x[:, 0])
    assert denoise(x, ['FP1-F7', 'F7-T7'] * 10) is None
    print('icunet self-check ok', float(np.corrcoef(y[:, 0].ravel(), x[:, 0].ravel())[0, 1]))
