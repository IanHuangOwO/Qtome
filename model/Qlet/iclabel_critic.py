"""ICLabel as a frozen, differentiable critic of a component (a channel map + its time course), for the class slots of
docs/notes/cards/2026-11-24-class-slots-iclabel-critic.md. No ICA is fitted: the map and the activation come from the model.

The three ICLabel features are mne_icalabel 0.9.0's (iclabel/features.py) ported to torch for one 5 s window at 200 Hz:
  topo     _eeg_topoplot: the map, average-referenced here, interpolated onto 32 x 32 (`_topoplotFast` is linear in the
           values, so one fixed [1024, C] matrix per channel layout, built by pushing unit vectors through it), NaN outside the head
           -> 0, divided by its max |value|;
  psd      _eeg_rpsd: 1 s Hamming segments at half overlap (9 in 5 s), |FFT|^2 at 1-100 Hz, median over segments, 20 log10,
           the 50 / 60 Hz notch undo, divided by its max |value|;
  autocorr _eeg_autocorr (the path ICLabel takes at <= 5 s): FFT autocorrelation to 1 s lag, normalised by lag 0, resampled
           200 -> 100 Hz (resample_poly as a fixed matrix), lags 1..100.
All three times 0.99, then ICLabel's 4-fold input (topo, -topo, mirrored, -mirrored; averaged by the network).
The psd is not scale-free (dB, then max-normalised): activations are given in the unit of ICA activations (microvolts)."""
from importlib.resources import files

import numpy as np
import torch
import torch.nn as nn

CLASSES = ('brain', 'muscle', 'eye', 'heart', 'line_noise', 'channel_noise', 'other')   # ICLabelNet output order
FS = 200
WIN = 1000                                                                           # 5 s


def _topo_matrix(xyz):
    """xyz [C, 3] head-frame positions (m) -> [1024, C] float64 interpolation matrix (row-major 32 x 32, outside head = 0)."""
    import mne
    from mne_icalabel.iclabel._utils import _mne_to_eeglab_locs
    from mne_icalabel.iclabel.features import _topoplotFast
    names = [f'c{i}' for i in range(len(xyz))]
    info = mne.create_info(names, FS, 'eeg')
    raw = mne.io.RawArray(np.zeros((len(names), 1)), info, verbose='ERROR')
    raw.set_montage(mne.channels.make_dig_montage(dict(zip(names, np.asarray(xyz, float))), coord_frame='head'), verbose='ERROR')
    rd, th = _mne_to_eeglab_locs(raw, names)
    th = np.pi / 180 * th
    cols = []
    for i in range(len(names)):
        v = np.zeros(len(names)); v[i] = 1.0
        cols.append(np.nan_to_num(_topoplotFast(v, rd.copy(), th.copy())).reshape(-1))
    return np.stack(cols, 1)


def _resample_matrix(n_in=FS + 1):
    """[101, n_in]: mne_icalabel's _resample (resample_poly up 100 / down fs) as a matrix, so autocorr stays differentiable."""
    from scipy.signal import resample_poly
    down = FS
    if 101 < n_in * 100 / down:
        down += 1
    return resample_poly(np.eye(n_in), 100, down, axis=0)


class ICLabelCritic(nn.Module):
    """probs(map [n, C], act [n, T=1000], xyz [C, 3]) -> [n, 7] ICLabel class probabilities. Frozen network; gradients flow
    to map and act. One channel layout per call (the training batches are one montage each)."""

    def __init__(self):
        super().__init__()
        from mne_icalabel.iclabel.network.torch import ICLabelNet
        self.net = ICLabelNet()
        self.net.load_state_dict(torch.load(files('mne_icalabel.iclabel.network') / 'assets' / 'ICLabelNet.pt', weights_only=True))
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.register_buffer('hamming', torch.from_numpy(np.hamming(FS)).float(), persistent=False)
        self.register_buffer('resamp', torch.from_numpy(_resample_matrix()).float(), persistent=False)
        self._topo = {}

    def train(self, mode=True):                                                     # the network stays in eval mode
        super().train(mode)
        self.net.eval()
        return self

    def topo_matrix(self, xyz):
        key = np.round(np.asarray(xyz, np.float64), 6).tobytes()
        if key not in self._topo:
            self._topo[key] = torch.from_numpy(_topo_matrix(xyz)).float()
        return self._topo[key]

    def topo(self, maps, xyz):
        m = maps - maps.mean(1, keepdim=True)                                         # average reference (ICLabel's)
        t = m @ self.topo_matrix(xyz).to(maps.device).T                                # [n, 1024]
        t = t / t.abs().amax(1, keepdim=True).clamp_min(1e-12)
        return (0.99 * t).reshape(-1, 1, 32, 32)

    def psd(self, act):
        n_seg = (act.shape[1] - FS) // (FS // 2) + 1                                   # 9 in 5 s
        seg = torch.stack([act[:, k * FS // 2: k * FS // 2 + FS] for k in range(n_seg)], 1) * self.hamming   # [n, S, 200]
        p = torch.fft.fft(seg, FS, dim=-1)
        p = (p.real ** 2 + p.imag ** 2)[..., 1:101] * 2 / (FS * (self.hamming ** 2).sum())
        p = torch.cat([p[..., :-1], p[..., -1:] / 2], -1)                               # nfreqs == nyquist: last bin halved
        p = 20 * torch.log10(p.median(1).values.clamp_min(1e-30))                     # [n, 100]
        for li in (49, 59):                                                            # undo a notch at 50 / 60 Hz
            around = p[:, [li - 1, li + 1]]
            notch = ((around - p[:, li:li + 1]) > 5).all(1)
            p = torch.cat([p[:, :li], torch.where(notch, around.mean(1), p[:, li])[:, None], p[:, li + 1:]], 1)
        p = p / p.abs().amax(1, keepdim=True).clamp_min(1e-12)
        return (0.99 * p).reshape(-1, 1, 1, 100)

    def autocorr(self, act):
        T = act.shape[1]
        nfft = 1 << (2 * T - 2).bit_length()
        f = torch.fft.rfft(act, nfft, dim=-1)
        c = torch.fft.irfft(f.real ** 2 + f.imag ** 2, nfft, dim=-1)[:, :FS + 1]
        c = c / c[:, :1].clamp_min(1e-30)
        r = c @ self.resamp.T                                                          # [n, 101]
        return (0.99 * r[:, 1:]).reshape(-1, 1, 1, 100)

    def forward(self, maps, act, xyz):
        t, p, a = self.topo(maps, xyz), self.psd(act), self.autocorr(act)
        imgs = torch.cat([t, -t, t.flip(-1), -t.flip(-1)], 0)                          # _format_input: component axis blocks
        return self.net(imgs, p.repeat(4, 1, 1, 1), a.repeat(4, 1, 1, 1)).reshape(-1, 7)
