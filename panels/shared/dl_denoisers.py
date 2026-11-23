"""Two outside deep-learning denoisers for comparison (2026-11-23, user: not IC-U-Net / ART, the same laboratory as ours), trained here on
EEGdenoiseNet (Zhang et al. 2021, MIT; single-channel 2 s segments at 256 Hz: 4514 clean EEG, 3400 EOG, 5598 EMG) with eye and muscle
artifacts mixed together, as DeepSeparator's own recipe: the first 3000 EEG and noise segments train, the next 400 test; every training
segment is a clean EEG plus one noise at a random SNR of -7 to 2 dB (10 shuffled pairings), and both are divided by the noisy segment's
standard deviation. No pretrained weights are published for either.
  DeepSeparator (Yu et al. 2022, github.com/ncclabsustech/DeepSeparator): the network as published (multi-kernel 1D convolutions, an
    embedding branch, a learned attention branch and a decoder; the artifact indicator 0 = return the brain signal); trained as published:
    Adam 1e-4, batch 1000, MSE, also on the bare artifacts (indicator 1) and bare EEG (indicator 0); best test loss kept.
  1D-ResCNN (Sun et al. 2020; EEGdenoiseNet's Complex_CNN): a 5-tap conv, three residual branches (kernels 3, 5, 7; two blocks each), a 1x1
    conv and a dense layer back to 512 samples; trained as in EEGdenoiseNet: RMSprop 5e-5, batch 40, MSE, 50 epochs, best test loss kept.
Applied per channel (both are single-channel): each window is resampled 200 -> 256 Hz, cut into 2 s segments at half overlap, each segment
divided by its own standard deviation, denoised, scaled back, overlap-added with a Hann weight and resampled to 200 Hz.
Check against the papers (2026-11-23; EEGdenoiseNet test segments, mean over the 10 SNRs -7..2 dB, RRMSE_t / RRMSE_s / CC): DeepSeparator
EOG 0.554 / 0.411 / 0.853, EMG 0.598 / 0.470 / 0.804 (paper 0.705 / 0.747 / 0.769 and 0.712 / 0.717 / 0.734); 1D-ResCNN EOG 0.612 / 0.457 / 0.790,
EMG 0.684 / 0.504 / 0.740 (EEGdenoiseNet 0.336 / 0.343 / 0.923 and 0.632 / 0.604 / 0.786). The EOG gap is the split: EEGdenoiseNet shuffles the
segments before splitting, so its test EEG shares subjects with training; on that split an EOG-only 1D-ResCNN here reaches 0.364 / 0.315 / 0.917
after 10 of its 30 epochs. The held-out split above (last segments) is kept, since the networks are applied to unseen recordings.
Weights: output/reference/dl_denoisers/<name>.pt (train: python -m panels.shared.dl_denoisers --data <EEGdenoiseNet data folder>)."""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

WEIGHTS = 'output/reference/dl_denoisers'
SEG, FS_NET, FS = 512, 256, 200


def _branch(cin):
    return nn.ModuleList([nn.Conv1d(cin, 5, k, padding=k // 2) for k in (3, 5, 11, 15)])


class DeepSeparator(nn.Module):
    """Yu et al. 2022, as published: three 4-layer stacks of 4 parallel kernels (5 channels each), squeezed to 1 channel."""
    def __init__(self):
        super().__init__()
        self.stacks = nn.ModuleList([nn.ModuleList([_branch(1), _branch(20), _branch(20), _branch(20)]) for _ in range(3)])
        self.squeeze = nn.ModuleList([nn.Conv1d(20, 1, 1) for _ in range(3)])

    def _stack(self, k, x):
        cat = lambda layer, v: torch.cat([c(v) for c in layer], 1)
        s = self.stacks[k]; h = torch.relu(cat(s[0], x)); skip = h
        h = torch.sigmoid(cat(s[1], h)); h = torch.sigmoid(cat(s[2], h)) + skip
        return self.squeeze[k](cat(s[3], h))[:, 0]

    def forward(self, x, indicator):                                     # x [B, T], indicator [B, 1]: 0 = brain, 1 = artifact
        emb = self._stack(0, x[:, None]); att = torch.sigmoid(self._stack(1, x[:, None]))
        return self._stack(2, (emb * torch.abs(indicator - att))[:, None])


class _Res(nn.Module):
    def __init__(self, k):
        super().__init__()
        c = lambda a, b: [nn.Conv1d(a, b, k, padding=k // 2), nn.BatchNorm1d(b), nn.ReLU()]
        self.f = nn.Sequential(*c(32, 32), *c(32, 16), *c(16, 32))

    def forward(self, x):
        return self.f(x) + x


class ResCNN(nn.Module):
    """Sun et al. 2020 1D-ResCNN, EEGdenoiseNet's Complex_CNN."""
    def __init__(self, n=SEG):
        super().__init__()
        self.head = nn.Sequential(nn.Conv1d(1, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU())
        self.branches = nn.ModuleList([nn.Sequential(_Res(k), _Res(k)) for k in (3, 5, 7)])
        self.tail = nn.Sequential(nn.Conv1d(96, 32, 1), nn.BatchNorm1d(32), nn.ReLU(), nn.Flatten(), nn.Linear(32 * n, n))

    def forward(self, x, indicator=None):
        h = self.head(x[:, None])
        return self.tail(torch.cat([b(h) for b in self.branches], 1))


NETS = {'DeepSeparator': DeepSeparator, '1D-ResCNN': ResCNN}


def mix(eeg, noise, pairings, rng, snr=None):
    """EEGdenoiseNet mixing: clean + noise scaled to an SNR (dB; random -7..2 if None), both divided by the noisy std -> (noisy, clean)."""
    e = np.concatenate([eeg[rng.permutation(len(eeg))] for _ in range(pairings)]); n = np.concatenate([noise[rng.permutation(len(noise))][:len(eeg)] for _ in range(pairings)])
    db = rng.uniform(-7, 2, len(e)) if snr is None else np.full(len(e), snr)
    rms = lambda a: np.sqrt((a ** 2).mean(1, keepdims=True))
    y = e + n * rms(e) / (rms(n) * 10 ** (0.1 * db[:, None])); sd = y.std(1, keepdims=True)
    return (y / sd).astype(np.float32), (e / sd).astype(np.float32)


def train(name, data, out=WEIGHTS, seed=0):
    eeg, eog, emg = (np.load(os.path.join(data, f'{k}_all_epochs.npy'), allow_pickle=False) for k in ('EEG', 'EOG', 'EMG'))
    rng = np.random.default_rng(seed); torch.manual_seed(seed); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tr = [mix(eeg[:3000], z[:3000], 10, rng) for z in (eog, emg)]; te = [mix(eeg[3000:3400], z[3000:3400], 1, rng) for z in (eog, emg)]
    X = np.concatenate([t[0] for t in tr]); Y = np.concatenate([t[1] for t in tr]); I = np.zeros(len(X), np.float32)
    if name == 'DeepSeparator':                                          # its recipe: also the bare artifacts (indicator 1) and the bare EEG
        art = np.concatenate([(z - z.mean(0)) / z.std(0) for z in (eog, emg)]).astype(np.float32); cl = Y
        X = np.concatenate([X, art, cl]); Y = np.concatenate([Y, art, cl]); I = np.concatenate([I, np.ones(len(art), np.float32), np.zeros(len(cl), np.float32)])
    Xt = torch.from_numpy(np.concatenate([t[0] for t in te])).to(dev); Yt = torch.from_numpy(np.concatenate([t[1] for t in te])).to(dev)
    net = NETS[name]().to(dev)
    opt, bs, epochs = ((torch.optim.Adam(net.parameters(), 1e-4), 1000, 300) if name == 'DeepSeparator' else (torch.optim.RMSprop(net.parameters(), 5e-5, alpha=0.9), 40, 50))
    X, Y, I = (torch.from_numpy(a) for a in (X, Y, I)); best = np.inf; os.makedirs(out, exist_ok=True)
    for ep in range(epochs):
        net.train(); p = torch.randperm(len(X))
        for k in range(0, len(X), bs):
            j = p[k:k + bs]; opt.zero_grad()
            loss = ((net(X[j].to(dev), I[j, None].to(dev)) - Y[j].to(dev)) ** 2).mean(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            tl = float(np.mean([((net(Xt[k:k + 1000], torch.zeros(len(Xt[k:k + 1000]), 1, device=dev)) - Yt[k:k + 1000]) ** 2).mean().item() for k in range(0, len(Xt), 1000)]))
        if tl < best:
            best = tl; torch.save(net.state_dict(), os.path.join(out, f'{name}.pt'))
        print(f'{name} epoch {ep + 1}: train {loss.item():.4f} test {tl:.4f} (best {best:.4f})', flush=True)
    return best


_NET = {}


def denoise(name, x):
    """x [N, C, T] at 200 Hz -> the network's output, channel by channel (2 s segments at 256 Hz, half overlap, Hann overlap-add)."""
    from scipy.signal import resample_poly
    if name not in _NET:
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'; net = NETS[name]()
        net.load_state_dict(torch.load(os.path.join(WEIGHTS, f'{name}.pt'), map_location=dev)); _NET[name] = (net.to(dev).eval(), dev)
    net, dev = _NET[name]
    N, C, T = x.shape; u = resample_poly(x.reshape(N * C, T), 32, 25, axis=-1); L = u.shape[-1]
    starts = sorted({*range(0, max(L - SEG, 0) + 1, SEG // 2), max(L - SEG, 0)}); pad = max(SEG - L, 0); u = np.pad(u, ((0, 0), (0, pad)))
    seg = np.stack([u[:, s:s + SEG] for s in starts], 1).reshape(-1, SEG); sd = seg.std(1, keepdims=True) + 1e-12
    with torch.no_grad():
        o = np.concatenate([net(torch.from_numpy((seg[k:k + 2048] / sd[k:k + 2048]).astype(np.float32)).to(dev), torch.zeros(len(seg[k:k + 2048]), 1, device=dev)).cpu().numpy()
                            for k in range(0, len(seg), 2048)]) * sd
    o = o.reshape(N * C, len(starts), SEG); w = np.hanning(SEG + 2)[1:-1]; acc = np.zeros_like(u); wt = np.zeros(u.shape[-1])
    for i, s in enumerate(starts):
        acc[:, s:s + SEG] += o[:, i] * w; wt[s:s + SEG] += w
    out = resample_poly((acc / wt)[:, :L], 25, 32, axis=-1)[:, :T]
    return out.reshape(N, C, -1).astype(np.float64)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--net', nargs='+', default=list(NETS)); a = ap.parse_args()
    for n in a.net:
        print(n, 'best test MSE', train(n, a.data))
