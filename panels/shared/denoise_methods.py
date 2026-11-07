"""The denoising methods the noise_removal panels compare, applied to windows of one dataset: raw (nothing), ICLabel (the ICA artifact components removed: the reference by construction), backbone64
(the reconstruction, nothing removed), the multi-task filter, atom removal by each qlet's ICLabel class, ASR (cutoff 20 and 5) and ASR in the qlet space (cutoff 1.5)."""
import numpy as np
import torch

from panels.shared.task_filter.atom_asr import atom_asr
from panels.shared.task_filter.tests import _setup, asr_clean, iclabel_clean


def _np(v):
    return np.asarray(v.detach().cpu().numpy() if torch.is_tensor(v) else v, dtype=np.float64)


def build(tf, ds, atom_keep, shares, thr):
    """-> (channel names, apply). apply(x [N, C, T] float64, keep=None) -> {method: windows in x's units}; x is one recording's windows on a single scale (the backbone sees them z-scored per
    window and its output is scaled back). keep: filled with the ICLabel fit (ica, classes, ...)."""
    _, dst_c, sel, encode, _ = _setup(tf, ds); dec = tf.backbone.decode; cache = f'datas/finetune/{ds}/ica_cache'

    def apply(x, keep=None):
        T = x.shape[-1]; x32 = x.astype(np.float32) * 1e-5                                    # volts, what the mne tools expect (x is unit-spread)
        clean, _ = iclabel_clean(x32, dst_c, thr, keep, None, cache); sig = {'raw': x, 'ICLabel': clean.astype(np.float64) * 1e5}; parts = {}
        for i in range(0, len(x), 96):
            xc = x[i:i + 96]; s = xc.std((1, 2), keepdims=True); g = encode(xc / s, True); p = {'backbone64': dec(g[:, :, sel])[..., :T]}
            for q in shares:
                p[f'multi-task {q:g}'] = dec(torch.einsum('scd,bndsx->bncsx', tf.filt['filters'][q][:, sel], g))[..., :T]
            for n, m in atom_keep.items():
                p[n] = dec(g[:, :, sel] * m.view(1, 1, 1, -1, 1))[..., :T]
            if 'atoms -line' in atom_keep:
                ga, _ = atom_asr(g[:, :, sel], torch.arange(len(xc)), 1.5); p['ASR atoms 1.5'] = dec(ga)[..., :T]; p['ASR atoms 1.5 + atoms -line'] = dec(ga * atom_keep['atoms -line'].view(1, 1, 1, -1, 1))[..., :T]
            for k, v in p.items():
                parts.setdefault(k, []).append(_np(v) * s)
        sig.update({k: np.concatenate(v) for k, v in parts.items()})
        for c in (20, 5):
            sig['ASR' if c == 20 else f'ASR {c}'] = asr_clean(x32, x32, dst_c, c).astype(np.float64) * 1e5
        return sig
    return dst_c, apply
