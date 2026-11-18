"""The denoising methods the denoiser_ica panels compare, applied to windows of one dataset: raw (nothing), ICLabel (the ICA artifact components removed: the reference by construction), backbone64
(the reconstruction, nothing removed), atom removal by each qlet's ICLabel class read on the recording's own windows, and ASR (cutoff 5)."""
import types

import numpy as np
import torch

from model.Qlet.patches import overlap_add_patches
from panels.shared import methods as registry
from panels.shared.noise import ATOM_GROUPS
from panels.shared.task_filter.tests import _setup, asr_clean, iclabel_clean


def _np(v):
    return np.asarray(v.detach().cpu().numpy() if torch.is_tensor(v) else v, dtype=np.float64)




def slot_classes(sel_gains, names):
    """One recording's slot classes: sel_gains = [(gains [B, N, C, S] of the recording's channels, their per-patch waves [B, N, S, L])] over its windows, names = the channels -> top ICLabel class per slot [S].
    Like panels.pretrain.slot_labels.read_atoms, from the gains: the slot's topography w = the leading eigenvector of the second moment of its per-patch channel gains, its source = the gains projected on w times the
    patch waves, overlap-added; ICLabel on (w, source)."""
    from panels.pretrain.slot_labels import CLASSES, UV, iclabel_probabilities
    a = torch.cat([g.double() for g, _ in sel_gains]); waves = torch.cat([w for _, w in sel_gains]).double()                 # [W, N, C, S], [W, N, S, L]
    w = torch.linalg.eigh(torch.einsum('wncs,wnds->scd', a, a))[1][..., -1]                                                          # [S, C], unit
    w = w * torch.sign(w[torch.arange(len(w)), w.abs().argmax(1)])[:, None]
    coef = torch.einsum('wncs,sc->wns', a, w)                                                                                       # [W, N, S]: the source's amplitude per patch
    src = overlap_add_patches((coef[..., None] * waves).permute(0, 2, 1, 3).float(), waves.shape[-1] // 2).numpy()                    # [W, S, T]
    _, probs = iclabel_probabilities(names, w.T.float().numpy(), src.transpose(1, 0, 2).reshape(src.shape[1], -1) * UV)
    return [CLASSES[i] for i in probs.argmax(1)]


def build(tf, ds, thr):
    """-> (channel names, apply). apply(x [N, C, T] float64, keep=None) -> {method: windows in x's units}; x is one recording's windows on a single scale (the backbone sees them z-scored per
    window and its output is scaled back). keep: filled with the ICLabel fit (ica, classes, ...) and the slot classes read on this recording's windows (keep['slot_classes']); the atom removals (ATOM_GROUPS) use those classes."""
    _, dst_c, sel, encode, _ = _setup(tf, ds); dec = tf.backbone.decode; cache = f'datas/finetune/{ds}/ica_cache'

    def apply(x, keep=None):
        T = x.shape[-1]; x32 = x.astype(np.float32) * 1e-5                                    # volts, what the mne tools expect (x is unit-spread)
        clean, _ = iclabel_clean(x32, dst_c, thr, keep, None, cache); sig = {'raw': x, 'ICLabel': clean.astype(np.float64) * 1e5}; parts = {}
        enc = []
        for i in range(0, len(x), 96):
            xc = x[i:i + 96]; sd = xc.std((1, 2), keepdims=True); enc.append((xc, sd, encode(xc / sd, True)))
        top = slot_classes([(g[:, :, sel].as_subclass(torch.Tensor), g.waves) for _, _, g in enc], dst_c)
        if keep is not None:
            keep['slot_classes'] = top
        rec_keep = {n: torch.tensor([t not in grp for t in top], dtype=torch.float32) for n, grp in ATOM_GROUPS.items()}
        for xc, s, g in enc:
            p = {'backbone64': dec(g[:, :, sel])[..., :T]}
            for n, m in rec_keep.items():
                p[n] = dec(g[:, :, sel] * m.view(1, 1, 1, -1))[..., :T]
            for k, v in p.items():
                parts.setdefault(k, []).append(_np(v) * s)
        sig.update({k: np.concatenate(v) for k, v in parts.items()})
        sig['ASR 5'] = asr_clean(x32, x32, dst_c, 5).astype(np.float64) * 1e5
        if registry.EXTRA:
            env = types.SimpleNamespace(chans=dst_c, x32=x32, enc=enc, sel=sel, dec=dec, keep=keep, sig=sig, encode=encode, top=top, model=tf.backbone.model, bb=tf.bb)
            for name, fn in registry.EXTRA.items():                                           # the methods added in panels/shared/methods.py
                sig[name] = np.asarray(fn(x, env), dtype=np.float64)
        return sig
    return dst_c, apply
