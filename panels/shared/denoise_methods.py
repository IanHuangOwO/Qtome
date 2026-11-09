"""The denoising methods the denoiser_ica panels compare, applied to windows of one dataset: raw (nothing), ICLabel (the ICA artifact components removed: the reference by construction), backbone64
(the reconstruction, nothing removed), the multi-task filter, atom removal by each qlet's ICLabel class, ASR (cutoff 20 and 5) and ASR in the qlet space (cutoff 1.5)."""
import numpy as np
import torch

from model.Qlet.patches import overlap_add_patches
from panels.shared.noise import ATOM_GROUPS
from panels.shared.task_filter.atom_asr import atom_asr
from panels.shared.task_filter.tests import _setup, asr_clean, iclabel_clean


def _np(v):
    return np.asarray(v.detach().cpu().numpy() if torch.is_tensor(v) else v, dtype=np.float64)


COMBOS = ('ASR atoms 5 + removal (per recording)', 'ASR atoms 1.5 + removal (per recording)', 'ASR 5 raw, then removal (per recording)', 'removal (per recording), then ASR 5 raw')   # per-recording atom removal with ASR: in the qlet space (per-qlet ASR commutes with zeroing a qlet, so before = after), in the raw space before / after the removal
PER_RECORDING = ('atoms -artifacts', 'atoms -artifacts keep eye')               # the atom removals that can also take each recording's own slot classes (named '<method> (per recording)')


def slot_classes(sel_gains, names):
    """One recording's slot classes: sel_gains = [(gains [B, N, C, S, 2] of the recording's channels, their per-patch waves [B, N, S, L])] over its windows, names = the channels -> top ICLabel class per slot [S].
    Like panels.pretrain.slot_labels.read_atoms, from the gains: the slot's topography w = the leading eigenvector of the second moment of its per-patch channel gains, its source = the gains projected on w times the
    patch waves, overlap-added; ICLabel on (w, source)."""
    from panels.pretrain.slot_labels import CLASSES, UV, iclabel_probabilities
    a = torch.cat([g[..., 0].double() for g, _ in sel_gains]); waves = torch.cat([w for _, w in sel_gains]).double()                 # [W, N, C, S], [W, N, S, L]
    w = torch.linalg.eigh(torch.einsum('wncs,wnds->scd', a, a))[1][..., -1]                                                          # [S, C], unit
    w = w * torch.sign(w[torch.arange(len(w)), w.abs().argmax(1)])[:, None]
    coef = torch.einsum('wncs,sc->wns', a, w)                                                                                       # [W, N, S]: the source's amplitude per patch
    src = overlap_add_patches((coef[..., None] * waves).permute(0, 2, 1, 3).float(), waves.shape[-1] // 2).numpy()                    # [W, S, T]
    _, probs = iclabel_probabilities(names, w.T.float().numpy(), src.transpose(1, 0, 2).reshape(src.shape[1], -1) * UV)
    return [CLASSES[i] for i in probs.argmax(1)]


def build(tf, ds, atom_keep, shares, thr, per_rec=False):
    """-> (channel names, apply). apply(x [N, C, T] float64, keep=None) -> {method: windows in x's units}; x is one recording's windows on a single scale (the backbone sees them z-scored per
    window and its output is scaled back). keep: filled with the ICLabel fit (ica, classes, ...). per_rec: also the PER_RECORDING removals with the slot classes read on this recording's windows (keep['slot_classes'])."""
    _, dst_c, sel, encode, _ = _setup(tf, ds); dec = tf.backbone.decode; cache = f'datas/finetune/{ds}/ica_cache'

    def apply(x, keep=None):
        T = x.shape[-1]; x32 = x.astype(np.float32) * 1e-5                                    # volts, what the mne tools expect (x is unit-spread)
        clean, _ = iclabel_clean(x32, dst_c, thr, keep, None, cache); sig = {'raw': x, 'ICLabel': clean.astype(np.float64) * 1e5}; parts = {}
        enc = []
        for i in range(0, len(x), 96):
            xc = x[i:i + 96]; sd = xc.std((1, 2), keepdims=True); enc.append((xc, sd, encode(xc / sd, True)))
        rec_keep = {}
        if per_rec:
            top = slot_classes([(g[:, :, sel].as_subclass(torch.Tensor), g.waves) for _, _, g in enc], dst_c)
            if keep is not None:
                keep['slot_classes'] = top
            rec_keep = {f'{n} (per recording)': torch.tensor([t not in ATOM_GROUPS[n] for t in top], dtype=torch.float32) for n in PER_RECORDING}
        for xc, s, g in enc:
            p = {'backbone64': dec(g[:, :, sel])[..., :T]}
            for q in shares:
                p[f'multi-task {q:g}'] = dec(torch.einsum('scd,bndsx->bncsx', tf.filt['filters'][q][:, sel], g))[..., :T]
            for n, m in {**atom_keep, **rec_keep}.items():
                p[n] = dec(g[:, :, sel] * m.view(1, 1, 1, -1, 1))[..., :T]
            if rec_keep:
                M = rec_keep['atoms -artifacts (per recording)'].view(1, 1, 1, -1, 1)
                for c in (5, 1.5):
                    ga, _ = atom_asr(g[:, :, sel], torch.arange(len(xc)), c); p[f'ASR atoms {c:g} + removal (per recording)'] = dec(ga * M)[..., :T]
            if 'atoms -line' in atom_keep:
                ga, _ = atom_asr(g[:, :, sel], torch.arange(len(xc)), 1.5); p['ASR atoms 1.5'] = dec(ga)[..., :T]; p['ASR atoms 1.5 + atoms -line'] = dec(ga * atom_keep['atoms -line'].view(1, 1, 1, -1, 1))[..., :T]
            for k, v in p.items():
                parts.setdefault(k, []).append(_np(v) * s)
        sig.update({k: np.concatenate(v) for k, v in parts.items()})
        for c in (20, 5):
            sig['ASR' if c == 20 else f'ASR {c}'] = asr_clean(x32, x32, dst_c, c).astype(np.float64) * 1e5
        if rec_keep:                                                                                  # raw-space ASR before / after the removal (the removal's slot classes are always read on the raw windows)
            M = rec_keep['atoms -artifacts (per recording)'].view(1, 1, 1, -1, 1); out = []
            for i in range(0, len(x), 96):
                xa = sig['ASR 5'][i:i + 96]; sd = xa.std((1, 2), keepdims=True) + 1e-12; ga = encode(xa / sd, True)
                out.append(_np(dec(ga[:, :, sel] * M)[..., :T]) * sd)
            sig['ASR 5 raw, then removal (per recording)'] = np.concatenate(out)
            y = sig['atoms -artifacts (per recording)'].astype(np.float32) * 1e-5
            sig['removal (per recording), then ASR 5 raw'] = asr_clean(y, y, dst_c, 5).astype(np.float64) * 1e5
        return sig
    return dst_c, apply
