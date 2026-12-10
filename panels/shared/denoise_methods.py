"""The denoising methods the denoiser_ica panels compare, applied to windows of one dataset: raw (nothing), ICLabel (the ICA artifact components removed: the reference by construction), ASR (cutoff 5),
and the methods registered in panels/shared/methods.py (refill surprise, the two deep-learning denoisers). Below 3 channels no ICA row
(ICA needs >= 3). backbone64 and the tune removals by tune class were dropped 2026-11-20; slot_classes stays for the slot_labels story."""
import types

import numpy as np
import torch

from model.Choir.patches import overlap_add_patches
from panels.shared import methods as registry
from panels.shared.task_filter.tests import _setup, asr_clean, iclabel_clean




def slot_classes(sel_gains, names):
    """One recording's slot classes: sel_gains = [(gains [B, N, C, S] of the recording's channels, their per-patch waves [B, N, S, L])] over its windows, names = the channels -> top ICLabel class per slot [S].
    Like panels.pretrain.slot_labels.read_tunes, from the gains: the slot's topography w = the leading eigenvector of the second moment of its per-patch channel gains, its source = the gains projected on w times the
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
    """-> (channel names, apply). apply(x [N, C, T] float64, keep=None, scale=None) -> {method: windows in x's units}; x is one recording's windows on a single scale (the backbone sees them z-scored per
    window and its output is scaled back). keep: filled with the ICLabel fit (ica, classes, ...). scale [N] (optional): x was cut from the recording with each window divided by its own spread
    (the ICA panels do this so no window dominates the pooled ICA); then ICLabel and ASR run on x as given, and the registered methods (panels/shared/methods.py) on the windows put back on one
    recording scale (x * scale / rms(scale)), their outputs mapped back per window: the blink removals' size gate is recording-relative (window spread over the recording's), which per-window
    scaling erases (card 2026-11-20-recording-blink-map). Without scale, every method sees x."""
    _, dst_c, sel, encode, _ = _setup(tf, ds); dec = tf.backbone.decode; cache = f'datas/finetune/{ds}/ica_cache'
    # a backbone trained on per-recording inputs or with the Hilbert bank (card 2026-12-07-detector-hilbert, stage 2): the encoder here z-scores each window and reads
    # a-only gains, so its backbone methods take the windows on the recording's one scale and build the model input themselves (panels/shared/methods.py direct)
    import json
    rec = (json.load(open(f'{tf.bb}/pretrain/artifacts/config.json'))['preprocess_params'].get('normalization', 'trial') != 'trial'
           or tf.backbone.model.tunes.wave_span == 'hilbert')

    def apply(x, keep=None, scale=None):
        T = x.shape[-1]; x32 = x.astype(np.float32) * 1e-5                                    # volts, what the mne tools expect (x is unit-spread)
        sig = {'raw': x}
        if len(dst_c) >= 3:                                                                   # ICA needs >= 3 channels (average reference leaves C - 1 components; MNE refuses 1): below, no ICA rows (Sleep_EDFx, 2 channels; 2026-11-22)
            clean, _ = iclabel_clean(x32, dst_c, thr, keep, None, cache); sig['ICLabel'] = clean.astype(np.float64) * 1e5
        if 'ASR 5' in registry.names():
            sig['ASR 5'] = asr_clean(x32, x32, dst_c, 5).astype(np.float64) * 1e5
        run = [n for n in registry.EXTRA if n in registry.names()]
        if run:
            f = np.ones((len(x), 1, 1)) if scale is None else (np.asarray(scale, float) / np.sqrt(np.mean(np.square(scale))))[:, None, None]
            xb = x * f                                                                        # the registered methods' input: one scale per recording
            enc = None if rec else []                                                         # rec: the backbone methods build the model input themselves (methods.py direct)
            for i in range(0, len(xb) if not rec and any(n not in registry.NO_BACKBONE for n in run) else 0, 96):      # no encoding when only backbone-free methods run
                xc = xb[i:i + 96]; sd = xc.std((1, 2), keepdims=True); enc.append((xc, sd, encode(xc / sd, True)))
            bsig = {'raw': xb}                                                                # outputs on xb's scale (a later method reads an earlier one's, e.g. the refill)
            env = types.SimpleNamespace(chans=dst_c, x32=xb.astype(np.float32) * 1e-5, enc=enc, sel=sel, dec=dec, keep=keep, sig=bsig, encode=encode, model=tf.backbone.model, bb=tf.bb,
                                        thr=thr, cache=cache, tf=tf, coords64=tf.filt['coords64'])
            for name in run:                                                                  # the methods added in panels/shared/methods.py
                out = registry.EXTRA[name](xb, env)
                if out is None:                                                               # the method does not apply here (an ICA row below 3 channels)
                    continue
                bsig[name] = np.asarray(out, dtype=np.float64); sig[name] = bsig[name] / f
        return sig
    return dst_c, apply
