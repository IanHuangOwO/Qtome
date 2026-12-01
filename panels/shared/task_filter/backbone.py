"""The frozen backbone a task filter is built on and applied through: templates, dominant frequencies, decoding of gains, and the imputing encoder."""
import numpy as np
import torch

from IO.preprocessing import slice_patches
from model.factory import build_from_checkpoint
from model.Choir.head.extractor import TuneExtractor
from model.Choir.patches import overlap_add_patches
from panels.shared.tune_dictionary import slot_peaks
from panels.shared.task_filter.cells import CHANNELS, FS, layout, names, slot_map


class Gains(torch.Tensor):
    """Gains [B, N, C, S] of the source bank with the patches' own waves `.waves` [B, N, S, L] attached: its waves change per patch, so edited gains
    (channel selection, the task filter, ASR / tune removal) can only be decoded with the waves they were encoded with. Torch ops keep the waves;
    Backbone.patches fails loudly when they are missing or the batch no longer matches."""
    waves = None

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        ret = super().__torch_function__(func, types, args, kwargs or {})
        src = next((a for a in args if isinstance(a, Gains) and a.waves is not None), None)
        if src is not None and isinstance(ret, Gains) and ret.waves is None:
            ret.waves = src.waves
        return ret


class Backbone:
    """The frozen backbone of output/Choir/<backbone>: the model, each slot's prior wave D (the source bank's mean wave: for peak frequencies), and decoding of
    gains [B, N, C, S] (a Gains tensor, from imputed_encoder) to waveforms [B, C, T] with the patches' own waves."""

    def __init__(self, bb):
        ck = torch.load(f'{bb}/pretrain/checkpoint/last.pth', map_location='cpu', weights_only=False)
        self.model = build_from_checkpoint(ck).eval()
        D = self.model.tunes.templates().detach().cpu()
        self.freqs = slot_peaks(f'{bb}/pretrain/analysis', self.model)      # [S] peak of each slot's real content (slot_labels), not of its prior
        self.D = torch.nn.functional.normalize(D, dim=-1).numpy()

    def patches(self, g):                                                 # gains [B, N, C, S] -> patches [B, C, N, L]
        assert isinstance(g, Gains) and g.waves is not None and g.shape[0] == g.waves.shape[0] and g.shape[1] == g.waves.shape[1], \
            'gains without their waves (or a different batch): decode only what imputed_encoder returned, through torch ops that keep the batch'
        gt, w = g.as_subclass(torch.Tensor).detach().cpu().numpy(), g.waves.numpy()
        return np.einsum('tncs,tnsl->tcnl', gt, w)

    def decode(self, g):                                                  # -> [B, C, T], overlap-add at the 50% patch stride
        return overlap_add_patches(torch.from_numpy(self.patches(g)), self.D.shape[1] // 2).numpy()


def imputed_encoder(bb, ds, model, coords64):
    """encode(w [B, C, T] of ds's real channels in gain order, impute) -> gains in trial units [B, N, C or 64, S]: of
    the real channels only, or (impute) of all 64 slots, the missing ones as mask tokens at their template coordinates."""
    valid, coords, pp = layout(bb, ds); lab, slot = slot_map(ds)
    idx = torch.tensor(sorted(slot[n] for n in lab if n in CHANNELS))      # the montage's own channels only: another channel sits in a
    valid = torch.zeros_like(valid); valid[idx] = True                      # free slot at its own position, which the filter does not know
    assert idx.tolist() == [slot[n] for n in names(ds)[1] if n in CHANNELS] and torch.allclose(coords[idx], coords64[idx], atol=1e-5)
    ext, ext64 = TuneExtractor(model, idx.tolist()).eval(), TuneExtractor(model, list(range(64))).eval()

    def encode(w, impute, want_z=False, mask=None):                         # want_z: also the encoder output z [B, N, C or 64, D] the tunes read; mask [B, 64, N] bool: tokens fed as the mask token
        w = torch.from_numpy(w).float(); mu, s_ = w.mean((1, 2), keepdim=True), w.std((1, 2), keepdim=True)
        x = torch.zeros(len(w), len(valid), w.shape[-1]); x[:, idx] = (w - mu) / s_; out = []
        with torch.no_grad():
            for i in range(0, len(w), 64):
                xp, _ = slice_patches(x[i:i + 64], pp['patch_length'], pp['patch_stride']); b, P = xp.shape[0], xp.shape[2]
                out.append((ext64 if impute else ext)(xp, coords64[None].expand(b, -1, -1), torch.arange(P)[None].expand(b, P), valid[None].expand(b, -1), impute_missing=impute, return_z=want_z, return_waves=not want_z,
                                                      extra_mask=None if mask is None else torch.as_tensor(mask[i:i + 64])))
        if want_z:
            raise NotImplementedError('the source bank panels decode with per-patch waves: want_z is not supported')
        g = (torch.cat([o[0] for o in out]) * s_[:, :, :, None]).as_subclass(Gains)        # amp [B, N, C, S], s_ [B, 1, 1]
        g.waves = torch.cat([o[1] for o in out])
        return g

    def inputs(w):                                                         # the model input encode builds (real channels only): x [B, 64, N, L], coords [B, 64, 3], valid [B, 64]
        w = torch.from_numpy(w).float(); x = torch.zeros(len(w), len(valid), w.shape[-1])
        x[:, idx] = (w - w.mean((1, 2), keepdim=True)) / w.std((1, 2), keepdim=True)
        xp, _ = slice_patches(x, pp['patch_length'], pp['patch_stride'])
        return xp, coords64[None].expand(len(w), -1, -1), valid[None].expand(len(w), -1)
    encode.inputs = inputs
    return encode
