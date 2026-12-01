"""Other EEG foundation models read layer by layer, for comparing their representation with Choir's: LaBraM (base), CBraMod, EEGPT (large).
Model code: the EEG-FM-Compass copies (github.com/Dingkun0817/EEG-FM-Benchmark, models/FM/), cloned with the upstream repos into FM_ROOT
(default ../fm_external, not part of this repo). Weights: LaBraM labram-base.pth (its repo), CBraMod pretrained_weights.pth
(huggingface.co/weighting666/CBraMod), EEGPT the target_encoder of eegpt_mcae_58chs_4s_large4E.ckpt as republished by braindecode
(huggingface.co/braindecode/eegpt-pretrained; the official figshare link refuses scripted downloads).

Shared input (the user's choice, 2026-11-16): every model gets the same trials Choir gets (our compiled caches, per-trial z-scored over all
channels and samples), rescaled by one global constant to a typical 10 uV spread (TYPICAL_UV) and converted to the unit the model was
trained on (LaBraM, CBraMod: uV / 100; EEGPT: mV), resampled to its rate and cut to a whole number of its patches. Only the channels whose
name the model knows are fed (LaBraM: its 10-20 list; EEGPT: its 58 pretraining channels, not AF7 / AF8 / PO5 / PO6, whose embeddings were
never trained); CBraMod takes any channel.

adapter.layers(model, x, names) -> (layer names, [B, N', C', F] per layer, kept channel indices): the model's own token grid (N' patches of
its own length, C' channels; EEGPT's last entry 'summary' has its 4 summary tokens on the channel axis). No token is repeated or
interpolated onto Choir's grid."""
import os
import sys
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FM_ROOT = os.environ.get('FM_ROOT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'fm_external'))
TYPICAL_UV = 10.0
EEGPT_UNTRAINED = {'AF7', 'AF8', 'PO5', 'PO6'}


def _import_compass():
    """Compass's model files import timm (only drop_path, to_2tuple, trunc_normal_, register_model); timm would pull in torchvision, so a
    four-function stand-in is registered instead (eval only: drop_path is the identity there)."""
    if 'timm' not in sys.modules:
        def drop_path(x, drop_prob=0., training=False):
            if drop_prob == 0. or not training:
                return x
            keep = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(1 - drop_prob)
            return x * keep / (1 - drop_prob)
        layers = types.SimpleNamespace(drop_path=drop_path, to_2tuple=lambda v: v if isinstance(v, tuple) else (v, v),
                                       trunc_normal_=lambda t, std=1., **k: nn.init.trunc_normal_(t, std=std, **k))
        registry = types.SimpleNamespace(register_model=lambda f: f)
        timm = types.ModuleType('timm'); timm.models = types.ModuleType('timm.models')
        timm.models.layers = layers; timm.models.registry = registry
        sys.modules.update({'timm': timm, 'timm.models': timm.models, 'timm.models.layers': layers, 'timm.models.registry': registry})
    root = os.path.join(FM_ROOT, 'EEG-FM-Benchmark')
    if root not in sys.path:
        sys.path.insert(0, root)


def _resample(x, fs_from, fs_to):
    if fs_from == fs_to:
        return x
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(int(fs_from), int(fs_to))
    return torch.from_numpy(resample_poly(x.cpu().numpy(), int(fs_to) // g, int(fs_from) // g, axis=-1).astype(np.float32)).to(x.device)


def _hooked(model, modules, run):
    outs, hooks = [], [m.register_forward_hook(lambda m, i, o: outs.append(o)) for m in modules]
    try:
        with torch.no_grad():
            run()
    finally:
        for h in hooks:
            h.remove()
    return outs


class Adapter:
    name = fs = patch = unit = None                                   # unit: multiply uV by this

    def prepare(self, x, names):
        """x [B, C, T] z-scored at 200 Hz, names [C] -> (model input [B, C', T'] in its unit, kept channel indices)."""
        keep = [i for i, n in enumerate(names) if self.knows(n)]
        assert keep, f'{self.name}: none of the channels {names} is known'
        x = _resample(x[:, keep] * TYPICAL_UV * self.unit, 200, self.fs)
        return x[..., :x.shape[-1] // self.patch * self.patch], keep

    def knows(self, name):
        return True


class CBraMod(Adapter):
    name, fs, patch, unit = 'CBraMod', 200, 200, 1 / 100

    def load(self, random=False):
        _import_compass()
        from models.FM.CBraMod.Model_CBraMod import CBraMod as M
        m = M()
        if not random:
            m.load_state_dict(torch.load(os.path.join(FM_ROOT, 'weights', 'cbramod_pretrained_weights.pth'), map_location='cpu', weights_only=True), strict=True)
        return m.eval()

    def layers(self, model, x, names):
        x, keep = self.prepare(x, names); B, C, T = x.shape
        xi = x.reshape(B, C, T // self.patch, self.patch)
        outs = _hooked(model, [model.patch_embedding, *model.encoder.layers], lambda: model(xi))
        return ['embed', *(f'block{i + 1}' for i in range(len(model.encoder.layers)))], [o.permute(0, 2, 1, 3) for o in outs], keep


class LaBraM(Adapter):
    name, fs, patch, unit = 'LaBraM', 200, 200, 1 / 100

    def knows(self, name):
        _import_compass()
        from utils.channels import standard_1020
        return name is not None and name.upper() in standard_1020

    def load(self, random=False):
        _import_compass()
        from models.FM.LaBraM.Model_LaBraM import labram_base_patch200_200
        # the checkpoint was trained without q / v biases and with the final norm (Compass builds qkv_bias=True, which leaves those
        # biases at their initial values): built to match it, loaded strictly except the unused classification head and mask token
        m = labram_base_patch200_200(num_classes=0, drop_rate=0.0, drop_path_rate=0.0, attn_drop_rate=0.0, use_mean_pooling=False,
                                     init_scale=0.001, use_rel_pos_bias=False, use_abs_pos_emb=True, init_values=0.1, qkv_bias=False)
        if not random:
            ck = torch.load(os.path.join(FM_ROOT, 'LaBraM', 'checkpoints', 'labram-base.pth'), map_location='cpu', weights_only=False)
            sd = {k[8:]: v for k, v in ck['model'].items() if k.startswith('student.')}
            missing, unexpected = m.load_state_dict(sd, strict=False)
            assert set(unexpected) <= {'mask_token', 'lm_head.weight', 'lm_head.bias'} and set(missing) <= {'head.weight', 'head.bias'}, (missing, unexpected)
        return m.eval()

    def layers(self, model, x, names):
        from utils.channels import standard_1020
        x, keep = self.prepare(x, names); B, C, T = x.shape; S = T // self.patch
        chans = [0] + [standard_1020.index(names[i].upper()) + 1 for i in keep]
        xi = x.reshape(B, C, S, self.patch)
        outs = _hooked(model, [model.pos_drop, *model.blocks], lambda: model.forward_features(xi, input_chans=chans, return_all_tokens=True))
        # tokens: cls, then channel-major (c * S + s), as the position and time embeddings are laid out in forward_features
        return (['embed', *(f'block{i + 1}' for i in range(len(model.blocks)))],
                [o[:, 1:].reshape(B, C, S, -1).permute(0, 2, 1, 3) for o in outs], keep)


class EEGPT(Adapter):
    name, fs, patch, unit = 'EEGPT', 256, 64, 1 / 1000

    def knows(self, name):
        _import_compass()
        from models.FM.EEGPT.Model_EEGPT import CHANNEL_DICT
        return name is not None and name.upper() in CHANNEL_DICT and name.upper() not in EEGPT_UNTRAINED

    def load(self, random=False):
        _import_compass()
        from functools import partial
        from models.FM.EEGPT.Model_EEGPT import EEGTransformer
        m = EEGTransformer(img_size=[58, 1024], patch_size=64, embed_num=4, embed_dim=512, depth=8, num_heads=8, mlp_ratio=4.0, drop_rate=0.0,
                           attn_drop_rate=0.0, drop_path_rate=0.0, init_std=0.02, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
        if not random:
            sd = torch.load(os.path.join(FM_ROOT, 'weights', 'eegpt_braindecode.bin'), map_location='cpu', weights_only=True)
            sd = {k[len('target_encoder.'):]: v for k, v in sd.items() if k.startswith('target_encoder.')}
            m.load_state_dict(sd, strict=True)
        return m.eval()

    def layers(self, model, x, names):
        from models.FM.EEGPT.Model_EEGPT import CHANNEL_DICT
        x, keep = self.prepare(x, names); B, C, T = x.shape; N = T // self.patch
        model.num_patches = (C, N)                                    # the encoder has no time embedding: any length runs
        ids = torch.tensor([CHANNEL_DICT[names[i].upper()] for i in keep], device=x.device)
        outs = _hooked(model, [model.patch_embed, *model.blocks, model.norm], lambda: model(x, ids))
        emb = outs[0] + model.chan_embed(ids.long()).unsqueeze(0)       # what the blocks receive (before the summary tokens are appended)
        blocks = [o.reshape(B, N, C + 4, -1)[:, :, :C] for o in outs[1:-1]]
        summary = outs[-1].reshape(B, N, 4, -1)
        return ['embed', *(f'block{i + 1}' for i in range(len(model.blocks))), 'summary'], [emb, *blocks, summary], keep


ADAPTERS = {a.name: a for a in (LaBraM(), CBraMod(), EEGPT())}
