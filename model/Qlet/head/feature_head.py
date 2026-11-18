"""The composable finetune head: one entry per cfg['features'] item, each behind its own spatial filter, concatenated -> BatchNorm / Dropout / Linear readout. Runnable self-check: _selfcheck_head_modules()."""
import torch
import torch.nn as nn

from model.Qlet.head.pooling import spatial_mix, PerAtomSpatial, FlatTimePool, LearnedTimePool
from model.Qlet.head.config import feature_names, resolve_head_config, _entry_cfg, needs_atom, needs_raw, _entry_dim, feature_dim, spatial_width
from model.Qlet.head.entries import ENTRY_TYPES
from model.Qlet.head.gate import QletGate


def _selfcheck_head_modules():
    """Runnable check against independent formulas; not run on import."""
    # self-check against independent formulas (complex dtype, explicit softmax)
    torch.manual_seed(0)
    B, N, K, S, R = 3, 39, 8, 25, 2
    a = torch.randn(B, N, K, S)
    ltp = LearnedTimePool(R, S, N)
    nn.init.normal_(ltp.p); nn.init.normal_(ltp.q)
    w = ltp.weights()
    assert torch.allclose(w.sum(-1), torch.ones(S), atol=1e-6)
    power = a.pow(2)
    ref = torch.einsum('sn,bnks->bks', w, power)
    assert torch.allclose(ltp(power), ref, atol=1e-6)
    nn.init.zeros_(ltp.p)                                        # zero logits => uniform => flat mean
    assert torch.allclose(ltp(power), FlatTimePool()(power), atol=1e-5)
    lin = nn.Linear(64, K, bias=False)
    t = torch.randn(B, N, 64, S)
    assert spatial_mix(lin, t, 2).shape == (B, N, K, S) and spatial_mix(None, t, 2) is t
    assert [n for n, _ in ltp.named_parameters()] == ['p', 'q']

    # -- head config: one form, features = [{"type": ...}] with top-level defaults --
    base = dict(num_channels=22, num_atoms=25, sample_freq=200.0, patch_len=50, patch_stride=50)
    two = resolve_head_config(dict(features=[{'type': 'atom_power'}, {'type': 'raw_band', 'time_pool': 'flat'}],
                                   spatial_k=8, time_pool='learned', time_rank=2), num_patches=16, **base)
    assert needs_atom(two) and needs_raw(two) and feature_names(two) == ['atom_power', 'raw_band']
    assert _entry_cfg(two, 'atom_power')['time_pool'] == 'learned' and _entry_cfg(two, 'raw_band')['time_pool'] == 'flat'
    assert feature_dim(two) == _entry_dim(two, 'atom_power') + _entry_dim(two, 'raw_band')
    for bad in (dict(features=['atom_power']), dict(features=[{'type': 'atom_power'}] * 2),
                dict(features=[{'type': 'nope'}]), dict(features=[{'type': 'atom_power', 'typo': 1}]),
                dict(features=[{'type': 'atom_power'}], overrides={})):
        try:
            resolve_head_config(bad, num_patches=16, **base)
            assert False, f"{bad} should have raised"
        except ValueError:
            pass
    hcfg = resolve_head_config(dict(features=[{'type': 'atom_power', 'spatial_k': 4}, {'type': 'raw_band'},
                                              {'type': 'signed_a'}],
                                    time_pool='flat', dropout=0.0, time_rank=2),
                               num_patches=8, num_channels=6, num_classes=3, num_atoms=S,
                               sample_freq=200.0, patch_len=50, patch_stride=50)
    out = FeatureHead(hcfg)({'atom': torch.randn(2, 8, 6, S), 'raw': torch.randn(2, 6, 8, 50)})
    assert out.shape == (2, 3), out.shape
    ps = resolve_head_config(dict(features=[{'type': 'atom_power', 'spatial_k': 2, 'spatial_per_atom': True}], time_pool='flat',
                                  dropout=0.0), num_patches=8, num_channels=6, num_classes=3, num_atoms=S,
                             sample_freq=200.0, patch_len=50, patch_stride=50)
    ph = FeatureHead(ps)
    x = torch.randn(2, 8, 6, S)
    assert ph({'atom': x}).shape == (2, 3)
    W = ph.spatials['atom_power'].weight                        # [S, K, C]: qlet s mixed by its own filters only
    ref = torch.stack([x[..., s] @ W[s].T for s in range(S)], -1)
    assert torch.allclose(ph.spatials['atom_power'](x), ref, atol=1e-5)

    sw = resolve_head_config(dict(features=[{'type': 'atom_power'}, {'type': 'signed_window'}], spatial_k=3, time_pool='learned',
                                  time_rank=2, dropout=0.0), num_patches=8, num_channels=6, num_classes=3, num_atoms=S,
                             sample_freq=200.0, patch_len=50, patch_stride=50)
    sh = FeatureHead(sw)
    assert sh({'atom': x}).shape == (2, 3) and _entry_dim(sw, 'signed_window') == _entry_dim(sw, 'atom_power') == 3 * S
    pw, sg = sh.entries['atom_power'], sh.entries['signed_window']   # signed_window = atom_power without the square and the log
    sg.time.load_state_dict(pw.time.state_dict())
    xm = spatial_mix(sh.spatials['atom_power'], x, 2)
    assert torch.allclose(sg(xm), pw.time(xm).flatten(1), atol=1e-6)
    assert torch.allclose(torch.log(pw.time(xm.pow(2)) + 1e-12).flatten(1), pw(xm), atol=1e-6)

    print('head_modules self-check OK')


class FeatureHead(nn.Module):
    """Composable finetune head, no backbone inside: one ENTRY_TYPES submodule per
    cfg['features'] entry, each behind its own spatial filter, concatenated ->
    BatchNorm/Dropout/Linear readout."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        names = feature_names(cfg)
        self.entries = nn.ModuleDict({name: ENTRY_TYPES[name](_entry_cfg(cfg, name)) for name in names})
        # spatial_k None/0 = no mixing (ablation control): spatial_mix(None, ...) is identity,
        # so each real channel stays its own feature row instead of being pooled to K filters.
        self.spatials = nn.ModuleDict({name: (PerAtomSpatial(cfg['num_channels'], k, cfg['num_atoms'])
                                              if _entry_cfg(cfg, name)['spatial_per_atom']
                                              else nn.Linear(cfg['num_channels'], k, bias=False))
                                       for name in names if (k := _entry_cfg(cfg, name)['spatial_k'])})
        n_feat = feature_dim(cfg)
        # BatchNorm stands in for the probe's StandardScaler: log-powers are far from unit scale.
        self.cls = nn.Sequential(nn.BatchNorm1d(n_feat), nn.Dropout(cfg['dropout']),
                                 nn.Linear(n_feat, cfg['num_classes']))
        # qlet gate (cfg 'gate' learned and/or 'drop_atoms' fixed): off by default, and then no parameter and no code path changes
        g, drop = cfg.get('gate'), cfg.get('drop_atoms')
        self.gate = QletGate(cfg['num_atoms'], g['type'] if g else None, g.get('init', 3.0) if g else 3.0, drop or ()) if (g or drop) else None
        if self.gate is not None:
            cols = []
            for name, mod in self.entries.items():
                c = None if mod.gates_input else type(mod).qlet_columns(_entry_cfg(cfg, name), spatial_width(cfg, name))
                cols.append(torch.full((_entry_dim(cfg, name),), -1, dtype=torch.long) if c is None else c)
            self.register_buffer('col_qlet', torch.cat(cols), persistent=False)         # [n_feat]: qlet of each output column, -1 = not per qlet

    def forward(self, inp):
        """inp: {'raw': [B, C, N', L] or absent, 'atom': [B, N', C, S] or absent}."""
        # Feature math in fp32: under autocast, squared amplitudes overflow in fp16 and the 1e-12
        # epsilon rounds to 0 (NaN loss). The readout stays outside, as before.
        with torch.autocast(device_type=next(iter(inp.values())).device.type, enabled=False):
            raw = inp['raw'].float() if 'raw' in inp else None
            amp = inp['atom'].float() if 'atom' in inp else None
            latent = inp['latent'].float() if 'latent' in inp else None                # [B, N', C, D]
            outs = []
            m = self.gate() if self.gate is not None else None                                   # [S]
            for name, mod in self.entries.items():
                spatial = self.spatials[name] if name in self.spatials else None
                if mod.source == 'raw':
                    outs.append(mod(spatial_mix(spatial, raw, 1)))                           # [B, K, N', L]
                    continue
                if mod.source == 'latent':
                    outs.append(mod(spatial_mix(spatial, latent, 2)))                        # [B, N', K, D]
                    continue
                a = spatial(amp) if isinstance(spatial, PerAtomSpatial) else spatial_mix(spatial, amp, 2)      # [B, N', K, S]
                if m is not None and mod.gates_input:                                       # signed entries mix the qlet axis inside: gate their input
                    a = a * m
                outs.append(mod(a))
            feat = torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]
        if m is None:
            return self.cls(feat)
        # power entries: the gate acts after BatchNorm (BatchNorm would cancel a gain on the log-power), before dropout and the readout
        h = self.cls[0](feat)
        h = h * torch.where(self.col_qlet >= 0, m[self.col_qlet.clamp(min=0)], h.new_ones(()))
        return self.cls[2](self.cls[1](h))
