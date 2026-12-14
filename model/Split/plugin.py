"""Split (working name): v2 of docs/notes/cards/2026-12-10-style-encoder-v2.md (fork B of 2026-12-10-style-content-decoder). The dataset
(preprocess_params.normalization trial_easpec2raw) gives the content input (whitened, each channel's spectral shape to the reference), the raw
target and the recording's style (per channel 11 features, the channel correlation). The model is Choir (TSA encoder -> z, the content read
downstream; SourceBank; nested loss) plus a style encoder (style -> s per channel and global), a style mixer between the encoder and the bank
(per patch, [z, s] attend over channels, added to z: the re-mixing the raw target needs) and a style gain on the bank's amplitudes. Without the
style inputs it runs with s = the style of all-zero features (train_pretrain's first forward). The fork A design (bottleneck + MLP decoder) of
2026-12-10 was replaced here the same day."""

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.Choir.Choir import ChoirPretrain
from model.Choir.embeddings import FOURIER_DIM, RelativeSpatialBias, fourier_features
from model.Choir.plugin import ChoirTrainer, _check_removed
from model.Choir.source_bank import SourceBank
from model.base_plugin import BasePlugin

N_STYLE = 11   # IO/dataset.py style_features: relative level, 8-band shape, 1/f slope, relative offset



class _Block(nn.Module):
    """Pre-norm attention over channels with an additive bias [B', H, C, C] (-inf on padded keys), then an MLP."""
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, bias):                                              # x [B', C, d]
        Bp, C, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(Bp, C, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.o(a.transpose(1, 2).reshape(Bp, C, d))
        return x + self.mlp(self.n2(x))


def _key_mask(valid):                                                         # [B, C] -> additive [B, 1, 1, C]
    return torch.zeros(valid.shape, device=valid.device).masked_fill(~valid, float('-inf'))[:, None, None]


class StyleEncoder(nn.Module):
    """Per-channel tokens (style features + coordinate embedding) -> spatial attention blocks with the relative spatial bias plus a learned
    per-head weight on the recording's channel correlation -> s_ch [B, C, d_s], s_glob [B, d_s] (mean over real channels). No time axis."""
    def __init__(self, d=64, d_s=32, heads=4, depth=2, n_style=N_STYLE):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_style, d), nn.LayerNorm(d))
        self.coord = nn.Sequential(nn.Linear(FOURIER_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.bias = RelativeSpatialBias(depth, heads)
        self.corr_w = nn.Parameter(torch.zeros(depth, heads))
        self.blocks = nn.ModuleList([_Block(d, heads) for _ in range(depth)])
        self.out = nn.Linear(d, d_s)

    def forward(self, f, corr, coords, valid):
        h = self.inp(f) + self.coord(fourier_features(coords.float()))
        bias = self.bias(coords) + self.corr_w[None, :, :, None, None] * corr[:, None, None] + _key_mask(valid)[:, None]   # [B, depth, H, C, C]
        for i, blk in enumerate(self.blocks):
            h = blk(h, bias[:, i])
        s = self.out(h) * valid[..., None]
        return s, s.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


class RawStyle(nn.Module):
    """v11 (card 2026-12-13-split-v11-raw-style): no style network. s_ch = LayerNorm(Linear(style features)) per channel, s_glob = their mean
    over real channels; the correlation is not read here (the StyleMixer takes it as an attention bias). Same call and outputs as StyleEncoder."""
    def __init__(self, d_s=32, n_style=N_STYLE):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_style, d_s), nn.LayerNorm(d_s))

    def forward(self, f, corr, coords, valid):
        s = self.inp(f) * valid[..., None]
        return s, s.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


class StyleMixer(nn.Module):
    """Per patch, tokens [z_ch, s_ch, s_glob] -> D -> one spatial attention block over channels (relative spatial bias) -> zero-initialised
    output added to z (training starts as run D's bank input)."""
    def __init__(self, D, d_s, heads, corr_bias=False):
        super().__init__()
        self.inp = nn.Linear(D + 2 * d_s, D)
        self.bias = RelativeSpatialBias(1, heads)
        self.corr_w = nn.Parameter(torch.zeros(heads)) if corr_bias else None   # v11: the channel correlation as a per-head attention bias
        self.blk = _Block(D, heads)
        self.out = nn.Linear(D, D)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, z, s_ch, s_glob, coords, valid, corr=None):            # z [B, C, N, D]
        B, C, N, D = z.shape
        t = self.inp(torch.cat([z, s_ch[:, :, None].expand(B, C, N, -1), s_glob[:, None, None].expand(B, C, N, -1)], -1))
        t = t.permute(0, 2, 1, 3).reshape(B * N, C, D)                       # (B, N) adjacent after the permute: one row per patch, b outer
        bias = self.bias(coords)[:, 0] + _key_mask(valid)
        if self.corr_w is not None:
            bias = bias + self.corr_w[None, :, None, None] * corr.float()[:, None]
        bias = bias.repeat_interleave(N, 0)                                                                     # [B*N, H, C, C], b outer
        h = self.blk(t, bias).reshape(B, N, C, D).permute(0, 2, 1, 3)
        return z + self.out(h)


class StyleBank(SourceBank):
    """SourceBank whose amplitudes are multiplied by a per-channel, per-tune style gain set for one forward (amp_gain [G, C, K]); None = 1."""
    amp_gain = None

    def _amp(self, zn, m):
        a = super()._amp(zn, m)
        return a if self.amp_gain is None else a * self.amp_gain.to(a.dtype)


class SplitPretrain(ChoirPretrain):
    accepts_style = True                                                    # model/pretrain_loop.py model_inputs

    def __init__(self, d_style=64, d_s=32, style_heads=4, style_depth=2, decoder='bank', n_style=N_STYLE, style_encoder='network', **choir_kw):
        super().__init__(**choir_kw)
        assert decoder in ('bank', 'linear'), f'style.decoder {decoder!r}: bank or linear'
        self.decoder = decoder
        old = self.tunes
        self.tunes = StyleBank(self.head_dim, self.patch_len, n_tunes=old.n_tunes, hidden_width=choir_kw.get('tune_hidden_width', 16),
                               patch_stride=self.patch_stride)
        assert style_encoder in ('network', 'raw'), f'style.encoder {style_encoder!r}: network or raw'
        raw = style_encoder == 'raw'
        self.style_enc = RawStyle(d_s, n_style) if raw else StyleEncoder(d_style, d_s, style_heads, style_depth, n_style)
        self.mixer = StyleMixer(self.head_dim, d_s, choir_kw.get('spatial_heads', 8), corr_bias=raw)
        self.gain = nn.Linear(d_s, self.n_tunes)
        nn.init.zeros_(self.gain.weight); nn.init.zeros_(self.gain.bias)
        if decoder == 'linear':   # card 2026-12-11-simple-decoder: FiLM of s_ch on the mixed z, then one Linear per token; plain MSE (SplitTrainer)
            del self.gain
            self.film = nn.Linear(d_s, 2 * self.head_dim)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
            self.head = nn.Linear(self.head_dim, self.patch_len)
            for p in self.tunes.parameters():   # shortcut: bank kept, frozen and unused in training, only so TuneExtractor's amp path runs (the zfilter head reads z); drop it if a z-only extractor is added
                p.requires_grad_(False)

    def _decode(self, z, s_ch, s_glob, coords, vc, valid_channels, corr=None):
        B, C, N, _ = z.shape
        zs = self.mixer(z, s_ch, s_glob, coords, vc, corr)
        if self.decoder == 'linear':
            g, b = self.film(s_ch)[:, :, None].chunk(2, -1)                   # [B, C, 1, D] each, zero at the start
            recon = self.head(zs * (1 + g) + b)                               # [B, C, N, L]
            return SimpleNamespace(h=None, amp=None), recon, recon.unsqueeze(3)   # ranked [B, C, N, 1, L]: nested sizes [1] = plain MSE
        G = B * N
        z_g = zs.permute(0, 2, 1, 3).reshape(G, C, -1)                       # Choir.forward's layout: row b * N + n
        vc_g = None if valid_channels is None else valid_channels.unsqueeze(1).expand(B, N, C).reshape(G, C)
        self.tunes.amp_gain = (1 + self.gain(s_ch))[:, None].expand(B, N, C, -1).reshape(G, C, -1)
        try:
            out = self.tunes(z_g, valid_channels=vc_g, rank=True, bn=(B, N))
        finally:
            self.tunes.amp_gain = None                                      # dense_amp (feature cache) never sees a stale gain
        L = out.recon.shape[-1]
        return out, out.recon.reshape(B, N, C, L).permute(0, 2, 1, 3), out.ranked.reshape(B, N, C, *out.ranked.shape[2:]).permute(0, 2, 1, 3, 4)

    def forward(self, x, coords, time_idx=None, bool_masked_pos=None, valid_channels=None, style=None, style_corr=None):
        B, C, N, L = x.shape
        z, lb = self.stage_features(x, coords, time_idx=time_idx, bool_masked_pos=bool_masked_pos, valid_channels=valid_channels)
        vc = valid_channels if valid_channels is not None else torch.ones(B, C, dtype=torch.bool, device=x.device)
        has_style = style is not None
        if not has_style:
            style, style_corr = x.new_zeros(B, C, self.style_enc.inp[0].in_features), x.new_zeros(B, C, C)   # inp[0]: the Linear in both encoders
        s_ch, s_glob = self.style_enc(style.float(), style_corr.float(), coords, vc)
        out, recon, ranked = self._decode(z, s_ch, s_glob, coords, vc, valid_channels, style_corr)
        res = SimpleNamespace(recon=recon, h=out.h, amp=out.amp, ranked=ranked, ffn_lb_loss=lb,
                              ffn_router_entropy=self.encoder.last_ffn_router_entropy, ffn_router_load_std=self.encoder.last_ffn_router_load_std,
                              ffn_gate_entropy=self.encoder.last_ffn_gate_entropy, valid_channels=valid_channels, s_glob=s_glob)
        if not self.training and has_style and B > 1:                       # swap test: each window decoded with the next window's style
            perm = torch.roll(torch.arange(B, device=x.device), 1)
            res.swap_ok = (style - style[perm]).abs().amax((1, 2)) > 1e-6   # a different recording (its style differs)
            with torch.no_grad():
                res.recon_swap = self._decode(z, s_ch[perm], s_glob[perm], coords, vc, valid_channels, style_corr[perm])[1]
        return res


def build_model(bp, num_channels):
    """bp: config['model_params']['Split']['pretrain'] = Choir's pretrain keys + a `style` block (d, d_s, heads, depth)."""
    _check_removed(bp)
    moe, sb, st = bp.get('moe_ffn', {}), bp.get('tune_bank', {}), bp.get('style', {})
    return SplitPretrain(
        d_style=st.get('d', 64), d_s=st.get('d_s', 32), style_heads=st.get('heads', 4), style_depth=st.get('depth', 2), decoder=st.get('decoder', 'bank'), n_style=st.get('n_style', N_STYLE), style_encoder=st.get('encoder', 'network'),   # 46 for v8 (preprocess_params.style_cmn)
        embed_dim=bp.get('embed_dim', 100), enc_depth=bp.get('enc_depth', 12), mlp_ratio=moe.get('mlp_ratio', 4.0), patch_len=bp.get('patch_len', 20),
        spatial_heads=bp.get('spatial_heads', 8), dropout=bp.get('dropout', 0.0), num_channels=num_channels,
        spatial_embedding=bp.get('spatial_embedding', True), n_tunes=sb.get('n_tunes', 16), tune_hidden_width=sb.get('hidden_width', 16),
        n_routed_ffn_experts=moe.get('n_routed_experts', 4), n_shared_ffn_experts=moe.get('n_shared_experts', 1), ffn_top_k=moe.get('top_k', 2),
        patch_stride=bp.get('patch_stride'), fope_train_len=bp.get('fope_train_len'), temporal_position=bp.get('temporal_position', 'fope'))


class SplitTrainer(ChoirTrainer):
    """Choir's loss; in validation also the swap test's masked MSE (own style vs another recording's), summed over the epoch and reported as
    swap_ratio by epoch_metrics."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._swap = [0.0, 0.0]

    def compute_loss(self, model, x, out, mp, **hparams):
        if getattr(model, 'decoder', 'bank') == 'linear':   # plain MSE: one 'tune' (the whole patch), no band weighting
            assert not hparams.get('band_weight'), 'style.decoder linear: set loss.band_weight false (plain MSE)'
            hparams = dict(hparams, nested_sizes=[1], nested_weights=[1.0])
        res = super().compute_loss(model, x, out, mp, **hparams)
        if getattr(out, 'recon_swap', None) is not None and mp is not None:
            with torch.no_grad():
                w = (mp[..., None].float() * out.swap_ok[:, None, None, None].float())
                if out.valid_channels is not None:
                    w = w * out.valid_channels[:, :, None, None].float()
                self._swap[0] += float(((out.recon.float() - x.float()) ** 2 * w).sum())
                self._swap[1] += float(((out.recon_swap.float() - x.float()) ** 2 * w).sum())
        return res

    def epoch_metrics(self, model, out):
        m = super().epoch_metrics(model, out)
        if self._swap[0] > 0:
            m['swap_ratio'] = self._swap[1] / self._swap[0]
        self._swap = [0.0, 0.0]
        return m


def _selfcheck():
    torch.manual_seed(0)
    bp = {'embed_dim': 32, 'enc_depth': 2, 'patch_len': 20, 'patch_stride': 10, 'spatial_heads': 4, 'tune_bank': {'n_tunes': 6, 'hidden_width': 4},
          'style': {'d': 16, 'd_s': 8, 'heads': 2, 'depth': 2}}
    m = build_model(bp, 6); m.enter_masked_phase(freeze_tunes=False)
    B, C, N = 3, 6, 5
    x = torch.randn(B, C, N, 20); coords = torch.randn(B, C, 3) * 0.05; valid = torch.ones(B, C, dtype=torch.bool); valid[1, 5] = False; x[1, 5] = 0
    st, sc = torch.randn(B, C, N_STYLE), torch.rand(B, C, C); mp = torch.zeros(B, C, N, dtype=torch.bool); mp[:, 0, 1:3] = True
    out = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=st, style_corr=sc)
    assert out.recon.shape == x.shape and out.ranked.shape[:3] == (B, C, N)
    tr = SplitTrainer(); tot, _, _ = tr.compute_loss(m, x, out, mp, nested_sizes=[1, 6], nested_weights=[0.5, 0.5]); tot.backward()
    assert torch.isfinite(tot) and m.style_enc.inp[0].weight.grad is not None and m.mixer.out.weight.grad is not None
    # zero-initialised mixer and gain: the decoder starts as Choir's bank on z, whatever the style
    with torch.no_grad():
        o2 = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=torch.randn(B, C, N_STYLE), style_corr=sc)
    assert torch.allclose(out.recon, o2.recon, atol=1e-5)
    m.eval(); ev = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=st, style_corr=sc)
    assert ev.recon_swap.shape == x.shape and ev.swap_ok.all()
    tr.compute_loss(m, x, ev, mp, nested_sizes=[1, 6], nested_weights=[0.5, 0.5]); assert 'swap_ratio' in tr.epoch_metrics(m, ev)
    assert m.tunes.amp_gain is None
    from model.Choir.head.extractor import TuneExtractor
    amp, z = TuneExtractor(m, list(range(C))).eval()(x, coords, valid_channels=valid, return_z=True)
    assert z.shape == (B, N, C, 32)
    # linear decoder: plain MSE equals the masked / visible weighted patch MSE, FiLM starts neutral, swap test runs
    bp['style']['decoder'] = 'linear'; torch.manual_seed(0); m = build_model(bp, 6); m.enter_masked_phase(freeze_tunes=False)
    out = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=st, style_corr=sc)
    tr = SplitTrainer(); tot, _, _ = tr.compute_loss(m, x, out, mp, unmasked_weight=0.1, ffn_lb_weight=0.0)
    _, w, _ = m._position_weights(x, mp, valid, 0.1)                       # Choir's sample-level masked / visible weights
    ref = (w * (out.recon - x) ** 2).sum() / w.sum()
    assert torch.allclose(tot, ref, rtol=1e-5), (tot, ref)
    tot.backward(); assert m.film.weight.grad is not None and m.head.weight.grad is not None
    assert not any(p.requires_grad for p in m.tunes.parameters())
    with torch.no_grad():
        o2 = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=torch.randn(B, C, N_STYLE), style_corr=sc)
    assert torch.allclose(out.recon, o2.recon, atol=1e-5)
    m.eval(); ev = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=st, style_corr=sc); assert ev.recon_swap.shape == x.shape
    # v11 raw style: no style network, the correlation reaches the mixer's attention; gradients reach both, a padded channel gets s 0
    bp['style']['encoder'] = 'raw'; torch.manual_seed(0); m = build_model(bp, 6); m.enter_masked_phase(freeze_tunes=False)
    assert isinstance(m.style_enc, RawStyle) and m.mixer.corr_w is not None
    with torch.no_grad():
        m.mixer.out.weight.normal_(0, 0.1)
    out = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=st, style_corr=sc)
    tot, _, _ = SplitTrainer().compute_loss(m, x, out, mp, unmasked_weight=1.0, ffn_lb_weight=0.0); tot.backward()
    assert m.style_enc.inp[0].weight.grad.abs().sum() > 0 and m.mixer.corr_w.grad is not None
    assert m.style_enc(st, sc, coords, valid)[0][1, 5].abs().max() == 0
    with torch.no_grad():
        m.mixer.corr_w.fill_(1.0); o1 = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=st, style_corr=sc)
        o2 = m(x, coords, bool_masked_pos=mp, valid_channels=valid, style=st, style_corr=sc * 0)
    assert not torch.allclose(o1.recon, o2.recon, atol=1e-6)               # the correlation changes the output once its weight is not 0


PLUGIN = BasePlugin(build=build_model, trainer_cls=SplitTrainer)

if __name__ == '__main__':
    _selfcheck(); print('Split (v2) selfcheck ok')
