from types import SimpleNamespace

import torch
import torch.nn as nn

from model.Choir.source_bank import SourceBank
from model.Choir.embeddings import RelativeSpatialBias, SpatialTemporalEmbeddings
from model.Choir.encoder import TSAEncoder
from model.Choir.head.config import needs_tune, needs_raw, needs_latent
from model.Choir.head.extractor import TuneExtractor
from model.Choir.head.feature_head import FeatureHead
from model.Choir.patches import fold_sum


def _ema_update(buf, val, decay=0.99):
    """In-place EMA update, skipped if val is NaN/Inf. A plain `.mul_(decay).add_(val,
    alpha=1-decay)` permanently poisons buf the moment val is ever NaN even once (a single
    bad batch, e.g. a transient fp16-autocast overflow early in training): NaN propagates
    through every future update (decay*NaN + (1-decay)*anything = NaN), so a diagnostic
    stuck NaN for an entire run can trace back to one early outlier batch long since
    recovered from. Skipping non-finite updates lets the EMA keep tracking real values."""
    if torch.isfinite(val):
        buf.mul_(decay).add_(val, alpha=1 - decay)


def _restore_phase(module, incompatible_keys):
    """load_state_dict post-hook: re-apply the checkpoint's phase flags (plain
    attributes, not state). Does not freeze anything."""
    if bool(module.masked_phase):
        module.enter_masked_phase(freeze_tunes=False)
    else:
        module.enter_tokenizer_phase()


class ChoirPretrain(nn.Module):
    """
    Spatiotemporal tune-dictionary EEG tokenizer. Goal is explainable, per-patch embeddings (not a discrete vocabulary):
    channel-count invariant (cross-dataset unification still matters) but NOT
    length-invariant (each patch keeps its own embedding, for temporal localization of
    events within a trial).

    Pipeline: encoder -> SourceBank (K waves shared by all channels of a patch position, each channel
    scaling every wave by its own amplitude) -> reconstruction, summed directly in patch space (no
    separate decoder stage); every tune is active everywhere.

    Trains in two phases of one run (train_pretrain.py, CONTEXT.md:
    Tokenizer stage / Masked stage):
    - enter_tokenizer_phase(): every block runs with temporal mixing only (spatial
      attention and the coordinate embedding off), no masking (bool_masked_pos=None) —
      encoder + SourceBank train jointly on single-channel features, so the tune dictionary
      isn't built from cross-channel-mixed input.
    - enter_masked_phase(freeze_tunes): every block runs, spatial attention + coord
      embedding on, bool_masked_pos set. SourceBank optionally frozen.
    The phase is a buffer, so any load_state_dict restores it (_restore_phase).
    """
    def __init__(
        self,
        embed_dim=100,
        enc_depth=12,
        mlp_ratio=4.0,
        patch_len=20,
        spatial_heads=10,
        dropout=0.0,
        num_channels=1,
        spatial_embedding=True,
        n_tunes=16,
        tune_hidden_width=16,
        tune_wave_span='patch',
        tune_window_len=None,
        noise_tunes=None,
        noise_attend=False,
        tune_wave_hidden=None,
        n_routed_ffn_experts=4,
        n_shared_ffn_experts=1,
        ffn_top_k=2,
        patch_stride=None,
        fope_train_len=None,
        parallel_attention=False,
        mask_position=False,
        temporal_position='fope',
    ):
        super().__init__()
        self.patch_len = patch_len
        # patch_stride: which samples a masked run truly hides (_position_weights, 50% overlap).
        # Falls back to patch_len (non-overlapping) matching PretrainDataset.
        self.patch_stride = patch_stride or patch_len
        self.head_dim = embed_dim
        self.num_channels = num_channels

        self.embed   = SpatialTemporalEmbeddings(patch_len, embed_dim, spatial=spatial_embedding, mask_position=mask_position)
        self.encoder = TSAEncoder(embed_dim, depth=enc_depth, num_heads=spatial_heads, mlp_ratio=mlp_ratio,
                                   dropout=dropout,
                                   n_routed_ffn_experts=n_routed_ffn_experts, n_shared_ffn_experts=n_shared_ffn_experts,
                                   ffn_top_k=ffn_top_k, parallel_attention=parallel_attention, temporal_position=temporal_position,
                                   # FoPE's training length in patches (default 19 = a 5 s window of 100-sample patches at stride 50; ablation A1 sets 39 for patch 50)
                                   **({} if fope_train_len is None else {'fope_train_len': int(fope_train_len)}))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        # Masked tokens swap their CONTENT for mask_token before the coord embedding is added (MAE convention), so a masked token knows its channel's place
        # but not its time (there is no absolute time term; FoPE only rotates q and k): mask_position adds the distance to the nearest visible patch.
        # Zero-padded (missing) channels are left out of spatial attention as keys (TSABlock).
        # spatial_embedding: Fourier coordinate embedding + a directional relative-position bias in
        # every block's spatial attention (RelativeSpatialBias), on or off together (the ablation).
        self.spatial_bias = RelativeSpatialBias(enc_depth, spatial_heads) if spatial_embedding else None

        # K shared waves x per-channel amplitudes (the tunes); the tune dictionary (TuneBank) was removed 2026-11-04
        self.tunes = SourceBank(embed_dim, patch_len, n_tunes=n_tunes, hidden_width=tune_hidden_width,
                                wave_span=tune_wave_span, patch_stride=self.patch_stride, window_len=tune_window_len, n_noise=sum(noise_tunes or []), noise_attend=noise_attend,
                                wave_hidden=tune_wave_hidden)
        self.noise_tunes = list(noise_tunes or [])
        # convenience alias — viz/checker code reads it off the model directly
        self.n_tunes = self.tunes.n_tunes
        self.tunes_frozen = False
        self.register_buffer('masked_phase', torch.tensor(False))
        self.register_load_state_dict_post_hook(_restore_phase)

        # EMA health of the FFN MoE routers (MoEFFN/FFNRouter, one per TSABlock, averaged
        # across blocks by TSAEncoder.forward), see update_ffn_router_metrics below.
        self.register_buffer('ema_ffn_router_entropy',  torch.tensor(0.0))
        self.register_buffer('ema_ffn_router_load_std', torch.tensor(0.0))
        self.register_buffer('ema_ffn_gate_entropy',    torch.tensor(0.0))

    def enable_coord_embed(self):
        """Coordinate embedding ONLY — each channel's token learns WHERE it is, with no
        cross-channel content mixing (that is enable_spatial's MHA half, below). Kept as
        a standalone manual/experimental toggle (no longer auto-called anywhere in the
        training path: it measurably did nothing during the Tokenizer stage, no matter how the embedding's
        own architecture was fixed, because per-channel content already differentiates
        channels enough for that stage's loss without it).

        Was originally meant to let amp_i(z_c) become position-aware even while tunes
        stay single-channel (SourceBank can't otherwise tell "alpha at Oz" from "alpha at
        Fz" when the raw content happens to coincide) — a real idea, just not one the
        Tokenizer stage's own reconstruction objective rewards learning. enable_spatial
        (below) now enables this alongside cross-channel attention in the Pretrain
        stage instead, where position could plausibly matter for attending across
        channels."""
        self.embed.enable_spatial()

    def enable_spatial(self):
        self.embed.enable_spatial()
        self.encoder.enable_spatial()

    def enable_temporal(self):
        self.encoder.enable_temporal()

    def enter_tokenizer_phase(self):
        self.masked_phase.fill_(False)
        self.enable_temporal()

    def enter_masked_phase(self, freeze_tunes=True):
        """Freeze before enable_spatial: a frozen dictionary never sees mixed z. With
        freeze_tunes=False it trains on mixed z, so per-tune amp is no longer a
        source topomap."""
        self.masked_phase.fill_(True)
        if freeze_tunes:
            self.freeze_tunes()
        self.enable_temporal()
        self.enable_spatial()

    def freeze_tunes(self):
        """
        End of Tokenizer stage: lock SourceBank so the Masked stage's frozen reconstruction
        target stops moving: two-stage/sequential rather than joint-warmup-then-freeze.
        """
        for p in self.tunes.parameters():
            p.requires_grad_(False)
        self.tunes_frozen = True

    @torch.no_grad()
    def update_ffn_router_metrics(self, ffn_router_entropy, ffn_router_load_std, ffn_gate_entropy):
        """EMA smoothing of the FFN MoE router health — see TSAEncoder.forward (encoder.py) for where these three
        already-averaged-across-blocks values come from. Called from
        ChoirTrainer.update_diagnostics with out.ffn_router_entropy/out.ffn_router_load_std/
        out.ffn_gate_entropy, same call site as update_head_metrics."""
        _ema_update(self.ema_ffn_router_load_std, ffn_router_load_std)
        _ema_update(self.ema_ffn_router_entropy, ffn_router_entropy)
        _ema_update(self.ema_ffn_gate_entropy, ffn_gate_entropy)

    def stage_features(self, x, coords, time_idx=None, bool_masked_pos=None, valid_channels=None):
        """Returns (z [B, C, N, D], ffn_lb_loss scalar) — ffn_lb_loss is the summed
        load-balance loss of every TSABlock's MoEFFN (see encoder.TSAEncoder)."""
        z = self.embed(x, coords=coords, bool_masked_pos=bool_masked_pos,
                       mask_token=self.mask_token)  # [B, C, N, D]
        bias = self.spatial_bias(coords) if self.spatial_bias is not None and coords is not None else None
        # a window's zero-padded tail patches (zero on every channel) are left out of temporal attention
        valid_patches = x.abs().amax(dim=(1, 3)) > 0                                    # [B, N]
        return self.encoder(z, valid_channels, bias, valid_patches)  # [B, C, N, D], ffn_lb_loss

    @torch.no_grad()
    def encode_tunes(self, x, coords, time_idx=None, valid_channels=None):
        """Unmasked tune code for analysis/viz: SourceBank output (recon [G, C, L], amp
        [G, C, n_tunes] h [G, n_tunes]; G = B*N positions, b*N + n), no ranked contents.
        """
        B, C, N, L = x.shape
        z, _ = self.stage_features(x, coords, time_idx=time_idx, valid_channels=valid_channels)
        z_g = z.permute(0, 2, 1, 3).reshape(B * N, C, -1)
        vc_g = None if valid_channels is None else valid_channels.unsqueeze(1).expand(B, N, C).reshape(B * N, C)
        return self.tunes(z_g, valid_channels=vc_g, bn=(B, N))

    def forward(self, x, coords, time_idx=None, bool_masked_pos=None, valid_channels=None):
        """
        x: [B, C, N, L], coords: [B, C, 3]
        bool_masked_pos: [B, C, N] bool — None during the Tokenizer stage (no masking);
        pass real masks only in the Masked stage, once temporal/spatial mixing are enabled
        and the tunes are frozen (see enable_temporal/enable_spatial/freeze_tunes).
        valid_channels: [B, C] bool, True=real (not zero-padded) channel, or None. Passed into
        SourceBank (padded channels stay out of h) and carried through on the returned
        SimpleNamespace so get_loss/_recon_loss can exclude padded channels from the loss — a
        zero-padded channel's "reconstruction" is meaningless signal, not a real target. Padded
        channels still decode/reconstruct like any other.
        returns SimpleNamespace(recon [B,C,N,L], h [G, n_tunes] tune strengths and amp
        [G, C, n_tunes] (G = B*N patch positions, b*N + n; SourceBank.decode re-expands amp),
        ranked [B, C, N, n_tunes, L] (every tune's content, strongest first per patch: the nested loss), ffn_lb_loss scalar (TSABlock MoEFFN routers, summed across blocks), FFN
        router health.
        """
        B, C, N, L = x.shape

        z, ffn_lb_loss = self.stage_features(x, coords, time_idx=time_idx, bool_masked_pos=bool_masked_pos,
                                              valid_channels=valid_channels)  # [B, C, N, D]
        # Channel-grouped layout for SourceBank: [B, C, N, *] -> permute to [B, N, C, *]
        # then merge (B, N) — adjacent after the permute, so the merge is a safe reshape
        # (docs/agents/reshape-pitfalls.md; permute forces a copy, contiguity handled by
        # reshape itself). One group = one patch position with all its channels.
        G = B * N
        z_g = z.permute(0, 2, 1, 3).reshape(G, C, -1)          # [G, C, D]

        vc_g = None
        if valid_channels is not None:
            # [B, C] -> broadcast over N -> [G, C]: real channels only in h.
            vc_g = valid_channels.unsqueeze(1).expand(B, N, C).reshape(G, C)

        out = self.tunes(z_g, valid_channels=vc_g, rank=True, bn=(B, N))

        recon = out.recon.reshape(B, N, C, L).permute(0, 2, 1, 3)  # back to [B, C, N, L]

        return SimpleNamespace(
            recon=recon,
            h=out.h,
            amp=out.amp,   # [G, C, n_tunes] (G = B*N), for SourceBank.decode
            # [B, C, N, S, L] (G = B*N rows split into adjacent B, N): rank-ordered content, the nested loss
            ranked=out.ranked.reshape(B, N, C, *out.ranked.shape[2:]).permute(0, 2, 1, 3, 4),
            ffn_lb_loss=ffn_lb_loss,
            ffn_router_entropy=self.encoder.last_ffn_router_entropy,
            ffn_router_load_std=self.encoder.last_ffn_router_load_std,
            ffn_gate_entropy=self.encoder.last_ffn_gate_entropy,
            valid_channels=valid_channels,
        )

    def _position_weights(self, x, bool_masked_pos, valid_channels, unmasked_weight):
        """-> (valid [B, C, N, 1], w [B, C, N, L], hidden [B, C, N, L] or None). valid: 1 on real
        channels AND real patches. A patch that is exactly zero on every channel is time padding
        (a window's zero tail, see IO/preprocessing.py's window_continuous_signal) -- z-scored
        real EEG is never all-zero across a whole patch. hidden: a SAMPLE counts as masked only
        if every patch covering it is masked -- with 50% patch overlap, the outer half of a run's
        first/last masked patch is also inside a visible neighbour, so it is visible content,
        not a reconstruction target. w: valid, times (1 on hidden samples, unmasked_weight on
        visible ones) in the masked phase."""
        B, C, N, L = x.shape
        valid = x.new_ones(B, C, 1, 1) if valid_channels is None \
            else valid_channels.view(B, C, 1, 1).to(x.dtype)
        real_patch = (x.abs().amax(dim=(1, 3)) > 0).to(x.dtype).view(B, 1, N, 1)
        valid = valid * real_patch
        if bool_masked_pos is None:
            return valid, valid.expand(B, C, N, L), None
        stride = self.patch_stride
        m = bool_masked_pos.to(x.dtype).unsqueeze(-1).expand(B, C, N, L)
        n_cover = fold_sum(torch.ones(N, L, device=x.device, dtype=x.dtype), stride)       # [T]
        hidden = (fold_sum(m, stride) > n_cover - 0.5).to(x.dtype).unfold(-1, L, stride)  # [B, C, N, L]
        return valid, valid * (hidden + unmasked_weight * (1.0 - hidden)), hidden

    BANDS = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 45), 'high': (45, 90)}

    @classmethod
    def _band_errors(cls, e, x, valid, fs=200.0):
        """Relative reconstruction error per band for the log: error power / target power in each band (rFFT of every
        valid patch; 0 = perfect, 1 = predicting zero), all valid positions as mse_patch. Patch bins are 2 Hz wide at
        100 samples, so delta is the 2 Hz bin alone. shortcut: fs fixed at 200 Hz.
        Returned as per-band sums ('<band>_num' error power, '<band>_den' target power): train_pretrain.py divides the
        epoch sums, so the logged value is the ratio over the epoch. A per-batch ratio explodes on a batch with almost
        no power in a band (a single pure-50 Hz BI2014a window in val, 2026-10-17)."""
        L = e.shape[-1]; f = torch.fft.rfftfreq(L, 1 / fs, device=e.device)
        v = valid.expand(*e.shape[:3], 1)                                   # [B, C, N, 1]
        Pe, Px = (torch.fft.rfft(t, dim=-1).abs().pow(2) * v for t in (e, x))
        out = {}
        for b, (lo, hi) in cls.BANDS.items():
            sel = (f >= lo) & (f < hi)
            out[f'{b}_num'], out[f'{b}_den'] = float(Pe[..., sel].sum()), float(Px[..., sel].sum())
        return out

    # Nested sets (default): the strongest S/8, S/4, S/2 and all S tunes, weighted 1/8, 1/8, 1/4, 1/2 -- half the
    # weight on the full reconstruction, so the first tunes cannot dominate.
    NESTED_FRACTIONS, NESTED_WEIGHTS = (1 / 8, 1 / 4, 1 / 2, 1), (0.125, 0.125, 0.25, 0.5)

    def _recon_loss(self, recon, x, ranked, bool_masked_pos, valid_channels=None,
                    mse_patch_weight=1.0, unmasked_weight=1.0, nested_sizes=None, nested_weights=None, band_weight=False, mp_weight=0.0, noise=None, noise_weight=1.0):
        """Recon loss: the nested reconstruction loss (docs/notes/decisions/0018-nested-reconstruction-loss.md; adopted 2026-10-17 over 3 seeds,
        docs/notes/cards/2026-10-17-nested-loss-retest.md) -- per patch, sum_k w_k * |x - (strongest s_k tunes)|^2,
        tunes ranked per patch by strength (ranked [B, C, N, S, L], SourceBank.forward), nothing detached. The last
        size is every tune, so that term is the plain patch MSE (nested_sizes [S] + nested_weights [1] is plain MSE,
        bit-identical). The smaller sets penalise a tune that repeats a stronger one's content: the anti-duplicate
        job of the MP residual loss it replaced (ADR 0011; MP code removed 2026-10-17). Defaults: NESTED_FRACTIONS /
        NESTED_WEIGHTS ([3, 6, 12, 24] at 24 tunes).

        Position weights: padded channels 0; in the masked phase masked positions 1 and visible
        positions `unmasked_weight` (0 = standard MAE, loss on masked patches only; 1 = every
        position counts equally). With bool_masked_pos=None (tokenizer phase) every valid position
        is a target and unmasked_weight is unused.

        Removed terms, with the evidence: the overlap-added trial MSE (it let
        neighbouring patches disagree on their shared samples as long as the crossfade averaged
        out; without it seam disagreement fell 40%), a masked STFT loss (0019); a window level (0011); spectral
        whitening of the error (full to 90 Hz, then partial S^-1/2 to 40 Hz: it did not beat plain error,
        docs/notes/cards/2026-10-17-whitened-mse.md and 2026-10-17-partial-whitening-mse-mp.md; removed 2026-10-18).

        Logged mse_patch stays the plain all-valid-position MSE, comparable across phases
        whatever the weights, and mse_nested_<k> each set's plain error. masked/unmasked are a diagnostic split.
        Returns (weighted total, l_masked, l_unmasked).
        """
        recon, x = recon.float(), x.float()
        valid, w, hidden = self._position_weights(x, bool_masked_pos, valid_channels, unmasked_weight)

        def wmean(err, wt):
            wt = wt.expand_as(err)
            s = wt.sum()
            return (wt * err).sum() / s if s > 0 else err.new_zeros(())

        K = ranked.shape[3]
        noise_loss = None
        if self.noise_tunes:
            noise_loss, noise_log, ranked = self._noise_loss(x, ranked, valid, noise)
        nested_sizes = list(nested_sizes or [int(K * f) for f in self.NESTED_FRACTIONS])
        nested_weights = list(nested_weights or self.NESTED_WEIGHTS)
        assert nested_sizes == sorted(set(nested_sizes)) and nested_sizes[0] > 0 and nested_sizes[-1] == K, \
            f"nested_sizes {nested_sizes}: increasing, last = every tune ({K})"
        assert len(nested_weights) == len(nested_sizes) and abs(sum(nested_weights) - 1) < 1e-6, \
            f"nested_weights {nested_weights}: one per size, summing to 1"
        sel = torch.as_tensor([k - 1 for k in nested_sizes], device=x.device)
        prefix = ranked.float().cumsum(dim=3).index_select(3, sel)                     # [B, C, N, P, L]
        nw = torch.as_tensor(nested_weights, dtype=x.dtype, device=x.device).view(1, 1, 1, -1, 1)
        nested_d = prefix - x.unsqueeze(3)                                             # [B, C, N, P, L]
        if band_weight:   # fixed DCT-domain gain (docs/notes/cards/2026-11-13-beta-reconstruction.md, adopted 2026-11-13) sqrt(w_m), w_m = 1 below 13 Hz, m/13 at 13-45 Hz, 1 above
            Bd = self.tunes.B.to(nested_d.dtype); Lp = Bd.shape[0]
            f_ = torch.arange(Lp, device=x.device, dtype=nested_d.dtype) * (100 / Lp)        # DCT index m sits at m * fs / (2 L) Hz (fs 200: m Hz at patch 100); shortcut: fs fixed at 200 Hz
            g = torch.where((f_ >= 13) & (f_ < 45), f_ / 13, torch.ones_like(f_)).sqrt()
            nested_d = ((nested_d @ Bd.T) * g) @ Bd
        nested_err = nested_d.pow(2)                                                   # [B, C, N, P, L]
        total = mse_patch_weight * wmean((nested_err * nw).sum(dim=3), w)
        mp = None
        if mp_weight:   # MP residual loss (ADR 0011, brought back 2026-12-03): rank m graded against x minus the stronger ranks' detached contributions
            rd = ranked.float().detach()
            mp_err = (ranked.float() - (x.unsqueeze(3) - (rd.cumsum(dim=3) - rd))).pow(2)[:, :, :, sum(self.noise_tunes):].mean(dim=3)   # [B, C, N, L], mean over ranks (the noise tunes stand in front and are not graded: the free tunes' target is x minus them)
            mp = wmean(mp_err, w)
            total = total + mp_weight * mp
        if noise_loss is not None:
            total = total + noise_weight * noise_loss

        patch_err = (recon - x).pow(2)
        with torch.no_grad():
            plain_patch = wmean(patch_err, valid)
            l_masked, l_unmasked = 1.0, plain_patch
            if bool_masked_pos is not None:
                l_masked = wmean(patch_err, valid * hidden)
                l_unmasked = wmean(patch_err, valid * (1.0 - hidden))
            bands = self._band_errors(recon - x, x, valid)
            nested_plain = {f'nested_{k}': wmean(nested_err[:, :, :, i], valid).item() for i, k in enumerate(nested_sizes)}
        # Logged as mse_<name> (train_pretrain.py reads _last_loss_terms; plugin.py matches 'mse_').
        self._last_loss_terms = {'patch': plain_patch.item(), **{f'band_{b}': v for b, v in bands.items()}, **nested_plain}
        if mp is not None:
            self._last_loss_terms['mp'] = mp.item()
        if noise_loss is not None:
            self._last_loss_terms.update(noise_log, noise=noise_loss.item())
        return total, l_masked, l_unmasked

    def _noise_loss(self, x, ranked, valid, noise):
        """The noise tunes' ICA term (docs/notes/cards/2026-12-04-noise-tunes.md). ranked [B, C, N, K, L] with the noise tunes in front (SourceBank._order), self.noise_tunes = tunes per class.
        noise = (target [B, Q, C, N, L], guided [B, Q] bool), Q = classes, or None (no targets in the batch: nothing is guided).
        Per guided window and class: sum (y - t)^2 / (sum t^2 + 0.05 sum x^2), y = the class's summed tunes, over valid channels and patches, masked or not.
        Returns (mean over the guided pairs, log sums, ranked with the UNGUIDED classes' tunes detached: there only the reconstruction could train them, and it would pull brain signal in)."""
        B, Q = x.shape[0], len(self.noise_tunes)
        if noise is None:
            target, guided = x.new_zeros(B, Q, *x.shape[1:]), torch.zeros(B, Q, dtype=torch.bool, device=x.device)
        else:
            target, guided = noise[0].float(), noise[1]
        v, parts, terms, log, a = valid.expand_as(x), [], [], {}, 0
        ex = (x.pow(2) * v).sum((1, 2, 3))                                                             # [B]
        for q, k in enumerate(self.noise_tunes):
            part = ranked[:, :, :, a:a + k]; a += k; g = guided[:, q]; y = part.float().sum(3); t = target[:, q]
            err, et, ey = (((y - t).pow(2) * v).sum((1, 2, 3)), (t.pow(2) * v).sum((1, 2, 3)), (y.pow(2) * v).sum((1, 2, 3)))
            terms.append((err / (et + 0.05 * ex).clamp(min=1e-6))[g])
            parts.append(torch.where(g[:, None, None, None, None], part, part.detach()))
            n = 'eye muscle'.split()[q]                                                                # pooled over the epoch: error and energy against the target (guided), energy share of the EEG where unguided
            log.update({f'{n}_err_num': err[g].sum().item(), f'{n}_err_den': et[g].sum().item(), f'{n}_energy_num': ey[g].sum().item(), f'{n}_energy_den': et[g].sum().item(),
                        f'{n}_unguided_num': ey[~g].sum().item(), f'{n}_unguided_den': ex[~g].sum().item(), f'{n}_guided_num': float(g.sum()), f'{n}_guided_den': float(B)})
        terms = torch.cat(terms)
        loss = terms.mean() if len(terms) else x.new_zeros(())
        return loss, log, torch.cat(parts + [ranked[:, :, :, a:]], 3)

    def get_loss(self, x, recon, ranked, bool_masked_pos=None,
                 mse_patch_weight=1.0, unmasked_weight=1.0,
                 ffn_lb_loss=None, ffn_lb_weight=0.01, valid_channels=None,
                 nested_sizes=None, nested_weights=None, band_weight=False, mp_weight=0.0, noise=None, noise_weight=1.0):
        """
        Returns (total, l_masked, l_unmasked).

        Reconstruction term is _recon_loss's nested loss (see its docstring for mse_patch_weight /
        unmasked_weight / nested_*). Dictionary shaping (no near-duplicate tunes) is the nested
        sets' job; earlier attempts -- activation decorrelation / negentropy, then the MP residual loss
        (ADR 0011) -- were measured and dropped.

        Tokenizer stage (bool_masked_pos=None): full reconstruction, l_masked=1.0
        placeholder (nothing masked yet).

        ffn_lb_loss (MoEFFN routers' load-balance loss, summed across TSABlocks) is added unconditionally, both stages: it comes
        from the encoder, which keeps training through the Masked stage (freeze_tunes()
        never locks the encoder).
        """
        total, l_masked, l_unmasked = self._recon_loss(
            recon, x, ranked, bool_masked_pos, valid_channels=valid_channels,
            mse_patch_weight=mse_patch_weight, unmasked_weight=unmasked_weight,
            nested_sizes=nested_sizes, nested_weights=nested_weights, band_weight=band_weight, mp_weight=mp_weight, noise=noise, noise_weight=noise_weight)

        if ffn_lb_loss is not None:
            total = total + ffn_lb_weight * ffn_lb_loss
        return total, l_masked, l_unmasked

    def get_metrics(self):
        metrics = {}

        # Per-block contribution norm — direct measure of how much each encoder block
        # actually changes its input (not the skip-gate proxy above, which conflates
        # "shallow skip re-injected" with "deep processing did nothing"). For a block
        # right before a pool point, this already has that block's own gate folded in
        # (see TSAEncoder.forward) — its real surviving contribution, not just its raw
        # pre-gate delta. Only populated after an eval-mode forward pass
        # (validate_one_epoch), same convention as the other diagnostics that gate on
        # `not self.training`.
        block_norms = getattr(self.encoder, 'last_block_norms', None)
        if block_norms:
            for i, v in enumerate(block_norms):
                metrics[f'block_norm_{i}'] = v

        # Largest branch output magnitude anywhere in the encoder, measured BEFORE
        # LayerScale shrinks it (see TSABlock._watch). The norms bound each branch's input
        # and each block's output; nothing bounds the middle, and LayerScale hides it from
        # block_norm. Early warning: this climbs for epochs before a float ceiling is
        # actually crossed, while every other diagnostic still looks healthy — v13 died
        # that way. Judge it against the training dtype's ceiling (65504 for fp16); order
        # 1-10 is normal, hundreds means the next run dies whatever the loss curve says.
        # No separate headroom fraction: it is this number over a constant, and it rounds
        # to 0.0000 in the log across the entire healthy range.
        branch_max = getattr(self.encoder, 'last_branch_max', None)
        if branch_max is not None:
            metrics['branch_max'] = branch_max.item()

        # FFN router health — see update_ffn_router_metrics above (per-TSABlock MoEFFN routers,
        # averaged across blocks).
        metrics['ffn_router_entropy']  = self.ema_ffn_router_entropy.item()
        metrics['ffn_router_load_std'] = self.ema_ffn_router_load_std.item()
        metrics['ffn_gate_entropy']    = self.ema_ffn_gate_entropy.item()

        return metrics


class FinetuneModel(nn.Module):
    """Frozen Choir backbone + one FeatureHead (model/Choir/head/). Call signature
    matches the old finetune classes so train_finetune.py is unchanged: forward -> (logits, None, None)."""
    def __init__(self, backbone, head_cfg, channel_idx):
        super().__init__()
        self.backbone = backbone
        for p in backbone.parameters():
            p.requires_grad_(False)
        self.register_buffer('channel_idx', torch.as_tensor(channel_idx, dtype=torch.long))
        self.head_cfg = head_cfg
        if needs_latent(head_cfg):
            raise NotImplementedError("latent_* head entries run from the feature cache (train_finetune.py) only")
        tune = needs_tune(head_cfg)
        self.extractor = TuneExtractor(backbone, channel_idx) if tune else None
        if tune:
            assert head_cfg['num_tunes'] == backbone.n_tunes, "num_tunes must equal the tune count"
        self.head = FeatureHead(head_cfg)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()   # frozen: no dropout noise
        return self

    def forward(self, x, coords, time_idx=None, valid_channels=None, pad_mask=None):
        B, C = x.shape[:2]
        vm = valid_channels if valid_channels is not None else x.new_ones(B, C, dtype=torch.bool)
        inp = {}
        with torch.no_grad():
            if self.extractor is not None:
                inp['tune'] = self.extractor(x, coords, time_idx, vm)
            if needs_raw(self.head_cfg):
                inp['raw'] = x[:, self.channel_idx] * vm[:, self.channel_idx].float()[:, :, None, None]
        return self.head(inp), None, None

    @classmethod
    def from_checkpoint(cls, backbone, ckpt):
        from IO.config import legacy_ckpt
        ckpt = legacy_ckpt(ckpt)                                       # names from before the 2026-12-01 rename (atom_power -> tune_power, ...)
        cfg = dict(ckpt['head_config'])
        channel_idx = cfg.pop('channel_idx')
        model = cls(backbone, cfg, channel_idx)
        model.head.load_state_dict(ckpt['model_state_dict'])
        return model
