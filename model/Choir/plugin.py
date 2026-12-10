"""Choir's implementation of the shared model-plugin contract (model/base_trainer.py,
model/base_plugin.py)."""

import torch

from model.Choir.Choir import ChoirPretrain
from model.base_trainer import BaseTrainer
from model.base_plugin import BasePlugin


def _check_removed(bp):
    """Options removed 2026-11-04 (SourceBank variant C, no pre-norms, is the only design): their default-equivalent values still load, anything else raises."""
    src = bp.get('source') or {}
    for k, ok in (('use_rms', False), ('amp_raw', False), ('rms_in', False), ('adapt', True)):
        if src.get(k, ok) != ok:
            raise ValueError(f"model_params.Choir.pretrain.source.{k} was removed 2026-11-04 (variant C is the only design); backbones trained with it can no longer be rebuilt")
    if src.get('n_basis', bp.get('patch_len', 20)) != bp.get('patch_len', 20):
        raise ValueError("source.n_basis was removed 2026-11-04 (the basis has patch_len functions)")
    if bp.get('pre_norm', False):
        raise ValueError("pre_norm=true was removed 2026-11-04 (no norm in front of the sub-layers); backbones trained with it can no longer be rebuilt")


def build_model(bp, num_channels):
    """bp: config['model_params']['Choir']['pretrain']."""
    _check_removed(bp)
    sb = bp.get('tune_bank', {})
    moe_ffn = bp.get('moe_ffn', {})

    return ChoirPretrain(
        embed_dim=bp.get('embed_dim', 100),
        enc_depth=bp.get('enc_depth', 12),
        mlp_ratio=moe_ffn.get('mlp_ratio', 4.0),
        patch_len=bp.get('patch_len', 20),
        spatial_heads=bp.get('spatial_heads', 8),
        dropout=bp.get('dropout', 0.0),
        num_channels=num_channels,
        spatial_embedding=bp.get('spatial_embedding', True),
        n_tunes=sb.get('n_tunes', 16),
        tune_hidden_width=sb.get('hidden_width', 16),
        n_routed_ffn_experts=moe_ffn.get('n_routed_experts', 4),
        n_shared_ffn_experts=moe_ffn.get('n_shared_experts', 1),
        ffn_top_k=moe_ffn.get('top_k', 2),
        # patch_stride duplicates preprocess_params (same convention as patch_len
        # above) — the shared build_model(bp, num_channels) interface
        # (model/factory.py) doesn't pass preprocess_params through.
        patch_stride=bp.get('patch_stride'),
        fope_train_len=bp.get('fope_train_len'),
        parallel_attention=bp.get('parallel_attention', False),
        mask_position=bp.get('mask_position', False),
        temporal_position=bp.get('temporal_position', 'fope'),
        tune_wave_span=sb.get('wave_span', 'patch'),                # 'spectrum': card 2026-12-03-spectral-tunes
        tune_wave_hidden=sb.get('wave_hidden'),                     # wave network width, default 2 x embed_dim
        noise_attend=sb.get('noise_attend', False),                 # the noise tunes' waves read their own channel average (same card)
        noise_tunes=sb.get('noise_tunes'),                          # [eye, muscle] tune counts, the first tunes of the bank (card 2026-12-04-noise-tunes)
        tune_window_len=sb.get('window_len'),   # 'fope' | 'fope_alibi' | 'alibi' (TSAEncoder); old checkpoints have no key: FoPE
    )


class ChoirTrainer(BaseTrainer):
    def compute_loss(self, model, x, out, mp, **hparams):
        ffn_lb_weight = hparams.get('ffn_lb_weight', 0.0001)
        return model.get_loss(x, out.recon, out.ranked, bool_masked_pos=mp,
                               mse_patch_weight=hparams.get('mse_patch_weight', 1.0),
                               unmasked_weight=hparams.get('unmasked_weight', 1.0),
                               ffn_lb_loss=out.ffn_lb_loss, ffn_lb_weight=ffn_lb_weight,
                               valid_channels=out.valid_channels,
                               # nested reconstruction loss (docs/notes/decisions/0018-nested-reconstruction-loss.md); unset = ChoirPretrain.NESTED_* defaults
                               nested_sizes=hparams.get('nested_sizes'), nested_weights=hparams.get('nested_weights'),
                               band_weight=hparams.get('band_weight', False),
                               mp_weight=hparams.get('mp_weight', 0.0),         # MP residual loss (ADR 0011), 0 = off
                               noise=hparams.get('noise'), noise_weight=hparams.get('noise_weight', 1.0))   # ICA targets of the noise tunes, from the batch (pretrain_loop.noise_targets)

    @torch.no_grad()
    def epoch_snapshot(self, model):
        D = model.tunes.templates()                                 # the slots' prior waves [n_tunes, patch_len]
        return {'tune_templates': D.float().cpu().numpy()}

    def update_diagnostics(self, model, out):
        model.update_ffn_router_metrics(out.ffn_router_entropy, out.ffn_router_load_std, out.ffn_gate_entropy)

    def epoch_metrics(self, model, out):
        # mse_patch (and the other mse_* terms) are accumulated per-batch and epoch-averaged in
        # train_pretrain.py (train_one_epoch/validate_one_epoch), not added here — this
        # function only ever sees the last batch's out, which would make them a
        # last-batch snapshot instead of an epoch average like every other loss stat.
        metrics = model.get_metrics()
        metrics['ffn_lb_loss'] = out.ffn_lb_loss.item() if hasattr(out.ffn_lb_loss, 'item') else float(out.ffn_lb_loss)
        return metrics


PLUGIN = BasePlugin(
    build=build_model,
    trainer_cls=ChoirTrainer,
)
