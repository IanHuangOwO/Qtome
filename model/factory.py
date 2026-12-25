import torch
from model.Split.plugin import PLUGIN as SPLIT_PLUGIN
from IO.channels import resolve_canonical_channels
from IO.config import legacy, legacy_ckpt

# Adding a model = implement model/<Name>/plugin.py (Trainer/Checker/Plotter + build_model,
# bundled into a BasePlugin) and register the PLUGIN instance here. No other shared file
# needs editing.
MODEL_REGISTRY = {
    'Split': SPLIT_PLUGIN,   # the only model since 2026-12-14 (Choir removed; its backbones are archived on the Expansion drive)
}


def checkpoint_build_config(config, mode='pretrain'):
    """Everything that decides the backbone's architecture, saved inside every pretrain checkpoint:
    a trained backbone is always rebuilt from its own checkpoint, never from a config file that
    may have been edited since it was trained."""
    model_type = config['training_params'][mode].get('model_type', 'Split')
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model type: {model_type}")
    canonical_channels = config.get('preprocess_params', {}).get('canonical_channels')
    if not canonical_channels:
        raise ValueError("preprocess_params.canonical_channels must be set (it fixes the channel count)")
    bc = {'model_type': model_type, 'num_channels': len(resolve_canonical_channels(canonical_channels)),
          'model_params': config['model_params'][model_type]['pretrain']}
    norm = config.get('preprocess_params', {}).get('normalization', 'trial')
    if norm != 'trial':                 # input normalisation the backbone was trained on; absent = 'trial' (keeps older build_configs and cache keys as they were)
        bc['normalization'] = norm
    if config.get('preprocess_params', {}).get('recording_level'):   # S(f) per cap placement (card 2026-12-23-identity-levels); absent = per subject file
        bc['recording_level'] = True
    if config.get('preprocess_params', {}).get('context_patches'):   # v22b: the patches of a training window; at use, trials of one recording fill it together
        bc['context_patches'] = int(config['preprocess_params']['context_patches'])
    if config.get('preprocess_params', {}).get('xspec_taper') is False:   # S(f) without the Hann window (card 2026-12-24-split-v21-1hz-rotation); absent = with it
        bc['xspec_taper'] = False
    return bc


def build_pretrain_from_config(config, mode='pretrain'):
    """A fresh, untrained backbone -- training starts here; a trained one comes from build_from_checkpoint."""
    bc = checkpoint_build_config(config, mode)
    return MODEL_REGISTRY[bc['model_type']].build(bc['model_params'], bc['num_channels'])


def build_from_checkpoint(ckpt):
    """The backbone exactly as trained: built from ckpt['build_config'], weights loaded (the load
    restores its phase flags, backbone _restore_phase)."""
    if 'build_config' not in ckpt:
        raise ValueError("checkpoint has no build_config: trained before the 2026-09-26 encoder redesign, "
                         "the current code cannot rebuild it")
    ckpt = legacy_ckpt(ckpt)                                           # names from before the 2026-10-27 / 2026-12-01 renames
    bc = dict(ckpt['build_config'])
    sd = ckpt['model_state_dict']
    if bc['model_type'] not in MODEL_REGISTRY:
        raise ValueError(f"model_type {bc['model_type']!r} can no longer be rebuilt: Split is the only model since 2026-12-14 (Choir backbones are archived)")
    model = MODEL_REGISTRY[bc['model_type']].build(bc['model_params'], bc['num_channels'])
    model.load_state_dict(sd)
    return model


def optimizer_param_groups(model, weight_decay, lr=None, slow=None):
    """Splits model.parameters() into decay/no-decay groups for AdamW — ndim<=1 params
    (LayerNorm/RMSNorm weights, every bias) get weight_decay=0.0, everything else (linear/
    conv/embedding matrices, SourceBank's coef0 / MLPs, ...) gets the configured decay.
    Standard BERT/ViT-style recipe: decaying a norm's gain or a bias toward zero fights the
    norm's job and has no overfitting-prevention upside (biases have no capacity to
    memorize on their own), so excluding them is a strict improvement, not a tunable
    tradeoff — unlike the decay *value* itself, which does trade fit against generalization.
    slow (training_params.pretrain.slow_lr, card 2026-12-25-split-v23-shared-style): {'prefixes': [...], 'factor': f}; those modules start from f * lr, in groups of their own, with their
    gradient clipped apart from the rest (v23: the style parts' norm of 100-900 set the clipping of the whole model)."""
    split = lambda ps, **kw: [{'params': [p for p in ps if p.ndim > 1], 'weight_decay': weight_decay, **kw}, {'params': [p for p in ps if p.ndim <= 1], 'weight_decay': 0.0, **kw}]
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]; pre = tuple(slow['prefixes']) if slow else ()
    if not slow:
        return split([p for _, p in named])
    late = [p for n, p in named if n.startswith(pre)]
    if not late:
        raise ValueError(f'slow_lr: no parameter starts with {pre}')
    return split([p for n, p in named if not n.startswith(pre)]) + split(late, lr=lr * float(slow['factor']), own_clip=True)


def load_backbone(config, checkpoint_path=None, mode='finetune'):
    """Frozen-backbone loader shared by the finetune builders and the feature cache."""
    path = checkpoint_path or config['training_params'][mode]['pretrained_checkpoint']
    return build_from_checkpoint(torch.load(path, map_location='cpu', weights_only=False))


def legacy_path(path):
    """A path stored in a checkpoint before the renames (output/Qtome/qtome_..., output/Qlet/qlet_...) -> its current place."""
    return legacy(path)


def load_finetune_checkpoint(config, path, device):
    """Rebuild a finetune model from a head checkpoint: backbone from ckpt['backbone_checkpoint'],
    head from ckpt['head_config'] (no shape inference)."""
    from model.Split.backbone import FinetuneModel
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    backbone = load_backbone(config, legacy_path(ckpt['backbone_checkpoint']))
    return FinetuneModel.from_checkpoint(backbone, ckpt).to(device).eval()
