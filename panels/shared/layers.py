"""The representation at every depth of a Choir backbone, read with forward hooks (model/ is not touched): the embedding output, each
encoder block's output (the last one is z, asserted), the signed tune gains a (SourceBank.dense_amp, what the finetune head reads) and
their log power log(a^2 + 1e-4) (power is a square of a: a linear readout of the signed gains cannot see it; the floor is ~ the 10th percentile of a^2),
and both side by side (gains_both: the head's pairing of tune_power and signed_a, at token level; the consumers z-score it per feature
with `zscore`, since the two halves have different scales).
Used by the representation and layer_probe panels."""
import torch
from IO.config import legacy_ckpt


def layer_names(model):
    return ['embed', *(f'block{i + 1}' for i in range(len(model.encoder.blocks))), 'gains', 'gains_power', 'gains_both']


@torch.no_grad()
def layer_outputs(model, x, coords, valid):
    """x [B, C, N, L], coords [B, C, 3], valid [B, C] bool -> one tensor [B, C, N, F] per layer_names entry (float32; padded channels
    included, zero gains there). Unmasked input."""
    outs, hooks = [], [model.embed.register_forward_hook(lambda m, i, o: outs.append(o))]
    hooks += [b.register_forward_hook(lambda m, i, o: outs.append(o[0])) for b in model.encoder.blocks]
    try:
        z, _ = model.stage_features(x, coords, valid_channels=valid)
    finally:
        for h in hooks:
            h.remove()
    assert len(outs) == len(model.encoder.blocks) + 1 and torch.equal(outs[-1], z), 'the last block output is not z'
    B, C, N, _ = z.shape
    zg = z.permute(0, 2, 1, 3).reshape(B * N, C, -1)                                          # G = b * N + n, as TuneExtractor
    vg = valid[:, None].expand(B, N, C).reshape(B * N, C)
    amp = model.tunes.dense_amp(zg, valid_channels=vg).reshape(B, N, C, -1).permute(0, 2, 1, 3) * valid[:, :, None, None].to(z.dtype)
    a = amp.float(); lp = torch.log(a.square() + 1e-4)
    return [o.float() for o in outs] + [a, lp, torch.cat([a, lp], -1)]


def zscore(t):
    """Per feature (last axis) over every other axis: label-free, on all collected tokens (test subjects included)."""
    d = tuple(range(t.dim() - 1)); return (t - t.mean(d)) / (t.std(d) + 1e-6)


def random_like(checkpoint, seed=0):
    """The checkpoint's backbone with freshly initialised weights (the grounding: what the architecture alone gives), in the trained
    one's phase (masked: every block, spatial attention on)."""
    from model.factory import MODEL_REGISTRY
    bc = dict(legacy_ckpt(torch.load(checkpoint, map_location='cpu', weights_only=False))['build_config'])
    bc['model_type'] = 'Choir' if bc['model_type'] == 'Qtome' else bc['model_type']
    torch.manual_seed(seed)
    model = MODEL_REGISTRY[bc['model_type']].build(bc['model_params'], bc['num_channels'])
    model.enter_masked_phase(freeze_tunes=False)
    return model.eval()
