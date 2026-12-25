"""Choir codes (and optionally z) from the frozen backbone: what the finetune head reads."""
import numpy as np
import torch
import torch.nn as nn


def trial_packs(rec, n_patches, context_patches):
    """v22b (card 2026-12-25-split-v22b-30s): a backbone trained on long windows reads several trials of one recording at once. rec [T] the trials' recordings -> (order [m * k] trial indices, k in a
    row per input, one recording each, in time order; back [T] where each trial's output is in that order; k). The last pack of a recording overlaps the one before; a recording shorter than k repeats."""
    rec = np.asarray(rec); k = max(1, round(context_patches / n_patches)); packs = []
    for r in np.unique(rec):
        i = np.flatnonzero(rec == r)
        packs += [np.resize(i, k)] if len(i) < k else [i[a:a + k] if a + k <= len(i) else i[-k:] for a in range(0, len(i), k)]
    order = np.concatenate(packs); return torch.from_numpy(order), torch.from_numpy(np.unique(order, return_index=True)[1]), k


class TuneExtractor(nn.Module):
    """Everything that needs the frozen backbone: tune gain a per patch, channel and
    tune. Output [B, N', C_valid, S] float32, padded channels dropped."""
    def __init__(self, backbone, channel_idx):
        super().__init__()
        self.backbone = backbone
        self.register_buffer('channel_idx', torch.as_tensor(channel_idx, dtype=torch.long))

    @torch.no_grad()
    def forward(self, x, coords, time_idx=None, valid_channels=None, impute_missing=False, return_z=False, return_waves=False, extra_mask=None, block_hook=None, pack=1, S=None):
        """return_z: False, True / 'output' (the encoder output the tunes read) or 'bottleneck' (the
        deepest stage, linearly upsampled back to the patch grid)."""
        """impute_missing (experiment, 2026-09-25): feed every missing channel as the pretrain
        mask_token at its own coordinate (coords must hold real positions for them), so spatial
        attention fills it in. Every channel then counts as valid."""
        assert pack == 1 or S is None, 'pack and S(f) together are not supported'
        if pack > 1:   # trial_packs: x [m * k, C, N, L] -> k trials after each other in one input, the outputs per trial again
            m, (_, C, N, L) = len(x) // pack, x.shape; x = x.reshape(m, pack, C, N, L).permute(0, 2, 1, 3, 4).reshape(m, C, pack * N, L)
            out = self.forward(x, coords[::pack], torch.arange(pack * N, device=x.device)[None].expand(m, -1), None if valid_channels is None else valid_channels[::pack], impute_missing, return_z)
            cut = lambda a: a.reshape(m * pack, N, *a.shape[2:]); return tuple(map(cut, out)) if isinstance(out, tuple) else cut(out)
        B, C, N, L = x.shape
        vmask = (valid_channels if valid_channels is not None
                 else x.new_ones(B, C, dtype=torch.bool))
        masked = None
        if impute_missing:
            miss = ~vmask
            masked = miss[:, :, None].expand(B, C, N)
            vmask = torch.ones_like(vmask)
        if extra_mask is not None:   # [B, C, N] bool: real tokens fed as the pretrain mask token too (the token-refill denoiser)
            masked = extra_mask if masked is None else masked | extra_mask
        z, _ = self.backbone.stage_features(x, coords, time_idx=time_idx, bool_masked_pos=masked,
                                            valid_channels=vmask, block_hook=block_hook, **({} if S is None else {'S': S}))   # S: an AdaSN backbone's input recording S(f), [B, 96, C, C]
        # [B, C, N, D]; block_hook: v15's predicted normalisation
        zg = z.permute(0, 2, 1, 3).reshape(B * N, C, -1)
        vg = vmask[:, None].expand(B, N, C).reshape(B * N, C)                             # the bank pools over real channels only, as in pretraining
        if return_waves:   # the source bank's waves change per patch: [B, N, S, L] beside the gains (panels that decode edited gains)
            amp, waves = self.backbone.tunes.dense_amp(zg, valid_channels=vg, return_waves=True)
            waves = waves.reshape(B, N, *waves.shape[1:]).float()
        else:
            amp = self.backbone.tunes.dense_amp(zg, valid_channels=vg)
        amp = amp.reshape(B, N, C, -1).float() * vmask.float()[:, None, :, None]
        amp = amp[:, :, self.channel_idx]                                                 # [B, N, Cv, S]
        if return_z:   # z for the latent_* head entries: [B, N, Cv, D]
            if return_z == 'bottleneck':
                z = self.backbone.encoder.upsample_bottleneck(N)
            return amp, z.permute(0, 2, 1, 3)[:, :, self.channel_idx].float()
        return (amp, waves) if return_waves else amp
