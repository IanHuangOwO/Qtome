"""Choir codes (and optionally z) from the frozen backbone: what the finetune head reads."""
import torch
import torch.nn as nn


class TuneExtractor(nn.Module):
    """Everything that needs the frozen backbone: tune gain a per patch, channel and
    tune. Output [B, N', C_valid, S] float32, padded channels dropped."""
    def __init__(self, backbone, channel_idx):
        super().__init__()
        self.backbone = backbone
        self.register_buffer('channel_idx', torch.as_tensor(channel_idx, dtype=torch.long))

    @torch.no_grad()
    def forward(self, x, coords, time_idx=None, valid_channels=None, impute_missing=False, return_z=False, return_waves=False, extra_mask=None, block_hook=None):
        """return_z: False, True / 'output' (the encoder output the tunes read) or 'bottleneck' (the
        deepest stage, linearly upsampled back to the patch grid)."""
        """impute_missing (experiment, 2026-09-25): feed every missing channel as the pretrain
        mask_token at its own coordinate (coords must hold real positions for them), so spatial
        attention fills it in. Every channel then counts as valid."""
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
                                            valid_channels=vmask, block_hook=block_hook)   # [B, C, N, D]; block_hook: v15's predicted normalisation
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
