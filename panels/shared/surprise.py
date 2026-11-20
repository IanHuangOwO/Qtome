"""Model surprise of each token (card docs/notes/cards/2026-11-18-token-refill-denoiser.md): how badly the frozen backbone predicts a
(channel, patch) token from its context when the token is masked. Label-free: brain rhythm is predictable from neighbouring channels and
patches, a local artifact (pop, muscle burst) is not. The cutoff is one global value per backbone, the 99th percentile of token surprise
on held-out pretraining windows (data the test datasets never touch), cached in <backbone>/pretrain/analysis/surprise_cutoff.json."""
import json
import os

import numpy as np
import torch

from panels.shared.mask_baselines import run_model

PARTS, RUN, Q, CAL_WINDOWS = 3, 2, 99.0, 256          # 3 passes since 2026-11-19 (4 before; card docs/notes/cards/2026-11-19-surprise-passes.md)


@torch.no_grad()
def token_surprise(model, x, coords, valid, seed=0, bs=32, parts=PARTS):
    """x [B, C, N, L] per-window z-scored patches, coords [B, C, 3], valid [B, C] -> surprise [B, C, N] (NaN on padded channels).
    The (channel, RUN-patch run) units are split at random into PARTS groups; each pass masks one group (runs of 2: a lone masked patch
    is half visible through its 50%-overlapping neighbours), so every real token is masked exactly once. parts=0: one pass, nothing masked
    (the plain reconstruction error; card docs/notes/cards/2026-11-19-surprise-passes.md)."""
    B, C, N, L = x.shape; device = next(model.parameters()).device
    g = torch.Generator().manual_seed(seed)
    blk = (torch.arange(N) + int(torch.randint(RUN, (1,), generator=g))) // RUN
    grp = torch.randint(max(parts, 1), (B, C, int(blk.max()) + 1), generator=g)[:, :, blk]          # [B, C, N]: the pass that masks each token
    err = torch.full((B, C, N), float('nan'))
    t = torch.arange(N)[None].expand(B, N)
    for p in range(max(parts, 1)):
        mp = (grp == p) & valid[:, :, None]
        for i in range(0, B, bs):
            rec = run_model(model, device, x[i:i + bs], coords[i:i + bs], t[i:i + bs], bool_masked_pos=mp[i:i + bs] & (parts > 0),
                            valid_channels=valid[i:i + bs]).recon.float()
            e = (rec - x[i:i + bs]).pow(2).mean(-1)
            err[i:i + bs] = torch.where(mp[i:i + bs], e, err[i:i + bs])                       # parts=0: mp = every real token
    return err


def cutoff(model, config, numbers_dir):
    """The global cutoff of a backbone: the Q-th percentile of token surprise on CAL_WINDOWS held-out pretraining windows (cached)."""
    path = os.path.join(numbers_dir, 'surprise_cutoff.json')
    if os.path.exists(path):
        c = json.load(open(path))
        if (c['parts'], c['run'], c['q'], c['windows']) == (PARTS, RUN, Q, CAL_WINDOWS):
            return c['cutoff']
    from panels.shared.eval_windows import batches, eval_windows
    ds, idx = eval_windows(config, CAL_WINDOWS)
    s = torch.cat([token_surprise(model, x, coords, valid).flatten() for _, x, coords, _, valid in batches(ds, idx)])
    s = s[torch.isfinite(s)].numpy()
    c = dict(cutoff=float(np.percentile(s, Q)), parts=PARTS, run=RUN, q=Q, windows=CAL_WINDOWS, n_tokens=int(s.size),
             median=float(np.median(s)))
    json.dump(c, open(path, 'w'), indent=1)
    return c['cutoff']
