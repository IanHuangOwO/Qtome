"""The token detector (card docs/notes/cards/2026-11-30-token-gate.md): a small network on the frozen backbone's features of one window that says, per token
(channel, patch) and class (eye, muscle, line, electrode), the share of the token's energy that is noise; per tune component (patch, tune) the noise share
beta; per token the noise share rho of what the tunes do not reconstruct. Trained by docs/files/2026-11-30-token-gate/train_detector.py into
<backbone>/pretrain/analysis/token_gate.pt; the repairs (recon: the tune reconstruction minus gamma x waves; remove: beta x components (or gamma x waves) and rho x
residual subtracted) are the panels' `refill + detector *` methods (panels/shared/methods.py), lambda / t chosen by docs/files/2026-11-30-token-gate/choose_strength.py.

Input of every function: the panels' model input (encode.inputs: x [B, 64, N, L] z-scored, coords [B, 64, 3], valid [B, 64] the real channels); missing
slots are imputed (fed as the mask token), as the panels encode."""
import os

import torch
import torch.nn as nn

from panels.shared import tune_gate as Q

CLASSES = ('eye', 'muscle', 'line', 'electrode')


class Detector(nn.Module):
    """gamma=False: component head beta [B, N, K] (a noise share per patch and tune, the first version). gamma=True (2026-12-01, card option 1): a
    signed noise gain per (channel, patch, tune) [B, 64, N, K] in the input's z units; the noise the waves carry is gamma x waves."""
    def __init__(self, d_z, k, L, h=128, gamma=False, layers=1, tmap=False, raw_in=False):
        super().__init__()
        self.gamma, self.tmap, self.raw_in = gamma, tmap, raw_in      # raw_in (card 2026-12-07-detector-hilbert, stage 1d B): each token's input samples (over their rms: the shape; the scale is in e) + its channel's input flag join the token input
        self.inp = nn.Sequential(nn.Linear(d_z + k + 1 + ((L + 1) if raw_in else 0), h), nn.GELU(), nn.Linear(h, h))
        att = [nn.TransformerEncoderLayer(h, 4, 2 * h, dropout=0.1, batch_first=True, norm_first=True) for _ in range(layers)]
        self.att = att[0] if layers == 1 else nn.ModuleList(att)         # layers 1: the first gamma net's state-dict keys
        self.tok, self.res = nn.Linear(h, 4), nn.Linear(h, 1)
        if gamma:
            self.gam = nn.Sequential(nn.Linear(h + k, h), nn.GELU(), nn.Linear(h, k))
        else:
            self.comp = nn.Sequential(nn.Linear(64 + L // 2 + 2 + h, h), nn.GELU(), nn.Linear(h, 1))
        if tmap:                                                         # tune-map branch (2026-12-01 screen B): each (patch, tune) reads its 64-channel gain map
            p = 64
            self.cmp_in = nn.Sequential(nn.Linear(64 + 1 + h, h), nn.GELU(), nn.Linear(h, h))
            self.cmp_att = nn.TransformerEncoderLayer(h, 4, 2 * h, dropout=0.1, batch_first=True, norm_first=True)
            self.pt, self.pc, self.pa = nn.Linear(h, p), nn.Linear(h, p), nn.Linear(1, p)
            self.pout = nn.Linear(p, 1)

    def forward(self, f):
        """f (features): z [B, 64, N, D], amp [B, 64, N, K], tgt [B, 64] (the window's channels) -> logits: token [B, 64, N, 4], residual [B, 64, N], component
        [B, N, K] (or, gamma: the signed noise gains [B, 64, N, K], not a logit)."""
        z, a, tgt = f['z'], f['amp'], f['tgt']; B, C, N, _ = z.shape
        e = torch.log(a.pow(2).sum(-1, keepdim=True) + 1e-8)
        h = self.inp(torch.cat([z, a, e] + ([f['xp'] / f['xp'].pow(2).mean(-1, keepdim=True).add(1e-6).sqrt(), f['valid'][:, :, None, None].float().expand(B, C, N, 1)] if self.raw_in else []), -1))
        h = h.reshape(B, C * N, -1); pad = ~tgt[:, :, None].expand(B, C, N).reshape(B, C * N)
        for blk in (self.att if isinstance(self.att, nn.ModuleList) else [self.att]):
            h = blk(h, src_key_padding_mask=pad)
        h = h.reshape(B, C, N, -1)
        if self.gamma:
            g = self.gam(torch.cat([h, a], -1))
            if self.tmap:
                m = tgt[:, :, None, None].float(); am = a * m                                     # [B, C, N, K] gain maps on the window's channels
                nrm = am.pow(2).sum(1).add(1e-8).sqrt()                                           # [B, N, K]
                hp = (h * m).sum(1) / m.sum(1).clamp(min=1)                                       # [B, N, h]
                c = self.cmp_in(torch.cat([(am / nrm[:, None]).permute(0, 2, 3, 1), nrm.log()[..., None], hp[:, :, None].expand(-1, -1, a.shape[-1], -1)], -1))
                c = self.cmp_att(c.reshape(B * N, a.shape[-1], -1)).reshape(B, N, a.shape[-1], -1)  # [B, N, K, h], attention over the patch's tunes
                pair = self.pt(h)[:, :, :, None] + self.pc(c)[:, None] + self.pa(a[..., None])  # [B, C, N, K, p]
                g = g + self.pout(nn.functional.gelu(pair)).squeeze(-1)
            return self.tok(h), self.res(h).squeeze(-1), g
        m = tgt[:, :, None, None].float(); hp = (h * m).sum(1) / m.sum(1).clamp(min=1)
        X = comp_features(f)
        cb = self.comp(torch.cat([X, hp[:, :, None].expand(-1, -1, X.shape[2], -1)], -1)).squeeze(-1)
        return self.tok(h), self.res(h).squeeze(-1), cb


def comp_features(f):
    """tune_gate.features of every component over the window's own channels -> [B, N, K, F]."""
    from panels.shared.task_filter.backbone import Gains
    g = f['amp_n'].as_subclass(Gains); g.waves = f['waves']
    if f['tgt'].eq(f['tgt'][0]).all():                                            # one montage in the batch
        return Q.features(g, f['tgt'][0].nonzero().squeeze(-1).tolist())
    return torch.stack([Q.features(g[b:b + 1], f['tgt'][b].nonzero().squeeze(-1).tolist())[0] for b in range(len(g))])


@torch.no_grad()
def features(model, xp, coords, valid, tgt=None, mask=None):
    """The backbone on the model input (missing slots and `mask` [B, 64, N] tokens fed as the mask token) -> dict(z, amp [B, 64, N, K], amp_n [B, N, 64, K],
    waves [B, N, K, L], tgt [B, 64] (default: valid))."""
    B, C, N, _ = xp.shape; dev = next(model.parameters()).device
    xp, coords, valid = xp.to(dev), coords.to(dev), valid.to(dev)
    masked = (~valid)[:, :, None].expand(B, C, N)
    if mask is not None:
        masked = masked | torch.as_tensor(mask, device=dev)
    z, _ = model.stage_features(xp, coords, time_idx=torch.arange(N, device=dev)[None].expand(B, N), bool_masked_pos=masked,
                                valid_channels=torch.ones_like(valid))
    amp, waves = model.tunes.dense_ab(z.permute(0, 2, 1, 3).reshape(B * N, C, -1), valid_channels=torch.ones(B * N, C, dtype=torch.bool, device=dev))   # Hilbert bank: 2K gains [a, b] on [w, H(w)]
    amp = amp.reshape(B, N, C, -1).float(); waves = waves.reshape(B, N, *waves.shape[1:]).float()
    return dict(z=z, amp=amp.permute(0, 2, 1, 3), amp_n=amp, waves=waves, tgt=(valid if tgt is None else tgt.to(dev)), xp=xp.float(), valid=valid)


@torch.no_grad()
def refill(model, x, coords, valid, cut):
    """refill surprise (panels/shared/methods.py refill) on the model input x [B, 64, T] (missing slots 0): tokens whose surprise is over `cut` fed as the
    mask token (missing slots imputed, as features does) and the backbone's prediction cross-faded in by the overlap-added flag; raw elsewhere.
    -> (refilled x [B, 64, T], cross-fade weight w [B, 64, T], 0 on missing slots). Card docs/notes/cards/2026-12-07-detector-hilbert.md (refill-trained detector)."""
    from IO.preprocessing import slice_patches
    from model.Choir.patches import overlap_add_patches
    from panels.shared.mask_baselines import run_model
    from panels.shared.surprise import token_surprise
    L, S_ = model.patch_len, model.patch_stride; dev = next(model.parameters()).device; T = x.shape[-1]
    xp = slice_patches(x, L, S_)[0]; B, C, N, _ = xp.shape
    flag = (token_surprise(model, xp, coords, valid) > cut) & valid[:, :, None]                              # NaN (missing) -> False
    if not flag.any():
        return x, torch.zeros_like(x)
    rec = run_model(model, dev, xp, coords, torch.arange(N)[None].expand(B, N), bool_masked_pos=flag | (~valid)[:, :, None],
                    valid_channels=torch.ones_like(valid)).recon.float()
    OA = lambda p: torch.nn.functional.pad(overlap_add_patches(p, S_), (0, max(0, T - (N - 1) * S_ - L)))[..., :T]
    w = OA(flag[..., None].float().expand(B, C, N, L))
    return (1 - w) * x + w * OA(rec), w


def surprise_cut(model, bb):
    """The backbone's refill cutoff (panels/shared/surprise.py cutoff, cached in <bb>/pretrain/analysis/surprise_cutoff.json)."""
    import json
    from panels.shared.surprise import cutoff
    return cutoff(model, json.load(open(f'{bb}/pretrain/artifacts/config.json')), f'{bb}/pretrain/analysis')


_NETS = {}


def load(bb, device='cpu', name='token_gate'):
    """-> the trained Detector of backbone folder bb (eval), or None; name: another checkpoint in its analysis folder (a screen)."""
    path = f'{bb}/pretrain/analysis/{name}.pt'
    if (bb, device, name) not in _NETS:
        if not os.path.exists(path):
            return None
        v = torch.load(path, map_location='cpu', weights_only=False)
        net = Detector(v['d_z'], v['K'], v.get('L', 100), h=v.get('h', 128), gamma=v.get('gamma', False), layers=v.get('layers', 1), tmap=v.get('tmap', False), raw_in=v.get('raw_in', False)); net.load_state_dict(v['state']); _NETS[(bb, device, name)] = net.to(device).eval()
    return _NETS[(bb, device, name)]


@torch.no_grad()
def predict(net, f):
    """-> (token shares [B, 64, N, 4], rho [B, 64, N], beta [B, N, K] probabilities, or gamma [B, 64, N, K] signed gains for a gamma net)."""
    lt, lr, lc = net(f)
    return torch.sigmoid(lt), torch.sigmoid(lr), (lc if net.gamma else torch.sigmoid(lc))


def gated(tok, gam, mode=''):
    """gamma [B, 64, N, K] gated by the token head (card docs/notes/cards/2026-12-07-detector-hilbert.md, gate test, user 2026-12-08): p = the token's
    noise share, min(1, sum of the four class shares); mode 'soft' = gamma x p, 'hard' = gamma where p > 0.5, '' = gamma unchanged."""
    if not mode:
        return gam
    p = tok.sum(-1).clamp(max=1)[..., None]
    return gam * (p if mode == 'soft' else (p > 0.5).float())


@torch.no_grad()
def removed_patches(xp, f, beta, rho, lam, lam_r=None):
    """What the remove repair takes away, as patches [B, 64, N, L] in the input's z units: min(lam beta, 1) x each component (beta [B, N, K]), or
    lam gamma x each wave (gamma [B, 64, N, K], signed gains), + min(lam_r rho, 1) x the token's residual (input patch - the tunes' reconstruction;
    lam_r defaults to lam). Real channels only (zero elsewhere)."""
    a = f['amp']; w = f['waves'].to(a.device); xp = xp.to(a.device)
    if beta.dim() == 4:                                                                 # gamma
        comp = lam * torch.einsum('bcnk,bnkl->bcnl', beta, w)
    else:
        comp = torch.einsum('bcnk,bnk,bnkl->bcnl', a, (lam * beta).clamp(max=1), w)
    rec = torch.einsum('bcnk,bnkl->bcnl', a, w)
    out = comp + ((lam if lam_r is None else lam_r) * rho).clamp(max=1)[..., None] * (xp - rec)
    return out * f['tgt'][:, :, None, None].float()
