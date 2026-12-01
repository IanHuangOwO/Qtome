"""The tune gate (card docs/notes/cards/2026-11-27-window-slots.md, user 2026-11-30): per component (patch, tune) = the tune's channel gains in that patch
times its wave, one small MLP trained on injected eye, muscle, line and electrode together gives the share of the component that is noise; the panels'
`refill + one gate` methods (panels/shared/methods.py) subtract alpha x component after the refill, alpha = min(lambda x gate, 1). Trained on injected noise by
docs/files/2026-11-27-window-slots/train_gates.py into <backbone>/pretrain/analysis/tune_gates.pt.

Features are montage-free: the component's map over the 64 slots (missing channels imputed by the backbone, imputed_encoder(impute=True)), sign-fixed
and unit, the unit amplitude spectrum of its wave, and log of its energy per real channel."""
import torch
import torch.nn.functional as F

KINDS = ('eye', 'muscle', 'line', 'electrode')


def features(g, sel):
    """g: Gains [B, N, 64, S] with .waves [B, N, S, L] (units of the z-scored window), sel: the real channels' slots -> X [B, N, S, F]."""
    a = g.as_subclass(torch.Tensor).float(); w = g.waves.float()
    u = a.permute(0, 1, 3, 2)                                                       # [B, N, S, 64]
    sg = torch.sign(u.gather(-1, u.abs().argmax(-1, keepdim=True)))
    e = a[:, :, sel].pow(2).mean(2)                                                 # [B, N, S] energy per real channel
    return torch.cat([F.normalize(torch.cat([F.normalize(u * sg, dim=-1), F.normalize(torch.fft.rfft(w, dim=-1).abs(), dim=-1)], -1), dim=-1),
                      torch.log(e.clamp(min=1e-8))[..., None]], -1)


def net(n_in, hidden=64):
    return torch.nn.Sequential(torch.nn.Linear(n_in, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 1))


def load(path):
    """-> {'all': (net, mu, sd, lam {base: lambda})}: the one gate trained on the four kinds together, or None when the backbone has none."""
    import os
    if not os.path.exists(path):
        return None
    v = torch.load(path, map_location='cpu', weights_only=False)
    m = net(len(v['mu']), v['hidden']); m.load_state_dict(v['state']); m.eval()
    return {'all': (m, v['mu'], v['sd'], v['lam'])}


@torch.no_grad()
def alpha(gates, X, base):
    """X [..., F] -> alpha [...]: min(lambda x gate, 1) (the max over the gates given)."""
    return torch.stack([(lam[base] * torch.sigmoid(m((X - mu) / sd).squeeze(-1))).clamp(max=1) for m, mu, sd, lam in gates.values()]).amax(0)


def _selfcheck():
    from panels.shared.task_filter.backbone import Gains
    g = torch.randn(2, 3, 64, 5).as_subclass(Gains); g.waves = F.normalize(torch.randn(2, 3, 5, 100), dim=-1)
    X = features(g, list(range(19))); assert X.shape == (2, 3, 5, 64 + 51 + 1) and torch.isfinite(X).all()
    gates = {k: (net(X.shape[-1]), X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6, {'raw': 1.0, 'recon': 2.0}) for k in KINDS}
    al = alpha(gates, X, 'recon'); assert al.shape == (2, 3, 5) and (al >= 0).all() and (al <= 1).all()
    print('tune_gate self-check ok')


if __name__ == '__main__':
    _selfcheck()
