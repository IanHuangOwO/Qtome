"""Class-slot losses (docs/notes/cards/2026-11-24-class-slots-iclabel-critic.md): extra terms added to the reconstruction loss when the
SourceBank has class slots. No ICA is fitted: ICLabel's frozen network scores the slots' own map and activation.

  critic  -log p_class of each window-map slot of a named class (the class slots; with brain_window_map also -log p_brain of the brain
          slots), on windows with >= min_channels real channels where the slot holds > min_share of the window's energy (0 by default:
          the slots start at 0.1-0.5% of the energy, so any gate kept the critic off; smoke test 2026-11-24);
  leak    per class slot: the brain slots' reconstruction projected on the slot's map, u(t) = map' x brain(t), squared correlation with
          the slot's activation (patch space, every patch of the window);
  energy  mean energy share of the class slots in the window (they should be off where there is no such artifact).
total extra = ramp x (w_critic critic + w_leak leak + w_energy energy), ramp = min(1, epoch / ramp_epochs). The reconstruction loss
(val.masked) is not touched. Logged per epoch (train_pretrain.py, as mse_cls_*): each term, and per class the energy share and the
mean p_class on the >= min_channels windows."""
import torch

from model.Qlet.patches import overlap_add_patches

DEFAULTS = dict(cls_critic_weight=0.05, cls_leak_weight=0.1, cls_energy_weight=0.01, cls_min_channels=19, cls_min_share=0.0,
                cls_act_rms=8.6, cls_ramp_epochs=5)
_CRITIC = {}


def critic(device):
    """The frozen ICLabel critic, kept outside the model (not in its state_dict / checkpoint)."""
    if device not in _CRITIC:
        from model.Qlet.iclabel_critic import ICLabelCritic
        _CRITIC[device] = ICLabelCritic().to(device)
    return _CRITIC[device]


def class_terms(model, x, out, loss_epoch=None, **hp):
    """-> (extra loss scalar, logs {name: float}). x [B, C, N, L]; out = QletPretrain.forward's namespace."""
    from model.Qlet.iclabel_critic import CLASSES
    hp = {k: hp.get(k, v) for k, v in DEFAULTS.items()}
    bank = model.atoms
    B, C, N, L = x.shape
    with torch.autocast(device_type=x.device.type, enabled=False):
        amp, waves, maps, s = out.amp.float(), out.waves.float(), out.maps.float(), out.s.float()
        K = amp.shape[-1]
        widx = bank.win_idx.tolist()                                                   # window-map slots
        cls_of = bank.slot_class
        vc = out.valid_channels if out.valid_channels is not None else x.new_ones(B, C, dtype=torch.bool)
        e = amp.pow(2).sum(1).reshape(B, N, K).sum(1)                                  # [B, K] slot energy in the window (unit waves)
        share = e / e.sum(1, keepdim=True).clamp(min=1e-12)
        noise = [j for j, k in enumerate(widx) if cls_of[k] != 'brain']               # positions in widx of the class slots
        act_p = s.reshape(B, N, -1)[..., None] * waves.reshape(B, N, K, L)[:, :, widx]   # [B, N, nw, L]
        act = overlap_add_patches(act_p.permute(0, 2, 1, 3), model.patch_stride)       # [B, nw, T]
        logs, zero = {}, x.new_zeros(())
        # critic, per channel layout (one montage per batch, but flat channels differ per window)
        nll, n_nll, pmean = zero, 0, {}
        dense = vc.sum(1) >= hp['cls_min_channels']
        for pat in torch.unique(vc[dense], dim=0):
            rows = (vc == pat).all(1) & dense
            ch = pat.nonzero()[:, 0]
            xyz = out.coords[rows.nonzero()[0, 0], ch].detach().cpu().double().numpy()
            m = maps[rows][:, ch].permute(0, 2, 1).reshape(-1, len(ch))                # [r * nw, c]
            a = act[rows].reshape(-1, act.shape[-1])
            a = a * (hp['cls_act_rms'] / a.pow(2).mean(1, keepdim=True).clamp(min=1e-12).sqrt()).detach()
            p = critic(x.device)(m, a, xyz).reshape(int(rows.sum()), len(widx), 7)     # [r, nw, 7]
            target = torch.tensor([CLASSES.index(cls_of[k]) for k in widx], device=x.device)
            pt = p.gather(2, target[None, :, None].expand(p.shape[0], -1, 1))[..., 0]  # [r, nw]
            gate = share[rows][:, widx] > hp['cls_min_share']
            nll = nll - (pt.clamp(min=1e-6).log() * gate).sum(); n_nll += int(gate.sum())
            for j, k in enumerate(widx):
                pmean.setdefault(cls_of[k], []).append(pt[:, j].detach())
        critic_term = nll / max(n_nll, 1)
        # leak: brain reconstruction projected on each class slot's map vs the slot's activation, every patch of the window
        brain = [k for k in range(K) if cls_of[k] == 'brain']
        rec_b = torch.einsum('gck,gkl->gcl', amp[..., brain], waves[:, brain]).reshape(B, N, C, L)
        leak = zero
        for j in noise:
            u = torch.einsum('bc,bncl->bnl', maps[..., j], rec_b).reshape(B, -1)
            a = act_p[:, :, j].reshape(B, -1)
            u, a = u - u.mean(1, keepdim=True), a - a.mean(1, keepdim=True)
            r = (u * a).sum(1) / (u.norm(dim=1) * a.norm(dim=1)).clamp(min=1e-12)
            leak = leak + r.pow(2).mean()
        leak = leak / max(len(noise), 1)
        energy = share[:, [widx[j] for j in noise]].sum(1).mean() if noise else zero
        ramp = 1.0 if loss_epoch is None else min(1.0, loss_epoch / hp['cls_ramp_epochs'])
        total = ramp * (hp['cls_critic_weight'] * critic_term + hp['cls_leak_weight'] * leak + hp['cls_energy_weight'] * energy)
        logs.update(cls_critic=critic_term.item(), cls_leak=leak.item(), cls_energy=energy.item(), cls_critic_n=float(n_nll))
        for c in dict.fromkeys(cls_of[k] for k in widx):
            ks = [k for k in widx if cls_of[k] == c]
            logs[f'cls_share_{c}'] = share[:, ks].sum(1).mean().item()
            if c in pmean:
                logs[f'cls_p_{c}'] = torch.cat(pmean[c]).mean().item()
    return total, logs
