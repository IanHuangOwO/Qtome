"""The head's qlet gate: one value in [0, 1] per qlet, shared by every entry, so the task's choice of qlets is one readable list.
kinds: 'l1' = sigmoid(logit), penalty = mean gate; 'l0' = hard-concrete (Louizos et al. 2018), penalty = mean probability that the gate is open.
`drop` (qlet indices) is a fixed mask on top (the artifact qlets): those values are 0 whatever the logits say. Parameters exist only for a learned kind."""
import math

import torch
import torch.nn as nn

_BETA, _GAMMA, _ZETA = 2.0 / 3.0, -0.1, 1.1


class QletGate(nn.Module):
    def __init__(self, num_atoms, kind=None, init=3.0, drop=()):
        super().__init__()
        self.kind = kind
        if kind is not None:
            self.logit = nn.Parameter(torch.full((num_atoms,), float(init)))     # init 3: open (sigmoid 0.95; hard-concrete mean ~1)
        keep = torch.ones(num_atoms)
        keep[list(drop)] = 0.0
        self.register_buffer('keep', keep, persistent=False)

    def forward(self):
        """-> [S] gate values (stochastic in training for 'l0', deterministic in eval)."""
        if self.kind is None:
            return self.keep
        if self.kind == 'l1':
            return torch.sigmoid(self.logit) * self.keep
        if self.training:
            u = torch.rand_like(self.logit).clamp(1e-6, 1 - 1e-6)
            s = torch.sigmoid((torch.log(u) - torch.log1p(-u) + self.logit) / _BETA)
        else:
            s = torch.sigmoid(self.logit)
        return (s * (_ZETA - _GAMMA) + _GAMMA).clamp(0, 1) * self.keep

    def penalty(self):
        """Mean over the qlets that are not dropped; 0 for a fixed mask."""
        if self.kind is None:
            return self.keep.new_zeros(())
        if self.kind == 'l1':
            p = torch.sigmoid(self.logit)
        else:
            p = torch.sigmoid(self.logit - _BETA * math.log(-_GAMMA / _ZETA))
        return (p * self.keep).sum() / self.keep.sum().clamp(min=1)

    def values(self):
        """Eval-mode gate values as a list, for the selection tables."""
        was = self.training
        self.eval()
        with torch.no_grad():
            v = self.forward().tolist()
        self.train(was)
        return v
