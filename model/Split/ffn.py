"""Feed-forward blocks of the encoder: the SwiGLU expert, the DeepSeek-V3 router and the mixture-of-experts FFN."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FFN(nn.Module):
    """SwiGLU feed-forward (the expert form of DeepSeek-V3): fc2(silu(gate(x)) * fc1(x))."""
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.gate = nn.Linear(dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        """ x: [B*C, N, D] """
        return self.fc2(self.drop(F.silu(self.gate(x)) * self.fc1(x)))


class FFNRouter(nn.Module):
    """
    DeepSeek-V3 router for MoEFFN's routed experts. Each token scores every expert with an
    independent sigmoid; the top-k are chosen by score + bias (the bias is a buffer, no
    gradient: it only moves the choice, never the weight); the k weights are the chosen
    scores normalised to sum 1. Balance comes from the bias (auxiliary-loss-free): after
    every training forward an overloaded expert's bias drops by `bias_speed`, an
    underloaded one's rises. lb_loss is V3's small complementary balance loss
    (n_routed * sum f_i P_i, f = hard selection share, P = mean normalised score).
    """
    def __init__(self, dim, n_routed, top_k, bias_speed=1e-3):
        super().__init__()
        self.n_routed = n_routed
        self.top_k = min(top_k, n_routed)
        self.bias_speed = bias_speed
        self.gate = nn.Linear(dim, n_routed, bias=False)
        self.register_buffer('bias', torch.zeros(n_routed))

    def forward(self, x):
        """x: [T, D] -> gate_mask [T, n_routed], lb_loss scalar"""
        score = torch.sigmoid(self.gate(x).float())                    # [T, R]
        topk_idx = (score.detach() + self.bias).topk(self.top_k, dim=-1).indices
        sel = torch.zeros_like(score).scatter_(-1, topk_idx, 1.0)
        gate_mask = sel * score / (sel * score).sum(-1, keepdim=True)  # chosen scores, sum 1
        gate_mask = gate_mask.to(x.dtype)

        f = sel.detach().mean(dim=0)                                   # [R] hard selection frequency
        p = (score / score.sum(-1, keepdim=True)).mean(dim=0)          # [R] normalised score, has grad
        lb_loss = self.n_routed * ((f / (f.sum() + 1e-8)) * p).sum()
        if self.training and self.bias_speed:
            with torch.no_grad():
                self.bias -= self.bias_speed * torch.sign(f - f.mean())
        return gate_mask, lb_loss


class MoEFFN(nn.Module):
    """
    DeepSeek-V3-style FFN (sigmoid gate, normalised top-k, bias balancing, SwiGLU experts): n_routed Experts (top-k gated per token, competing for a fixed
    per-token budget) + n_shared Experts (always active on every token, summed at full
    weight). Replaces the single dense FFN sub-layer in
    TSABlock.

    Each expert's inner width is a fraction of the dense FFN's hidden_dim (dim * mlp_ratio)
    so total *active* per-token compute (n_shared + top_k experts firing) stays roughly at
    parity with a single dense FFN of that hidden_dim — standard DeepSeekMoE
    fine-grained-expert sizing. mlp_ratio is the single knob controlling expert width.

    Routed Experts run only on the tokens routed to them (index_add back, gate-weighted).
    """
    def __init__(self, dim, hidden_dim, n_routed, n_shared, top_k, dropout=0.0):
        super().__init__()
        self.n_routed = n_routed
        self.n_shared = n_shared
        expert_hidden = max(8, round(2 * hidden_dim / (3 * (n_shared + top_k))))  # SwiGLU has 3 matrices: 2/3 width keeps the parameters and compute of a GELU FFN

        self.routed_experts = nn.ModuleList([
            FFN(dim, expert_hidden, dropout=dropout) for _ in range(n_routed)
        ])
        self.shared_experts = nn.ModuleList([
            FFN(dim, expert_hidden, dropout=dropout) for _ in range(n_shared)
        ])
        self.router = FFNRouter(dim, n_routed, top_k)

    def forward(self, x):
        """x: [B*C, N, D] -> out [B*C, N, D], lb_loss scalar"""
        BC, N, D = x.shape
        x_flat = x.reshape(BC * N, D)

        gate_mask, lb_loss = self.router(x_flat)  # [T, R]
        self._record_health(gate_mask)
        routed_sum = x_flat.new_zeros(x_flat.shape)                               # [T, D]
        for r, e in enumerate(self.routed_experts):                               # only the tokens routed to e
            idx = gate_mask[:, r].nonzero(as_tuple=True)[0]
            if len(idx):
                routed_sum = routed_sum.index_add(0, idx, (e(x_flat[idx]) * gate_mask[idx, r, None]).to(routed_sum.dtype))

        shared_sum = x_flat.new_zeros(x_flat.shape)
        for e in self.shared_experts:
            shared_sum = shared_sum + e(x_flat)

        out = (routed_sum + shared_sum).reshape(BC, N, D)
        return out, lb_loss

    @torch.no_grad()
    def _record_health(self, gate_mask):
        """Same router-health formulas as MaskedBackbone.update_head_metrics (entropy of the
        LOAD distribution across routed Experts, entropy of the WITHIN-token gate weights,
        load std) — computed every forward call (cheap, R is small) and stashed on self so
        TSAEncoder.forward can average across all TSABlocks' MoEFFNs into one dashboard
        number, mirroring the SAE Filter router's diagnostic but kept as a separate metric
        (two distinct MoEs, two distinct health
        readouts)."""
        selected = (gate_mask > 0).float()
        load = selected.mean(dim=0)
        load_p = load / (load.sum() + 1e-8)
        self.last_router_entropy = -(load_p * torch.log(load_p + 1e-10)).sum()
        self.last_router_load_std = load.std()
        # .float() matters here: this runs inside forward(), under autocast during
        # training, so gate_mask is fp16 — 1e-10 underflows to exactly 0.0 in fp16, making
        # log(0+0)=-inf and 0*-inf=NaN for every masked-out (always-present) entry, which
        # _ema_update's NaN-guard then silently skips forever (see MaskedBackbone.
        # update_head_metrics's gate_routed.detach().float().clamp(...) for the same fix
        # applied to the SAE Filter router's equivalent metric).
        gm = gate_mask.float().clamp(min=0)
        self.last_gate_entropy = -(gm * torch.log(gm + 1e-10)).sum(dim=-1).mean()
