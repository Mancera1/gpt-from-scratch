"""Normalization, activations, and feed-forward blocks (dense and MoE)."""

import torch
import torch.nn as nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight).to(dtype)


def make_norm(kind, dim, bias=True):
    if kind == "rmsnorm":
        return RMSNorm(dim)
    return nn.LayerNorm(dim, bias=bias)


def activation(kind, x):
    if kind == "gelu":
        return F.gelu(x)
    if kind == "relu2":
        return F.relu(x).square()
    raise ValueError(kind)


class MLP(nn.Module):
    """Dense position-wise feed-forward. Supports GELU, ReLU^2, and SwiGLU."""

    def __init__(self, cfg):
        super().__init__()
        self.kind = cfg.activation
        hidden = 4 * cfg.n_embd
        if self.kind == "swiglu":
            # gated unit: two projections in, one out; hidden sized to keep params ~equal
            hidden = int(2 / 3 * 4 * cfg.n_embd)
            self.w_gate = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
            self.w_up = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
            self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        else:
            self.c_fc = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
            self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        if self.kind == "swiglu":
            x = F.silu(self.w_gate(x)) * self.w_up(x)
        else:
            x = activation(self.kind, self.c_fc(x))
        return self.dropout(self.c_proj(x))


class Expert(nn.Module):
    """A single MoE expert: a clamped SwiGLU."""

    def __init__(self, n_embd, hidden, bias=False, clamp=7.0):
        super().__init__()
        self.w_gate = nn.Linear(n_embd, hidden, bias=bias)
        self.w_up = nn.Linear(n_embd, hidden, bias=bias)
        self.c_proj = nn.Linear(hidden, n_embd, bias=bias)
        self.clamp = clamp

    def forward(self, x):
        gate = F.silu(self.w_gate(x).clamp(-self.clamp, self.clamp))
        return self.c_proj(gate * self.w_up(x))


class MoE(nn.Module):
    """Sparse mixture of experts. Top-k routing with the gate softmax taken
    after the top-k selection, then a weighted sum of the selected experts.
    Tokens are processed expert-by-expert so only the routed tokens hit each
    expert."""

    def __init__(self, cfg):
        super().__init__()
        self.n_expert = cfg.n_expert
        self.top_k = cfg.moe_top_k
        hidden = int(2 / 3 * 4 * cfg.n_embd)
        self.router = nn.Linear(cfg.n_embd, cfg.n_expert, bias=False)
        self.experts = nn.ModuleList(
            Expert(cfg.n_embd, hidden, bias=cfg.bias) for _ in range(cfg.n_expert)
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        x = x.reshape(B * T, C)
        logits = self.router(x)                                   # (N, E)
        topv, topi = logits.topk(self.top_k, dim=-1)              # select first
        weights = F.softmax(topv, dim=-1).to(x.dtype)             # softmax after top-k
        out = torch.zeros_like(x)
        for e in range(self.n_expert):
            hit = (topi == e)                                     # (N, k)
            if not hit.any():
                continue
            tok = hit.any(dim=-1)                                 # tokens routed to expert e
            w = (weights * hit).sum(dim=-1)[tok].unsqueeze(-1)    # their gate weight
            out[tok] += w * self.experts[e](x[tok])
        return self.dropout(out).reshape(B, T, C)
