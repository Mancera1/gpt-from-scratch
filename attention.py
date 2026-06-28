"""Rotary embeddings (with YaRN scaling) and causal self-attention.

The attention block covers a multi-head / grouped-query head layout, an
optional sliding window, and optional learned attention sinks. It can run
through PyTorch's fused flash kernel or an explicit scaled-dot-product path
(the explicit path is needed for sinks and is the clearest reference)."""

import math

import torch
import torch.nn as nn
from torch.nn import functional as F

from layers import RMSNorm


def _yarn_inv_freq(dim, base, factor, orig_max, beta_fast=32, beta_slow=1):
    """NTK-by-parts (YaRN) inverse frequencies. High-frequency dims are kept
    as-is (extrapolation), low-frequency dims are interpolated by 1/factor,
    with a smooth ramp in between."""
    half = dim // 2
    freqs = base ** (torch.arange(0, dim, 2).float() / dim)
    inv_extra = 1.0 / freqs                         # keep
    inv_interp = 1.0 / (factor * freqs)             # stretch

    def rotations_to_dim(n):
        return (dim * math.log(orig_max / (n * 2 * math.pi))) / (2 * math.log(base))

    low = max(math.floor(rotations_to_dim(beta_fast)), 0)
    high = min(math.ceil(rotations_to_dim(beta_slow)), half - 1)
    ramp = ((torch.arange(half).float() - low) / max(high - low, 1e-3)).clamp(0, 1)
    keep = 1.0 - ramp                               # 1 = extrapolate, 0 = interpolate
    return inv_interp * (1 - keep) + inv_extra * keep


def build_rope_cache(head_dim, max_seq, theta=10000.0, yarn=False, factor=1.0, orig_max=2048):
    if yarn:
        inv_freq = _yarn_inv_freq(head_dim, theta, factor, orig_max)
        seq = max_seq
    else:
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        seq = max_seq
    t = torch.arange(seq).float()
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, cos, sin):
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_kv = cfg.n_kv_head or cfg.n_head      # grouped-query when n_kv < n_head
        assert self.n_head % self.n_kv == 0
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout
        self.use_rope = cfg.pos_emb == "rope"

        self.c_q = nn.Linear(cfg.n_embd, self.n_head * self.head_dim, bias=cfg.bias)
        self.c_kv = nn.Linear(cfg.n_embd, 2 * self.n_kv * self.head_dim, bias=cfg.bias)
        self.c_proj = nn.Linear(self.n_head * self.head_dim, cfg.n_embd, bias=cfg.bias)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        # sliding window on alternating layers
        self.window = cfg.sliding_window if (cfg.sliding_window and layer_idx % 2 == 1) else 0

        # learned per-head attention sink (escape valve in the softmax denominator)
        self.sink = nn.Parameter(torch.zeros(self.n_head)) if cfg.attention_sinks else None
        # sinks need the explicit path; otherwise use the fused flash kernel
        self.manual = cfg.attn_impl == "manual" or self.sink is not None

    def _mask(self, T, device):
        i = torch.arange(T, device=device)[:, None]
        j = torch.arange(T, device=device)[None, :]
        keep = j <= i                                # causal
        if self.window:
            keep &= (i - j) < self.window            # only the last `window` keys
        return keep                                  # True = attend

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        kv = self.c_kv(x).view(B, T, 2, self.n_kv, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)

        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.use_rope:
            q, k = apply_rope(q, k, cos[:T], sin[:T])

        if self.n_kv != self.n_head:                 # expand grouped KV heads
            rep = self.n_head // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if self.manual:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            att = att.masked_fill(~self._mask(T, x.device), float("-inf"))
            if self.sink is not None:
                sink = self.sink.view(1, self.n_head, 1, 1).expand(B, self.n_head, T, 1)
                att = torch.cat([att, sink], dim=-1).softmax(-1)[..., :T]  # sink absorbs mass, holds no value
            else:
                att = att.softmax(-1)
            y = self.attn_drop(att) @ v
        else:
            attn_mask = None
            if self.window:
                attn_mask = torch.where(self._mask(T, x.device), 0.0, float("-inf"))
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=attn_mask is None,
                dropout_p=self.dropout if self.training else 0.0,
            )

        y = y.transpose(1, 2).contiguous().view(B, T, self.n_head * self.head_dim)
        return self.resid_drop(self.c_proj(y))
