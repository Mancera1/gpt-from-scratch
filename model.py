"""A configurable GPT.

By default it mirrors GPT-2: learned token and positional embeddings,
LayerNorm, GELU, multi-head causal attention. Flags switch individual pieces
to their modern counterparts (RoPE, RMSNorm, SwiGLU/ReLU^2, QK-norm), or turn
on grouped-query attention, attention sinks, sliding-window attention, YaRN
long-context scaling, and a sparse mixture-of-experts feed-forward.
"""

import dataclasses
from dataclasses import dataclass, field
import math

import torch
import torch.nn as nn
from torch.nn import functional as F

from layers import MLP, MoE, make_norm
from attention import CausalSelfAttention, build_rope_cache


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True

    # architecture lineage (defaults reproduce GPT-2)
    pos_emb: str = "learned"        # "learned" | "rope"
    norm: str = "layernorm"         # "layernorm" | "rmsnorm"
    activation: str = "gelu"        # "gelu" | "relu2" | "swiglu"
    qk_norm: bool = False
    tie_weights: bool = True
    attn_impl: str = "flash"        # "flash" | "manual"

    # grouped-query attention
    n_kv_head: int = 0              # 0 => equals n_head (standard MHA)

    # sparse and long-context options
    attention_sinks: bool = False
    sliding_window: int = 0         # 0 => off; applied on alternating layers
    rope_theta: float = 10000.0
    rope_yarn: bool = False
    rope_yarn_factor: float = 1.0
    rope_orig_max: int = 2048
    moe: bool = False
    n_expert: int = 0
    moe_top_k: int = 2

    @classmethod
    def from_ckpt(cls, d):
        # older checkpoints predate the lineage flags; they were rope/rmsnorm/relu2
        legacy = dict(pos_emb="rope", norm="rmsnorm", activation="relu2")
        merged = {**legacy, **d}
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in merged.items() if k in names})


def migrate_state_dict(sd):
    """Map pre-refactor checkpoints onto the current module names: the fused
    qkv (c_attn) splits into c_q/c_kv, and the feed-forward (mlp) is now ffn.
    A no-op on checkpoints already in the current format."""
    out = {}
    for k, v in sd.items():
        if k.endswith("attn.c_attn.weight"):
            e = v.shape[1]
            base = k[: -len("c_attn.weight")]
            out[base + "c_q.weight"] = v[:e]
            out[base + "c_kv.weight"] = v[e:]
        elif ".mlp." in k:
            out[k.replace(".mlp.", ".ffn.")] = v
        else:
            out[k] = v
    return out


class Block(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        self.ln_1 = make_norm(cfg.norm, cfg.n_embd, cfg.bias)
        self.attn = CausalSelfAttention(cfg, layer_idx)
        self.ln_2 = make_norm(cfg.norm, cfg.n_embd, cfg.bias)
        self.ffn = MoE(cfg) if cfg.moe else MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln_1(x), cos, sin)
        x = x + self.ffn(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.use_rope = cfg.pos_emb == "rope"

        modules = dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layer)),
            ln_f=make_norm(cfg.norm, cfg.n_embd, cfg.bias),
        )
        if not self.use_rope:
            modules["wpe"] = nn.Embedding(cfg.block_size, cfg.n_embd)  # learned positions
        self.transformer = nn.ModuleDict(modules)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.transformer.wte.weight = self.lm_head.weight

        if self.use_rope:
            cos, sin = build_rope_cache(
                cfg.n_embd // cfg.n_head, cfg.block_size, cfg.rope_theta,
                yarn=cfg.rope_yarn, factor=cfg.rope_yarn_factor, orig_max=cfg.rope_orig_max,
            )
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):                         # scale residual paths
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))
        print(f"model: {self.num_params() / 1e6:.2f}M parameters")

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and not self.use_rope:
            n -= self.transformer.wpe.weight.numel()
        return n

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size {self.cfg.block_size}"
        x = self.transformer.wte(idx)
        if self.use_rope:
            cos, sin = self.rope_cos, self.rope_sin
        else:
            pos = torch.arange(T, device=idx.device)
            x = x + self.transformer.wpe(pos)
            cos = sin = None
        x = self.transformer.drop(x)
        for block in self.transformer.h:
            x = block(x, cos, sin)
        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
            return logits, loss
        return self.lm_head(x[:, [-1], :]), None

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, greedy=False):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.cfg.block_size else idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if greedy:
                idx_next = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / max(temperature, 1e-8)
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                idx_next = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        decay, no_decay = [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused = device_type == "cuda" and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, **({"fused": True} if fused else {}))
