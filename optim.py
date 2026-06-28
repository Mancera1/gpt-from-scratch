"""
optim.py - optimizers.

AdamW is the default and is configured on the model itself. This file adds the
optional Muon optimizer.

Muon idea: for a 2-D weight matrix, take the momentum-smoothed gradient and
orthogonalize it (via a few Newton-Schulz iterations) before applying it.
Orthogonalized updates spread learning evenly across directions and train
quickly. Embeddings, the output head, norms, and biases are left to AdamW;
Muon is only for the hidden matrices.
"""

import torch


def zeropower_via_newtonschulz5(G, steps: int = 5, eps: float = 1e-7):
    """Approximate the orthogonal factor of G (i.e. U V^T from its SVD) with a
    quintic Newton-Schulz iteration. The coefficients are intentionally
    "non-convergent" - they don't drive singular values exactly to 1, but they
    push them into a good range fast, which is all we need."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    X = X / (X.norm() + eps)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(mom).add_(g)
                update = g.add(buf, alpha=mom) if group["nesterov"] else buf
                update = zeropower_via_newtonschulz5(update, steps=group["ns_steps"])
                # scale so the step size is comparable across shapes
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(update.to(p.dtype), alpha=-lr * scale)


def build_optimizers(model, *, weight_decay, adamw_lr, muon_lr, betas, device_type, use_muon):
    """Return a list of optimizers. With Muon: hidden block matrices -> Muon,
    everything else -> AdamW. Without: a single AdamW over all params."""
    if not use_muon:
        return [model.configure_optimizers(weight_decay, adamw_lr, betas, device_type)]

    muon_params, adamw_decay, adamw_nodecay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and name.startswith("transformer.h"):
            muon_params.append(p)          # attention/MLP weight matrices
        elif p.dim() >= 2:
            adamw_decay.append(p)          # tied embedding / lm_head
        else:
            adamw_nodecay.append(p)        # norms, biases

    adamw = torch.optim.AdamW(
        [
            {"params": adamw_decay, "weight_decay": weight_decay},
            {"params": adamw_nodecay, "weight_decay": 0.0},
        ],
        lr=adamw_lr, betas=betas,
    )
    muon = Muon(muon_params, lr=muon_lr)
    return [muon, adamw]
