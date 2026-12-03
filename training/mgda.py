"""MGDA-UB (Sener & Koltun, 2018): min-norm convex combination of task gradients
taken w.r.t. the shared representation Z instead of the shared parameters."""
from __future__ import annotations

import torch


def min_norm_weights(grads: list[torch.Tensor], iters: int = 250, tol: float = 1e-6) -> torch.Tensor:
    """Frank-Wolfe solver for min_w ||sum_k w_k g_k||^2, w in the simplex."""
    V = torch.stack([g.flatten() for g in grads])            # (K, P)
    G = V @ V.T                                              # (K, K)
    K = len(grads)
    w = torch.full((K,), 1.0 / K, dtype=G.dtype, device=G.device)
    for _ in range(iters):
        Gw = G @ w
        i = int(torch.argmin(Gw))
        a = w @ Gw                    # ||v_w||^2
        b = Gw[i]                     # <v_w, g_i>
        c = G[i, i]                   # ||g_i||^2
        denom = a - 2 * b + c
        if denom <= 1e-12:
            break
        gamma = torch.clamp((a - b) / denom, 0.0, 1.0)
        new_w = (1 - gamma) * w
        new_w[i] += gamma
        if torch.sum(torch.abs(new_w - w)) < tol:
            w = new_w
            break
        w = new_w
    return w


def mgda_ub_weights(losses: list[torch.Tensor], z: torch.Tensor, norm: str = "none") -> torch.Tensor:
    """Returns lambda scaled to sum to K (so that 'all ones' is the neutral point, as in 3.7)."""
    grads = []
    for L in losses:
        g = torch.autograd.grad(L, z, retain_graph=True)[0].detach()
        if norm == "l2":
            g = g / (g.norm() + 1e-12)
        elif norm == "loss":
            g = g / (L.detach().abs() + 1e-12)
        grads.append(g)
    w = min_norm_weights(grads)
    return w * len(losses)
