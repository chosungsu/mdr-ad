"""3.6-3.7 losses (Eqs. 11-17)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

TASKS = ("rec", "fwd", "bwd", "dist")


def active_tasks(cfg) -> tuple[str, ...]:
    """Tasks trained under the ablation switches (A7: no fwd / bwd, A8: no dist)."""
    return tuple(k for k in TASKS
                 if (k not in ("fwd", "bwd") or getattr(cfg, "use_fb_heads", True))
                 and (k != "bwd" or getattr(cfg, "use_bwd", True))
                 and (k != "dist" or getattr(cfg, "use_distill", True)))


def _sq_l2(a: torch.Tensor, b: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    per = ((a - b) ** 2).flatten(1).sum(1)              # ||.||_2^2 per sample
    if weight is None:
        return per.mean()
    return (per * weight).sum() / weight.sum().clamp_min(1.0)


def task_losses(out: dict, batch: dict) -> dict[str, torch.Tensor]:
    return {
        "rec": _sq_l2(batch["x"], out["x_hat"]),                                 # Eq. (12)
        "fwd": _sq_l2(batch["x_next"], out["fwd"], batch["has_next"]),           # Eq. (13)
        "bwd": _sq_l2(batch["x_prev"], out["bwd"]),                              # Eq. (14), target x_{t-T}
        "dist": F.binary_cross_entropy_with_logits(out["p_logit"], batch["s_stat"]),  # Eqs. (15)-(16)
    }


def kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1)).mean()


def disc_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    """Eq. (11)."""
    return (F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real))
            + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))


def adv_loss(d_fake: torch.Tensor) -> torch.Tensor:
    """E[-log Dis(X_hat)] in Eq. (17)."""
    return F.binary_cross_entropy_with_logits(d_fake, torch.ones_like(d_fake))
