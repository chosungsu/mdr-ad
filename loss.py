from __future__ import annotations

import torch
import torch.nn.functional as F
from utils.utils import attribute_matrix

def loss(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    m_avg: torch.Tensor,
    m_hat: torch.Tensor,
    z1: torch.Tensor,
    z2: torch.Tensor,
    z3: torch.Tensor,
    *,
    alpha_corr: float = 1.0,
    beta_disc: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    - raw reconstruction (TCAD view)
    - correlation reconstruction (MSCVAE view, 평균 attribute matrix)
    - discrepancy penalty (TCAD view, latent 불일치)
    """
    recon_x = F.mse_loss(x_hat, x)
    recon_m = F.mse_loss(m_hat, m_avg)

    disc12 = F.mse_loss(z1, z2)
    disc13 = F.mse_loss(z1, z3)
    disc23 = F.mse_loss(z2, z3)
    disc = (disc12 + disc13 + disc23) / 3.0

    total = recon_x + alpha_corr * recon_m + beta_disc * disc
    return total, recon_x, recon_m, disc

def tcad_loss(x, x_hat, z1, z2):
    return F.mse_loss(x_hat, x) + F.mse_loss(z1, z2)

def mscvae_loss(x, recon_temporal, mus, logvars, kl_weight=0.1):
    """
    MSCVAE loss function
    
    Args:
        x: 원본 입력 (batch, seq, dim)
        recon_temporal: 재구성된 attribute matrix (batch, seq, 1, dim, dim)
        mus: 각 시점의 mu (list of (batch, latent_dim))
        logvars: 각 시점의 logvar (list of (batch, latent_dim))
        kl_weight: KL divergence 가중치
    
    Returns:
        total_loss: 전체 loss
    """
    # 원본 attribute matrix 계산
    M = attribute_matrix(x)  # (batch, seq, dim, dim)
    M = M.unsqueeze(2)  # (batch, seq, 1, dim, dim)
    
    # Reconstruction loss
    recon_loss = F.mse_loss(recon_temporal, M)
    
    # KL divergence loss (모든 시점의 평균)
    kl_loss = 0.0
    for mu, logvar in zip(mus, logvars):
        kl_loss += -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    kl_loss = kl_loss / len(mus)
    
    total_loss = recon_loss + kl_weight * kl_loss
    return total_loss, recon_loss, kl_loss

