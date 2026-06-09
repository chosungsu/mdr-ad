import torch

def attribute_matrix(x: torch.Tensor) -> torch.Tensor:
    """
    x: (batch, seq, dim)
    return: (batch, seq, dim, dim) attribute matrices (outer products)
    """
    batch, seq, dim = x.shape
    mats = []
    for t in range(seq):
        xt = x[:, t]  # (batch, dim)
        mats.append(xt.unsqueeze(2) * xt.unsqueeze(1))
    return torch.stack(mats, dim=1)

def anomaly_score_mdrad(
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
) -> torch.Tensor:
    # per-sample raw recon error
    recon_x = torch.mean((x_hat - x) ** 2, dim=(1, 2))
    recon_m = torch.mean((m_hat - m_avg) ** 2, dim=(1, 2))
    disc = (
        torch.mean((z1 - z2) ** 2, dim=1)
        + torch.mean((z1 - z3) ** 2, dim=1)
        + torch.mean((z2 - z3) ** 2, dim=1)
    ) / 3.0

    return recon_x + alpha_corr * recon_m + beta_disc * disc

def anomaly_score_mscvae(x, recon_temporal):
    """
    이상치 점수 계산
    
    Args:
        x: 원본 입력 (batch, seq, dim)
        recon_temporal: 재구성된 attribute matrix (batch, seq, 1, dim, dim)
    
    Returns:
        scores: (batch,) 이상치 점수
    """
    M = attribute_matrix(x)  # (batch, seq, dim, dim)
    M = M.unsqueeze(2)  # (batch, seq, 1, dim, dim)
    
    # Reconstruction error를 이상치 점수로 사용
    recon_err = torch.mean((M - recon_temporal) ** 2, dim=[2, 3, 4])  # (batch, seq)
    # 시퀀스 전체의 평균
    scores = torch.mean(recon_err, dim=1)  # (batch,)
    return scores

def anomaly_score_tcad(x, x_hat, z1, z2):
    """
    x, x_hat, z1, z2: (batch, seq_len, dim)
    """
    recon_err = torch.mean((x - x_hat) ** 2, dim=[1, 2])  # 전체 시계열 MSE
    rep_diff = torch.mean((z1 - z2) ** 2, dim=[1, 2])

    # final score
    return recon_err + rep_diff