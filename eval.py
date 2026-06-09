import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import SensorSequenceDataset
from utils.utils import anomaly_score_mdrad, anomaly_score_mscvae, anomaly_score_tcad
from utils.viz import plot_anomaly_scores, plot_early_detection
from model.mdrad import MDRAD


def _gmm_thresholds(scores: np.ndarray):
    """
    GMM 기반 임계값. 2-컴포넌트 GMM으로 정상/이상 분포를 분리.

    경고 임계값 = 두 가우시안의 교차점 (decision boundary)
    위험 임계값 = 이상 성분의 평균

    Returns
    -------
    (threshold_warn, threshold_danger, mu_normal, mu_anomaly, sigma_normal, sigma_anomaly)
    """
    from sklearn.mixture import GaussianMixture

    X = scores.reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, random_state=0, max_iter=500)
    gmm.fit(X)

    means = gmm.means_.ravel()
    covs = gmm.covariances_.ravel()
    weights = gmm.weights_.ravel()

    idx = np.argsort(means)
    mu1, mu2 = means[idx[0]], means[idx[1]]
    var1, var2 = covs[idx[0]], covs[idx[1]]
    w1, w2 = weights[idx[0]], weights[idx[1]]
    s1, s2 = np.sqrt(var1), np.sqrt(var2)

    A = 0.5 / var2 - 0.5 / var1
    B = mu1 / var1 - mu2 / var2
    C = -mu1**2 / (2 * var1) + mu2**2 / (2 * var2) - np.log(w2 * s1 / (w1 * s2))

    if abs(A) < 1e-12:
        x_int = -C / B if abs(B) > 1e-12 else (mu1 + mu2) * 0.5
    else:
        disc = B**2 - 4 * A * C
        if disc < 0:
            x_int = (mu1 + mu2) * 0.5
        else:
            r1 = (-B + np.sqrt(disc)) / (2 * A)
            r2 = (-B - np.sqrt(disc)) / (2 * A)
            lo, hi = sorted([r1, r2])
            if mu1 <= lo <= mu2:
                x_int = lo
            elif mu1 <= hi <= mu2:
                x_int = hi
            else:
                x_int = (mu1 + mu2) * 0.5

    thr_warn = float(x_int)
    thr_danger = float(mu2)
    if thr_danger < thr_warn:
        thr_danger = thr_warn * 1.5

    return thr_warn, thr_danger, float(mu1), float(mu2), float(s1), float(s2)


def _default_data_path() -> str:
    return "../data/sensor_data_rms2_fixed.csv"


def evaluate_mdrad(model, dataloader, device: torch.device, *, alpha_corr: float, beta_disc: float):
    model.eval()
    scores = []

    for x_batch in dataloader:
        x_batch = x_batch.to(device)
        with torch.no_grad():
            x_hat, m_hat, m_avg, z1, z2, z3, _z, _w = model(x_batch)
            score = (
                anomaly_score_mdrad(
                    x_batch,
                    x_hat,
                    m_avg,
                    m_hat,
                    z1,
                    z2,
                    z3,
                    alpha_corr=alpha_corr,
                    beta_disc=beta_disc,
                )
                .detach()
                .cpu()
                .numpy()
            )
            scores.append(score)

    scores = np.concatenate(scores)
    threshold_warn, threshold_danger, _, _, _, _ = _gmm_thresholds(scores)

    pred_labels = np.zeros_like(scores, dtype=int)
    pred_labels[(scores > threshold_warn) & (scores <= threshold_danger)] = 1
    pred_labels[scores > threshold_danger] = 2

    return pred_labels, scores, float(threshold_warn), float(threshold_danger)

def evaluate_mscvae(model, dataloader, device: torch.device):
    model.eval()
    scores = []

    for x_batch in dataloader:
        x_batch = x_batch.to(device)
        with torch.no_grad():
            recon_temporal, mus, logvars = model(x_batch)
            score = anomaly_score_mscvae(x_batch, recon_temporal).cpu().numpy()
            scores.append(score)

    scores = np.concatenate(scores)
    threshold_warn, threshold_danger, _, _, _, _ = _gmm_thresholds(scores)
    
    pred_labels = np.zeros_like(scores, dtype=int)
    pred_labels[(scores > threshold_warn) & (scores <= threshold_danger)] = 1
    pred_labels[scores > threshold_danger] = 2
    
    return pred_labels, scores, threshold_warn, threshold_danger

def evaluate_tcad(model, dataloader, device: torch.device):
    model.eval()
    scores = []

    for x_batch in dataloader:
        x_batch = x_batch.to(device)
        with torch.no_grad():
            x_hat, z1, z2 = model(x_batch)
            score = anomaly_score_tcad(x_batch, x_hat, z1, z2).cpu().numpy()
            scores.append(score)

    scores = np.concatenate(scores)
    threshold_warn, threshold_danger, _, _, _, _ = _gmm_thresholds(scores)
    
    pred_labels = np.zeros_like(scores, dtype=int)
    pred_labels[(scores > threshold_warn) & (scores <= threshold_danger)] = 1
    pred_labels[scores > threshold_danger] = 2
    
    return pred_labels, scores, threshold_warn, threshold_danger

def main():
    parser = argparse.ArgumentParser(description="Evaluate MDRAD model and compute anomaly scores")
    parser.add_argument("--model", type=str, default="mdrad", choices=["mdrad", "mscvae", "tcad"],
                        help="Model type for plot naming (default: mdrad)")
    parser.add_argument("--data-path", type=str, default=_default_data_path(), help="CSV 데이터 경로 (기본: ../data/...)")
    parser.add_argument("--seq-len", type=int, default=50, help="시퀀스 길이(학습과 동일)")
    parser.add_argument("--stride", type=int, default=1, help="슬라이딩 윈도우 stride")
    parser.add_argument("--batch-size", type=int, default=64, help="배치 크기")
    parser.add_argument("--model-path", type=str, default="mdrad_model.pt", help="학습된 모델 파일 경로")
    parser.add_argument("--alpha-corr", type=float, default=1.0, help="correlation reconstruction 가중치")
    parser.add_argument("--beta-disc", type=float, default=0.1, help="discrepancy 가중치")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = SensorSequenceDataset(
        csv_path=args.data_path,
        seq_len=args.seq_len,
        stride=args.stride,
        normalize=True,
    )
    input_dim = dataset.input_dim
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    print(f"Eval dataset size: {len(dataset)}, seq_len={args.seq_len}, input_dim={input_dim}")

    # 모델 로드 (없으면 새로 학습하지는 않음)
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"학습된 모델 파일이 없습니다: {args.model_path}")

    checkpoint = torch.load(args.model_path, map_location=device)
    ckpt_seq_len = checkpoint.get("seq_len", args.seq_len)
    ckpt_input_dim = checkpoint.get("input_dim", input_dim)
    d_model = checkpoint.get("d_model", 128)
    transformer_layers = checkpoint.get("transformer_layers", 3)
    nhead = checkpoint.get("nhead", 4)

    if ckpt_seq_len != args.seq_len:
        print(f"[경고] 체크포인트 seq_len={ckpt_seq_len}, 현재 인자 seq_len={args.seq_len}")
    if ckpt_input_dim != input_dim:
        print(f"[경고] 체크포인트 input_dim={ckpt_input_dim}, 현재 데이터 input_dim={input_dim}")

    model = MDRAD(
        seq_len=ckpt_seq_len,
        input_dim=ckpt_input_dim,
        d_model=d_model,
        transformer_layers=transformer_layers,
        nhead=nhead,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    pred_labels, scores, threshold_warn, threshold_danger = evaluate_mdrad(
        model,
        dataloader,
        device,
        alpha_corr=args.alpha_corr,
        beta_disc=args.beta_disc,
    )

    normal_count = int(np.sum(pred_labels == 0))
    warning_count = int(np.sum(pred_labels == 1))
    danger_count = int(np.sum(pred_labels == 2))

    print("Anomaly score thresholds (GMM):")
    print(f"  - 주의 (결정경계): {threshold_warn:.6f}")
    print(f"  - 위험 (이상성분 평균): {threshold_danger:.6f}")
    print(f"총 시퀀스 수: {len(scores)}")
    print(f"  - 정상: {normal_count} ({100 * normal_count / len(scores):.2f}%)")
    print(f"  - 주의: {warning_count} ({100 * warning_count / len(scores):.2f}%)")
    print(f"  - 위험: {danger_count} ({100 * danger_count / len(scores):.2f}%)")

    raw = np.loadtxt(args.data_path, delimiter=",", skiprows=1)
    key_column = raw[:, 0]
    plot_anomaly_scores(
        scores=scores,
        key_column=key_column,
        seq_starts=dataset._indices,
        seq_len=args.seq_len,
        model_name=args.model,
        save_dir="src/img",
        threshold_warn=threshold_warn,
        threshold_danger=threshold_danger,
    )

    plot_early_detection(
        scores=scores,
        key_column=key_column,
        seq_starts=dataset._indices,
        seq_len=args.seq_len,
        model_name=args.model,
        save_dir="src/img",
        threshold_warn=threshold_warn,
        threshold_danger=threshold_danger,
    )


if __name__ == "__main__":
    main()

