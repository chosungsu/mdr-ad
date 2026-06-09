import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import SensorSequenceDataset
from model.mdrad import MDRAD
from model.mscvae import MSCVAE
from model.tcad import TCAD
from train import train_mdrad, train_mscvae, train_tcad
from eval import evaluate_mdrad, evaluate_mscvae, evaluate_tcad
from utils.viz import plot_anomaly_scores, plot_early_detection


def _default_data_path() -> str:
    return "data/sensor_data_rms2_fixed.csv"


def build_model(model_type: str, args, input_dim: int):
    if model_type == "mdrad":
        return MDRAD(
            seq_len=args.seq_len,
            input_dim=input_dim,
            d_model=args.d_model,
            transformer_layers=args.transformer_layers,
            nhead=args.nhead,
        )
    elif model_type == "mscvae":
        return MSCVAE(
            dim=input_dim,
            latent_dim=args.latent_dim,
            lstm_hidden=args.lstm_hidden,
        )
    elif model_type == "tcad":
        return TCAD(
            seq_len=args.seq_len,
            input_dim=input_dim,
            d_model=args.d_model,
            transformer_layers=args.transformer_layers,
            nhead=args.nhead,
        )
    raise ValueError(f"Unknown model type: {model_type}")


def get_model_config(model_type: str, args, input_dim: int) -> dict:
    base = {
        "model_type": model_type,
        "input_dim": input_dim,
    }
    if model_type == "mdrad":
        base.update({
            "seq_len": args.seq_len,
            "d_model": args.d_model,
            "transformer_layers": args.transformer_layers,
            "nhead": args.nhead,
            "alpha_corr": args.alpha_corr,
            "beta_disc": args.beta_disc,
        })
    elif model_type == "mscvae":
        base.update({
            "latent_dim": args.latent_dim,
            "lstm_hidden": args.lstm_hidden,
        })
    elif model_type == "tcad":
        base.update({
            "seq_len": args.seq_len,
            "d_model": args.d_model,
            "transformer_layers": args.transformer_layers,
            "nhead": args.nhead,
        })
    return base


def load_model_from_checkpoint(model_type: str, checkpoint: dict, device: torch.device):
    if model_type == "mdrad":
        model = MDRAD(
            seq_len=checkpoint.get("seq_len", 50),
            input_dim=checkpoint.get("input_dim", 16),
            d_model=checkpoint.get("d_model", 128),
            transformer_layers=checkpoint.get("transformer_layers", 3),
            nhead=checkpoint.get("nhead", 4),
        ).to(device)
    elif model_type == "mscvae":
        model = MSCVAE(
            dim=checkpoint.get("input_dim", 16),
            latent_dim=checkpoint.get("latent_dim", 64),
            lstm_hidden=checkpoint.get("lstm_hidden", 64),
        ).to(device)
    elif model_type == "tcad":
        model = TCAD(
            seq_len=checkpoint.get("seq_len", 50),
            input_dim=checkpoint.get("input_dim", 16),
            d_model=checkpoint.get("d_model", 128),
            transformer_layers=checkpoint.get("transformer_layers", 3),
            nhead=checkpoint.get("nhead", 4),
        ).to(device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def run_train(model_type: str, model, dataloader, args, device: torch.device):
    print(f"Starting {model_type} training for {args.epochs} epochs...")
    if model_type == "mdrad":
        train_mdrad(model, dataloader, args.epochs, device, alpha_corr=args.alpha_corr, beta_disc=args.beta_disc)
    elif model_type == "mscvae":
        train_mscvae(model, dataloader, args.epochs, device)
    elif model_type == "tcad":
        train_tcad(model, dataloader, args.epochs, device)


def run_eval(model_type: str, model, dataloader, args, device: torch.device):
    print(f"Running {model_type} evaluation...")
    if model_type == "mdrad":
        pred_labels, scores, thr_warn, thr_danger = evaluate_mdrad(
            model, dataloader, device, alpha_corr=args.alpha_corr, beta_disc=args.beta_disc,
        )
    elif model_type == "mscvae":
        pred_labels, scores, thr_warn, thr_danger = evaluate_mscvae(model, dataloader, device)
    elif model_type == "tcad":
        pred_labels, scores, thr_warn, thr_danger = evaluate_tcad(model, dataloader, device)

    normal_count = int(np.sum(pred_labels == 0))
    warning_count = int(np.sum(pred_labels == 1))
    danger_count = int(np.sum(pred_labels == 2))

    print("Anomaly score thresholds (GMM):")
    print(f"  - Warning (decision boundary): {thr_warn:.6f}")
    print(f"  - Danger (anomaly mean):       {thr_danger:.6f}")
    print(f"Total sequences: {len(scores)}")
    print(f"  - Normal: {normal_count} ({100 * normal_count / len(scores):.2f}%)")
    print(f"  - Warning: {warning_count} ({100 * warning_count / len(scores):.2f}%)")
    print(f"  - Danger:  {danger_count} ({100 * danger_count / len(scores):.2f}%)")

    return pred_labels, scores, thr_warn, thr_danger


def main():
    parser = argparse.ArgumentParser(description="MDR-AD: Train/Evaluate anomaly detection models")

    # === Shared arguments ===
    parser.add_argument("--model", type=str, default="mdrad", choices=["mdrad", "mscvae", "tcad"],
                        help="Model type (default: mdrad)")
    parser.add_argument("--mode", type=str, default="all", choices=["train", "eval", "all"],
                        help="Run mode: train / eval / all (default: all)")
    parser.add_argument("--data-path", type=str, default=_default_data_path(),
                        help="CSV data path (default: ../data/sensor_data_rms2_fixed.csv)")
    parser.add_argument("--seq-len", type=int, default=50, help="Sequence length (default: 50)")
    parser.add_argument("--stride", type=int, default=1, help="Sliding window stride (default: 1)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs (default: 100)")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Model save/load path (default: model/saved/{model}_model.pt)")

    # === MDRAD / TCAD shared hyperparams ===
    parser.add_argument("--d-model", type=int, default=128, help="Latent dimension (d_model) (default: 128)")
    parser.add_argument("--transformer-layers", type=int, default=3, help="Transformer encoder layers (default: 3)")
    parser.add_argument("--nhead", type=int, default=4, help="Transformer heads (default: 4)")

    # === MDRAD-specific ===
    parser.add_argument("--alpha-corr", type=float, default=1.0, help="MDRAD correlation recon weight (default: 1.0)")
    parser.add_argument("--beta-disc", type=float, default=0.1, help="MDRAD latent discrepancy weight (default: 0.1)")

    # === MSCVAE-specific ===
    parser.add_argument("--latent-dim", type=int, default=64, help="MSCVAE latent dimension (default: 64)")
    parser.add_argument("--lstm-hidden", type=int, default=64, help="MSCVAE ConvLSTM hidden dim (default: 64)")

    args = parser.parse_args()

    # Default model path
    if args.model_path is None:
        os.makedirs("model/saved", exist_ok=True)
        args.model_path = f"model/saved/{args.model}_model.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Model: {args.model}, Mode: {args.mode}, Device: {device}")

    # --- Dataset ---
    dataset = SensorSequenceDataset(
        csv_path=args.data_path,
        seq_len=args.seq_len,
        stride=args.stride,
        normalize=True,
    )
    input_dim = dataset.input_dim
    print(f"Dataset: {len(dataset)} sequences, seq_len={args.seq_len}, input_dim={input_dim}")

    # ========== TRAIN ==========
    if args.mode in ("train", "all"):
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
        model = build_model(args.model, args, input_dim).to(device)
        run_train(args.model, model, dataloader, args, device)

        config = get_model_config(args.model, args, input_dim)
        torch.save({"model_state_dict": model.state_dict(), **config}, args.model_path)
        print(f"Saved trained model to {args.model_path}")

    # ========== EVAL ==========
    if args.mode in ("eval", "all"):
        if not os.path.exists(args.model_path):
            raise FileNotFoundError(f"Checkpoint not found: {args.model_path}")

        checkpoint = torch.load(args.model_path, map_location=device)
        ckpt_type = checkpoint.get("model_type", args.model)
        if ckpt_type != args.model:
            print(f"[Warning] checkpoint model_type={ckpt_type}, but --model={args.model}")

        model = load_model_from_checkpoint(ckpt_type, checkpoint, device)

        # For eval, we don't shuffle
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        pred_labels, scores, thr_warn, thr_danger = run_eval(args.model, model, dataloader, args, device)

        # Visualization
        raw = np.loadtxt(args.data_path, delimiter=",", skiprows=1)
        key_column = raw[:, 0]
        plot_anomaly_scores(
            scores=scores,
            key_column=key_column,
            seq_starts=dataset._indices,
            seq_len=args.seq_len,
            model_name=args.model,
            save_dir="src/img",
            threshold_warn=thr_warn,
            threshold_danger=thr_danger,
        )
        plot_early_detection(
            scores=scores,
            key_column=key_column,
            seq_starts=dataset._indices,
            seq_len=args.seq_len,
            model_name=args.model,
            save_dir="src/img",
            threshold_warn=thr_warn,
            threshold_danger=thr_danger,
        )


if __name__ == "__main__":
    main()
