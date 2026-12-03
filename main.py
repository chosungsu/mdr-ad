"""MDRAD experiment runner (paper Section 3).

    python main.py                         # 5 seeds, train + evaluate
    python main.py --seeds 0 --epochs 20   # quick run
    python main.py --eval-only true        # re-evaluate saved checkpoints
"""
from __future__ import annotations

import dataclasses
import json
import os
import pickle
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines.rule_threshold import rule_score
from config import Config, parse_config
from data.dataset import AnchorDataset, all_anchors, train_anchors, val_anchors, windows
from data.preprocess import (SEG_TRAIN, GroupRobustScaler, correlation_adjacency,
                             load_pump_csv)
from evaluation.plots import plot_runs
from evaluation.protocol import evaluate_alarms
from model.heads import Discriminator
from model.mdrad import MDRAD
from model.stat_branch import StatBranch
from scoring.scorer import DeepScorer, anchor_outputs, combine, smooth_and_threshold
from training.trainer import train_mdrad


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: Config, D: int, adj: np.ndarray | None):
    adj_t = None if adj is None else torch.from_numpy(adj)
    model = MDRAD(T=cfg.window, D=D, hidden=cfg.hidden, attn_heads=cfg.attn_heads, adj=adj_t,
                  mem_slots=cfg.mem_slots, mem_temperature=cfg.mem_temperature,
                  vae_latent=cfg.vae_latent, head_hidden=cfg.head_hidden, dropout=cfg.dropout)
    return model, Discriminator(cfg.window, D)


def _fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def run_seed(seed: int, cfg: Config, data, xbar, adj, device) -> dict:
    T = cfg.window
    set_seed(seed)
    out_dir = os.path.join(cfg.out_dir, f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(cfg.ckpt_dir, f"mdrad_seed{seed}.pt")
    stat_path = os.path.join(cfg.ckpt_dir, f"stat_seed{seed}.pkl")

    tr_a, va_a, all_a = train_anchors(data, T), val_anchors(data, T), all_anchors(data, T)
    print(f"[seed {seed}] anchors: train={len(tr_a)} val={len(va_a)} all={len(all_a)}")

    model, disc = build_model(cfg, data.n_channels, adj)
    model, disc = model.to(device), disc.to(device)

    if cfg.eval_only:
        with open(stat_path, "rb") as fh:
            stat = pickle.load(fh)
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        disc.load_state_dict(ck["disc"])
        train_info = ck.get("train_info", {})
    else:
        # ---- 3.5 statistical branch (also the distillation target) ----
        stat = StatBranch(cfg.if_trees, cfg.if_max_samples, cfg.ocsvm_nu, seed).fit(windows(xbar, tr_a, T))
        s_tr = stat.score(windows(xbar, tr_a, T))
        s_va = stat.score(windows(xbar, va_a, T))
        train_loader = DataLoader(AnchorDataset(data, xbar, tr_a, T, s_tr), batch_size=cfg.batch_size,
                                  shuffle=True, drop_last=len(tr_a) > cfg.batch_size)
        val_loader = DataLoader(AnchorDataset(data, xbar, va_a, T, s_va), batch_size=256)
        # ---- 3.6-3.7 deep branch ----
        train_info = train_mdrad(model, disc, train_loader, val_loader, cfg, device)
        torch.save({"model": model.state_dict(), "disc": disc.state_dict(),
                    "config": dataclasses.asdict(cfg), "adj": adj,
                    "train_info": {k: v for k, v in train_info.items() if k != "history"}}, ckpt_path)
        with open(stat_path, "wb") as fh:
            pickle.dump(stat, fh)
        with open(os.path.join(out_dir, "train_history.json"), "w") as fh:
            json.dump(train_info["history"], fh, indent=1)

    # ---- 3.8 scoring ----
    outputs = anchor_outputs(model, data, xbar, all_a, T, device)
    times, s_deep, _, i_cur = DeepScorer(cfg.deep_scale).fit_transform(data, xbar, T, outputs, all_a)
    w_all = windows(xbar, all_a, T)
    s_if_a, s_oc_a = stat.components(w_all)
    s_if, s_oc = s_if_a[i_cur], s_oc_a[i_cur]
    s_stat = 0.5 * (s_if + s_oc)

    candidates = {f"mdrad_a{a:g}": combine(s_stat, s_deep, a) for a in cfg.alpha_sweep}
    candidates.update({"rule_threshold": rule_score(xbar, times), "iforest": s_if, "ocsvm": s_oc})

    results = {}
    for name, score in candidates.items():
        sm, thr = smooth_and_threshold(score, times, data, cfg.smooth, cfg.threshold_q)
        results[name] = evaluate_alarms(times, sm, thr, data, cfg.label_last, cfg.degradation_window,
                                        cfg.alarm_persist)
        if name == f"mdrad_a{cfg.alpha:g}" or name == "rule_threshold":
            plot_runs(times, sm, thr, data, results[name], f"{name} — seed {seed}",
                      os.path.join(out_dir, f"{name}_runs.png"))
    np.savez(os.path.join(out_dir, "scores.npz"), times=times, s_stat=s_stat, s_deep=s_deep,
             s_if=s_if, s_ocsvm=s_oc, rule=candidates["rule_threshold"])
    results["_train"] = {k: v for k, v in train_info.items() if k != "history"}
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(results, fh, indent=1)

    print(f"[seed {seed}] {'method':<16}{'recall':>8}{'runs':>7}{'lead(min)':>11}{'FAR':>8}")
    for name, r in results.items():
        if name.startswith("_"):
            continue
        print(f"[seed {seed}] {name:<16}{_fmt(r['recall_label_points']):>8}"
              f"{r['runs_detected']:>4}/{r['runs_total']}{_fmt(r['mean_lead_time_min'], 1):>11}"
              f"{_fmt(r['far_test_label0']):>8}")
    return results


def aggregate(all_results: list[dict]) -> dict:
    keys = ("recall_label_points", "runs_detected", "mean_lead_time_min", "far_test_label0",
            "far_before_degradation", "far_degradation_window", "n_alarms_test")
    summary = {}
    for name in all_results[0]:
        if name.startswith("_"):
            continue
        summary[name] = {}
        for k in keys:
            vals = [r[name][k] for r in all_results if r[name][k] is not None]
            summary[name][k] = ({"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}
                                if vals else None)
    return summary


def main():
    cfg = parse_config()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)
    print(f"device={device}")

    # ---- 3.2-3.3 ----
    data = load_pump_csv(cfg.data_path, cfg.split, cfg.label_last)
    train_mask = data.seg == SEG_TRAIN
    scaler = GroupRobustScaler().fit(data.x, data.group, train_mask)
    xbar = scaler.transform(data.x, data.group)
    adj, R = correlation_adjacency(xbar, train_mask, cfg.corr_threshold)
    isolated = [c for c, row in zip(data.channels, adj) if not row.any()]
    print(f"channels={data.channels}")
    print(f"runs={ {k: e - s for k, (s, e) in data.run_bounds.items()} }, positives={int(data.label.sum())}")
    print(f"graph edges={int(adj.sum()) // 2}, isolated nodes={isolated}")

    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, "setup.json"), "w") as fh:
        json.dump({"config": dataclasses.asdict(cfg), "channels": data.channels,
                   "corr": np.round(R, 3).tolist(), "adj": adj.astype(int).tolist(),
                   "scaler": {k: v.tolist() for k, v in scaler.state().items()}}, fh, indent=1)

    all_results = [run_seed(s, cfg, data, xbar, adj, device) for s in cfg.seeds]
    summary = aggregate(all_results)
    with open(os.path.join(cfg.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)

    def ms(d, nd=3):
        return "-" if d is None else f"{d['mean']:.{nd}f}+-{d['std']:.{nd}f}"

    print(f"\n=== summary over seeds {cfg.seeds} ===")
    print(f"{'method':<16}{'recall':>16}{'runs det.':>14}{'lead(min)':>16}{'FAR':>16}")
    for name, r in summary.items():
        print(f"{name:<16}{ms(r['recall_label_points']):>16}{ms(r['runs_detected'], 1):>14}"
              f"{ms(r['mean_lead_time_min'], 1):>16}{ms(r['far_test_label0']):>16}")
    print(f"saved -> {os.path.join(cfg.out_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
