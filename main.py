"""MDRAD experiment runner (paper Section 3).

    python main.py                         # 5 seeds, train + evaluate
    python main.py --seeds 0 --epochs 20   # quick run
    python main.py --eval-only true        # re-evaluate saved checkpoints
    python main.py --run-mdrad false       # comparison models only
    python main.py --mdrad-version v1      # the Section 3 model instead of MDRAD v2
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

from baselines.deep_models import model_window, score_deep_baseline, train_deep_baseline
from baselines.hotelling import HotellingT2
from baselines.lof import LOFBaseline
from config import Config, parse_config
from data.dataset import AnchorDataset, all_anchors, train_anchors, val_anchors, windows
from data.preprocess import (SEG_TRAIN, GroupRobustScaler, correlation_adjacency,
                             load_pump_csv)
from evaluation.plots import METHOD_LABELS, plot_runs, plot_timeline
from evaluation.protocol import evaluate_alarms
from model.heads import Discriminator
from model.mdrad import MDRAD
from model.stat_branch import StatBranch
from scoring.mdrad_v2 import mdrad_v2_scores
from scoring.mdrad import mdrad_v3_scores
from scoring.scorer import (DeepScorer, anchor_outputs, fuse, n_normal_excluded, normal_val_mask, scoring_times,
                            smooth_and_threshold)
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
                  vae_latent=cfg.vae_latent, head_hidden=cfg.head_hidden, dropout=cfg.dropout,
                  temporal_gat=cfg.temporal_gat, temporal_gat_width=cfg.temporal_gat_width,
                  use_memory=cfg.use_memory, use_gat=cfg.use_gat,
                  use_spatial_gat=cfg.use_spatial_gat)
    return model, Discriminator(cfg.window, D)


def split_tag(cfg: Config) -> str:
    return "-".join(f"{round(r * 100)}" for r in cfg.split)


def _fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def score_all(seed, cfg, data, xbar, adj, device, out_dir, tr_a, va_a, all_a):
    """Scores of every method at the scoring times (MDRAD only if cfg.run_mdrad)."""
    T = cfg.window
    train_info, aux = {}, {}
    if cfg.run_mdrad and cfg.mdrad_version == "v3":
        times, candidates, aux, train_info = mdrad_v3_scores(seed, cfg, data, xbar, adj, device, out_dir)
        s_stat = s_deep = None
    elif cfg.run_mdrad and cfg.mdrad_version == "v2":
        times, candidates, aux, train_info = mdrad_v2_scores(seed, cfg, data, xbar, adj, device, out_dir)
        s_stat = s_deep = None
    elif cfg.run_mdrad:
        times, s_stat, s_deep, candidates, train_info = mdrad_scores(seed, cfg, data, xbar, adj, device,
                                                                     out_dir, tr_a, va_a, all_a)
    else:                                                   # comparison models only
        times, _ = scoring_times(data, T)
        s_stat = s_deep = None
        candidates = {}
    i_cur = np.searchsorted(all_a, times)
    w_all = windows(xbar, all_a, T)
    # standalone IF baseline: same windows and normalisation as the statistical branch
    base = StatBranch(cfg.if_trees, cfg.if_max_samples, cfg.ocsvm_nu, seed, ("iforest",))
    s_if = base.fit(windows(xbar, tr_a, T)).normalised(w_all, clip=cfg.stat_clip)["iforest"][i_cur]
    s_lof = LOFBaseline(cfg.lof_neighbors).fit(xbar, data).score(xbar, data, times)
    s_t2 = HotellingT2().fit(xbar, data).score(xbar, data, times)
    candidates.update({"hotelling_t2": s_t2, "lof": s_lof, "iforest": s_if})
    return times, s_stat, s_deep, s_if, s_lof, s_t2, candidates, train_info, aux


def mdrad_scores(seed, cfg, data, xbar, adj, device, out_dir, tr_a, va_a, all_a):
    T = cfg.window
    tag = split_tag(cfg)
    ckpt_path = os.path.join(cfg.ckpt_dir, f"mdrad_split{tag}_seed{seed}.pt")
    stat_path = os.path.join(cfg.ckpt_dir, f"stat_split{tag}_seed{seed}.pkl")
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    model, disc = build_model(cfg, data.n_channels, adj)
    model, disc = model.to(device), disc.to(device)

    if cfg.eval_only or (cfg.reuse_ckpt and os.path.exists(ckpt_path) and os.path.exists(stat_path)):
        with open(stat_path, "rb") as fh:
            stat = pickle.load(fh)
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        disc.load_state_dict(ck["disc"])
        train_info = ck.get("train_info", {})
    else:
        # ---- 3.5 statistical branch (also the distillation target) ----
        stat = StatBranch(cfg.if_trees, cfg.if_max_samples, cfg.ocsvm_nu, seed, cfg.stat_models,
                          cfg.lof_neighbors).fit(windows(xbar, tr_a, T))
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
    metrics = ("rec", "fwd", "bwd") if cfg.use_fb_heads else ("rec",)
    normal = lambda t: normal_val_mask(t, data, cfg.normal_exclude_last, cfg.normal_exclude_first)
    times, s_deep, _, i_cur = DeepScorer(cfg.deep_scale, metrics, normal).fit_transform(data, xbar, T, outputs, all_a)
    s_stat = stat.score(windows(xbar, all_a, T), clip=cfg.stat_clip)[i_cur]
    ex = (cfg.normal_exclude_last, cfg.normal_exclude_first)
    candidates = {f"mdrad_a{a:g}": fuse(s_stat, s_deep, a, times, data, cfg.fusion, *ex) for a in cfg.alpha_sweep}
    for f in cfg.fusion_ablations:                          # A3 / A4 from the same run
        if f != "none":
            candidates[f"mdrad_{f}_a{cfg.alpha:g}"] = fuse(s_stat, s_deep, cfg.alpha, times, data, f, *ex)
    return times, s_stat, s_deep, candidates, train_info


def run_seed(seed: int, cfg: Config, data, xbar, adj, device) -> dict:
    T = cfg.window
    set_seed(seed)
    out_dir = os.path.join(cfg.out_dir, f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    tr_a, va_a, all_a = train_anchors(data, T), val_anchors(data, T), all_anchors(data, T)
    print(f"[seed {seed}] anchors: train={len(tr_a)} val={len(va_a)} all={len(all_a)}")
    times, s_stat, s_deep, s_if, s_lof, s_t2, candidates, train_info, aux = score_all(
        seed, cfg, data, xbar, adj, device, out_dir, tr_a, va_a, all_a)

    # ---- deep comparison models (trained once per seed, cached in ckpt_dir) ----
    deep_info = {}
    for name in [m for m in cfg.deep_baselines if m != "none"]:
        os.makedirs(cfg.dl_ckpt_dir, exist_ok=True)
        path = os.path.join(cfg.dl_ckpt_dir, f"{name}_w{model_window(name)}_split{split_tag(cfg)}_seed{seed}.pt")
        if os.path.exists(path):
            dm = torch.load(path, map_location=device, weights_only=False)
        else:
            dm, deep_info[name] = train_deep_baseline(name, xbar, data, cfg.dl_window, seed, device,
                                                      cfg.dl_epochs, cfg.dl_patience)
            torch.save(dm, path)
        candidates[name] = score_deep_baseline(dm, xbar, data, times, None, device, seed=seed)

    mdrad_key = f"mdrad_a{cfg.alpha:g}"
    timeline_methods = {"hotelling_t2": "hotelling_t2", "lof": "lof", "iforest": "isolation_forest",
                        mdrad_key: "mdrad",
                        **{m: m for m in cfg.deep_baselines if m != "none"}}
    tag = split_tag(cfg)
    results = {}
    for name, score in candidates.items():
        persist = cfg.long_persist if name in cfg.long_persist_methods else cfg.alarm_persist
        sm, thr = smooth_and_threshold(score, times, data, cfg.smooth, cfg.threshold_q)
        results[name] = evaluate_alarms(times, sm, thr, data, cfg.label_last, cfg.degradation_window,
                                        persist)
        results[name]["alarm_persist"] = persist
        for q in cfg.lead_qs:        # lead time at fixed validation false-alarm budgets
            sm_q, thr_q = smooth_and_threshold(score, times, data, cfg.smooth, q)
            # method's own alert rule (no suffix) and every method under both rules (_p3, _p10)
            for p, suffix in ((persist, ""), (3, "_p3"), (10, "_p10")):
                r_q = evaluate_alarms(times, sm_q, thr_q, data, cfg.label_last, cfg.degradation_window, p)
                results[name][f"lead_q{q:g}{suffix}"] = r_q["mean_lead_time_min"]
                results[name][f"runs_q{q:g}{suffix}"] = r_q["runs_detected"]
                results[name][f"lead_runs_q{q:g}{suffix}"] = {k: v["lead_time_min"]
                                                              for k, v in r_q["per_run"].items()}
        if name == mdrad_key or name == "lof":
            plot_runs(times, sm, thr, data, results[name], f"{name} — seed {seed}",
                      os.path.join(out_dir, f"{name}_runs.png"))
        if name in timeline_methods and cfg.fig_dir and seed == cfg.seeds[0]:
            _, thr_warn = smooth_and_threshold(score, times, data, cfg.smooth, cfg.warn_q)
            short = timeline_methods[name]
            label = METHOD_LABELS["mdrad" if short == "mdrad" else name]
            if short == "mdrad":
                label += f" (alpha={cfg.alpha:g})"
            fname = f"timeline_split{tag}_seed{seed}_{short}.png"
            plot_timeline(times, sm, thr_warn, thr, data, results[name],
                          f"{label} — split {tag}, seed {seed}", os.path.join(cfg.fig_dir, fname))
            print(f"[fig] {os.path.join(cfg.fig_dir, fname)}")
    mdrad_arrays = {} if s_stat is None else {"s_stat": s_stat, "s_deep": s_deep}
    # every method's raw score (input of evaluation/far_curve.py) + MDRAD's two branches
    np.savez(os.path.join(out_dir, "scores.npz"), times=times, **mdrad_arrays, **aux, **candidates)
    results["_train"] = {k: v for k, v in train_info.items() if k != "history"}
    results["_train_deep"] = deep_info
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
    keys = ["recall_label_points", "runs_detected", "mean_lead_time_min", "far_test_label0",
            "far_before_degradation", "far_degradation_window", "n_alarms_test",
            "coverage_after_first", "f1_point", "f1_point_adjusted"]
    keys += [k for k in all_results[0][next(iter(all_results[0]))] if k.startswith(("lead_q", "runs_q"))]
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
    # normal-data rule: the last normal_exclude_last minutes of each run are never train / validation
    # data. The comparison models use the train / validation segments as they are, so stop if the split
    # would put such minutes there.
    n_ex = n_normal_excluded(data, cfg.normal_exclude_last)
    if n_ex:
        raise ValueError(f"{n_ex} train/validation minutes fall in the last {cfg.normal_exclude_last} min of a run")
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
