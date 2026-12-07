"""Experiment 2: are the alerts right at the evaluation start a boundary artifact of scoring?

Two ways to score the same trained models (10 seeds, the 9 comparison models of a results directory):
  whole   (pipeline default) the whole series is scored with past data only, then cut into segments:
          windows ending at t reach back over the segment boundary, the 3-min moving average and the
          10-min alert streak run continuously through each key.
  sliced  each segment (validation, evaluation) is scored on its own: windows are padded with the
          segment's first row, and the moving average and the alert streak restart at the segment start.
Both are calibrated the same way (group-wise exceed-mode FAR on validation-normal minutes).

Reported per model at FAR 1 % (mean over seeds): start-alert keys, lead with / without them, FAR_clean
(before the sensor drift onset), and two boundary diagnostics on the whole-series score, in units of
the group's validation-normal std:
  jump   mean of the first 5 evaluation minutes - mean of the last 5 validation minutes
  ramp   mean of the last 10 validation minutes - mean of the first 10 validation minutes
A step at 70 % (large jump, small ramp) points to an artifact; a rise already inside validation (large
ramp, jump ~ the local slope) is drift, handled in experiment 3.

    python -m evaluation.causal_check --results results_baselines
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from baselines.deep_models import model_window
from config import Config
from data.dataset import train_anchors
from data.preprocess import SEG_TEST, SEG_TRAIN, SEG_VAL, GroupRobustScaler, load_pump_csv
from evaluation.drift_onset import drift_onsets
from evaluation.far_curve import LABELS, ORDER, ms
import evaluation.far_curve as fc
from evaluation.protocol import evaluate_alarms, persistent_alarm
from model.stat_branch import StatBranch
from scoring.scorer import causal_moving_average, normal_val_mask

DEEP = ["mad_gan", "tadgan", "mtad_gat", "mgadn", "memaae", "lstm_ed"]


def seg_start(data, times):
    """Index of the first minute of the segment (train / validation / evaluation) of each time."""
    out = np.empty(len(times), dtype=int)
    for k, (s, e) in data.run_bounds.items():
        seg = data.seg[s:e]
        for g in np.unique(seg):
            first = s + int(np.argmax(seg == g))
            out[(data.run[times] == k) & (data.seg[times] == g)] = first
    return out


def windows_sliced(x, times, starts, L):
    idx = np.maximum(times[:, None] + np.arange(-L + 1, 1)[None, :], starts[:, None])
    return x[idx].astype(np.float32)


def score_deep_sliced(model, xbar, data, times, starts, device="cpu", seed=0, bs=256):
    model.eval()
    torch.manual_seed(seed)
    L = model_window(model.name) + getattr(model, "extra_steps", 0)
    x = (xbar - model.mm_lo) / model.mm_rng
    X = torch.from_numpy(windows_sliced(x, times, starts, L))
    with torch.no_grad():
        out = np.concatenate([model.score(X[i:i + bs].to(device)).cpu().numpy()
                              for i in range(0, len(X), bs)]).astype(float)
    val = data.seg[times] == SEG_VAL
    if getattr(model, "postprocess_scores", False):
        out = model.postprocess(out, val)
    elif getattr(model, "standardize", False):
        q25, q50, q75 = np.percentile(out[val], [25, 50, 75], axis=0)
        out = ((out - q50) / np.maximum(q75 - q25, 1e-8)).max(1)
    return out


def evaluate(score, times, data, cfg, segkey, far, onset):
    """exceed-mode FAR calibration; moving average and alert streak restart at every change of segkey."""
    sm = causal_moving_average(score, segkey, cfg["smooth"])
    thr, _ = fc.calibrate(sm, times, data, cfg["alarm_persist"], far, mode="exceed")
    alarm = persistent_alarm(sm > thr, segkey, cfg["alarm_persist"])
    r = evaluate_alarms(times, sm, thr, data, cfg["label_last"], cfg["degradation_window"], cfg["alarm_persist"],
                        onset, alarm=alarm)
    return r, sm, thr


def boundary_stats(sm, times, data):
    val_n = normal_val_mask(times, data, fc.EXCLUDE, fc.EXCLUDE_FIRST)
    jump, ramp = [], []
    for k, (s, e) in data.run_bounds.items():
        mk = data.run[times] == k
        sd = max(sm[val_n & (data.group[times] == data.group[s])].std(), 1e-12)
        v = sm[mk & (data.seg[times] == SEG_VAL)]
        t = sm[mk & (data.seg[times] == SEG_TEST)]
        jump.append((t[:5].mean() - v[-5:].mean()) / sd)
        ramp.append((v[-10:].mean() - v[:10].mean()) / sd)
    return float(np.mean(jump)), float(np.mean(ramp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_baselines")
    ap.add_argument("--fars", type=float, nargs="*", default=[0.01, 0.05])
    args = ap.parse_args()
    setup = json.load(open(os.path.join(args.results, "setup.json")))["config"]
    cfg = Config(**{k: v for k, v in setup.items() if k in Config.__dataclass_fields__})
    data = load_pump_csv(setup["data_path"], setup["split"], setup["label_last"])
    fc.EXCLUDE, fc.EXCLUDE_FIRST = setup.get("normal_exclude_last", 10), setup.get("normal_exclude_first", 0)
    onset = {k: v["onset_t"] for k, v in drift_onsets(data).items()}
    xbar = GroupRobustScaler().fit(data.x, data.group, data.seg == SEG_TRAIN).transform(data.x, data.group)
    tag = "-".join(f"{round(r * 100)}" for r in setup["split"])
    seeds = sorted(int(d[4:]) for d in os.listdir(args.results) if d.startswith("seed"))

    res = {}
    for seed in seeds:
        npz = np.load(os.path.join(args.results, f"seed{seed}", "scores.npz"))
        times = npz["times"]
        keep = data.seg[times] != SEG_TRAIN                     # only validation + evaluation matter here
        starts = seg_start(data, times)
        segkey = data.run[times] * 10 + data.seg[times]          # one id per (key, segment)
        T = cfg.window
        for m in ORDER:
            if m not in npz.files:
                continue
            whole = npz[m]
            if m in ("hotelling_t2", "lof"):                     # point-wise: identical scores
                sliced = whole.copy()
            elif m == "iforest":
                sb = StatBranch(cfg.if_trees, cfg.if_max_samples, cfg.ocsvm_nu, seed, ("iforest",))
                tr = train_anchors(data, T)
                sb.fit(xbar[tr[:, None] + np.arange(-T + 1, 1)[None, :]])
                w = xbar[np.maximum(times[:, None] + np.arange(-T + 1, 1)[None, :], starts[:, None])]
                sliced = sb.normalised(w, clip=cfg.stat_clip)["iforest"]
            else:
                path = os.path.join(cfg.dl_ckpt_dir, f"{m}_w{model_window(m)}_split{tag}_seed{seed}.pt")
                dm = torch.load(path, map_location="cpu", weights_only=False)
                sliced = score_deep_sliced(dm, xbar, data, times, starts, seed=seed)
            t_k, w_k, s_k, seg_k, run_k = times[keep], whole[keep], sliced[keep], segkey[keep], data.run[times][keep]
            for far in args.fars:
                rw, smw, _ = evaluate(w_k, t_k, data, setup, run_k, far, onset)
                rs, _, _ = evaluate(s_k, t_k, data, setup, seg_k, far, onset)
                jump, ramp = boundary_stats(smw, t_k, data)
                d = res.setdefault(m, {}).setdefault(far, {"whole": [], "sliced": [], "jump": [], "ramp": [],
                                                           "start_keys_whole": []})
                for name, r in (("whole", rw), ("sliced", rs)):
                    d[name].append({"start": r["n_start_alarms"], "lead": fc.lead_all_runs(r),
                                    "lead_excl_start": r["lead_excl_start"], "far_clean": r["far_clean_onset"],
                                    "episodes": r["n_episodes_per_run"]})
                d["jump"].append(jump)
                d["ramp"].append(ramp)
                d["start_keys_whole"].append([k for k, v in rw["per_run"].items() if v["start_alarm"]])
        print(f"seed {seed} done", flush=True)

    summary = {}
    for far in args.fars:
        print(f"\nExperiment 2 at FAR {far:.0%} (mean over {len(seeds)} seeds). whole = score the whole series "
              "then cut; sliced = score each segment alone")
        print(f"    {'method':<18}{'start keys':>16}{'lead':>16}{'lead excl.start':>18}{'FAR_clean':>16}"
              f"{'jump@70%':>10}{'ramp(val)':>11}")
        print(f"    {'':<18}{'whole/sliced':>16}{'whole/sliced':>16}{'whole/sliced':>18}{'whole/sliced':>16}")
        for m in [k for k in ORDER if k in res]:
            d = res[m][far]
            g = lambda name, key: ms([x[key] for x in d[name]])[0]
            row = {name: {key: g(name, key) for key in ("start", "lead", "lead_excl_start", "far_clean", "episodes")}
                   for name in ("whole", "sliced")}
            row["jump"], row["ramp"] = ms(d["jump"]), ms(d["ramp"])
            ks = {}
            for lst in d["start_keys_whole"]:
                for k in lst:
                    ks[k] = ks.get(k, 0) + 1
            row["start_keys_whole_count"] = ks
            summary.setdefault(m, {})[far] = row
            w, s = row["whole"], row["sliced"]
            print(f"    {LABELS[m]:<18}{w['start']:>8.1f}/{s['start']:<7.1f}{w['lead']:>8.1f}/{s['lead']:<7.1f}"
                  f"{w['lead_excl_start']:>9.1f}/{s['lead_excl_start']:<8.1f}{w['far_clean']:>8.3f}/{s['far_clean']:<7.3f}"
                  f"{row['jump'][0]:>10.2f}{row['ramp'][0]:>11.2f}   start keys (whole): "
                  + (", ".join(f"key {k}×{c}" for k, c in sorted(ks.items())) or "-"))
    out = os.path.join(args.results, "causal_check.json")
    json.dump({str(m): {str(f): v for f, v in d.items()} for m, d in summary.items()}, open(out, "w"), indent=1)
    print(f"\n[json] {out}")


if __name__ == "__main__":
    main()
