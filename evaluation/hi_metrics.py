"""Label-free health-indicator (HI) quality of each method's anomaly score (Coble & Hines, 2009;
Milani et al., 2025; Bajarunas et al., 2024).

    python -m evaluation.hi_metrics --results results_baselines

The score of each method (scores.npz, smoothed with the same causal 3-point average as the alarms)
is read as a health indicator over the unseen part of each run: validation + test (56 -> 100 % of the
run with the default split; the train segment is left out because the models were fitted on it). Higher = better:

  Monotonicity     per run, Spearman rank correlation between time and HI, clipped at 0 (an HI
                   that falls towards the run end scores 0); mean over runs. Also the sign-count
                   form of Coble & Hines, |#(dh > 0) - #(dh < 0)| / (n - 1), on the same HI.
  Mann-Kendall tau per run, Kendall's tau between time and HI (the Mann-Kendall trend statistic,
                   -1..1, not clipped); mean over runs (Milani et al. 2025).
  Trendability     each run's HI resampled to 100 points of normalised life (bin means); Coble &
                   Hines' minimum over run pairs of |Pearson correlation|; also the mean over pairs.
  Prognosability   exp(-std_k(h_end) / mean_k |h_end - h_start|), h_end = mean HI of the last 5
                   minutes, h_start = mean HI of the first 5 minutes of the validation segment:
                   end-of-life values that agree across runs relative to the rise -> 1. Favours
                   scores that rise late and to a common level; early-rising scores score lower.
  MI (HI, time to stop) mutual information (nats, k-NN estimator, k = 3) between the HI and the
                   minutes left to the run end, all runs pooled (Bajarunas et al. 2024, HI-RUL MI;
                   the run end is known, so no label is needed).

MDRAD v2 / v3: every mdrad_* score except `mdrad_hi` is a validation rank (0..1). A rank saturates at 1
near the stop, so its end values agree across runs by construction and prognosability is not reported for
it ("n/a"). The MDRAD health indicator is `mdrad_hi` (v3: slow path standardised by the validation-normal
median / IQR, unbounded).

No label is used: only the run order in time and the run end. The metrics are reported
separately (no sum: there is no basis for equal weights).
Figures: F2 HI trajectories (seed 0; thin line per key, median in bold, first alert at FAR 1 %),
F4 the five metrics as bars (mean +- std over seeds), F6 (only when MDRAD scores exist) the
statistical vs deep branch percentile ranks of seed 0, coloured by minutes to the run end.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.feature_selection import mutual_info_regression

from data.preprocess import SEG_TRAIN
import evaluation.far_curve as fc
from evaluation.far_curve import _axes_style, calib_for, calibrate, label, load_scores, method_order, methods_of, style
from evaluation.protocol import persistent_alarm
from scoring.scorer import causal_moving_average

N_BINS = 100


def rank_based(m: str) -> bool:
    return fc.VERSION in ("v2", "v3") and m.startswith("mdrad") and m != "mdrad_hi"

EDGE = 5                                                    # minutes averaged for h_start / h_end


def run_curves(score, times, data, k):
    """Per run: (smoothed HI over validation + test in time order, minutes left to the run end)."""
    sm = causal_moving_average(score, data.run[times], k)
    out = []
    for r, (_, e) in data.run_bounds.items():
        m = (data.run[times] == r) & (data.seg[times] != SEG_TRAIN)
        idx = np.argsort(times[m])
        out.append((sm[m][idx], (e - 1) - times[m][idx]))
    return out


def hi_metrics(curves_ttl):
    curves = [h for h, _ in curves_ttl]
    mono_s, mono_c, mk = [], [], []
    for h in curves:
        mk.append(float(kendalltau(np.arange(len(h)), h).statistic))
        rho = spearmanr(np.arange(len(h)), h).statistic
        mono_s.append(max(float(rho), 0.0))
        d = np.sign(np.diff(h))
        mono_c.append(abs(d.sum()) / (len(h) - 1))
    binned = np.array([[b.mean() for b in np.array_split(h, N_BINS)] for h in curves])
    corr = np.corrcoef(binned)
    pairs = np.abs(corr[np.triu_indices(len(curves), 1)])
    start = np.array([h[:EDGE].mean() for h in curves])
    end = np.array([h[-EDGE:].mean() for h in curves])
    prog = float(np.exp(-end.std() / max(np.abs(end - start).mean(), 1e-12)))
    hi_all = np.concatenate(curves)[:, None]
    ttl_all = np.concatenate([t for _, t in curves_ttl]).astype(float)
    mi = float(mutual_info_regression(hi_all, ttl_all, n_neighbors=3, random_state=0)[0])
    return {"monotonicity": float(np.mean(mono_s)), "monotonicity_sign": float(np.mean(mono_c)),
            "mann_kendall_tau": float(np.mean(mk)), "mi_time_to_end": mi,
            "trendability": float(pairs.min()), "trendability_mean": float(pairs.mean()),
            "prognosability": prog, "per_run_monotonicity": mono_s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_baselines")
    ap.add_argument("--fig-dir", default="paper/figs")
    args = ap.parse_args()
    setup, data, seeds = load_scores(args.results)
    methods = method_order(methods_of(seeds[0]), setup.get("alpha"))
    res = {m: [hi_metrics(run_curves(s[m], s["_times"], data, setup["smooth"])) for s in seeds] for m in methods}
    keys = ["monotonicity", "mann_kendall_tau", "trendability", "prognosability", "mi_time_to_end",
            "monotonicity_sign", "trendability_mean"]
    summary = {}
    for m in methods:
        summary[m] = {k: [float(np.mean([r[k] for r in res[m]])), float(np.std([r[k] for r in res[m]]))]
                      for k in keys}
        summary[m]["per_run_monotonicity"] = np.mean([r["per_run_monotonicity"] for r in res[m]], 0).tolist()
        if rank_based(m):
            summary[m]["prognosability"] = [None, None]          # rank saturates at 1: not meaningful
    with open(os.path.join(args.results, "hi_metrics.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"T3. seeds={len(seeds)}, HI over validation + test of each run (reported separately, no sum)")
    heads = ["monotonicity", "MK tau", "trendability", "prognosability", "MI(HI,stop)"]
    print(f"    {'method':<24}" + "".join(f"{k:>16}" for k in heads) + f"{'mono(sign)':>12}{'trend(mean)':>13}")
    for m in methods:
        s = summary[m]
        print(f"    {label(m):<24}" + "".join(f"{'n/a (rank)':>16}" if s[k][0] is None else f"{s[k][0]:>10.3f}±{s[k][1]:.3f}"
                                            for k in keys[:5])
              + f"{s['monotonicity_sign'][0]:>12.3f}{s['trendability_mean'][0]:>13.3f}")
    print("\n    per-run monotonicity (Spearman, clipped at 0)")
    for m in methods:
        print(f"    {label(m):<24}" + " ".join(f"{v:.2f}" for v in summary[m]["per_run_monotonicity"]))
    if args.fig_dir:
        os.makedirs(args.fig_dir, exist_ok=True)
        plot_bars(summary, methods, os.path.join(args.fig_dir, "hi_metrics.png"))
        plot_trajectories(seeds[0], methods, data, setup, os.path.join(args.fig_dir, "hi_trajectories.png"))
        print(f"\n[fig] {args.fig_dir}/hi_metrics.png, hi_trajectories.png")
        npz0 = np.load(os.path.join(args.results, "seed0", "scores.npz"))
        if "s_stat" in npz0.files and npz0["s_stat"].ndim == 1:
            plot_complementarity(npz0, data, os.path.join(args.fig_dir, "branch_complementarity.png"))
            print(f"[fig] {args.fig_dir}/branch_complementarity.png")


def plot_bars(summary, methods, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("monotonicity", "Monotonicity"), ("mann_kendall_tau", "Mann-Kendall τ"),
              ("trendability", "Trendability"), ("prognosability", "Prognosability"),
              ("mi_time_to_end", "MI(HI, time to stop), nats")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 0.42 * len(methods) + 1.6), sharey=True)
    y = np.arange(len(methods))
    for ax, (k, title) in zip(axes, panels):
        mean = [summary[m][k][0] or 0.0 for m in methods]               # n/a (rank) drawn as 0
        sd = [summary[m][k][1] or 0.0 for m in methods]
        ax.barh(y, mean, xerr=sd, height=0.6, color=[style(m, i)["color"] for i, m in enumerate(methods)],
                error_kw=dict(ecolor="#555555", lw=1, capsize=2))
        top = 1.0 if k != "mi_time_to_end" else max(np.add(mean, sd))
        for yi, v, e, m in zip(y, mean, sd, methods):
            txt = "n/a (rank)" if summary[m][k][0] is None else f"{v:.2f}"
            ax.text(max(v, 0) + e + 0.02 * top, yi, txt, va="center", fontsize=8, color="#333333")
        ax.set_xlim(min(0, min(mean) - 0.05), top * 1.22)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=11)
        _axes_style(ax)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [label(m) for m in methods], fontsize=9)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_trajectories(seed_scores, methods, data, cfg, path, far: float = 0.01):
    """F2: HI over normalised life (validation + test). Thin line per key, bold median,
    dot at each key's first alert at validation FAR `far`; grey dotted line = evaluation start (70 %),
    ticks = each key's 2σ (light purple) and 3σ (red) sensor drift onset (evaluation.drift_onset)."""
    from evaluation.drift_onset import drift_onsets
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    md = [m for m in methods if m == "mdrad_hi"] or [m for m in methods if m.startswith("mdrad")]
    pick = md[:1] + [m for m in ("memaae", "tadgan", "hotelling_t2") if m in methods]
    onset = drift_onsets(data, "3s")
    onset2 = drift_onsets(data, "2s")
    times = seed_scores["_times"]
    run = data.run[times]
    fig, axes = plt.subplots(1, len(pick), figsize=(3.6 * len(pick), 3.6))
    for ax, m in zip(np.atleast_1d(axes), pick):
        sm = causal_moving_average(seed_scores[m], run, cfg["smooth"])
        thr, _ = calibrate(sm, times, data, cfg["alarm_persist"], far, calib=calib_for(seed_scores, m))
        alarm = persistent_alarm(sm > thr, run, cfg["alarm_persist"])
        grid = np.linspace(cfg["split"][0] * 100, 100, N_BINS)
        binned = []
        for k, (s, e) in data.run_bounds.items():
            mk = (run == k) & (data.seg[times] != SEG_TRAIN)
            o = np.argsort(times[mk])
            t, h, a = times[mk][o], sm[mk][o], alarm[mk][o]
            life = (t - s) / (e - 1 - s) * 100
            ax.plot(life, h, color="#9c9c9c", lw=0.8, alpha=0.8)
            if a.any():
                ax.plot(life[a.argmax()], h[a.argmax()], "o", ms=5, color=style(m, 0)["color"],
                        mec="white", mew=1, zorder=3)
            binned.append(np.interp(grid, life, h))
            on2 = onset2[int(k)]["onset_t"]
            if on2 is not None:
                ax.plot((on2 - s) / (e - 1 - s) * 100, np.interp((on2 - s) / (e - 1 - s) * 100, life, h), "|",
                        ms=9, mew=1.6, color="#c4a8ff", zorder=3)
            on = onset[int(k)]["onset_t"]
            if on is not None:
                ax.plot((on - s) / (e - 1 - s) * 100, np.interp((on - s) / (e - 1 - s) * 100, life, h), "|",
                        ms=9, mew=1.6, color="#ec4647", zorder=3)
        ax.plot(grid, np.median(binned, 0), color="#111111", lw=2)
        ax.axvline(sum(cfg["split"][:2]) * 100, color="#9c9c9c", ls=":", lw=1)
        ax.set_title(label(m), loc="left", fontsize=11)
        ax.set_xlabel("Normalised life (%)")
        _axes_style(ax)
    np.atleast_1d(axes)[0].set_ylabel("Smoothed anomaly score (HI)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_complementarity(npz, data, path):
    """F6: group-wise validation percentile rank of s_stat vs s_deep (seed 0, validation + test),
    coloured by minutes to the run end."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scoring.scorer import val_percentile_rank
    times = npz["times"]
    m = data.seg[times] != SEG_TRAIN
    rs = val_percentile_rank(npz["s_stat"], times, data)[m]
    rd = val_percentile_rank(npz["s_deep"], times, data)[m]
    ttl = np.array([data.run_bounds[int(r)][1] - 1 for r in data.run[times][m]]) - times[m]
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    sc = ax.scatter(rs, rd, c=ttl, cmap="viridis_r", s=10, lw=0)
    fig.colorbar(sc, ax=ax, label="Minutes to run end")
    ax.set_xlabel("Statistical branch: validation percentile rank")
    ax.set_ylabel("Deep branch: validation percentile rank")
    _axes_style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
