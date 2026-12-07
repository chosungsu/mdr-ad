from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.preprocess import GROUP_NAMES, GROUP_OF_RUN, PumpData, SEG_TEST, SEG_VAL


def plot_runs(times, smoothed, thr, data: PumpData, metrics: dict, title: str, path: str):
    runs = sorted(data.run_bounds)
    fig, axes = plt.subplots(len(runs), 1, figsize=(12, 2.2 * len(runs)), sharex=False)
    for ax, k in zip(np.atleast_1d(axes), runs):
        s, e = data.run_bounds[k]
        m = data.run[times] == k
        t = times[m] - s
        ax.plot(t, smoothed[m], lw=1, color="tab:blue", label="score (3-MA)")
        ax.axhline(thr, color="red", ls="--", lw=1, label=f"thr={thr:.3f}")
        seg = data.seg[s:e]
        for code, color in ((SEG_VAL, "tab:green"), (SEG_TEST, "tab:orange")):
            idx = np.where(seg == code)[0]
            if len(idx):
                ax.axvspan(idx[0], idx[-1] + 1, color=color, alpha=0.08)
        lab = np.where(data.label[s:e] == 1)[0]
        ax.axvspan(lab[0], lab[-1] + 1, color="red", alpha=0.15)
        first = metrics["per_run"][k]["first_alarm_t"]
        if first is not None:
            ax.axvline(first - s, color="black", lw=1)
        lead = metrics["per_run"][k]["lead_time_min"]
        ax.set_title(f"run {k} (group {GROUP_NAMES[GROUP_OF_RUN[k]]}) — lead time: "
                     f"{'missed' if lead is None else f'{lead} min'}", fontsize=9)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(title + "   (green=val, orange=test, red=label, black=first alarm)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


METHOD_LABELS = {
    "lof": "LOF (Local Outlier Factor, k=20)",
    "hotelling_t2": "Hotelling's T$^2$",
    "iforest": "Isolation Forest",
    "mdrad": "MDRAD",
    "mad_gan": "MAD-GAN",
    "lstm_ed": "LSTM-ED",
    "tadgan": "TadGAN",
    "mtad_gat": "MTAD-GAT",
    "mgadn": "MGADN",
    "memaae": "MemAAE",
}


def plot_timeline(times, smoothed, thr_warn, thr_alert, data: PumpData, metrics: dict, title: str, path: str):
    """Whole-timeline view (all runs back to back), in the style of the earlier experiments:
    key-coloured background, key-change markers, score, warning / alert thresholds.
    Adds the label region of each run (red) and the first alert in the test segment (triangle)."""
    n = len(data.run)
    fig, ax = plt.subplots(figsize=(16, 5))
    for i, (k, (s, e)) in enumerate(sorted(data.run_bounds.items())):
        ax.axvspan(s, e, color=plt.cm.tab10(i % 10), alpha=0.07, lw=0)
        test_start = s + int(np.where(data.seg[s:e] == SEG_TEST)[0][0])
        ax.axvspan(test_start, e, color="gray", alpha=0.08, lw=0, hatch="///",
                   label="test segment" if i == 0 else None)
        ax.axvspan(e - int(data.label[s:e].sum()), e, color="red", alpha=0.25, lw=0,
                   label="label (last 5 min)" if i == 0 else None)
        ax.text((s + e) / 2, 0.01, f"key={k}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8, alpha=0.6)
        if s > 0:
            ax.axvline(s, color=plt.cm.tab10(i % 10), ls=":", lw=1.5)
            ax.text(s, 0.99, f" key→{k}", transform=ax.get_xaxis_transform(), rotation=90,
                    fontsize=7, va="top", color=plt.cm.tab10(i % 10))

    ax.plot(times, smoothed, color="blue", lw=0.8, alpha=0.85, label="Anomaly score (3-MA)")
    ax.fill_between(times, smoothed, smoothed.min(), color="blue", alpha=0.08)
    ax.axhline(thr_warn, color="orange", ls="--", lw=1, label=f"Warning (val q95: {thr_warn:.4g})")
    ax.axhline(thr_alert, color="red", ls="--", lw=1, label=f"Alert (val q99: {thr_alert:.4g})")

    firsts = [v["first_alarm_t"] for v in metrics["per_run"].values() if v["first_alarm_t"] is not None]
    if firsts:
        pos = {int(t): i for i, t in enumerate(times)}
        ax.scatter(firsts, [smoothed[pos[t]] for t in firsts], marker="v", s=60, color="black",
                   zorder=5, label=f"first alert ({metrics.get('alarm_persist', 3)} min, test)")

    # large dynamic range (MDRAD, LOF) -> symmetric log scale so the normal regime stays visible
    if smoothed.max() > 20 * max(abs(thr_alert), 1e-12):
        ax.set_yscale("symlog", linthresh=1.0, linscale=0.5)
        ax.set_ylabel("Anomaly score (symlog)")
    else:
        ax.set_ylabel("Anomaly score")

    lead = metrics.get("mean_lead_time_min")
    ax.set_title(f"{title}  |  runs detected {metrics['runs_detected']}/{metrics['runs_total']}, "
                 f"mean lead {('-' if lead is None else f'{lead:.1f} min')}, "
                 f"FAR {metrics['far_test_label0']:.3f}")
    ax.set_xlabel("Time step (min)")
    ax.set_xlim(0, n)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=6, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
