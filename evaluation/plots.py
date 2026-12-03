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
