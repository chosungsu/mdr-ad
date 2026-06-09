import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_anomaly_scores(
    scores: np.ndarray,
    key_column: np.ndarray,
    seq_starts: list[int],
    seq_len: int,
    model_name: str,
    save_dir: str = "src/img",
    threshold_warn: float | None = None,
    threshold_danger: float | None = None,
):
    """
    Plot anomaly scores over time with key-change markers.

    Args:
        scores: (num_sequences,) anomaly scores from evaluation.
        key_column: (N,) key values from the original CSV (first column).
        seq_starts: start index of each sliding window (len == len(scores)).
        seq_len: sequence length used for sliding windows.
        model_name: e.g. 'mdrad', 'mscvae', 'tcad' — used in title/filename.
        save_dir: directory to save the plot image.
        threshold_warn / threshold_danger: optional threshold lines to overlay.
    """
    os.makedirs(save_dir, exist_ok=True)

    centers = np.array([s + seq_len // 2 for s in seq_starts], dtype=int)
    clip_centers = np.clip(centers, 0, len(key_column) - 1)

    key_changes = np.where(np.diff(key_column) != 0)[0] + 1

    fig, ax = plt.subplots(figsize=(16, 5))

    # Background regions colored by key
    unique_keys = np.sort(np.unique(key_column))
    for k in unique_keys:
        mask = key_column == k
        if mask.any():
            start = int(np.where(mask)[0][0])
            end = int(np.where(mask)[0][-1])
            ax.axvspan(start, end, alpha=0.07, color=plt.cm.tab10(int(k) % 10))
            mid = (start + end) / 2
            ax.text(mid, ax.get_ylim()[0], f"key={int(k)}",
                    ha="center", va="bottom", fontsize=7, alpha=0.5)

    # Anomaly score line
    ax.plot(clip_centers, scores, "b-", linewidth=0.7, label="Anomaly Score", alpha=0.8)
    ax.fill_between(clip_centers, scores, alpha=0.1, color="blue")

    # Threshold lines
    if threshold_warn is not None:
        ax.axhline(y=threshold_warn, color="orange", linestyle="--", linewidth=1,
                   label=f"Warning (GMM: {threshold_warn:.4f})")
    if threshold_danger is not None:
        ax.axhline(y=threshold_danger, color="red", linestyle="--", linewidth=1,
                   label=f"Danger (GMM: {threshold_danger:.4f})")

    # Key-change vertical lines
    colors = plt.cm.Set1(np.linspace(0, 1, len(key_changes)))
    for i, cp in enumerate(key_changes):
        cp = int(cp)
        next_key = int(key_column[min(cp, len(key_column) - 1)])
        ax.axvline(x=cp, color=colors[i], linestyle=":", alpha=0.8, linewidth=1.5)
        ax.text(cp, ax.get_ylim()[1] * 0.97, f" key→{next_key}",
                rotation=90, fontsize=6, color=colors[i], va="top")

    ax.set_xlabel("Time Step")
    ax.set_ylabel("Anomaly Score")
    ax.set_title(f"{model_name.upper()} — Anomaly Scores with Key-Change Markers")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, len(key_column))

    save_path = os.path.join(save_dir, f"{model_name}_anomaly_scores.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Viz] Saved → {save_path}")


def plot_early_detection(
    scores: np.ndarray,
    key_column: np.ndarray,
    seq_starts: list[int],
    seq_len: int,
    model_name: str,
    save_dir: str = "src/img",
    threshold_warn: float | None = None,
    threshold_danger: float | None = None,
    ignore_window: int = 90,
):
    """
    Horizontal bar chart showing first warning/danger detection point per key
    transition, anchored at 0 = key change.  Bars extend in the *negative*
    direction (leftward) to show how many timesteps before the event the
    model first crossed each threshold.

    Detections that occur more than `ignore_window` timesteps before the key
    change are discarded — only alarms close to the event are considered
    actionable.
    """
    os.makedirs(save_dir, exist_ok=True)

    centers = np.array([s + seq_len // 2 for s in seq_starts], dtype=int)
    centers = np.clip(centers, 0, len(key_column) - 1)
    key_changes = np.where(np.diff(key_column) != 0)[0] + 1

    warn_lead: dict[str, float] = {}
    danger_lead: dict[str, float] = {}
    event_labels: list[str] = []

    for cp in key_changes:
        cp = int(cp)
        prev_key = int(key_column[cp - 1])
        next_key = int(key_column[min(cp, len(key_column) - 1)])
        label = f"{prev_key}→{next_key}"
        event_labels.append(label)

        # Only look within the valid window: [cp - ignore_window, cp)
        start = cp - ignore_window
        if start < 0:
            start = 0
        mask = (centers >= start) & (centers < cp)
        if not mask.any():
            continue

        scores_before = scores[mask]
        t_before = (centers[mask] - cp).astype(float)  # negative: timesteps before event
        order = np.argsort(t_before)
        t_before, scores_before = t_before[order], scores_before[order]

        if threshold_warn is not None:
            idx = np.where(scores_before >= threshold_warn)[0]
            if len(idx):
                ld = t_before[idx[0]]  # negative value: e.g. -33
                warn_lead[label] = ld

        if threshold_danger is not None:
            idx = np.where(scores_before >= threshold_danger)[0]
            if len(idx):
                ld = t_before[idx[0]]
                danger_lead[label] = ld

    # Filter events that have at least one detection
    shown = [l for l in event_labels if l in warn_lead or l in danger_lead]
    if not shown:
        print("[Viz] No early detections to plot.")
        return

    n = len(shown)
    fig, ax = plt.subplots(figsize=(10, 2.5 + 0.65 * n))

    y = np.arange(n)
    bar_h = 0.28
    off = bar_h * 0.55

    # Shaded grace zone for the first `start` timesteps
    ax.axvspan(-ignore_window, 0, color="lightgray", alpha=0.1, zorder=0)
    ax.axvline(-ignore_window, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
    ax.text(-ignore_window / 2, n - 0.3, f"Grace period\n({ignore_window} min)",
            ha="center", fontsize=7, color="gray", alpha=0.6)

    # Vertical line at event
    ax.axvline(0, color="black", linewidth=1.8, alpha=0.6)
    ax.text(2, n - 0.3, "Key Change", fontsize=7, color="black", alpha=0.7, va="bottom")

    max_bar = 0

    for i, ev in enumerate(shown):
        w = warn_lead.get(ev)
        d = danger_lead.get(ev)

        if w is not None:
            ax.barh(y[i] + off, w, height=bar_h, color="orange", alpha=0.85,
                    edgecolor="#cc7000", linewidth=0.5)
            ax.text(w - 3, y[i] + off, f"{int(abs(w))}m", va="center", ha="right",
                    fontsize=7, color="white", fontweight="bold")
            if abs(w) > max_bar:
                max_bar = abs(w)

        if d is not None:
            ax.barh(y[i] - off, d, height=bar_h, color="red", alpha=0.85,
                    edgecolor="#990000", linewidth=0.5)
            ax.text(d - 3, y[i] - off, f"{int(abs(d))}m", va="center", ha="right",
                    fontsize=7, color="white", fontweight="bold")
            if abs(d) > max_bar:
                max_bar = abs(d)

        if w is None and d is None:
            ax.text(3, y[i], "—", va="center", fontsize=8, color="gray")

    ax.set_yticks(y)
    ax.set_yticklabels(shown, fontsize=9)
    ax.set_xlabel("Timesteps Before Key Change (minutes)", fontsize=9)
    ax.set_title(
        f"{model_name.upper()} — First Detection Point (GMM, ignore >{ignore_window} min)",
        fontsize=11, fontweight="bold",
    )
    ax.legend([
        plt.Rectangle((0, 0), 1, 1, color="orange", alpha=0.85),
        plt.Rectangle((0, 0), 1, 1, color="red", alpha=0.85),
        plt.Rectangle((0, 0), 1, 1, color="lightgray", alpha=0.15),
    ], ["Warning (GMM boundary)", "Danger (GMM anomaly μ)", f"Ignored ({ignore_window} min)"],
        fontsize=7, loc="lower left")
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.margins(y=0.2)

    # Make x-axis show negative values explicitly
    ax.set_xticks(ax.get_xticks())
    ax.set_xticklabels([f"{int(-t)}" if t < 0 else "0" for t in ax.get_xticks()])
    ax.set_xlim(left=-(ignore_window + ignore_window * 0.15), right=ignore_window * 0.15)

    save_path = os.path.join(save_dir, f"{model_name}_early_detection.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Viz] Saved detection-point bar chart → {save_path}")

    # ── Console summary ──
    print(f"\n  Early detection summary ({model_name}, GMM, ignore >{ignore_window} min):")
    print(f"  {'Event':<10} {'Warning':<15} {'Danger':<15}")
    print(f"  {'─'*40}")
    for ev in shown:
        w = f"{-int(warn_lead[ev])} min" if ev in warn_lead else "—"
        d = f"{-int(danger_lead[ev])} min" if ev in danger_lead else "—"
        print(f"  {ev:<10} {w:<15} {d:<15}")
