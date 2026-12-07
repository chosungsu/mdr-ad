"""Data reference points of each key: 2-sigma and 3-sigma sensor drift onset (FPT).

Rule fixed in advance (first prediction time, Li et al., IEEE TIE 2015):
  reference  = the key's training segment without the first `skip_first` minutes (restart transient)
  z_c(t)     = (x_c(t) - mean_c) / std_c on the reference, per raw channel c (|z|)
  signal_c   = causal moving average of |z_c| over `smooth` minutes
  onset      = first minute after the reference with max_c signal_c > k for `persist` minutes in a row
               (some channel above k; the channel with the largest signal at the onset is reported)

  3-sigma onset: k = 3, smooth = 3 min
  2-sigma onset: k = 2, smooth = 10 min (the 10-min average removes the ~10-min process cycle)

Uses (see the research plan):
  normal evaluation part = evaluation start -> 2-sigma onset (FAR_clean is measured there)
  boundary part          = 2-sigma onset -> 3-sigma onset (alerts there are not false alarms)
First alerts are judged against both points (evaluation.protocol.judge_first_alarm).

    python -m evaluation.drift_onset           # T1 part, writes results_baselines/drift_onset.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from data.preprocess import SEG_TEST, SEG_TRAIN, PumpData, load_pump_csv
from scoring.scorer import causal_moving_average

PERSIST, SKIP_FIRST = 10, 30
RULES = {"3s": {"k": 3.0, "smooth": 3}, "2s": {"k": 2.0, "smooth": 10}}


def _first_streak(flag: np.ndarray, persist: int) -> int | None:
    streak = 0
    for i, f in enumerate(flag):
        streak = streak + 1 if f else 0
        if streak >= persist:
            return i - persist + 1
    return None


def drift_onsets(data: PumpData, kind: str = "3s", robust: bool = False, k: float | None = None,
                 smooth: int | None = None, persist: int = PERSIST, skip_first: int = SKIP_FIRST) -> dict[int, dict]:
    """Per key: absolute onset index (None = no onset), minutes before the run end, channel.
    kind picks the default k / smooth ("3s" or "2s"); k / smooth / robust override them (sensitivity)."""
    k = RULES[kind]["k"] if k is None else k
    smooth = RULES[kind]["smooth"] if smooth is None else smooth
    out = {}
    for key, (s, e) in data.run_bounds.items():
        x = data.x[s:e]
        tr = np.where(data.seg[s:e] == SEG_TRAIN)[0]
        ref = x[tr[tr >= skip_first]]
        if robust:
            c = np.median(ref, 0)
            sc = np.subtract(*np.percentile(ref, [75, 25], 0)) / 1.349        # IQR -> sigma
        else:
            c, sc = ref.mean(0), ref.std(0)
        z = np.abs(x - c) / np.maximum(sc, 1e-9)
        start = int(tr.max()) + 1                                             # search after the reference
        zs = np.stack([causal_moving_average(z[:, j], np.zeros(len(z), dtype=int), smooth)
                       for j in range(x.shape[1])], 1)                        # smoothed per channel
        best = _first_streak(zs[start:].max(1) > k, persist)                  # any channel above k
        on = None if best is None else s + start + best
        ch = None if on is None else data.channels[int(np.argmax(zs[on - s]))]
        out[int(key)] = {"onset_t": on, "min_before_end": None if on is None else int(e - 1 - on),
                         "pos_pct": None if on is None else 100 * (on - s) / (e - s), "channel": ch,
                         "length": int(e - s), "eval_start_before_end": int(e - s - np.argmax(data.seg[s:e] == SEG_TEST))}
    return out


def onset_index(data: PumpData, kind: str = "3s", **kw) -> dict[int, int | None]:
    return {k: v["onset_t"] for k, v in drift_onsets(data, kind, **kw).items()}


def stop_levels(data: PumpData, last: int = 5) -> dict[int, dict[str, float]]:
    """Mean of each channel over the last `last` minutes of every key (the manager's stop level)."""
    return {int(k): {c: float(data.x[e - last:e, j].mean()) for j, c in enumerate(data.channels)}
            for k, (s, e) in data.run_bounds.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sensor_data_rms2_fixed.csv")
    ap.add_argument("--split", type=float, nargs=3, default=[0.56, 0.14, 0.30])
    ap.add_argument("--out", default="results_baselines/drift_onset.json")
    args = ap.parse_args()
    data = load_pump_csv(args.data, tuple(args.split), 5)
    o2, o3 = drift_onsets(data, "2s"), drift_onsets(data, "3s")
    o2r, o3r = drift_onsets(data, "2s", robust=True), drift_onsets(data, "3s", robust=True)
    f = lambda v: "none" if v is None else str(v)
    print(f"Data reference points (training segment minus the first {SKIP_FIRST} min, {PERSIST} min in a row, "
          "earliest channel); minutes before the manager's stop")
    print(f"    {'key':<5}{'group':<7}{'eval start':>11}{'2σ (10-min)':>13}{'3σ (3-min)':>12}{'channel (2σ)':>17}"
          f"{'channel (3σ)':>17}{'margin to 2σ':>14}{'2σ/3σ IQR':>12}")
    for k in o3:
        g = "AB"[data.group[data.run_bounds[k][0]]]
        a, b = o2[k], o3[k]
        margin = None if a["min_before_end"] is None else a["eval_start_before_end"] - a["min_before_end"]
        print(f"    {k:<5}{g:<7}{b['eval_start_before_end']:>11}{f(a['min_before_end']):>13}{f(b['min_before_end']):>12}"
              f"{f(a['channel']):>17}{f(b['channel']):>17}{f(margin):>14}"
              f"{f(o2r[k]['min_before_end']) + '/' + f(o3r[k]['min_before_end']):>12}")
    print("\nManager's stop level: mean of the last 5 minutes")
    lv = stop_levels(data)
    print(f"    {'key':<5}" + "".join(f"{c:>17}" for c in data.channels))
    for k, v in lv.items():
        print(f"    {k:<5}" + "".join(f"{v[c]:>17.2f}" for c in data.channels))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"rules": RULES, "persist": PERSIST, "skip_first": SKIP_FIRST, "split": args.split,
               "onset_2s": o2, "onset_3s": o3, "onset_2s_robust": o2r, "onset_3s_robust": o3r,
               "stop_level": lv}, open(args.out, "w"), indent=1)
    print(f"\n[json] {args.out}")


if __name__ == "__main__":
    main()
