"""3.9 Evaluation labels and protocol."""
from __future__ import annotations

import numpy as np

from data.preprocess import PumpData, SEG_TEST


def persistent_alarm(exceed: np.ndarray, run: np.ndarray, persist: int) -> np.ndarray:
    """Alarm at t when the threshold was exceeded at t and the persist-1 points before it
    (all inside the same run). Scoring times are contiguous within a run."""
    if persist <= 1:
        return exceed.copy()
    out = np.zeros_like(exceed)
    for r in np.unique(run):
        idx = np.where(run == r)[0]
        streak = 0
        for i in idx:
            streak = streak + 1 if exceed[i] else 0
            out[i] = streak >= persist
    return out


def evaluate_alarms(times: np.ndarray, smoothed: np.ndarray, thr: float, data: PumpData,
                    label_last: int = 5, degradation_window: int = 30, persist: int = 1) -> dict:
    run = data.run[times]
    alarm = persistent_alarm(smoothed > thr, run, persist)
    test = data.seg[times] == SEG_TEST
    lab = data.label[times] == 1

    per_run = {}
    leads = []
    for k, (s, e) in data.run_bounds.items():
        m = test & (run == k)
        t_end = e - 1                                     # T_end^(k)
        hits = times[m & alarm]
        first = int(hits.min()) if len(hits) else None
        lead = (t_end - first) if first is not None else None   # Eq. (21), minutes (1-min sampling)
        if lead is not None:
            leads.append(lead)
        per_run[int(k)] = {
            "first_alarm_t": first,
            "lead_time_min": lead,
            "in_label_region": (lead is not None and lead < label_last),
            "n_alarms_test": int((m & alarm).sum()),
            "n_test_points": int(m.sum()),
        }

    # label-0 test points: split into "before degradation window" and "degradation window"
    pos_in_run = np.array([t - data.run_bounds[int(r)][0] for t, r in zip(times, run)])
    run_len = np.array([data.run_bounds[int(r)][1] - data.run_bounds[int(r)][0] for r in run])
    degr = pos_in_run >= run_len - label_last - degradation_window
    neg = test & ~lab

    def rate(mask):
        return float(alarm[mask].mean()) if mask.any() else None

    n_det = sum(v["lead_time_min"] is not None for v in per_run.values())
    return {
        "threshold": thr,
        "recall_label_points": float(alarm[test & lab].mean()) if (test & lab).any() else None,
        "n_positive_points": int((test & lab).sum()),
        "runs_detected": n_det,
        "runs_total": len(per_run),
        "mean_lead_time_min": float(np.mean(leads)) if leads else None,
        "far_test_label0": rate(neg),
        "far_before_degradation": rate(neg & ~degr),
        "far_degradation_window": rate(neg & degr),
        "n_alarms_test": int((test & alarm).sum()),
        "per_run": per_run,
    }
