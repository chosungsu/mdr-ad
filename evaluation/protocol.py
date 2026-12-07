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


JUDGEMENTS = ("false_alarm", "very_early", "detected", "missed")


def judge_first_alarm(first: int | None, onset_2s: int | None, onset_3s: int | None) -> str:
    """Position of a key's first alert in the evaluation part:
    false_alarm  before the 2-sigma onset (normal evaluation part)
    very_early   between the 2-sigma and the 3-sigma onset (drift has just begun; not a false alarm)
    detected     from the 3-sigma onset until the manager's stop
    missed       no alert before the stop"""
    if first is None:
        return "missed"
    if onset_2s is not None and first < onset_2s:
        return "false_alarm"
    if onset_3s is not None and first < onset_3s:
        return "very_early"
    return "detected"


def evaluate_alarms(times: np.ndarray, smoothed: np.ndarray, thr, data: PumpData,
                    label_last: int = 5, degradation_window: int = 30, persist: int = 1,
                    onset: dict | None = None, alarm: np.ndarray | None = None,
                    onset3: dict | None = None) -> dict:
    """thr: one threshold, or one per scoring time (e.g. group-wise FAR-calibrated thresholds).
    onset: {key: absolute onset index or None} from evaluation.drift_onset (2-sigma onset in the main
    protocol); with it FAR_clean is the alert share on evaluation minutes before that onset
    ("far_clean_onset", mean over keys of the per-key share). onset3: {key: 3-sigma onset}; with both, every key's first alert is judged
    (judge_first_alarm) and its delay to each onset is reported."""
    run = data.run[times]
    if alarm is None:                                     # else: alerts computed by the caller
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
        test_start = int(times[m].min()) if m.any() else None
        lead = (t_end - first) if first is not None else None   # Eq. (21), minutes (1-min sampling)
        if lead is not None:
            leads.append(lead)
        per_run[int(k)] = {
            "first_alarm_t": first,
            "lead_time_min": lead,
            "in_label_region": (lead is not None and lead < label_last),
            # alert within the first `persist` test minutes: the exceedance streak began in validation
            "start_alarm": bool(first is not None and first - test_start < max(persist, 1)),
            "n_alarms_test": int((m & alarm).sum()),
            "n_test_points": int(m.sum()),
            # alert episodes: off->on switches inside the evaluation part (on at its start counts)
            "n_episodes": int(np.sum(np.diff(np.r_[0, alarm[m].astype(int)]) == 1)),
        }

    # label-0 test points: split into "before degradation window" and "degradation window"
    pos_in_run = np.array([t - data.run_bounds[int(r)][0] for t, r in zip(times, run)])
    run_len = np.array([data.run_bounds[int(r)][1] - data.run_bounds[int(r)][0] for r in run])
    degr = pos_in_run >= run_len - label_last - degradation_window
    neg = test & ~lab

    def rate(mask):
        return float(alarm[mask].mean()) if mask.any() else None

    # alert coverage: after the first alert, share of the remaining test minutes still in alert.
    # A real early warning should stay on until the failure; a flickering one is closer to noise.
    for k, v in per_run.items():
        if v["first_alarm_t"] is None:
            v["coverage_after_first"] = None
            continue
        m = test & (run == k) & (times >= v["first_alarm_t"])
        v["coverage_after_first"] = float(alarm[m].mean())
    covs = [v["coverage_after_first"] for v in per_run.values() if v["coverage_after_first"] is not None]

    # benchmark-style point-wise F1 on test points (labels = last `label_last` points of each run),
    # without and with point adjustment (any alert inside a label segment marks the whole segment)
    def f1(pred):
        tp = int((pred & lab & test).sum())
        fp = int((pred & ~lab & test).sum())
        fn = int((~pred & lab & test).sum())
        return 2 * tp / max(2 * tp + fp + fn, 1)

    tp = int((alarm & lab & test).sum())
    fp = int((alarm & ~lab & test).sum())
    tn = int((~alarm & ~lab & test).sum())
    fn = int((~alarm & lab & test).sum())

    pred_pa = alarm.copy()
    for k in per_run:
        seg_lab = lab & test & (run == k)
        if (alarm & seg_lab).any():
            pred_pa |= seg_lab

    n_det = sum(v["lead_time_min"] is not None for v in per_run.values())
    clean_rates = []                                      # FAR_clean: per-key share, then mean over keys
    if onset is not None:
        for k, on in onset.items():
            e = data.run_bounds[int(k)][1]
            mk = test & (run == int(k)) & (times < (e if on is None else on))
            if mk.any():
                clean_rates.append(float(alarm[mk].mean()))
                per_run[int(k)]["far_clean"] = clean_rates[-1]
    late = [v["lead_time_min"] or 0 for v in per_run.values() if not v["start_alarm"]]
    if onset is not None and onset3 is not None:
        for k, v in per_run.items():
            f, o2, o3 = v["first_alarm_t"], onset.get(k), onset3.get(k)
            v["judgement"] = judge_first_alarm(f, o2, o3)
            v["delay_2s"] = None if f is None or o2 is None else int(f - o2)
            v["delay_3s"] = None if f is None or o3 is None else int(f - o3)
    judged = [v["judgement"] for v in per_run.values() if "judgement" in v]
    return {
        "threshold": float(thr) if np.ndim(thr) == 0 else None,
        "recall_label_points": float(alarm[test & lab].mean()) if (test & lab).any() else None,
        "n_positive_points": int((test & lab).sum()),
        "runs_detected": n_det,
        "runs_total": len(per_run),
        "mean_lead_time_min": float(np.mean(leads)) if leads else None,
        "far_test_label0": rate(neg),
        "far_before_degradation": rate(neg & ~degr),
        "far_degradation_window": rate(neg & degr),
        "n_alarms_test": int((test & alarm).sum()),
        "n_start_alarms": sum(v["start_alarm"] for v in per_run.values()),
        "far_clean_onset": float(np.mean(clean_rates)) if clean_rates else None,
        "judgement_counts": {j: judged.count(j) for j in JUDGEMENTS} if judged else None,
        "n_episodes_per_run": float(np.mean([v["n_episodes"] for v in per_run.values()])),
        # mean lead over the keys without a start alert (missed = 0); None if every key starts in alert
        "lead_excl_start": float(np.mean(late)) if late else None,
        "detection_rate": n_det / max(len(per_run), 1),
        "coverage_after_first": float(np.mean(covs)) if covs else None,
        "f1_point": f1(alarm),
        "precision_point": tp / max(tp + fp, 1),
        "recall_point": tp / max(tp + fn, 1),
        "specificity_point": tn / max(tn + fp, 1),
        "f1_point_adjusted": f1(pred_pa),
        "per_run": per_run,
    }
