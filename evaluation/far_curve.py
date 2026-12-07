"""Main evaluation (experiments 1 and 4): first-alert judgement, delay to the data reference points
and lead time before the manager's stop, at a fixed validation false-alarm rate (FAR).

    python -m evaluation.far_curve --results results_baselines

Protocol (research plan, "평가 프로토콜"):
  scores      causal, smoothed with the causal 3-min mean; the same for every method
  threshold   per group (A: keys 1-4, B: keys 5-6) = (1 - FAR)-quantile of the smoothed scores on
              validation-normal minutes (exceed mode, before the persistence rule); FAR 1 % and 5 %.
              --far-mode post_rule (rate after the 10-min rule) is degenerate here, kept for reference.
  alert       10 consecutive minutes above the threshold
  references  data: 2-sigma and 3-sigma sensor drift onset of each key (evaluation.drift_onset);
              human: the manager's stop (key end). No pseudo-labels in the main results.
  judgement   of each key's first alert in the evaluation part (70-100 %): false alarm (before 2σ),
              very early (2σ-3σ), detected (3σ - stop), missed (no alert before the stop);
              counted over keys x seeds.
Reported per method (mean +- std over seeds unless noted):
  T3  lead before the manager's stop at FAR 1 % / 5 % (stop - first alert; missed = 0),
      FAR_clean (share of evaluation minutes in alert before the 2σ onset), median delay of the first
      alert to the 2σ / 3σ onset (detected key x seed, minutes; + = after), judgement counts, alert
      episodes per key, coverage after the first alert, area under the lead-FAR curve (FAR 0-10 %)
  T5  per-key lead at FAR 1 %, and key-wise wins of the main MDRAD over each comparison model
  T1  data: key length, group, train / validation / evaluation minutes, 2σ / 3σ onset, stop level
  appendix  pseudo-label (last 5 / 10 / 15 min) precision, recall, F1 at FAR 1 % (sensitivity only)
Figures: F1 lead-FAR curve, F3 alert timeline, F9 score line charts, F10 sensor drift bands,
F11 judgement shares.
MDRAD: `mdrad_a<alpha>` keys; the main tables (T3, T5, figures) show the pre-set alpha (config.alpha) next
to the 9 comparison models; every other `mdrad_*` key is a variant, listed in T3b. MDRAD v2 methods named
in `_calib_methods` of scores.npz are thresholded on their calibration set (cross-fitted training span +
validation-normal minutes, `_calib`), the others on the validation-normal minutes.
F12 (MDRAD v2 / v3): fused score and slow-path score of every key with alert / caution, per seed.
T3c: paired differences per seed (main MDRAD lead - other lead, seed-mean over the 6 keys): mean, std
and the number of seeds where MDRAD is ahead. The gain is judged on these, not on the seed std of each.
MDRAD v3 (scoring/mdrad.py): `mdrad_hi` is the unbounded health indicator (slow path, median / IQR
standardised); every other mdrad_* score is a validation rank.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from data.preprocess import SEG_TEST, SEG_TRAIN, SEG_VAL, load_pump_csv
from evaluation.drift_onset import drift_onsets, stop_levels
from evaluation.protocol import JUDGEMENTS, evaluate_alarms, persistent_alarm
from scoring.scorer import causal_moving_average, normal_val_mask

ORDER = ["hotelling_t2", "iforest", "lof", "mad_gan", "tadgan", "mtad_gat", "mgadn", "memaae", "lstm_ed"]
LABELS = {"hotelling_t2": "Hotelling's T²", "iforest": "Isolation Forest", "lof": "LOF",
          "mad_gan": "MAD-GAN", "tadgan": "TadGAN", "mtad_gat": "MTAD-GAT", "mgadn": "MGADN",
          "memaae": "MemAAE", "lstm_ed": "LSTM-ED"}
RENAME = {"s_if": "iforest"}                                # older scores.npz key
SKIP = {"times", "s_stat", "s_deep"}
FAR_GRID = np.round(np.arange(0.0, 0.10001, 0.005), 4)
MAIN_FARS = (0.01, 0.05)
COLORS = ["#7f7f7f", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h"]
J_LABELS = {"false_alarm": "false alarm (before 2σ)", "very_early": "very early (2σ-3σ)",
            "detected": "detected (3σ - stop)", "missed": "missed"}
J_COLORS = {"false_alarm": "#ec4647", "very_early": "#f2a600", "detected": "#257de0", "missed": "#c4c4c4"}


VERSION = "v1"                                              # setup mdrad_version, set in load_scores
V2_NAMES = {"mdrad_a0.5": "MDRAD v2", "mdrad_a1": "V2 slow path only", "mdrad_a0": "V3 fast path only",
            "mdrad_valcal_a1": "V1 slow only, val. calib.", "mdrad_valcal_a0.5": "V4 no cross-fitting",
            "mdrad_joint_a0.5": "V5 joint exceedance", "mdrad_if_a0.5": "V6 fast path + IF",
            "mdrad_prod_a0.5": "V11 proto x rec", "mdrad_a0.25": "V12 α=0.25", "mdrad_a0.75": "V12 α=0.75",
            "mdrad_rank_global_a0.5": "V12 global rank", "mdrad_presmooth_a0.5": "pre-smoothed ranks"}
V3_NAMES = {"mdrad_a0.5": "MDRAD", "mdrad_a1": "slow path only (MemAAE)", "mdrad_a0": "fast path only",
            "mdrad_a0.25": "α=0.25", "mdrad_a0.75": "α=0.75", "mdrad_mgadn_a0.5": "fast path = MGADN",
            "mdrad_own_a0.5": "own slow path + fast", "mdrad_own_a1": "own slow path only",
            "mdrad_joint_a0.5": "joint exceedance", "mdrad_if_a0.5": "fast path + IF",
            "mdrad_rank_global_a0.5": "global rank", "mdrad_hi": "MDRAD HI"}


def label(m: str) -> str:
    if VERSION == "v2" and m in V2_NAMES:
        return V2_NAMES[m]
    if VERSION == "v3" and m in V3_NAMES:
        return V3_NAMES[m]
    if m.startswith("mdrad_a"):
        return f"MDRAD (α={m[7:]})"
    for f, name in (("zscore", "z-score"), ("rank_global", "global rank")):
        if m.startswith(f"mdrad_{f}_a"):
            return f"MDRAD {name} (α={m.rsplit('_a', 1)[1]})"
    return LABELS.get(m, m)


def method_order(keys, alpha: float | None = None) -> list[str]:
    md = sorted(k for k in keys if k.startswith("mdrad_a"))
    main_md = [k for k in md if alpha is not None and float(k[7:]) == alpha]
    md_fusion = sorted(k for k in keys if k.startswith("mdrad_") and k not in md)
    rest = sorted(k for k in keys if k not in ORDER and not k.startswith("mdrad_"))
    return main_md + [k for k in md if k not in main_md] + md_fusion + [k for k in ORDER if k in keys] + rest


MODE = "exceed"
EXCLUDE = 10                                                # last minutes of each run not used as normal (no-op)
EXCLUDE_FIRST = 0                                           # first minutes after each restart not used as normal
ONSET = None                                                # {key: 2σ onset index}, set in main()
ONSET3 = None                                               # {key: 3σ onset index}


def set_reference_points(data, **kw):
    """Fill the module-level 2σ / 3σ onsets (kw: drift_onsets overrides, for sensitivity runs)."""
    global ONSET, ONSET3
    ONSET = {k: v["onset_t"] for k, v in drift_onsets(data, "2s", **kw).items()}
    ONSET3 = {k: v["onset_t"] for k, v in drift_onsets(data, "3s", **kw).items()}


def calibrate(sm, times, data, persist: int, target: float, mode: str | None = None, calib=None):
    """Group-wise thresholds (one per scoring time) with validation FAR <= target (see --far-mode);
    also the achieved validation FAR of each group. calib: extra calibration minutes (MDRAD v2's
    cross-fitted training span), added to the validation-normal minutes."""
    mode = mode or MODE
    grp, run = data.group[times], data.run[times]
    val = normal_val_mask(times, data, EXCLUDE, EXCLUDE_FIRST)
    if calib is not None:
        val = val | calib
    thr_t = np.empty(len(times))
    achieved = {}
    for g in np.unique(grp):
        m = val & (grp == g)
        s, r = sm[m], run[m]
        if mode == "exceed":
            t = float(np.quantile(s, 1 - target, method="higher"))   # share above <= target
            thr_t[grp == g] = t
            achieved[int(g)] = float((s > t).mean())
            continue
        cands = np.r_[np.unique(s), s.max() + 1e-9]

        def rate(i):
            return persistent_alarm(s > cands[i], r, persist).mean()

        lo, hi = 0, len(cands) - 1                          # rate(hi) == 0 <= target
        while lo < hi:                                      # rate is non-increasing in the threshold
            mid = (lo + hi) // 2
            if rate(mid) <= target + 1e-12:
                hi = mid
            else:
                lo = mid + 1
        thr_t[grp == g] = cands[lo]
        achieved[int(g)] = float(rate(lo))
    return thr_t, achieved


def lead_all_runs(r: dict) -> float:
    return float(np.mean([v["lead_time_min"] or 0 for v in r["per_run"].values()]))


def pseudo_label_metrics(alarm, times, data, last: int) -> dict:
    """Point-wise precision / recall / F1 on the evaluation part with the last `last` minutes of each
    key as positives (appendix sensitivity only: the stop is a manager's decision, not a failure)."""
    test = data.seg[times] == SEG_TEST
    end = np.array([data.run_bounds[int(r)][1] for r in data.run[times]])
    lab = times >= end - last
    tp, fp, fn = int((alarm & lab & test).sum()), int((alarm & ~lab & test).sum()), int((~alarm & lab & test).sum())
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1)}


def evaluate_method(score, times, data, cfg, fars=FAR_GRID, persist: int | None = None, thr_fn=None, calib=None):
    """thr_fn(sm, times, data, far, calib) -> per-time thresholds; default = calibrate (exceed / post_rule).
    calib: the method's extra calibration minutes (calib_for), None = validation-normal only."""
    persist = cfg["alarm_persist"] if persist is None else persist
    sm = causal_moving_average(score, data.run[times], cfg["smooth"])
    out = {}
    for far in fars:
        if thr_fn is None:
            thr, ach = calibrate(sm, times, data, persist, float(far), calib=calib)
        else:
            thr, ach = thr_fn(sm, times, data, float(far), calib)
        alarm = persistent_alarm(sm > thr, data.run[times], persist)
        r = evaluate_alarms(times, sm, thr, data, cfg["label_last"], cfg["degradation_window"], persist,
                            ONSET, alarm=alarm, onset3=ONSET3)
        pr = r["per_run"]
        out[float(far)] = {
            "lead": lead_all_runs(r), "runs": r["runs_detected"], "far_clean": r["far_clean_onset"],
            "episodes": r["n_episodes_per_run"], "coverage": r["coverage_after_first"],
            "start": r["n_start_alarms"], "val_far": float(np.mean(list(ach.values()))),
            "judgement": r["judgement_counts"],
            "per_run": {k: v["lead_time_min"] for k, v in pr.items()},
            "per_run_judgement": {k: v.get("judgement") for k, v in pr.items()},
            "delay_2s": [v["delay_2s"] for v in pr.values() if v.get("delay_2s") is not None],
            "delay_3s": [v["delay_3s"] for v in pr.values() if v.get("delay_3s") is not None],
            "pseudo": {n: pseudo_label_metrics(alarm, times, data, n) for n in (5, 10, 15)}}
    return out


def load_scores(results: str):
    """Per seed: method -> raw score, plus `_times`, `_dir`, `_aux` (MDRAD v2 components) and, for MDRAD
    v2, `_calib` / `_calib_methods`. Keys starting with "_" are not methods (methods_of)."""
    global VERSION
    setup = json.load(open(os.path.join(results, "setup.json")))["config"]
    VERSION = setup.get("mdrad_version", "v1")
    data = load_pump_csv(setup["data_path"], setup["split"], setup["label_last"])
    seeds = []
    for sd in sorted(glob.glob(os.path.join(results, "seed*")), key=lambda p: int(p.rsplit("seed", 1)[1])):
        npz = np.load(os.path.join(sd, "scores.npz"))
        d = {RENAME.get(k, k): npz[k] for k in npz.files if k not in SKIP and not k.startswith(("aux_", "_"))}
        d.update({"_times": npz["times"], "_dir": sd, "_aux": {k[4:]: npz[k] for k in npz.files if k.startswith("aux_")}})
        if "_calib" in npz.files:
            d["_calib"] = npz["_calib"].astype(bool)
            d["_calib_methods"] = set(map(str, npz["_calib_methods"]))
        seeds.append(d)
    return setup, data, seeds


def methods_of(seed: dict) -> list[str]:
    return [k for k in seed if not k.startswith("_")]


def calib_for(seed: dict, m: str):
    """Extra calibration minutes of method m in this seed (MDRAD v2), else None."""
    return seed["_calib"] if m in seed.get("_calib_methods", ()) else None


def ms(v):
    v = np.array([np.nan if x is None else x for x in v], dtype=float)   # None = no alert in any run
    return [float(np.nanmean(v)), float(np.nanstd(v))] if np.isfinite(v).any() else [float("nan")] * 2


def summarise(R: list[dict], far: float) -> dict:
    """Seed-level results of one method at one FAR -> table row."""
    rows = [r[far] for r in R]
    out = {k: ms([x[k] for x in rows]) for k in ("lead", "runs", "far_clean", "episodes", "coverage", "start", "val_far")}
    out["judgement"] = {j: int(sum(x["judgement"][j] for x in rows)) for j in JUDGEMENTS}
    for d in ("delay_2s", "delay_3s"):
        allv = [v for x in rows for v in x[d]]
        out[d + "_median"] = float(np.median(allv)) if allv else None
    keys = list(rows[0]["per_run"])
    out["per_run"] = {str(k): ms([x["per_run"][k] or 0 for x in rows]) for k in keys}
    out["per_run_detected"] = {str(k): sum(x["per_run"][k] is not None for x in rows) for k in keys}
    out["per_run_judgement"] = {str(k): {j: sum(x["per_run_judgement"][k] == j for x in rows) for j in JUDGEMENTS}
                                for k in keys}
    out["pseudo"] = {str(n): {m: ms([x["pseudo"][n][m] for x in rows]) for m in ("precision", "recall", "f1")}
                     for n in (5, 10, 15)}
    return out


def _fmt_delay(v):
    return "   -" if v is None else f"{v:+5.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_baselines")
    ap.add_argument("--fig-dir", default="paper/figs")
    ap.add_argument("--far-mode", default="exceed", choices=("exceed", "post_rule"))
    ap.add_argument("--exclude-last", type=int, default=None)
    args = ap.parse_args()
    global MODE, EXCLUDE, EXCLUDE_FIRST
    MODE = args.far_mode
    suffix = "" if MODE == "exceed" else f"_{MODE}"
    setup, data, seeds = load_scores(args.results)
    EXCLUDE = args.exclude_last if args.exclude_last is not None else setup.get("normal_exclude_last", 10)
    EXCLUDE_FIRST = setup.get("normal_exclude_first", 0)
    set_reference_points(data)
    methods = method_order(methods_of(seeds[0]), setup.get("alpha"))
    res = {m: [evaluate_method(s[m], s["_times"], data, setup, calib=calib_for(s, m)) for s in seeds] for m in methods}

    summary = {}
    for m in methods:
        R = res[m]
        lead = np.array([[r[f]["lead"] for f in FAR_GRID] for r in R])        # (seeds, grid)
        auc = np.trapz(lead, FAR_GRID, axis=1) / FAR_GRID[-1]
        summary[m] = {"far_grid": FAR_GRID.tolist(), "lead_mean": lead.mean(0).tolist(),
                      "lead_std": lead.std(0).tolist(), "auc_0_10": ms(auc)}
        for f in MAIN_FARS:
            summary[m][f"far{f:g}"] = summarise(R, f)
    main_md = methods[0] if methods[0].startswith("mdrad_a") else None
    variants = [m for m in methods if m.startswith("mdrad") and m != main_md]
    methods = [m for m in methods if m not in variants]     # main tables: main MDRAD + comparison models
    if main_md:                                             # key-wise wins of the main MDRAD
        pr = summary[main_md]["far0.01"]["per_run"]
        for m in methods[1:] + variants:
            summary[m]["mdrad_wins_far0.01"] = sum(pr[k][0] > v[0] for k, v in summary[m]["far0.01"]["per_run"].items())
    paired = {}
    if main_md:                                             # paired per-seed differences of the main MDRAD
        for f in MAIN_FARS:
            md_lead = np.array([r[f]["lead"] for r in res[main_md]])
            for m in methods[1:] + variants:
                d = md_lead - np.array([r[f]["lead"] for r in res[m]])
                paired.setdefault(m, {})[f"far{f:g}"] = {"mean": float(d.mean()), "std": float(d.std()),
                                                       "ahead": int((d > 0).sum()), "tied": int((d == 0).sum())}
        for m in paired:
            summary[m]["paired_vs_main"] = paired[m]
    with open(os.path.join(args.results, f"far_curve{suffix}.json"), "w") as fh:
        json.dump({"methods": summary, "exclude_last": EXCLUDE, "onset_2s": ONSET, "onset_3s": ONSET3,
                   "far_mode": MODE}, fh, indent=1)

    n = len(seeds)
    print_data_summary(data, seeds[0]["_times"])
    print(f"\nseeds={n}, keys=6; threshold = group-wise validation-normal quantile ({MODE}); alert = "
          f"{setup['alarm_persist']} consecutive minutes; lead = stop - first alert, missed = 0")
    def t3(rows, f):
        print(f"    {'method':<26}{'lead':>13}{'FAR_clean':>11}{'delay 2σ/3σ':>14}{'FA / VE / D / M':>18}"
              f"{'episodes':>9}{'cov.':>6}{'AUC0-10':>9}{'valFAR':>8}{'wins':>6}")
        for m in rows:
            a = summary[m][f"far{f:g}"]
            j = a["judgement"]
            w = summary[m].get("mdrad_wins_far0.01")
            print(f"    {label(m):<26}{a['lead'][0]:>7.1f}±{a['lead'][1]:<5.1f}{a['far_clean'][0]:>11.3f}"
                  f"{_fmt_delay(a['delay_2s_median']):>8}/{_fmt_delay(a['delay_3s_median']).strip():<5}"
                  f"{j['false_alarm']:>6} /{j['very_early']:>3} /{j['detected']:>3} /{j['missed']:>3}"
                  f"{a['episodes'][0]:>9.2f}{a['coverage'][0]:>6.2f}{summary[m]['auc_0_10'][0]:>9.1f}"
                  f"{a['val_far'][0]:>8.4f}{'' if w is None or f != 0.01 else f'{w}/6':>6}")

    for f in MAIN_FARS:
        print(f"\nT3. FAR {f:.0%}. judgement of the first alert over {6 * n} key x seed "
              f"(FA = false alarm before 2σ, VE = very early 2σ-3σ, D = detected after 3σ, M = missed);"
              " delay = median first alert - onset (detected), minutes; wins = keys where the main MDRAD"
              " has the longer seed-mean lead (FAR 1 %)")
        t3(methods, f)
    if variants:
        for f in MAIN_FARS:
            print(f"\nT3b. MDRAD variants, FAR {f:.0%} (same columns; valFAR = rate on each variant's own "
                  "calibration set)")
            t3(variants, f)
    if paired:
        print(f"\nT3c. paired differences, {label(main_md)} lead - method lead per seed (seed-mean over 6 keys, "
              f"minutes): mean ± std over {n} seeds, [seeds ahead / tied]")
        print(f"    {'method':<26}" + "".join(f"{f'FAR {f:.0%}':>24}" for f in MAIN_FARS))
        for m in methods[1:] + variants:
            cells = [paired[m][f"far{f:g}"] for f in MAIN_FARS]
            print(f"    {label(m):<26}" + "".join(
                f"{c['mean']:>+9.1f} ± {c['std']:<4.1f} [{c['ahead']:>2}/{c['tied']}]".rjust(24) for c in cells))
    runs = list(summary[methods[0]]["far0.01"]["per_run"])
    print(f"\nT5. per-key lead at FAR 1 % (mean over seeds, missed = 0; [n] = seeds that alerted, if < {n}); "
          "letters = majority judgement")
    print(f"    {'method':<24}" + "".join(f"{'key ' + k:>13}" for k in runs))
    for m in methods:
        a = summary[m]["far0.01"]
        cells = []
        for k in runs:
            jj = a["per_run_judgement"][k]
            top = max(jj, key=jj.get)
            tag = {"false_alarm": "FA", "very_early": "VE", "detected": "D", "missed": "M"}[top]
            det = f"[{a['per_run_detected'][k]}]" if a["per_run_detected"][k] < n else ""
            cells.append(f"{a['per_run'][k][0]:>6.1f} {tag:<2}{det:<4}")
        print(f"    {label(m):<24}" + " ".join(f"{c:>12}" for c in cells))
    if main_md:
        print(f"\nKey-wise wins of {label(main_md)} at FAR 1 % (keys of 6 with a longer seed-mean lead)")
        for m in methods[1:]:
            print(f"    vs {label(m):<24}{summary[m]['mdrad_wins_far0.01']}/6")
    print("\nAppendix. pseudo-label sensitivity at FAR 1 % (last N min = positive; not a main result)")
    print(f"    {'method':<24}" + "".join(f"{f'P / R / F1 ({N} min)':>24}" for N in (5, 10, 15)))
    for m in methods:
        p = summary[m]["far0.01"]["pseudo"]
        print(f"    {label(m):<24}" + "".join(
            f"{p[str(N)]['precision'][0]:>10.3f} /{p[str(N)]['recall'][0]:.3f} /{p[str(N)]['f1'][0]:.3f}"
            for N in (5, 10, 15)))

    if args.fig_dir and MODE == "exceed":
        os.makedirs(args.fig_dir, exist_ok=True)
        fd = args.fig_dir
        plot_curve(summary, methods, os.path.join(fd, "lead_vs_far.png"))
        plot_timeline(seeds[0], methods, data, setup, os.path.join(fd, "alarm_timeline_far1.png"))
        plot_judgement(summary, methods, os.path.join(fd, "judgement_far1.png"))
        plot_score_lines(seeds[0], methods, data, setup, fd)
        plot_drift_bands(data, os.path.join(fd, "drift_onset_bands.png"))
        print(f"\n[fig] {fd}/lead_vs_far.png (F1), alarm_timeline_far1.png (F3), score_line_far1_seed0_*.png (F9), "
              f"drift_onset_bands.png (F10), judgement_far1.png (F11)")
        slow_m = {"v2": "mdrad_a1", "v3": "mdrad_hi"}.get(VERSION)
        if slow_m and main_md and slow_m in seeds[0]:
            for i, sd in enumerate(seeds):
                path = os.path.join(sd["_dir"], "mdrad_detection_far1.png")
                plot_mdrad_detection(sd, main_md, slow_m, data, setup, path, seed_name=os.path.basename(sd["_dir"]))
                if i == 0:
                    plot_mdrad_detection(sd, main_md, slow_m, data, setup,
                                         os.path.join(fd, "mdrad_detection_far1_seed0.png"), seed_name="seed0")
            print(f"[fig] {fd}/mdrad_detection_far1_seed0.png (F12); every seed: {args.results}/seed*/mdrad_detection_far1.png")


def print_data_summary(data, times):
    o2 = drift_onsets(data, "2s")
    o3 = drift_onsets(data, "3s")
    lv = stop_levels(data)
    print("T1. data: key, group, length, train / validation / evaluation minutes; 2σ / 3σ onset and "
          "evaluation start in minutes before the stop; stop level (last 5 min)")
    for k, (s, e) in data.run_bounds.items():
        seg = data.seg[s:e]
        g = data.group[s]
        chans = ("Pressure", "Power1", "Vibration_RMS1") if g == 0 else ("Power2", "Vibration_Peak2", "Vibration_RMS2")
        print(f"    key {k}  group {'AB'[g]}  {e - s:>4} min  " + " / ".join(str(int((seg == i).sum())) for i in range(3))
              + f"   eval start {o3[k]['eval_start_before_end']:>3}, 2σ {o2[k]['min_before_end']:>3} "
              f"({o2[k]['channel']}), 3σ {o3[k]['min_before_end']:>3} ({o3[k]['channel']})   stop: "
              + ", ".join(f"{c} {lv[k][c]:.2f}" for c in chans))
    val = normal_val_mask(times, data, EXCLUDE, EXCLUDE_FIRST)
    for g in np.unique(data.group):
        print(f"    group {'AB'[g]}: validation-normal minutes (scored) = {int((val & (data.group[times] == g)).sum())}")


def style(m, i):
    if m.startswith("mdrad"):
        return dict(color="#111111", lw=2.6, marker="o", ms=5)
    j = ORDER.index(m) if m in ORDER else i
    return dict(color=COLORS[j % len(COLORS)], lw=1.8, marker=MARKERS[j % len(MARKERS)], ms=5, markevery=2,
                ls="--" if m in ("hotelling_t2", "iforest", "lof") else "-")


def _axes_style(ax):
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9c9c9c")
    ax.tick_params(colors="#555555")


def plot_curve(summary, methods, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for i, m in enumerate(methods):
        s = summary[m]
        ax.plot(np.array(s["far_grid"]) * 100, s["lead_mean"], label=label(m), **style(m, i))
    for f in MAIN_FARS:
        ax.axvline(f * 100, color="#9c9c9c", ls=":", lw=1)
    ax.set_xlabel("Validation false-alarm rate, group-wise (%)")
    ax.set_ylabel("Mean lead before the manager's stop (min)")
    _axes_style(ax)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _alarms(seed_scores, m, data, cfg, far):
    times = seed_scores["_times"]
    run = data.run[times]
    sm = causal_moving_average(seed_scores[m], run, cfg["smooth"])
    thr, _ = calibrate(sm, times, data, cfg["alarm_persist"], far, calib=calib_for(seed_scores, m))
    return sm, thr, persistent_alarm(sm > thr, run, cfg["alarm_persist"])


def plot_timeline(seed_scores, methods, data, cfg, path, far: float = 0.01):
    """F3: rows = methods, x = minutes before the stop (evaluation part), shaded where in alert;
    shaded column = 2σ-3σ boundary part."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    times = seed_scores["_times"]
    run = data.run[times]
    test = data.seg[times] == SEG_TEST
    alarms = {m: _alarms(seed_scores, m, data, cfg, far)[2] for m in methods}
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey=True)
    for ax, k in zip(axes.flat, data.run_bounds):
        e = data.run_bounds[k][1]
        mk = test & (run == k)
        x = (e - 1) - times[mk]
        if ONSET.get(k) is not None and ONSET3.get(k) is not None:
            ax.axvspan(e - 1 - ONSET3[k], e - 1 - ONSET[k], color="#f2a600", alpha=0.12, lw=0)
        for i, m in enumerate(methods):
            ax.fill_between(x, i - 0.38, i + 0.38, where=alarms[m][mk], step="mid", color=style(m, i)["color"], lw=0)
            ax.plot([x.min(), x.max()], [i, i], color="#e6e6e6", lw=0.6, zorder=0)
        for o, ls in ((ONSET, "--"), (ONSET3, "-")):
            if o.get(k) is not None:
                ax.axvline(e - 1 - o[k], color="#6a4ce2", ls=ls, lw=1)
        ax.invert_xaxis()
        ax.set_title(f"key {k}", loc="left", fontsize=10)
        ax.set_yticks(range(len(methods)), [label(m) for m in methods], fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors="#555555")
    for ax in axes[-1]:
        ax.set_xlabel("Minutes before the manager's stop (evaluation part)")
    fig.suptitle(f"Alerts at validation FAR {far:.0%} (seed 0); purple dashed: 2σ onset, purple solid: 3σ onset",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_judgement(summary, methods, path, far: float = 0.01):
    """F11: share of first-alert judgements per method (keys x seeds)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(methods) + 1.5))
    y = np.arange(len(methods))
    left = np.zeros(len(methods))
    for j in JUDGEMENTS:
        cnt = np.array([summary[m][f"far{far:g}"]["judgement"][j] for m in methods], dtype=float)
        tot = np.array([sum(summary[m][f"far{far:g}"]["judgement"].values()) for m in methods], dtype=float)
        share = cnt / tot
        ax.barh(y, share, left=left, height=0.62, color=J_COLORS[j], label=J_LABELS[j], edgecolor="white", lw=1.5)
        for yi, l, s in zip(y, left, share):
            if s >= 0.08:
                ax.text(l + s / 2, yi, f"{s:.0%}", ha="center", va="center", fontsize=8,
                        color="#111111" if j in ("very_early", "missed") else "white")
        left += share
    ax.set_yticks(y, [label(m) for m in methods], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel(f"Share of first alerts (keys × seeds), validation FAR {far:.0%}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _score_panel(ax, seed_scores, m, data, cfg, k, far):
    sm, thr, alarm = _alarms(seed_scores, m, data, cfg, far)
    times = seed_scores["_times"]
    s, e = data.run_bounds[k]
    mk = data.run[times] == k
    t, h, th, a = times[mk] - s, sm[mk], thr[mk], alarm[mk]
    seg = data.seg[times][mk]
    for g, c in ((SEG_TRAIN, "#f0f0f0"), (SEG_VAL, "#e3ecf7")):
        if (seg == g).any():
            ax.axvspan(t[seg == g].min(), t[seg == g].max() + 1, color=c, lw=0, zorder=0)
    ev = seg == SEG_TEST
    lo = np.nanmin(h)
    ax.fill_between(t, 0, 1, where=a & ev, transform=ax.get_xaxis_transform(), color="#f47230", alpha=0.18, lw=0, step="mid")
    ax.plot(t, h, color="#333333", lw=0.8)
    ax.plot(t, th, color="#ec4647", ls="--", lw=1)
    for o, ls in ((ONSET, "--"), (ONSET3, "-")):
        if o.get(k) is not None:
            ax.axvline(o[k] - s, color="#6a4ce2", ls=ls, lw=1)
    hits = t[a & ev]
    if len(hits):
        f = hits.min()
        ax.plot(f, h[t == f][0], "o", color="#f47230", ms=5, mec="white", mew=1, zorder=4)
        ax.set_title(f"key {k}: lead {e - 1 - s - f} min", loc="left", fontsize=8)
    else:
        ax.set_title(f"key {k}: missed", loc="left", fontsize=8)
    ax.set_yscale("symlog", linthresh=max(abs(np.nanmedian(h)), 1e-3))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7, colors="#555555")


def plot_score_lines(seed_scores, methods, data, cfg, fig_dir, far: float = 0.01):
    """F9: smoothed score per key (symlog), train (grey) / validation (blue) shading, threshold (red
    dashed), 2σ (purple dashed) and 3σ (purple solid) onset, alert span (orange) and first alert."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(data.run_bounds)
    for m in methods:
        fig, axes = plt.subplots(2, 3, figsize=(13, 6))
        for ax, k in zip(axes.flat, keys):
            _score_panel(ax, seed_scores, m, data, cfg, k, far)
        for ax in axes[-1]:
            ax.set_xlabel("Minutes since key start", fontsize=8)
        fig.suptitle(f"{label(m)}: smoothed score at validation FAR {far:.0%} (seed 0)", x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"score_line_far1_seed0_{m}.png"), dpi=130)
        plt.close(fig)
    fig, axes = plt.subplots(len(methods), len(keys), figsize=(2.6 * len(keys), 1.7 * len(methods)))
    for i, m in enumerate(methods):
        for j, k in enumerate(keys):
            _score_panel(axes[i, j], seed_scores, m, data, cfg, k, far)
        axes[i, 0].set_ylabel(label(m), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "score_line_far1_seed0_all.png"), dpi=110)
    plt.close(fig)


def plot_mdrad_detection(seed_scores, main, slow, data, cfg, path, far: float = 0.01, seed_name: str = ""):
    """F12: MDRAD degradation detection per key, x = minutes before the manager's stop. Two panels per key.
    Upper: fused score (3-min mean, validation rank) and its alert threshold (red dashed); orange band =
    alert (10 min above the threshold), dot = first alert. Lower: slow path / health indicator (v3: MemAAE
    score standardised by the validation-normal median / IQR, unbounded; v2: its rank) and its own
    threshold (caution level, blue dotted); blue band = caution, triangle = first caution.
    Purple dashed / solid: 2σ / 3σ drift onset; grey / light blue shading: training / validation segment.
    Channel in the title: largest per-channel slow-path error at the first alert, each channel standardised
    by its own validation-normal median / IQR (v3), or its share of the window error (v2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    times = seed_scores["_times"]
    run = data.run[times]
    sm, thr, alarm = _alarms(seed_scores, main, data, cfg, far)
    ss, sthr, caution = _alarms(seed_scores, slow, data, cfg, far)
    aux = seed_scores["_aux"]
    ch_z, rec_ch = aux.get("slow_ch_z"), aux.get("slow_rec_ch")
    test = data.seg[times] == SEG_TEST
    keys = list(data.run_bounds)
    fig = plt.figure(figsize=(14, 9.2))
    outer = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.12)
    first_axes = []
    for n_k, k in enumerate(keys):
        r0, c = n_k // 3, n_k % 3
        inner = outer[r0, c].subgridspec(2, 1, height_ratios=[3, 2], hspace=0.08)
        ax = fig.add_subplot(inner[0])
        axs = fig.add_subplot(inner[1], sharex=ax)
        first_axes.append((ax, axs))
        s, e = data.run_bounds[k]
        mk = run == k
        x = (e - 1) - times[mk]
        seg = data.seg[times][mk]
        a, cz, ev = alarm[mk], caution[mk], test[mk]
        for axx in (ax, axs):
            for g, col in ((SEG_TRAIN, "#f0f0f0"), (SEG_VAL, "#e3ecf7")):
                if (seg == g).any():
                    axx.axvspan(x[seg == g].max() + 0.5, x[seg == g].min() - 0.5, color=col, lw=0, zorder=0)
            for o, ls in ((ONSET, "--"), (ONSET3, "-")):
                if o.get(k) is not None:
                    axx.axvline(e - 1 - o[k], color="#6a4ce2", ls=ls, lw=1)
            _axes_style(axx)
            axx.tick_params(labelsize=7)
        ax.fill_between(x, 0, 1, where=a & ev, transform=ax.get_xaxis_transform(), color="#f47230",
                        alpha=0.18, lw=0, step="mid")
        ax.plot(x, sm[mk], color="#222222", lw=1.2)
        ax.plot(x, thr[mk], color="#ec4647", ls="--", lw=1)
        axs.fill_between(x, 0, 1, where=cz & ev, transform=axs.get_xaxis_transform(), color="#257de0",
                         alpha=0.15, lw=0, step="mid")
        axs.plot(x, ss[mk], color="#257de0", lw=1.0)
        axs.plot(x, sthr[mk], color="#257de0", ls=":", lw=1.2)
        title = f"key {k} (group {'AB'[int(data.group[s])]})"
        hit = np.where(a & ev)[0]
        if len(hit):
            i = hit[np.argmax(x[hit])]                                  # first alert = largest x
            on2, on3 = ONSET.get(k), ONSET3.get(k)
            t_first = times[mk][i]
            jj = ("false alarm" if on2 is not None and t_first < on2 else
                  "very early" if on3 is not None and t_first < on3 else "detected")
            ax.plot(x[i], sm[mk][i], "o", color="#f47230", ms=6, mec="white", mew=1, zorder=4)
            title += f": alert {int(x[i])} min before stop ({jj})"
            if ch_z is not None and np.isfinite(ch_z[mk][i]).all():
                j = int(np.argmax(ch_z[mk][i]))
                title += f"\n top channel {data.channels[j]} (z = {ch_z[mk][i][j]:.1f} vs validation)"
            elif rec_ch is not None and np.isfinite(rec_ch[mk][i]).all():
                share = rec_ch[mk][i] / rec_ch[mk][i].sum()
                title += f"\n top channel {data.channels[int(np.argmax(share))]} ({share.max():.0%} of slow rec. error)"
        else:
            title += ": missed"
        hc = np.where(cz & ev)[0]
        if len(hc):
            i = hc[np.argmax(x[hc])]
            axs.plot(x[i], ss[mk][i], "v", color="#257de0", ms=6, mec="white", mew=1, zorder=4)
        ax.set_title(title, loc="left", fontsize=8)
        ax.set_xlim(x.max() + 1, -2)
        ax.set_ylim(-0.02, 1.05)
        plt.setp(ax.get_xticklabels(), visible=False)
        if c == 0:
            ax.set_ylabel("Fused score\n(validation rank)", fontsize=7.5)
            axs.set_ylabel("Health indicator\n(median/IQR units)" if slow == "mdrad_hi" else "Slow path\n(rank)",
                           fontsize=7.5)
        if r0 == 1:
            axs.set_xlabel("Minutes before the manager's stop", fontsize=8)
    handles = [Line2D([], [], color="#222222", lw=1.2, label=f"{label(main)} fused score"),
               Line2D([], [], color="#ec4647", ls="--", lw=1, label=f"alert threshold (FAR {far:.0%})"),
               Patch(color="#f47230", alpha=0.3, label="alert"),
               Line2D([], [], color="#257de0", lw=1, label="slow path (health indicator)"),
               Line2D([], [], color="#257de0", ls=":", lw=1.2, label="caution threshold"),
               Patch(color="#257de0", alpha=0.25, label="caution"),
               Line2D([], [], color="#6a4ce2", ls="--", lw=1, label="2σ onset"),
               Line2D([], [], color="#6a4ce2", lw=1, label="3σ onset"),
               Patch(color="#f0f0f0", label="training"), Patch(color="#e3ecf7", label="validation")]
    fig.legend(handles=handles, ncol=5, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{label(main)}: degradation detection ({seed_name}); dot = first alert, triangle = first caution",
                 x=0.01, ha="left", fontsize=10)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.91, bottom=0.10)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_drift_bands(data, path):
    """F10: 10-min mean |z| of the main channels per key (z vs the key's training segment), the
    2σ-3σ boundary part, evaluation start and the manager's stop."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    o2, o3 = drift_onsets(data, "2s"), drift_onsets(data, "3s")
    ch_cols = {"Pressure": "#257de0", "Power1": "#f47230", "Vibration_RMS1": "#00b894",
               "Power2": "#6a4ce2", "Vibration_Peak2": "#ee7fac", "Vibration_RMS2": "#008a17"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey=True)
    for ax, (k, (s, e)) in zip(axes.flat, data.run_bounds.items()):
        g = data.group[s]
        chans = ("Pressure", "Power1", "Vibration_RMS1") if g == 0 else ("Power2", "Vibration_Peak2", "Vibration_RMS2")
        x = data.x[s:e]
        tr = np.where(data.seg[s:e] == SEG_TRAIN)[0]
        ref = x[tr[tr >= 30]]
        ttl = (e - 1 - s) - np.arange(e - s)
        for c in chans:
            j = data.channels.index(c)
            z = np.abs(x[:, j] - ref[:, j].mean()) / max(ref[:, j].std(), 1e-9)
            ax.plot(ttl, causal_moving_average(z, np.zeros(len(z), dtype=int), 10), lw=1.2, color=ch_cols[c], label=c)
        ax.axvspan(o3[k]["min_before_end"], o2[k]["min_before_end"], color="#f2a600", alpha=0.15, lw=0)
        ax.axvline(o2[k]["min_before_end"], color="#6a4ce2", ls="--", lw=1)
        ax.axvline(o3[k]["min_before_end"], color="#6a4ce2", lw=1)
        ax.axvline(o3[k]["eval_start_before_end"], color="#9c9c9c", ls=":", lw=1)
        for lv in (2, 3):
            ax.axhline(lv, color="#c4c4c4", lw=0.8)
        ax.set_xlim(160, -2)
        ax.set_yscale("symlog", linthresh=3)
        ax.set_title(f"key {k} (group {'AB'[g]}): 2σ {o2[k]['min_before_end']} / 3σ {o3[k]['min_before_end']} min",
                     loc="left", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    for ax in axes[-1]:
        ax.set_xlabel("Minutes before the manager's stop (0 = stop)")
    fig.supylabel("10-min mean |z| vs the key's training segment (symlog)", fontsize=10)
    fig.suptitle("Sensor drift of each key. dotted: evaluation start, dashed: 2σ onset, solid: 3σ onset, "
                 "shaded: boundary part", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
