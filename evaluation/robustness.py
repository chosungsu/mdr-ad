"""Experiment 6: robustness of the main results to the threshold and the reference points.

    python -m evaluation.robustness --results results_baselines

  6a  FAR 5 % vs 1 %: is the ranking by lead kept (Spearman over methods; among methods without false
      alarms as well)?
  6b  POT thresholds (Siffer et al., KDD 2017; as in OmniAnomaly / MTAD-GAT): per group, a generalised
      Pareto tail fitted to the validation-normal scores above their q0.90, threshold at tail risk = FAR.
      Group B (70 validation-normal minutes) is the case it is meant for; reported per group.
  6c  2σ reference point: smoothing 5 / 10 / 15 min x mean-std vs median-IQR reference. Thresholds and
      alerts are unchanged; FAR_clean and the judgement are recounted.
  6d  persistence 5 / 10 / 15 min (appendix): thresholds unchanged (exceed mode does not depend on it).
All at the pre-set protocol otherwise (group-wise exceed FAR, causal 3-min smoothing).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.stats import genpareto, spearmanr

import evaluation.far_curve as fc
from evaluation.drift_onset import drift_onsets, onset_index
from evaluation.far_curve import calib_for, evaluate_method, label, load_scores, method_order, methods_of, ms, summarise
from scoring.scorer import normal_val_mask

POT_INIT_Q = 0.90


def pot_threshold(s: np.ndarray, risk: float, init_q: float = POT_INIT_Q) -> tuple[float, dict]:
    t = float(np.quantile(s, init_q))
    exc = s[s > t] - t
    n, nt = len(s), len(exc)
    if nt < 3:
        return float(s.max()), {"t": t, "n_exc": nt, "gamma": None, "sigma": None}
    gamma, _, sigma = genpareto.fit(exc, floc=0)
    r = risk * n / nt
    z = t - sigma * np.log(r) if abs(gamma) < 1e-6 else t + sigma / gamma * (r ** (-gamma) - 1)
    return float(z), {"t": t, "n_exc": nt, "gamma": float(gamma), "sigma": float(sigma)}


def pot_thr_fn(groups=(0, 1)):
    """thr_fn for evaluate_method: POT in the listed groups, the exceed-mode quantile elsewhere."""
    def fn(sm, times, data, far, calib=None):
        thr, ach = fc.calibrate(sm, times, data, 10, far, mode="exceed", calib=calib)
        val = normal_val_mask(times, data, fc.EXCLUDE, fc.EXCLUDE_FIRST)
        if calib is not None:
            val = val | calib
        grp = data.group[times]
        for g in groups:
            m = val & (grp == g)
            z, _ = pot_threshold(sm[m], far)
            thr[grp == g] = z
            ach[int(g)] = float((sm[m] > z).mean())
        return thr, ach
    return fn


def group_rows(R, far, keys):
    """lead / judgement over the keys of one group."""
    rows = [r[far] for r in R]
    lead = [np.mean([x["per_run"][k] or 0 for k in keys]) for x in rows]
    jud = {j: sum(x["per_run_judgement"][k] == j for x in rows for k in keys)
           for j in ("false_alarm", "very_early", "detected", "missed")}
    return ms(lead), jud


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_baselines")
    args = ap.parse_args()
    setup, data, seeds = load_scores(args.results)
    fc.EXCLUDE, fc.EXCLUDE_FIRST = setup.get("normal_exclude_last", 10), setup.get("normal_exclude_first", 0)
    fc.set_reference_points(data)
    methods = method_order(methods_of(seeds[0]), setup.get("alpha"))
    methods = [m for m in methods if not m.startswith("mdrad") or m == methods[0]]   # main MDRAD only
    out = {}

    # ---- 6a FAR 5 % vs 1 %
    base = {m: [evaluate_method(s[m], s["_times"], data, setup, (0.01, 0.05), calib=calib_for(s, m)) for s in seeds] for m in methods}
    S = {m: {f: summarise(base[m], f) for f in (0.01, 0.05)} for m in methods}
    l1 = [S[m][0.01]["lead"][0] for m in methods]
    l5 = [S[m][0.05]["lead"][0] for m in methods]
    clean = [m for m in methods if S[m][0.01]["judgement"]["false_alarm"] == 0 and S[m][0.05]["judgement"]["false_alarm"] == 0]
    rho = spearmanr(l1, l5).correlation
    rho_c = spearmanr([S[m][0.01]["lead"][0] for m in clean], [S[m][0.05]["lead"][0] for m in clean]).correlation
    print("6a. ranking by lead at FAR 1 % vs 5 %")
    print(f"    {'method':<24}{'lead@1%':>9}{'rank':>6}{'lead@5%':>9}{'rank':>6}{'FA@1%':>7}{'FA@5%':>7}")
    r1 = {m: i + 1 for i, m in enumerate(sorted(methods, key=lambda m: -S[m][0.01]["lead"][0]))}
    r5 = {m: i + 1 for i, m in enumerate(sorted(methods, key=lambda m: -S[m][0.05]["lead"][0]))}
    for m in methods:
        print(f"    {label(m):<24}{S[m][0.01]['lead'][0]:>9.1f}{r1[m]:>6}{S[m][0.05]['lead'][0]:>9.1f}{r5[m]:>6}"
              f"{S[m][0.01]['judgement']['false_alarm']:>7}{S[m][0.05]['judgement']['false_alarm']:>7}")
    print(f"    Spearman rho over all methods = {rho:.3f}; over the {len(clean)} methods without false alarms = {rho_c:.3f}")
    out["6a"] = {"rho_all": rho, "rho_clean": rho_c, "rank1": r1, "rank5": r5}

    # ---- 6b POT
    keysA = [k for k, (s, e) in data.run_bounds.items() if data.group[s] == 0]
    keysB = [k for k, (s, e) in data.run_bounds.items() if data.group[s] == 1]
    pot = {m: [evaluate_method(s[m], s["_times"], data, setup, (0.01, 0.05), thr_fn=pot_thr_fn(), calib=calib_for(s, m))
                for s in seeds]
           for m in methods}
    print(f"\n6b. POT thresholds (GPD tail above validation-normal q{POT_INIT_Q:.2f}, risk = FAR) vs the quantile;"
          " per group: lead (mean ± sd over seeds) and judgement FA/VE/D/M over keys x seeds")
    for gname, keys in (("B", keysB), ("A", keysA)):
        print(f"    group {gname} (keys {', '.join(map(str, keys))})")
        print(f"    {'method':<24}{'quantile 1%':>24}{'quantile 5%':>24}{'POT 1%':>24}{'POT 5%':>24}")
        for m in methods:
            cells = []
            for R, f in ((base[m], 0.01), (base[m], 0.05), (pot[m], 0.01), (pot[m], 0.05)):
                (lm, ls), j = group_rows(R, f, keys)
                cells.append(f"{lm:5.1f}±{ls:<4.1f} {j['false_alarm']}/{j['very_early']}/{j['detected']}/{j['missed']}")
            print(f"    {label(m):<24}" + "".join(f"{c:>24}" for c in cells))
    # POT fit diagnostics on seed 0
    print("    POT fit (seed 0): method, group: n exceedances, gamma, (POT - quantile) threshold at FAR 1 % "
          "in validation-normal sd")
    t0 = seeds[0]["_times"]
    val = normal_val_mask(t0, data, fc.EXCLUDE, fc.EXCLUDE_FIRST)
    from scoring.scorer import causal_moving_average
    diag = {}
    for m in methods:
        sm = causal_moving_average(seeds[0][m], data.run[t0], setup["smooth"])
        parts = []
        for g in (0, 1):
            s = sm[val & (data.group[t0] == g)]
            z, info = pot_threshold(s, 0.01)
            q = float(np.quantile(s, 0.99, method="higher"))
            gam = "-" if info["gamma"] is None else f"{info['gamma']:+.2f}"
            dz = (z - q) / max(s.std(), 1e-12)
            parts.append(f"{'AB'[g]}: {info['n_exc']}, γ={gam}, {dz:+.2f} sd")
            diag[f"{m}_{'AB'[g]}"] = dict(info, pot_minus_quantile_sd=dz)
        print(f"      {label(m):<22}" + "   ".join(parts))
    out["6b"] = {"fit_seed0": diag}

    # ---- 6c 2σ rule sensitivity
    print("\n6c. 2σ reference point sensitivity (alerts unchanged): FAR_clean and false alarms (of 60) at FAR 1 %")
    variants = [(w, r) for r in (False, True) for w in (5, 10, 15)]
    on_tab = {}
    for w, r in variants:
        on_tab[(w, r)] = {k: v["min_before_end"] for k, v in drift_onsets(data, "2s", smooth=w, robust=r).items()}
    print("    2σ onset (min before stop) per key:")
    for (w, r), v in on_tab.items():
        print(f"      smooth {w:>2} min, {'median-IQR' if r else 'mean-std  '}: " + " ".join(f"{x:>4}" for x in v.values()))
    heads = [f"{w}m {'IQR' if r else 'std'}" for w, r in variants]
    print(f"    {'method':<24}" + "".join(f"{h:>14}" for h in heads))
    keep2 = fc.ONSET
    sens = {}
    for m in methods:
        cells = []
        for w, r in variants:
            fc.ONSET = onset_index(data, "2s", smooth=w, robust=r)
            R = [evaluate_method(s[m], s["_times"], data, setup, (0.01,), calib=calib_for(s, m)) for s in seeds]
            a = summarise(R, 0.01)
            cells.append(f"{a['far_clean'][0]:.3f} / {a['judgement']['false_alarm']:>2}")
            sens.setdefault(m, {})[f"{w}_{'iqr' if r else 'std'}"] = {"far_clean": a["far_clean"][0],
                                                                      "judgement": a["judgement"]}
        print(f"    {label(m):<24}" + "".join(f"{c:>14}" for c in cells))
    fc.ONSET = keep2
    out["6c"] = {"onsets": {f"{w}_{'iqr' if r else 'std'}": v for (w, r), v in on_tab.items()}, "results": sens}

    # ---- 6d persistence
    print("\n6d. persistence 5 / 10 / 15 min at FAR 1 % (appendix): lead, FAR_clean, judgement FA/VE/D/M")
    print(f"    {'method':<24}" + "".join(f"{f'{p} min':>30}" for p in (5, 10, 15)))
    pers = {}
    for m in methods:
        cells = []
        for p in (5, 10, 15):
            R = [evaluate_method(s[m], s["_times"], data, setup, (0.01,), persist=p, calib=calib_for(s, m)) for s in seeds]
            a = summarise(R, 0.01)
            j = a["judgement"]
            cells.append(f"{a['lead'][0]:5.1f} {a['far_clean'][0]:.3f} {j['false_alarm']}/{j['very_early']}/{j['detected']}/{j['missed']}")
            pers.setdefault(m, {})[p] = {"lead": a["lead"], "far_clean": a["far_clean"][0], "judgement": j}
        print(f"    {label(m):<24}" + "".join(f"{c:>30}" for c in cells))
    out["6d"] = pers

    path = os.path.join(args.results, "robustness.json")
    json.dump(out, open(path, "w"), indent=1, default=str)
    print(f"\n[json] {path}")


if __name__ == "__main__":
    main()
