"""Experiment 3: which alert policy is least sensitive to slow drift of the score?

All policies start from the same causal 3-min smoothed score sm(t) (whole series, past data only) and
are calibrated the same way: a policy maps sm to a policy score p(t); the group-wise threshold is the
(1 - FAR)-quantile of p on validation-normal minutes (exceed mode), and an alert needs 10 consecutive
minutes with p > threshold. Policy parameters are fixed in advance (not tuned on evaluation data):

  level     p = sm                                                      (current rule)
  rise      p = sm where the OLS slope of sm over the last S=15 min is > 0, else -inf
            (level AND a sustained rise)
  relative  p = (sm(t) - mean) / std over the trailing window [t-G-Lw, t-G), Lw=120, G=10 min
            (long-window relative normalisation; Lw is longer than any drift onset, 32-65 min)
  accel     p = mean over the last 10 min of the second difference sm(t) - 2 sm(t-L) + sm(t-2L), L=10
            (rate-of-change feature)

Reported per model at FAR 1 % and 5 % (mean over seeds): lead (all keys, missed = 0), lead without
start-alert keys, start-alert keys, FAR_clean (evaluation minutes before the sensor drift onset),
alert episodes per key, detection rate, coverage after the first alert. Also the Lw sensitivity of
`relative` (60 / 120 / 180 min) at FAR 1 %.

    python -m evaluation.alarm_policy --results results_baselines
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

import evaluation.far_curve as fc
from evaluation.drift_onset import drift_onsets
from evaluation.far_curve import LABELS, ORDER, lead_all_runs, load_scores, ms
from evaluation.protocol import evaluate_alarms
from scoring.scorer import causal_moving_average

POLICIES = ("level", "rise", "relative", "accel")
NAMES = {"level": "level threshold", "rise": "level + sustained rise", "relative": "long-window relative",
         "accel": "rate of change (2nd diff)"}
S_RISE, LW, GAP, L_ACC, W_ACC = 15, 120, 10, 10, 10


def _per_run(f, sm, run):
    out = np.empty(len(sm))
    for r in np.unique(run):
        idx = np.where(run == r)[0]
        out[idx] = f(sm[idx])
    return out


def _slope(x, S):
    """OLS slope over the trailing S samples (fewer at the run start)."""
    out = np.zeros(len(x))
    for i in range(1, len(x)):
        y = x[max(0, i - S + 1):i + 1]
        t = np.arange(len(y)) - (len(y) - 1) / 2
        out[i] = (t * (y - y.mean())).sum() / max((t * t).sum(), 1e-12)
    return out


def _relative(x, Lw, G):
    out = np.full(len(x), -np.inf)
    c1, c2 = np.r_[0, np.cumsum(x)], np.r_[0, np.cumsum(x * x)]
    for i in range(len(x)):
        hi, lo = i - G, max(0, i - G - Lw)
        if hi - lo < 10:                                    # not enough history (train segment only)
            continue
        n = hi - lo
        mu = (c1[hi] - c1[lo]) / n
        sd = np.sqrt(max((c2[hi] - c2[lo]) / n - mu * mu, 0.0))
        out[i] = (x[i] - mu) / max(sd, 1e-9 * max(abs(mu), 1.0))
    return out


def _accel(x, L, W):
    d2 = np.zeros(len(x))
    d2[2 * L:] = x[2 * L:] - 2 * x[L:-L] + x[:-2 * L]
    c = np.r_[0, np.cumsum(d2)]
    n = np.arange(1, len(x) + 1)
    lo = np.maximum(n - W, 0)
    return (c[n] - c[lo]) / (n - lo)


def policy_score(policy, sm, run, lw=LW):
    if policy == "level":
        return sm
    if policy == "rise":
        sl = _per_run(lambda x: _slope(x, S_RISE), sm, run)
        return np.where(sl > 0, sm, -np.inf)
    if policy == "relative":
        return _per_run(lambda x: _relative(x, lw, GAP), sm, run)
    if policy == "accel":
        return _per_run(lambda x: _accel(x, L_ACC, W_ACC), sm, run)
    raise ValueError(policy)


def evaluate_policy(p, times, data, cfg, far, onset):
    thr, _ = fc.calibrate(p, times, data, cfg["alarm_persist"], far, mode="exceed")
    r = evaluate_alarms(times, p, thr, data, cfg["label_last"], cfg["degradation_window"], cfg["alarm_persist"], onset)
    return {"lead": lead_all_runs(r), "lead_excl_start": r["lead_excl_start"], "start": r["n_start_alarms"],
            "far_clean": r["far_clean_onset"], "episodes": r["n_episodes_per_run"],
            "detect": r["detection_rate"], "coverage": r["coverage_after_first"],
            "per_run": {k: v["lead_time_min"] or 0 for k, v in r["per_run"].items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_baselines")
    ap.add_argument("--fars", type=float, nargs="*", default=[0.01, 0.05])
    ap.add_argument("--fig", default="paper/figs/alarm_policy.png")
    args = ap.parse_args()
    setup, data, seeds = load_scores(args.results)
    fc.EXCLUDE, fc.EXCLUDE_FIRST = setup.get("normal_exclude_last", 10), setup.get("normal_exclude_first", 0)
    onset = {k: v["onset_t"] for k, v in drift_onsets(data).items()}
    methods = [m for m in ORDER if m in seeds[0]]

    raw = {}                                                # raw[m][policy][far] = list over seeds
    sens = {}                                               # sens[m][lw] = list over seeds (FAR 1 %)
    for sd in seeds:
        times = sd["_times"]
        run = data.run[times]
        for m in methods:
            sm = causal_moving_average(sd[m], run, setup["smooth"])
            for pol in POLICIES:
                p = policy_score(pol, sm, run)
                for far in args.fars:
                    raw.setdefault(m, {}).setdefault(pol, {}).setdefault(far, []).append(
                        evaluate_policy(p, times, data, setup, far, onset))
            for lw in (60, 120, 180):
                p = policy_score("relative", sm, run, lw)
                sens.setdefault(m, {}).setdefault(lw, []).append(evaluate_policy(p, times, data, setup, 0.01, onset))

    keys = ("lead", "lead_excl_start", "start", "far_clean", "episodes", "detect", "coverage")
    summary = {m: {pol: {far: {k: ms([r[k] for r in raw[m][pol][far]]) for k in keys}
                         for far in args.fars} for pol in POLICIES} for m in methods}
    for m in methods:
        for pol in POLICIES:
            for far in args.fars:
                summary[m][pol][far]["per_run"] = {k: ms([r["per_run"][k] for r in raw[m][pol][far]])[0]
                                                   for k in raw[m][pol][far][0]["per_run"]}

    print(f"Experiment 3: alert policies at the same validation FAR (exceed mode, group-wise), {len(seeds)} seeds")
    print(f"    parameters fixed in advance: rise S={S_RISE} min; relative Lw={LW}, gap={GAP} min; "
          f"accel L={L_ACC}, mean over {W_ACC} min")
    for far in args.fars:
        print(f"\n  FAR {far:.0%}")
        print(f"    {'method':<18}{'policy':<28}{'lead':>12}{'excl.start':>11}{'start':>7}{'FAR_clean':>10}"
              f"{'episodes':>9}{'det.':>6}{'cov.':>6}")
        for m in methods:
            for i, pol in enumerate(POLICIES):
                a = summary[m][pol][far]
                print(f"    {LABELS[m] if i == 0 else '':<18}{NAMES[pol]:<28}{a['lead'][0]:>6.1f}±{a['lead'][1]:<5.1f}"
                      f"{a['lead_excl_start'][0]:>11.1f}{a['start'][0]:>7.1f}{a['far_clean'][0]:>10.3f}"
                      f"{a['episodes'][0]:>9.2f}{a['detect'][0]:>6.2f}{a['coverage'][0]:>6.2f}")
        print(f"\n    mean over the {len(methods)} models")
        for pol in POLICIES:
            avg = {k: np.nanmean([summary[m][pol][far][k][0] for m in methods]) for k in keys}
            print(f"    {'':<18}{NAMES[pol]:<28}{avg['lead']:>6.1f}{'':6}{avg['lead_excl_start']:>11.1f}"
                  f"{avg['start']:>7.2f}{avg['far_clean']:>10.3f}{avg['episodes']:>9.2f}{avg['detect']:>6.2f}"
                  f"{avg['coverage']:>6.2f}")
    print("\n  Lw sensitivity of 'relative' at FAR 1 %: lead / start keys / FAR_clean")
    print(f"    {'method':<18}" + "".join(f"{f'Lw={lw}':>24}" for lw in (60, 120, 180)))
    sens_sum = {}
    for m in methods:
        row = {lw: {k: ms([r[k] for r in sens[m][lw]])[0] for k in ("lead", "start", "far_clean")} for lw in sens[m]}
        sens_sum[m] = row
        print(f"    {LABELS[m]:<18}" + "".join(f"{v['lead']:>10.1f} / {v['start']:.1f} / {v['far_clean']:.3f}"
                                             for v in row.values()))
    out = os.path.join(args.results, "alarm_policy.json")
    json.dump({"params": {"S_rise": S_RISE, "Lw": LW, "gap": GAP, "L_accel": L_ACC, "W_accel": W_ACC},
               "summary": {m: {p: {str(f): v for f, v in d.items()} for p, d in pp.items()} for m, pp in summary.items()},
               "relative_lw_sensitivity": sens_sum}, open(out, "w"), indent=1)
    print(f"\n[json] {out}")
    if args.fig:
        plot(summary, methods, args.fig)
        print(f"[fig] {args.fig}")


def plot(summary, methods, path, far=0.01):
    """Lead (x) vs FAR_clean (y) per model and policy at FAR 1 %: early AND clean = lower right."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"level": "#9c9c9c", "rise": "#257de0", "relative": "#f47230", "accel": "#00b894"}
    markers = {"level": "o", "rise": "s", "relative": "^", "accel": "D"}
    fig, axes = plt.subplots(3, 3, figsize=(11, 9), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, methods):
        for pol in POLICIES[1:] + POLICIES[:1]:              # level last, hollow, so overlaps stay visible
            a = summary[m][pol][far]
            hollow = pol == "level"
            ax.errorbar(a["lead"][0], a["far_clean"][0], xerr=a["lead"][1], fmt=markers[pol], color=colors[pol],
                        ms=11 if hollow else 7, mfc="none" if hollow else colors[pol],
                        mec=colors[pol] if hollow else "white", mew=1.6 if hollow else 1, elinewidth=1, capsize=2,
                        label=NAMES[pol], zorder=4 if hollow else 3)
        ax.set_title(LABELS[m], loc="left", fontsize=10)
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Lead time at FAR 1 % (min)")
    for ax in axes[:, 0]:
        ax.set_ylabel("FAR_clean (before drift onset)")
    axes[0, 0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
