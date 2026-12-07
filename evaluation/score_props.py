"""Score properties of slow-path candidates (checked before any full evaluation, MDRAD v3 review).

    python -m evaluation.score_props --results results_mdrad_v3 --extra results_mdrad:mdrad_valcal_a1:"v2 slow path"

Per key (validation + evaluation part), mean over keys, then mean over seeds:
  lag-1 AC       autocorrelation at lag 1 of the raw score over the validation-normal minutes
  wobble rho     Spearman correlation between the score (3-min mean) and the slow drift of the sensors
                 before the 2σ onset: wobble = 60-min trailing mean of max_c |z_c| (z per raw channel
                 against the key's training segment after the 30-min restart transient)
  degr. mono     Spearman correlation between time and the score (3-min mean) from the 2σ onset to the
                 stop (keys with a 2σ onset)
Target for a slow path that replaces MemAAE: wobble rho near 0.7 and lag-1 AC near 0.85 (review).
These definitions are fixed here; the review's own numbers may have used other windows.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

from data.preprocess import SEG_TRAIN, load_pump_csv
from evaluation.drift_onset import SKIP_FIRST, drift_onsets
from scoring.scorer import causal_moving_average, normal_val_mask

DEFAULT = [("memaae", "MemAAE (v3 slow path)"), ("aux_own_slow", "own slow path (patch, memory-only)"),
           ("aux_mgadn", "MGADN"), ("aux_fast_rank", "fast path rank"), ("mdrad_a0.5", "MDRAD v3 fused"),
           ("mdrad_hi", "MDRAD v3 HI")]


def wobble(data, win=60):
    out = np.zeros(len(data.run))
    for k, (s, e) in data.run_bounds.items():
        x = data.x[s:e]
        tr = np.where(data.seg[s:e] == SEG_TRAIN)[0]
        ref = x[tr[tr >= SKIP_FIRST]]
        z = np.abs(x - ref.mean(0)) / np.maximum(ref.std(0), 1e-9)
        out[s:e] = causal_moving_average(z.max(1), np.zeros(e - s, dtype=int), win)
    return out


def props(score, times, data, setup, onset2, wob):
    run = data.run[times]
    sm = causal_moving_average(np.nan_to_num(score), run, setup["smooth"])
    val = normal_val_mask(times, data, setup.get("normal_exclude_last", 10), setup.get("normal_exclude_first", 0))
    ac, rho, mono = [], [], []
    for k in data.run_bounds:
        mk = run == k
        v = score[mk & val]
        v = v[np.isfinite(v)]
        if len(v) > 2 and v.std() > 0:
            ac.append(np.corrcoef(v[:-1], v[1:])[0, 1])
        on = onset2.get(k)
        pre = mk & (data.seg[times] != SEG_TRAIN) & (times < on if on is not None else True)
        if pre.sum() > 5:
            rho.append(spearmanr(sm[pre], wob[times[pre]]).statistic)
        if on is not None:
            post = mk & (times >= on)
            if post.sum() > 5:
                mono.append(spearmanr(times[post], sm[post]).statistic)
    f = lambda a: float(np.nanmean(a)) if len(a) else float("nan")
    return {"lag1_ac": f(ac), "wobble_rho": f(rho), "degr_mono": f(mono)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_mdrad_v3")
    ap.add_argument("--extra", nargs="*", default=[], help="dir:key:label of other runs (same data)")
    args = ap.parse_args()
    setup = json.load(open(os.path.join(args.results, "setup.json")))["config"]
    data = load_pump_csv(setup["data_path"], setup["split"], setup["label_last"])
    onset2 = {k: v["onset_t"] for k, v in drift_onsets(data, "2s").items()}
    wob = wobble(data)
    entries = [(args.results, k, lab) for k, lab in DEFAULT] + [tuple(e.split(":", 2)) for e in args.extra]
    out = {}
    for d, key, lab in entries:
        rows = []
        for sd in sorted(glob.glob(os.path.join(d, "seed*"))):
            z = np.load(os.path.join(sd, "scores.npz"))
            if key in z.files:
                rows.append(props(z[key].astype(float), z["times"], data, setup, onset2, wob))
        if rows:
            out[lab] = {m: [float(np.mean([r[m] for r in rows])), float(np.std([r[m] for r in rows]))]
                        for m in rows[0]} | {"seeds": len(rows), "source": f"{d}:{key}"}
    with open(os.path.join(args.results, "score_props.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("Score properties (mean ± std over seeds; per key, then mean over keys)")
    print(f"    {'score':<36}{'lag-1 AC (val)':>18}{'wobble rho (pre-2σ)':>22}{'degr. mono (2σ-stop)':>23}")
    for lab, r in out.items():
        print(f"    {lab:<36}" + "".join(f"{r[m][0]:>14.3f}±{r[m][1]:.3f}".rjust(w)
                                         for m, w in (("lag1_ac", 18), ("wobble_rho", 22), ("degr_mono", 23))))


if __name__ == "__main__":
    main()
