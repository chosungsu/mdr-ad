"""T5 / F6: MDRAD ablations A0-A11 (research plan, experiment 4), same split, FAR calibration and
alert rule as the main results.

    python -m evaluation.ablation --a0 results_mdrad \
        --variants A3=results_abl_nomem A4=results_abl_nosgat A5=results_abl_notgat \
                   A6=results_abl_reconly A7=results_abl_nodist A11=results_abl_t10

Run `evaluation.far_curve` and `evaluation.hi_metrics` on every directory first. Scored inside the
A0 run (no extra training): A1 alpha=0 (deep branch only), A2 alpha=1 (statistical branch only),
A8 z-score fusion, A9 alpha=0.25 / 0.75, A10 one global rank instead of group-wise ranks.
A variant is `NAME=DIR` (method mdrad_a<alpha> of that run) or `NAME=DIR:METHOD`.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

NAMES = {"A0": "full MDRAD", "A1": "deep branch only (α=0)", "A2": "statistical branch only (α=1)",
         "A3": "no memory module", "A4": "no spatial GAT", "A5": "no temporal GAT",
         "A6": "reconstruction head only", "A7": "no distillation head", "A8": "z-score fusion",
         "A9a": "α=0.25", "A9b": "α=0.75", "A10": "global rank (no groups)", "A11": "input window T=10"}


def load(d):
    far = json.load(open(os.path.join(d, "far_curve.json")))["methods"]
    hi = json.load(open(os.path.join(d, "hi_metrics.json")))
    alpha = json.load(open(os.path.join(d, "setup.json")))["config"].get("alpha", 0.5)
    return far, hi, alpha


def row(far, hi, m):
    if m not in far:
        return None
    f, g = far[m]["far0.01"], far[m]["far0.05"]
    return {"method": m, "lead1": f["lead"], "lead5": g["lead"], "far_clean": f["far_clean"][0],
            "judgement": f["judgement"], "delay_3s": f["delay_3s_median"], "auc": far[m]["auc_0_10"],
            "trend": hi[m]["trendability"], "prog": hi[m]["prognosability"],
            "mk_tau": hi[m].get("mann_kendall_tau", [float("nan")] * 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a0", required=True)
    ap.add_argument("--a0-method", default=None)
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--fig", default="paper/figs/ablation.png")
    args = ap.parse_args()
    far, hi, alpha = load(args.a0)
    a = f"{alpha:g}"
    rows = {"A0": row(far, hi, args.a0_method or f"mdrad_a{a}"),
            "A1": row(far, hi, "mdrad_a0"), "A2": row(far, hi, "mdrad_a1"),
            "A8": row(far, hi, f"mdrad_zscore_a{a}"),
            "A9a": row(far, hi, "mdrad_a0.25"), "A9b": row(far, hi, "mdrad_a0.75"),
            "A10": row(far, hi, f"mdrad_rank_global_a{a}")}
    for spec in args.variants:
        name, target = spec.split("=", 1)
        d, _, m = target.partition(":")
        f2, h2, a2 = load(d)
        rows[name] = row(f2, h2, m or f"mdrad_a{a2:g}")
    order = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9a", "A9b", "A10", "A11"]
    rows = {k: rows[k] for k in order + [k for k in rows if k not in order] if rows.get(k) is not None}
    if "A0" not in rows:
        raise SystemExit("A0 method not found in the A0 results")
    base = rows["A0"]
    out = {k: dict(v, delta_lead1=v["lead1"][0] - base["lead1"][0], delta_far_clean=v["far_clean"] - base["far_clean"])
           for k, v in rows.items()}
    with open(os.path.join(args.a0, "ablation.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("T5. ablations at validation FAR 1 % (lead = stop - first alert; judgement over keys x seeds: "
          "false alarm / very early / detected / missed)")
    print(f"    {'variant':<36}{'lead@1%':>13}{'Δlead':>8}{'lead@5%':>9}{'FAR_clean':>11}{'FA/VE/D/M':>15}"
          f"{'delay 3σ':>10}{'trend':>8}{'prog.':>8}")
    for k, v in out.items():
        j = v["judgement"]
        d3 = "-" if v["delay_3s"] is None else f"{v['delay_3s']:+.1f}"
        print(f"    {k:<4} {NAMES.get(k, ''):<31}{v['lead1'][0]:>7.1f}±{v['lead1'][1]:<4.1f}{v['delta_lead1']:>+8.1f}"
              f"{v['lead5'][0]:>9.1f}{v['far_clean']:>11.3f}"
              f"{j['false_alarm']:>5}/{j['very_early']}/{j['detected']}/{j['missed']:<3}{d3:>10}"
              f"{v['trend'][0]:>8.3f}{v['prog'][0]:>8.3f}")
    print("    H1: A0 lead vs A1, A2, A8; H2: A0 FAR_clean and false alarms vs A1 (and A3); H3: prognosability A0 vs A10")
    if args.fig:
        plot(out, args.fig)
        print(f"\n[fig] {args.fig}")


def plot(out, path):
    """F6: change of lead (left) and FAR_clean (right) against full MDRAD."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = [k for k in out if k != "A0"]
    y = np.arange(len(ks))
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.45 * len(ks) + 1.6), sharey=True)
    for ax, key, xl in ((axes[0], "delta_lead1", f"Lead at FAR 1 % minus full MDRAD ({out['A0']['lead1'][0]:.1f} min)"),
                        (axes[1], "delta_far_clean", f"FAR_clean minus full MDRAD ({out['A0']['far_clean']:.3f})")):
        d = [out[k][key] for k in ks]
        good = (lambda v: v > 0) if key == "delta_lead1" else (lambda v: v < 0)
        ax.barh(y, d, height=0.6, color=["#257de0" if good(v) else "#ec4647" for v in d])
        if key == "delta_lead1":
            ax.errorbar(d, y, xerr=[out[k]["lead1"][1] for k in ks], fmt="none", ecolor="#555555", lw=1, capsize=2)
        ax.axvline(0, color="#555555", lw=1)
        ax.set_xlabel(xl, fontsize=9)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y, [f"{k} {NAMES.get(k, '')}" for k in ks], fontsize=9)
    axes[0].invert_yaxis()
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
