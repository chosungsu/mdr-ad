#!/usr/bin/env bash
# Experiment 4 of the research plan: MDRAD (A0) and its ablations A1-A11, 10 seeds each.
# A1 (alpha=0), A2 (alpha=1), A8 (z-score fusion), A9 (alpha=0.25 / 0.75) and A10 (global rank) are
# scored inside the A0 run; A3-A7 and A11 need their own training (MDRAD only).
set -e
run() {  # name, extra flags (MDRAD only)
  python main.py --deep-baselines none --fig-dir "" --ckpt-dir "checkpoints_$1" --out-dir "results_$1" "${@:2}"
  python -m evaluation.far_curve --results "results_$1" --fig-dir ""
  python -m evaluation.hi_metrics --results "results_$1" --fig-dir ""
}
# A0 (+ A1, A2, A8-A10) together with the 9 comparison models (their checkpoints in checkpoints_dl are
# reused), so that the main tables, the lead-FAR curve and the key-wise wins come from one directory
python main.py --ckpt-dir checkpoints_mdrad --out-dir results_mdrad
python -m evaluation.far_curve --results results_mdrad
python -m evaluation.hi_metrics --results results_mdrad
run abl_nomem    --use-memory false                         # A3 no memory module
run abl_nosgat   --use-spatial-gat false                    # A4 no spatial GAT
run abl_notgat   --temporal-gat false                       # A5 no temporal GAT
run abl_reconly  --use-fb-heads false --use-distill false   # A6 reconstruction head only
run abl_nodist   --use-distill false                        # A7 no distillation head
run abl_t10      --window 10                                # A11 input window T=10 (10-min process cycle)
python -m evaluation.ablation --a0 results_mdrad --variants \
  A3=results_abl_nomem A4=results_abl_nosgat A5=results_abl_notgat A6=results_abl_reconly \
  A7=results_abl_nodist A11=results_abl_t10
python -m evaluation.robustness --results results_mdrad     # experiment 6 incl. MDRAD
