# MDRAD: Multi-task Deep Representation Learning for Early Anomaly Detection

Implementation of Section 3 (Method) of *"MDRAD: A Multi-task Deep Representation Learning Framework
for Early Anomaly Detection in Semiconductor Pump Systems"*.

The previous multi-stream implementation (TCAD / MSCVAE / old MDRAD) is no longer tracked here;
it is available in the initial commit `33d3d8b`.

## Quick start

```bash
pip install -r requirements.txt
python main.py                              # 10 seeds, train + evaluate
python main.py --reuse-ckpt true            # load existing checkpoints, train only missing seeds
python main.py --seeds 0 --epochs 20        # quick run
python main.py --eval-only true             # re-score saved checkpoints
python main.py --run-mdrad false            # comparison models only (10 seeds), no MDRAD
python main.py --ckpt-dir checkpoints_mdrad --out-dir results_mdrad_v3   # MDRAD v3 (default): MemAAE slow path + v2 fast path, validation ranks, no cross-fitting, 10 seeds
python -m evaluation.far_curve --results results_mdrad_v3     # T3 incl. MDRAD v3, T3b variants, T3c paired per-seed differences, F12 (fused + unbounded HI)
python -m evaluation.hi_metrics --results results_mdrad_v3    # HI metrics; MDRAD HI = mdrad_hi (rank scores: prognosability n/a)
python -m evaluation.score_props --results results_mdrad_v3 --extra results_mdrad:mdrad_valcal_a1:"v2 slow path"   # slow-path score properties
python main.py --ckpt-dir checkpoints_mdrad --out-dir results_mdrad --mdrad-version v2   # MDRAD v2 (slow 60-min path + fast 5-min path + cross-fitted rank fusion) with the 9 comparison models, 10 seeds
python -m evaluation.far_curve --results results_mdrad        # T3 incl. MDRAD v2, T3b v2 variants (V1-V6, V11, V12), F12 mdrad_detection_far1_seed0.png
bash run_ablation.sh                        # experiment 4: MDRAD A0 (+A1, A2, A8-A10) with the comparison models, ablations A3-A7, A11; T5 / F6
python main.py --help                       # every hyperparameter of config.py is a flag
python -m evaluation.drift_onset                              # T1: data reference points per key (2σ: 10-min mean |z| > 2, 3σ: 3-min mean |z| > 3, 10 min in a row) and stop levels
python -m evaluation.causal_check --results results_baselines # experiment 2: whole-series vs per-segment scoring, start alerts, jump at 70 %
python -m evaluation.alarm_policy --results results_baselines # experiment 3: level / rise / long-window relative / 2nd-difference alert policies at equal FAR
python -m evaluation.far_curve --results results_baselines    # main (T3, T5, F1, F3, F9-F11): first-alert judgement (false alarm / very early / detected / missed), delay to 2σ/3σ, lead before the manager's stop, FAR_clean (before 2σ) at FAR 1/5 %
python -m evaluation.robustness --results results_baselines   # experiment 6: FAR 5 % ranking, POT thresholds, 2σ rule and persistence sensitivity
python -m evaluation.hi_metrics --results results_baselines   # label-free HI quality: monotonicity, Mann-Kendall tau, trendability, prognosability, MI(HI, time to end)
python -m evaluation.ablation --a0 results_mdrad --variants A3=results_abl_nomem ...   # T5 / F6
```

Outputs: `results/summary.json` (mean / std over seeds), `results/seed*/metrics.json`,
`results/seed*/*_runs.png` (score per run), `results/setup.json` (scaler, correlation matrix,
graph), checkpoints in `checkpoints/`.

Whole-timeline figures (all keys back to back, warning = val q95, alert = val q99, first alert per
key marked) for the first seed are written to `paper/figs/`, one per method:
`timeline_split56-14-30_seed0_{hotelling_t2,lof,isolation_forest,mad_gan,tadgan,mtad_gat,mgadn,memaae,lstm_ed,mdrad}.png` (`--fig-dir`).

## Paper section -> code

| Section | What | Where |
|---|---|---|
| 3.2 | 6 runs, group A = runs 1-4, B = 5-6; chronological train/val/test split inside each run | `data/preprocess.py::load_pump_csv` |
| 3.3 | Group-wise median/IQR scaling with train statistics (Eq. 1), T = 5, stride 1 | `GroupRobustScaler`, `data/dataset.py` |
| 3.5 | Statistical branch on flattened windows; min-max on train; s_stat = mean. Paper: Isolation Forest (100 trees, 256 samples) + OC-SVM (RBF, nu = 0.05, gamma = 1/Var). **Default now Isolation Forest + LOF** (`--stat-models iforest lof`; OC-SVM only in ablations) | `model/stat_branch.py` (`--stat-models`) |
| 3.6 | Shared Bi-LSTM + self-attention per sensor (d = 32, 2 heads) | `model/encoder.py::SensorTemporalEncoder` |
| 3.6 | Correlation graph \|r\| > 0.3 (Eq. 4) + GAT | `correlation_adjacency`, `SensorGAT` |
| 3.6 (ext.) | Time-oriented GAT over the T steps of each sensor (after MTAD-GAT), concatenated with the sensor GAT: g = [g_s; g_t] | `TemporalGAT` (`--temporal-gat`) |
| 3.6 | Memory, N = 16 (Eqs. 5-6), entropy L_ent | `MemoryModule` |
| 3.6 | VAE reconstruction, forward / backward forecast, distillation heads (Eqs. 7-10) | `model/heads.py`, `model/mdrad.py` |
| 3.6 | Discriminator (Eq. 11) | `model/heads.py::Discriminator` |
| 3.7 | Task losses (Eqs. 12-16), generator loss (Eq. 17), D-then-G alternation | `training/losses.py`, `training/trainer.py` |
| 3.7 (ext.) | L1 sparsity on Z, β·mean\|z\| (after FuSAGNet) | `training/trainer.py` (`--beta-sparse`) |
| 3.7 | MGDA-UB task weights, once per epoch, w.r.t. the shared representation Z | `training/mgda.py` |
| 3.8 | Group-wise error standardisation (Eq. 18), max over channels (Eq. 19), alpha-mix (Eq. 20), causal 3-MA, 0.99 val quantile | `scoring/scorer.py` |
| 3.9 | Labels = last 5 points per run (30 total), recall, lead time (Eq. 21), false-alarm rate | `evaluation/protocol.py` |
| 3.10 | Adam 1e-3 / 1e-4, batch 64, max 200 epochs, patience 20, 5 seeds | `config.py`, `training/trainer.py` |
| — | LOF baseline (k = 20, novelty mode), fitted per group on train x̄ | `baselines/lof.py` |
| — | Isolation Forest baseline (same windows as the statistical branch) | `main.py` |
| — | Adversarial generative models, ported from the repositories: MAD-GAN (LiDan456/MAD-GANs, TF1 -> PyTorch; window 30, discriminator score, 100 epochs) and TadGAN (sintel-dev/Orion, Keras -> PyTorch; window 100, critic x reconstruction (DTW) score, 35 epochs). Both train the repository epoch count and keep the last state | `baselines/official_ports.py` |
| — | Multi-task models: MTAD-GAT (ML4ITS re-implementation; no official code), MGADN and MemAAE (from the papers; no public code). Windows 100 / 5 / 32, at least the repository epochs, then early stopping on val | `baselines/official_ports.py`, `baselines/paper_models.py`, `baselines/deep_models.py` |
| — | PHM baseline LSTM-ED (Malhotra et al. 2016; DeepADoTS implementation, no official code): reverse-order LSTM encoder-decoder, hidden 5, window 30, 10 epochs, Gaussian on the reconstruction errors of 25 % held-out train windows, score = -log pdf of the last-step error | `baselines/official_ports.py` |
| — | Rule baseline: Hotelling's T² (group-wise mean / covariance) | `baselines/hotelling.py` |
| — | Early-detection metrics: lead time at validation false-alarm budgets 5 / 1 / 0 % (`lead_q0.95/0.99/1`), alert coverage after the first alert, point-wise F1 and point-adjusted F1 (benchmark convention, reference only) | `evaluation/protocol.py`, `main.py` (`--lead-qs`) |

## Choices the paper leaves open (all configurable)

| Item | Choice here | Flag |
|---|---|---|
| Split ratios | 56 / 14 / 30 per key (run), chronological: first 70 % = training span (its last fifth, 56-70 %, held out as validation for thresholds, early stopping and the rank reference), last 30 % = evaluation | `--split` |
| Restart transient | first 30 min after each restart kept for training, left out of validation-normal statistics | `--normal-exclude-first` |
| Backward target | **x_{t-T}** (just before the window). Eq. 9 says x_{t-T+1}, which is the first row of the input itself | — |
| Forward error at time t | (x_t − F(Z_{t-1}))², so the score at t uses no future data | — |
| Smoothing | Causal (trailing) 3-sample mean, reset at run boundaries | `--smooth` |
| Alert definition | Smoothed score above the threshold for **10 consecutive minutes**, every method. Lead times under 3 minutes are also stored (`lead_q*_p3`) | `--alarm-persist` |
| Memory similarity | cosine / temperature 0.1 | `--mem-temperature` |
| Per-sensor pooling of h_{t,d} | mean over the window | — |
| VAE latent / head width | 32 / 128 | `--vae-latent`, `--head-hidden` |
| MGDA gradient normalisation | **l2**. With raw gradients (`none`) lambda collapses to ≈[0, 0, 0, 4] on the distillation task and L_rec diverges | `--mgda-norm` |
| Mixing s_stat and s_deep | **rank**: alpha-mix of group-wise validation percentile ranks, so both branches are on the same [0,1] scale. `linear` = Eq. 20 on raw scores (s_deep dominates) | `--fusion` |
| IF / OC-SVM scores at scoring time | **not clipped** (train min-max only). Clipping to [0,1] puts the validation q0.99 at 1.0 and blocks alerts; the distillation target is still clipped | `--stat-clip` |
| LOF baseline | per-time-step x̄_t (not the window), one model per group; same smoothing, val q0.95 / q0.99 and 3-minute alert as MDRAD | `--lof-neighbors` |
| Early-stopping loss | unweighted sum of the 4 task losses on validation windows | — |
| False-alarm rate | over test label-0 points, also split into "degradation window" (30 points before the labels) and before it | `--degradation-window` |

## Not implemented yet

- Silhouette / Separation / Temporal scores (Table 1): the paper does not define how they are computed.

## Dataset

`data/sensor_data_rms2_fixed.csv` (proprietary, not in git): columns
`key, Pressure, Power1, Power2, Vibration_Peak1, Vibration_RMS1, Vibration_Peak2, Vibration_RMS2`.
`key` is the run id (1-6; 330 / 300 / 308 / 326 / 250 / 250 points, 1-minute sampling).
