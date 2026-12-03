# MDRAD: Multi-task Deep Representation Learning for Early Anomaly Detection

Implementation of Section 3 (Method) of *"MDRAD: A Multi-task Deep Representation Learning Framework
for Early Anomaly Detection in Semiconductor Pump Systems"*.

The previous multi-stream implementation (TCAD / MSCVAE / old MDRAD) is no longer tracked here;
it is available in the initial commit `33d3d8b`.

## Quick start

```bash
pip install -r requirements.txt
python main.py                              # 5 seeds, train + evaluate (~1 min/seed on CPU)
python main.py --seeds 0 --epochs 20        # quick run
python main.py --eval-only true             # re-score saved checkpoints
python main.py --help                       # every hyperparameter of config.py is a flag
```

Outputs: `results/summary.json` (mean / std over seeds), `results/seed*/metrics.json`,
`results/seed*/*_runs.png` (score per run), `results/setup.json` (scaler, correlation matrix,
graph), checkpoints in `checkpoints/`.

## Paper section -> code

| Section | What | Where |
|---|---|---|
| 3.2 | 6 runs, group A = runs 1-4, B = 5-6; chronological train/val/test split inside each run | `data/preprocess.py::load_pump_csv` |
| 3.3 | Group-wise median/IQR scaling with train statistics (Eq. 1), T = 5, stride 1 | `GroupRobustScaler`, `data/dataset.py` |
| 3.5 | Isolation Forest (100 trees, 256 samples) + OC-SVM (RBF, nu = 0.05, gamma = 1/Var); min-max to [0,1] on train; s_stat = mean | `model/stat_branch.py` |
| 3.6 | Shared Bi-LSTM + self-attention per sensor (d = 32, 2 heads) | `model/encoder.py::SensorTemporalEncoder` |
| 3.6 | Correlation graph \|r\| > 0.3 (Eq. 4) + GAT | `correlation_adjacency`, `SensorGAT` |
| 3.6 | Memory, N = 16 (Eqs. 5-6), entropy L_ent | `MemoryModule` |
| 3.6 | VAE reconstruction, forward / backward forecast, distillation heads (Eqs. 7-10) | `model/heads.py`, `model/mdrad.py` |
| 3.6 | Discriminator (Eq. 11) | `model/heads.py::Discriminator` |
| 3.7 | Task losses (Eqs. 12-16), generator loss (Eq. 17), D-then-G alternation | `training/losses.py`, `training/trainer.py` |
| 3.7 | MGDA-UB task weights, once per epoch, w.r.t. the shared representation Z | `training/mgda.py` |
| 3.8 | Group-wise error standardisation (Eq. 18), max over channels (Eq. 19), alpha-mix (Eq. 20), causal 3-MA, 0.99 val quantile | `scoring/scorer.py` |
| 3.9 | Labels = last 5 points per run (30 total), recall, lead time (Eq. 21), false-alarm rate | `evaluation/protocol.py` |
| 3.10 | Adam 1e-3 / 1e-4, batch 64, max 200 epochs, patience 20, 5 seeds | `config.py`, `training/trainer.py` |
| — | Fixed sensor-threshold rule baseline, IF-only, OC-SVM-only | `baselines/rule_threshold.py`, `main.py` |

## Choices the paper leaves open (all configurable)

| Item | Choice here | Flag |
|---|---|---|
| Split ratios | 60 / 20 / 20 per run, chronological | `--split` |
| Backward target | **x_{t-T}** (just before the window). Eq. 9 says x_{t-T+1}, which is the first row of the input itself | — |
| Forward error at time t | (x_t − F(Z_{t-1}))², so the score at t uses no future data | — |
| Smoothing | Causal (trailing) 3-sample mean, reset at run boundaries | `--smooth` |
| Alert definition | Smoothed score above the threshold for **3 consecutive minutes** (applied to every method); `1` = first exceedance | `--alarm-persist` |
| Memory similarity | cosine / temperature 0.1 | `--mem-temperature` |
| Per-sensor pooling of h_{t,d} | mean over the window | — |
| VAE latent / head width | 32 / 128 | `--vae-latent`, `--head-hidden` |
| MGDA gradient normalisation | **l2**. With raw gradients (`none`) lambda collapses to ≈[0, 0, 0, 4] on the distillation task and L_rec diverges | `--mgda-norm` |
| Mixing s_stat and s_deep | As written (`none`); `val_minmax` rescales s_deep first | `--deep-scale` |
| Rule baseline | max_d \|x̄_{t,d}\| through the same smoothing + 0.99 val quantile, so both use the same false-alarm budget | — |
| Early-stopping loss | unweighted sum of the 4 task losses on validation windows | — |
| False-alarm rate | over test label-0 points, also split into "degradation window" (30 points before the labels) and before it | `--degradation-window` |

## Not implemented yet

- OmniAnomaly / Anomaly Transformer baselines (Section 4).
- Silhouette / Separation / Temporal scores (Table 1): the paper does not define how they are computed.

## Dataset

`data/sensor_data_rms2_fixed.csv` (proprietary, not in git): columns
`key, Pressure, Power1, Power2, Vibration_Peak1, Vibration_RMS1, Vibration_Peak2, Vibration_RMS2`.
`key` is the run id (1-6; 330 / 300 / 308 / 326 / 250 / 250 points, 1-minute sampling).
