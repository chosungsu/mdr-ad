# MDR-AD: Multi-Stream Deep Residual Anomaly Detection

MDR-AD is an unsupervised anomaly detection framework for multivariate time-series sensor data, designed for predictive maintenance in industrial equipment.

The name reflects three key design axes:

| Component | Meaning |
|-----------|---------|
| **M**ulti-Stream | Three parallel feature extraction streams — global (transformer), local (ResNet), and correlational (attribute matrix) |
| **D**eep **R**esidual | ResNet-based local encoder captures fine-grained temporal patterns via residual learning |
| **A**nomaly **D**etection | Unsupervised scoring via reconstruction error + latent discrepancy |

The framework implements and compares **three models**:

- **MDRAD** — The proposed multi-stream fusion model combining TCAD and MSCVAE insights
- **MSCVAE** — Multi-Stream Convolutional VAE with temporal ConvLSTM for attribute matrix reconstruction
- **TCAD** — Temporal Convolutional Anomaly Detector with global/local encoder branches

## Introduction

Industrial sensor data exhibits complex temporal dependencies and inter-channel correlations. Traditional single-stream models (pure Transformer, pure CNN, or pure VAE) struggle to capture both **global temporal context** and **local pattern anomalies** simultaneously.

MDR-AD addresses this by:

1. **Global stream**: Transformer encoder capturing long-range temporal dependencies
2. **Local stream**: ResNet-1D capturing short-term pattern deviations
3. **Correlation stream**: Attribute matrix (outer product) encoding inter-sensor relationships via VAE-style reconstruction

Anomaly scores are computed per sliding window and classified into **Normal / Warning / Danger** using a **2-component Gaussian Mixture Model (GMM)**, which automatically learns the decision boundary from the score distribution.

## Getting Started

### Requirements

- Python 3.10+
- PyTorch ≥ 2.0
- NumPy, Matplotlib, scikit-learn

Install dependencies:

```bash
pip install torch numpy matplotlib scikit-learn
```

### Quick Start

Train and evaluate all three models:

```bash
# Train + Evaluate
bash run.sh

# Or step-by-step
python main.py --model mdrad  --mode all --epochs 100
python main.py --model mscvae --mode all --epochs 100
python main.py --model tcad   --mode all --epochs 100
```

Evaluate only with pre-trained checkpoints:

```bash
python main.py --model mdrad  --mode eval
python main.py --model mscvae --mode eval
python main.py --model tcad   --mode eval
```

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `mdrad` | Model type: `mdrad`, `mscvae`, `tcad` |
| `--mode` | `all` | Run mode: `train`, `eval`, `all` |
| `--epochs` | `100` | Number of training epochs |
| `--batch-size` | `64` | Batch size |
| `--seq-len` | `50` | Sliding window length |
| `--stride` | `1` | Window stride |
| `--data-path` | `data/sensor_data_rms2_fixed.csv` | CSV data path |
| `--model-path` | `model/saved/{model}_model.pt` | Checkpoint path |

## Dataset

The dataset consists of multivariate sensor readings from industrial equipment, recorded as time-series CSV data.

**Columns**: `key, Pressure, Power1, Power2, Vibration_Peak1, Vibration_RMS1, Vibration_Peak2, Vibration_RMS2`

| Column | Description |
|--------|-------------|
| `key` | Operation phase label (1–6), changes at equipment state transitions |
| `Pressure` | Hydraulic / pneumatic pressure |
| `Power1, Power2` | Dual-channel power consumption |
| `Vibration_Peak1, Vibration_RMS1` | Peak & RMS vibration (channel 1) |
| `Vibration_Peak2, Vibration_RMS2` | Peak & RMS vibration (channel 2) |

**Data preprocessing**:
- The `key` column is excluded from training (used only for evaluation & visualization)
- All sensor channels are z-score normalized
- Data is segmented into sliding windows of length `seq_len` with configurable `stride`

> **⚠️ Security Notice**: The actual sensor data file (`sensor_data_rms2_fixed.csv`) is proprietary and cannot be publicly shared. The repository includes a dummy sample for structural reference only. The results reported here are based on the original proprietary dataset.

**Dataset statistics**:
- Total timesteps: 1,764 (approx. 29.4 hours at 1 sample/sec)
- Key transitions: 5 (1→2, 2→3, 3→4, 4→5, 5→6)
- Sliding windows (seq_len=50, stride=1): 1,715 sequences
- Input dimension: 7 sensor channels

## Checkpoints

Pre-trained checkpoints are saved to `model/saved/`:

```bash
model/saved/
├── mdrad_model.pt    # 12 MB
├── mscvae_model.pt   # 6 MB
└── tcad_model.pt     # 10 MB
```

Each checkpoint stores:
- `model_state_dict` — Trained weights
- `model_type` — Model identifier
- All model hyperparameters (`seq_len`, `d_model`, `transformer_layers`, etc.)
- Model-specific params (`alpha_corr`, `beta_disc` for MDRAD; `latent_dim`, `lstm_hidden` for MSCVAE)

## Results

All results measured with **ignore_window = 90 minutes** (detections >90 min before key change are discarded as non-actionable). Thresholds computed via **2-component GMM** on anomaly scores.

### Anomaly Score Thresholds

| Model | Warning (GMM boundary) | Danger (GMM anomaly μ) | Normal | Warning | Danger |
|-------|----------------------|----------------------|--------|---------|--------|
| **MDRAD** | 0.304 | 0.743 | 84.8% | 6.9% | 8.3% |
| **MSCVAE** | 0.344 | 6.535 | 80.2% | 10.3% | 9.5% |
| **TCAD** | 0.016 | 0.024 | 78.7% | 9.7% | 11.7% |

### Early Detection Lead Time (minutes before key change)

| Model | Key Transition | Warning (mean±std) | Danger (mean±std) |
|-------|---------------|-------------------|-------------------|
| **MDRAD** | 1→2 | 28 min | 10 min |
| | 2→3 | 28 min | 22 min |
| | 3→4 | 25 min | 21 min |
| | 4→5 | 26 min | 23 min |
| | 5→6 | 28 min | 23 min |
| | **Average** | **27.0 min** | **19.8 min** |
| **MSCVAE** | 1→2 | 38 min | 26 min |
| | 2→3 | 37 min | 25 min |
| | 3→4 | 37 min | — |
| | 4→5 | 33 min | 27 min |
| | 5→6 | 46 min | — |
| | **Average** | **38.2 min** | **26.0 min** |
| **TCAD** | 1→2 | 47 min | 30 min |
| | 2→3 | 46 min | 31 min |
| | 3→4 | 45 min | 28 min |
| | 4→5 | 44 min | 28 min |
| | 5→6 | 45 min | 27 min |
| | **Average** | **45.4 min** | **28.8 min** |

### Key Observations

- **MDRAD** provides the most **consistent** early detection across all transitions (25–28 min warning)
- **TCAD** detects earliest on average (45 min warning) but has the highest false-positive rate (11.7% danger)
- **MSCVAE** misses danger detection for some transitions (3→4, 5→6), suggesting its VAE reconstruction is less sensitive to late-stage anomalies
- All models successfully detect anomalies **before** the key-change event, demonstrating practical predictive maintenance capability

### Visualization Samples

Results plots are saved to `src/img/` after each evaluation run:

- `{model}_anomaly_scores.png` — Full timeline with thresholds
- `{model}_early_detection.png` — Per-transition lead time bar chart