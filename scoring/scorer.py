"""3.8 Inference and anomaly scoring.

All scores are causal: the score at time t only uses x_{<= t}.
  e_rec[t]  = per-channel mean squared reconstruction error over window X_t
  e_bwd[t]  = (x_{t-T} - B(Z_t))^2
  e_fwd[t]  = (x_t - F(Z_{t-1}))^2        <- forecast made one step earlier
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import AnchorDataset, all_anchors
from data.preprocess import PumpData, SEG_VAL

METRICS = ("rec", "fwd", "bwd")


@torch.no_grad()
def anchor_outputs(model, data: PumpData, xbar: np.ndarray, anchors: np.ndarray, T: int, device,
                   batch_size: int = 256) -> dict[str, np.ndarray]:
    model.eval()
    ds = AnchorDataset(data, xbar, anchors, T)
    e_rec, e_bwd, fwd = [], [], []
    for batch in DataLoader(ds, batch_size=batch_size, shuffle=False):
        x = batch["x"].to(device)
        out = model(x)
        e_rec.append(((x - out["x_hat"]) ** 2).mean(1).cpu().numpy())
        e_bwd.append(((batch["x_prev"].to(device) - out["bwd"]) ** 2).cpu().numpy())
        fwd.append(out["fwd"].cpu().numpy())
    return {"rec": np.concatenate(e_rec), "bwd": np.concatenate(e_bwd), "fwd_pred": np.concatenate(fwd)}


def time_errors(data: PumpData, xbar: np.ndarray, T: int, outputs: dict, anchors: np.ndarray):
    """Assemble per-time error matrices. Scoring times t need anchors t and t-1."""
    pos = {int(t): i for i, t in enumerate(anchors)}
    times, i_cur, i_prev = [], [], []
    for s, e in data.run_bounds.values():
        for t in range(s + T + 1, e):
            times.append(t)
            i_cur.append(pos[t])
            i_prev.append(pos[t - 1])
    times, i_cur, i_prev = map(np.asarray, (times, i_cur, i_prev))
    errs = {
        "rec": outputs["rec"][i_cur],
        "bwd": outputs["bwd"][i_cur],
        "fwd": (xbar[times] - outputs["fwd_pred"][i_prev]) ** 2,
    }
    return times, errs, i_cur


class ErrorStandardizer:
    """Eq. (18): per metric m, group g, channel d -> (e - median) / IQR on validation times."""

    def fit(self, errs: dict, group: np.ndarray, val_mask: np.ndarray) -> "ErrorStandardizer":
        self.med, self.iqr = {}, {}
        n_groups = int(group.max()) + 1
        for m in METRICS:
            D = errs[m].shape[1]
            self.med[m] = np.zeros((n_groups, D))
            self.iqr[m] = np.ones((n_groups, D))
            for g in range(n_groups):
                e = errs[m][val_mask & (group == g)]
                if len(e) == 0:
                    raise ValueError(f"group {g} has no validation times")
                q25, q50, q75 = np.percentile(e, [25, 50, 75], axis=0)
                self.med[m][g] = q50
                self.iqr[m][g] = np.maximum(q75 - q25, 1e-8)
        return self

    def transform(self, errs: dict, group: np.ndarray) -> np.ndarray:
        return sum((errs[m] - self.med[m][group]) / self.iqr[m][group] for m in METRICS)


def causal_moving_average(s: np.ndarray, run: np.ndarray, k: int) -> np.ndarray:
    """Trailing k-sample mean, reset at every run boundary."""
    out = np.empty_like(s, dtype=float)
    for r in np.unique(run):
        idx = np.where(run == r)[0]
        c = np.cumsum(np.insert(s[idx].astype(float), 0, 0.0))
        n = np.arange(1, len(idx) + 1)
        lo = np.maximum(n - k, 0)
        out[idx] = (c[n] - c[lo]) / (n - lo)
    return out


def smooth_and_threshold(score: np.ndarray, times: np.ndarray, data: PumpData, k: int, q: float):
    """3-sample smoothing, then threshold = q-quantile of smoothed validation scores."""
    sm = causal_moving_average(score, data.run[times], k)
    thr = float(np.quantile(sm[data.seg[times] == SEG_VAL], q))
    return sm, thr


class DeepScorer:
    """Fits Eq. (18) on validation times and returns s_deep (Eq. 19) for all scoring times."""

    def __init__(self, deep_scale: str = "none"):
        self.deep_scale = deep_scale

    def fit_transform(self, data: PumpData, xbar: np.ndarray, T: int, outputs: dict, anchors: np.ndarray):
        times, errs, i_cur = time_errors(data, xbar, T, outputs, anchors)
        grp = data.group[times]
        val = data.seg[times] == SEG_VAL
        self.std = ErrorStandardizer().fit(errs, grp, val)
        e_tilde = self.std.transform(errs, grp)          # (n, D)
        s_deep = e_tilde.max(axis=1)                     # Eq. (19)
        if self.deep_scale == "val_minmax":
            lo, hi = s_deep[val].min(), s_deep[val].max()
            s_deep = (s_deep - lo) / max(hi - lo, 1e-12)
        return times, s_deep, e_tilde, i_cur


def combine(s_stat: np.ndarray, s_deep: np.ndarray, alpha: float) -> np.ndarray:
    return alpha * s_stat + (1 - alpha) * s_deep         # Eq. (20)


__all__ = ["anchor_outputs", "DeepScorer", "combine", "smooth_and_threshold", "all_anchors"]
