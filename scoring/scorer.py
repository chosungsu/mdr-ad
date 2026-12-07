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
from data.preprocess import PumpData, SEG_TEST, SEG_VAL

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


def scoring_times(data: PumpData, T: int) -> tuple[np.ndarray, np.ndarray]:
    """The scoring times of time_errors (t with anchors t and t-1) and their index in all_anchors,
    without a model."""
    times, i_cur, offset = [], [], 0
    for s, e in data.run_bounds.values():
        for t in range(s + T + 1, e):
            times.append(t)
            i_cur.append(offset + (t - s - T))
        offset += e - s - T
    return np.asarray(times), np.asarray(i_cur)


class ErrorStandardizer:
    """Eq. (18): per metric m, group g, channel d -> (e - median) / IQR on validation times."""

    def __init__(self, metrics=METRICS):
        self.metrics = tuple(metrics)

    def fit(self, errs: dict, group: np.ndarray, val_mask: np.ndarray) -> "ErrorStandardizer":
        self.med, self.iqr = {}, {}
        n_groups = int(group.max()) + 1
        for m in self.metrics:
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
        return sum((errs[m] - self.med[m][group]) / self.iqr[m][group] for m in self.metrics)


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

    def __init__(self, deep_scale: str = "none", metrics=METRICS, normal=None):
        self.deep_scale = deep_scale
        self.metrics = tuple(metrics)
        self.normal = normal                              # callable(times) -> validation-normal mask

    def fit_transform(self, data: PumpData, xbar: np.ndarray, T: int, outputs: dict, anchors: np.ndarray):
        times, errs, i_cur = time_errors(data, xbar, T, outputs, anchors)
        grp = data.group[times]
        val = self.normal(times) if self.normal else data.seg[times] == SEG_VAL
        self.std = ErrorStandardizer(self.metrics).fit(errs, grp, val)
        e_tilde = self.std.transform(errs, grp)          # (n, D)
        s_deep = e_tilde.max(axis=1)                     # Eq. (19)
        if self.deep_scale == "val_minmax":
            lo, hi = s_deep[val].min(), s_deep[val].max()
            s_deep = (s_deep - lo) / max(hi - lo, 1e-12)
        return times, s_deep, e_tilde, i_cur


def combine(s_stat: np.ndarray, s_deep: np.ndarray, alpha: float) -> np.ndarray:
    return alpha * s_stat + (1 - alpha) * s_deep         # Eq. (20)


def normal_val_mask(times: np.ndarray, data: PumpData, exclude_last: int = 0, exclude_first: int = 0) -> np.ndarray:
    """Validation-normal times: validation segment minus the last `exclude_last` minutes (possible
    degradation) and the first `exclude_first` minutes (restart transient) of each run."""
    b = np.array([data.run_bounds[int(r)] for r in data.run[times]])
    return (data.seg[times] == SEG_VAL) & (times < b[:, 1] - exclude_last) & (times >= b[:, 0] + exclude_first)


def n_normal_excluded(data: PumpData, exclude_last: int) -> int:
    """Train / validation minutes that fall in the last `exclude_last` minutes of a run."""
    n = 0
    for s, e in data.run_bounds.values():
        n += int((data.seg[max(s, e - exclude_last):e] != SEG_TEST).sum())
    return n


def val_percentile_rank(score: np.ndarray, times: np.ndarray, data: PumpData, by_group: bool = True,
                        exclude_last: int = 0, exclude_first: int = 0) -> np.ndarray:
    """Empirical CDF of the score among validation-normal times of the same group:
    r_t = #{validation scores of group g <= s_t} / N_val,g, in [0, 1]. by_group=False: one reference
    distribution over all groups (ablation A4)."""
    grp = data.group[times] if by_group else np.zeros(len(times), dtype=int)
    val = normal_val_mask(times, data, exclude_last, exclude_first)
    out = np.empty(len(score))
    for g in np.unique(grp):
        ref = np.sort(score[val & (grp == g)])
        m = grp == g
        out[m] = np.searchsorted(ref, score[m], side="right") / len(ref)
    return out


def val_zscore(score: np.ndarray, times: np.ndarray, data: PumpData, exclude_last: int = 0,
               exclude_first: int = 0) -> np.ndarray:
    """(s - mean) / std with the validation-normal times of the same group (ablation A3)."""
    grp = data.group[times]
    val = normal_val_mask(times, data, exclude_last, exclude_first)
    out = np.empty(len(score))
    for g in np.unique(grp):
        ref = score[val & (grp == g)]
        out[grp == g] = (score[grp == g] - ref.mean()) / max(ref.std(), 1e-12)
    return out


def fuse(s_stat: np.ndarray, s_deep: np.ndarray, alpha: float, times: np.ndarray, data: PumpData,
         method: str = "rank", exclude_last: int = 0, exclude_first: int = 0) -> np.ndarray:
    """Eq. (20) on: raw scores ("linear"), group-wise validation percentile ranks ("rank", MDRAD),
    group-wise validation z-scores ("zscore", A3), or ranks without groups ("rank_global", A4)."""
    if method == "linear":
        return combine(s_stat, s_deep, alpha)
    if method == "zscore":
        return combine(val_zscore(s_stat, times, data, exclude_last, exclude_first),
                       val_zscore(s_deep, times, data, exclude_last, exclude_first), alpha)
    if method not in ("rank", "rank_global"):
        raise ValueError(method)
    g = method == "rank"
    return combine(val_percentile_rank(s_stat, times, data, g, exclude_last, exclude_first),
                   val_percentile_rank(s_deep, times, data, g, exclude_last, exclude_first), alpha)


__all__ = ["anchor_outputs", "DeepScorer", "combine", "fuse", "val_percentile_rank",
           "smooth_and_threshold", "all_anchors"]
