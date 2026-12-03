"""Loading, run-wise splitting (3.2) and group-wise robust scaling (3.3)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# 3.2: group A = runs 1-4, group B = runs 5-6 (decided by sensor configuration, not labels)
GROUP_OF_RUN = {1: 0, 2: 0, 3: 0, 4: 0, 5: 1, 6: 1}
GROUP_NAMES = ("A", "B")
SEG_TRAIN, SEG_VAL, SEG_TEST = 0, 1, 2
SEG_NAMES = ("train", "val", "test")


@dataclass
class PumpData:
    x: np.ndarray            # (N, D) raw sensor values
    run: np.ndarray          # (N,) run id (1..K)
    group: np.ndarray        # (N,) 0 = A, 1 = B
    seg: np.ndarray          # (N,) SEG_TRAIN / SEG_VAL / SEG_TEST
    label: np.ndarray        # (N,) 1 only on the last `label_last` points of each run
    channels: list[str]
    run_bounds: dict[int, tuple[int, int]]   # run -> [start, end)

    @property
    def n_channels(self) -> int:
        return self.x.shape[1]


def load_pump_csv(path: str, split=(0.6, 0.2, 0.2), label_last: int = 5) -> PumpData:
    with open(path, encoding="utf-8") as fh:
        header = fh.readline().strip().split(",")
    raw = np.loadtxt(path, delimiter=",", skiprows=1)
    run = raw[:, 0].astype(int)
    x = raw[:, 1:].astype(np.float32)
    n = len(run)

    bounds: dict[int, tuple[int, int]] = {}
    for k in np.unique(run):
        idx = np.where(run == k)[0]
        if idx[-1] - idx[0] + 1 != len(idx):
            raise ValueError(f"run {k} is not contiguous in {path}")
        if int(k) not in GROUP_OF_RUN:
            raise ValueError(f"run {k} has no group assignment (GROUP_OF_RUN)")
        bounds[int(k)] = (int(idx[0]), int(idx[-1]) + 1)

    seg = np.empty(n, dtype=int)
    label = np.zeros(n, dtype=int)
    group = np.array([GROUP_OF_RUN[int(k)] for k in run], dtype=int)
    for k, (s, e) in bounds.items():
        length = e - s
        a = s + int(round(length * split[0]))
        b = s + int(round(length * (split[0] + split[1])))
        seg[s:a], seg[a:b], seg[b:e] = SEG_TRAIN, SEG_VAL, SEG_TEST
        label[e - label_last:e] = 1
        if e - b < label_last:
            raise ValueError(f"run {k}: test segment shorter than the label region")

    return PumpData(x=x, run=run, group=group, seg=seg, label=label,
                    channels=header[1:], run_bounds=bounds)


class GroupRobustScaler:
    """Eq. (1): per group g and channel d, (x - med) / IQR with statistics from the train segment."""

    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.med: np.ndarray | None = None   # (G, D)
        self.iqr: np.ndarray | None = None

    def fit(self, x: np.ndarray, group: np.ndarray, mask: np.ndarray) -> "GroupRobustScaler":
        n_groups = int(group.max()) + 1
        self.med = np.zeros((n_groups, x.shape[1]), dtype=np.float32)
        self.iqr = np.ones((n_groups, x.shape[1]), dtype=np.float32)
        for g in range(n_groups):
            xs = x[mask & (group == g)]
            if len(xs) == 0:
                raise ValueError(f"group {g} has no training points")
            q25, q50, q75 = np.percentile(xs, [25, 50, 75], axis=0)
            iqr = q75 - q25
            # constant channels: fall back to std, then to 1
            iqr = np.where(iqr > self.eps, iqr, np.where(xs.std(0) > self.eps, xs.std(0), 1.0))
            self.med[g], self.iqr[g] = q50, iqr
        return self

    def transform(self, x: np.ndarray, group: np.ndarray) -> np.ndarray:
        return ((x - self.med[group]) / self.iqr[group]).astype(np.float32)

    def state(self) -> dict:
        return {"med": self.med, "iqr": self.iqr}

    @classmethod
    def from_state(cls, st: dict) -> "GroupRobustScaler":
        obj = cls()
        obj.med, obj.iqr = np.asarray(st["med"]), np.asarray(st["iqr"])
        return obj


def correlation_adjacency(xbar: np.ndarray, mask: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Eq. (4): A_ij = 1[i != j and |R_ij| > tau], R = Pearson correlation on the train segment."""
    r = np.corrcoef(xbar[mask].T)
    r = np.nan_to_num(r)
    adj = (np.abs(r) > tau) & ~np.eye(len(r), dtype=bool)
    return adj, r
