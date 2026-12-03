"""Sliding windows that never cross run boundaries.

An *anchor* t is the last index of the window X_t = [x_{t-T+1}, ..., x_t].
Each anchor also carries
  * x_prev = x_{t-T}  -> target of the backward head (the point just before the window,
                          so the target is not part of the input)
  * x_next = x_{t+1}  -> target of the forward head (absent at the last point of a run)
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from data.preprocess import PumpData, SEG_TRAIN, SEG_VAL


def all_anchors(data: PumpData, T: int) -> np.ndarray:
    """Every t with t - T >= run start (so that x_{t-T} exists)."""
    out = []
    for s, e in data.run_bounds.values():
        out.extend(range(s + T, e))
    return np.asarray(out, dtype=int)


def has_next(data: PumpData, anchors: np.ndarray) -> np.ndarray:
    nxt = np.minimum(anchors + 1, len(data.run) - 1)
    return (anchors + 1 < len(data.run)) & (data.run[nxt] == data.run[anchors])


def train_anchors(data: PumpData, T: int) -> np.ndarray:
    """Anchors whose whole support x_{t-T} .. x_{t+1} lies in the train segment."""
    a = all_anchors(data, T)
    a = a[has_next(data, a)]
    ok = np.ones(len(a), dtype=bool)
    for off in range(-T, 2):
        ok &= data.seg[a + off] == SEG_TRAIN
    return a[ok]


def val_anchors(data: PumpData, T: int) -> np.ndarray:
    """Anchors with x_t and x_{t+1} in the validation segment (history may come from train)."""
    a = all_anchors(data, T)
    a = a[has_next(data, a)]
    return a[(data.seg[a] == SEG_VAL) & (data.seg[a + 1] == SEG_VAL)]


def windows(xbar: np.ndarray, anchors: np.ndarray, T: int) -> np.ndarray:
    idx = anchors[:, None] + np.arange(-T + 1, 1)[None, :]
    return xbar[idx]                                    # (A, T, D)


class AnchorDataset(Dataset):
    def __init__(self, data: PumpData, xbar: np.ndarray, anchors: np.ndarray, T: int,
                 s_stat: np.ndarray | None = None):
        self.anchors = anchors
        self.x = torch.from_numpy(windows(xbar, anchors, T))
        self.x_prev = torch.from_numpy(xbar[anchors - T])
        nxt_ok = has_next(data, anchors)
        nxt = xbar[np.minimum(anchors + 1, len(xbar) - 1)].copy()
        nxt[~nxt_ok] = 0.0
        self.x_next = torch.from_numpy(nxt)
        self.has_next = torch.from_numpy(nxt_ok.astype(np.float32))
        s = np.zeros(len(anchors), np.float32) if s_stat is None else s_stat.astype(np.float32)
        self.s_stat = torch.from_numpy(s)

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, i: int) -> dict:
        return {"x": self.x[i], "x_prev": self.x_prev[i], "x_next": self.x_next[i],
                "has_next": self.has_next[i], "s_stat": self.s_stat[i]}
