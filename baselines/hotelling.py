"""Hotelling's T^2 baseline (paper Section 3.5, "Hotelling's T^2").

For each group g (A = runs 1-4, B = runs 5-6) the mean vector mu_g and covariance Sigma_g are
estimated on the train segment of the preprocessed data x_bar (Eq. 1). The score at time t is

    T^2_t = (x_bar_t - mu_g)^T Sigma_g^{-1} (x_bar_t - mu_g).

It then goes through the same causal 3-MA, val q0.95 / q0.99 thresholds and 3-minute alert rule
as every other method.
"""
from __future__ import annotations

import numpy as np

from data.preprocess import SEG_TRAIN, PumpData


class HotellingT2:
    def __init__(self, ridge: float = 1e-6):
        self.ridge = ridge          # relative ridge on the diagonal, for a near-singular Sigma
        self.mu: dict[int, np.ndarray] = {}
        self.prec: dict[int, np.ndarray] = {}

    def fit(self, xbar: np.ndarray, data: PumpData) -> "HotellingT2":
        for g in np.unique(data.group):
            m = (data.group == g) & (data.seg == SEG_TRAIN)
            x = xbar[m]
            cov = np.cov(x, rowvar=False)
            cov += self.ridge * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
            self.mu[int(g)] = x.mean(axis=0)
            self.prec[int(g)] = np.linalg.inv(cov)
        return self

    def score(self, xbar: np.ndarray, data: PumpData, times: np.ndarray) -> np.ndarray:
        out = np.empty(len(times))
        groups = data.group[times]
        for g, mu in self.mu.items():
            m = groups == g
            diff = xbar[times[m]] - mu
            out[m] = np.einsum("ij,jk,ik->i", diff, self.prec[g], diff)
        return out
