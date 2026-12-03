"""Sensor fixed-threshold rule baseline (the abstract's comparison point).

The paper does not define it. Here: each channel is robust-scaled per group (Eq. 1); the rule
score at time t is max_d |x_bar_{t,d}|, i.e. "some sensor left its normal band". It then goes
through the same smoothing and 0.99-quantile-of-validation threshold as MDRAD, so both methods are
calibrated to the same validation false-alarm budget.
"""
from __future__ import annotations

import numpy as np


def rule_score(xbar: np.ndarray, times: np.ndarray) -> np.ndarray:
    return np.abs(xbar[times]).max(axis=1)
