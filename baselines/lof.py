"""Local Outlier Factor baseline (Breunig et al., 2000).

For each group g (A = runs 1-4, B = runs 5-6) a novelty-mode LOF with k neighbours is fitted on
the train segment of the preprocessed data x_bar (Eq. 1), one point per time step (D = 7).
The score is the LOF value -score_samples(x) (about 1 for normal points, larger = lower local
density than the neighbours). It then goes through the same causal 3-MA, val q0.95 / q0.99
thresholds and 3-minute alert rule as every other method.
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

from data.preprocess import SEG_TRAIN, PumpData


class LOFBaseline:
    def __init__(self, n_neighbors: int = 20):
        self.n_neighbors = n_neighbors
        self.models: dict[int, LocalOutlierFactor] = {}

    def fit(self, xbar: np.ndarray, data: PumpData) -> "LOFBaseline":
        for g in np.unique(data.group):
            m = (data.group == g) & (data.seg == SEG_TRAIN)
            self.models[int(g)] = LocalOutlierFactor(n_neighbors=self.n_neighbors,
                                                     novelty=True).fit(xbar[m])
        return self

    def score(self, xbar: np.ndarray, data: PumpData, times: np.ndarray) -> np.ndarray:
        out = np.empty(len(times))
        groups = data.group[times]
        for g, model in self.models.items():
            m = groups == g
            out[m] = -model.score_samples(xbar[times[m]])
        return out
