"""3.5 Statistical branch: Isolation Forest + One-Class SVM on flattened windows (T*D dims)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM


class StatBranch:
    def __init__(self, n_estimators: int = 100, max_samples: int = 256, nu: float = 0.05, seed: int = 0):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.nu = nu
        self.seed = seed

    @staticmethod
    def _flat(w: np.ndarray) -> np.ndarray:
        return w.reshape(len(w), -1)

    def _raw(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # sklearn's score_samples is the negated Eq. (2) score 2^{-E[h(x)]/c(n)}
        s_if = -self.iforest.score_samples(X)
        # signed distance to the Eq. (3) boundary; larger = more anomalous
        s_oc = -self.ocsvm.decision_function(X)
        return s_if, s_oc

    def fit(self, train_windows: np.ndarray) -> "StatBranch":
        X = self._flat(train_windows)
        self.iforest = IsolationForest(n_estimators=self.n_estimators,
                                       max_samples=min(self.max_samples, len(X)),
                                       random_state=self.seed).fit(X)
        self.gamma = 1.0 / float(X.var())            # gamma = 1 / variance of train windows
        self.ocsvm = OneClassSVM(kernel="rbf", gamma=self.gamma, nu=self.nu).fit(X)
        s_if, s_oc = self._raw(X)
        self.lo = np.array([s_if.min(), s_oc.min()])
        self.hi = np.array([s_if.max(), s_oc.max()])
        return self

    def components(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Min-max normalised (train min/max) and clipped to [0, 1]."""
        raw = np.stack(self._raw(self._flat(w)), axis=1)
        norm = (raw - self.lo) / np.maximum(self.hi - self.lo, 1e-12)
        norm = np.clip(norm, 0.0, 1.0)
        return norm[:, 0], norm[:, 1]

    def score(self, w: np.ndarray) -> np.ndarray:
        s_if, s_oc = self.components(w)
        return 0.5 * (s_if + s_oc)                   # s_stat
