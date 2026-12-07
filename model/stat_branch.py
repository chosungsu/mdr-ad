"""3.5 Statistical branch on flattened windows (T*D dims).

Detectors are chosen with `models` (any of "iforest", "ocsvm", "lof"); the paper uses
IF + OC-SVM. Each raw score is min-max normalised with its train min/max, and s_stat is the mean.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

ALL_MODELS = ("iforest", "ocsvm", "lof")


class StatBranch:
    def __init__(self, n_estimators: int = 100, max_samples: int = 256, nu: float = 0.05, seed: int = 0,
                 models: tuple[str, ...] = ("iforest", "ocsvm"), lof_neighbors: int = 20):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.nu = nu
        self.seed = seed
        self.models = tuple(models)
        self.lof_neighbors = lof_neighbors

    @staticmethod
    def _flat(w: np.ndarray) -> np.ndarray:
        return w.reshape(len(w), -1)

    def _raw_one(self, name: str, X: np.ndarray) -> np.ndarray:
        if name == "iforest":                       # negated sklearn score = Eq. (2) score
            return -self.iforest.score_samples(X)
        if name == "ocsvm":                         # signed distance to the Eq. (3) boundary
            return -self.ocsvm.decision_function(X)
        if name == "lof":                           # local outlier factor (about 1 = normal)
            return -self.lof.score_samples(X)
        raise ValueError(name)

    def fit(self, train_windows: np.ndarray) -> "StatBranch":
        X = self._flat(train_windows)
        if "iforest" in self.models:
            self.iforest = IsolationForest(n_estimators=self.n_estimators,
                                           max_samples=min(self.max_samples, len(X)),
                                           random_state=self.seed).fit(X)
        if "ocsvm" in self.models:
            self.gamma = 1.0 / float(X.var())        # gamma = 1 / variance of train windows
            self.ocsvm = OneClassSVM(kernel="rbf", gamma=self.gamma, nu=self.nu).fit(X)
        if "lof" in self.models:
            self.lof = LocalOutlierFactor(n_neighbors=self.lof_neighbors, novelty=True).fit(X)
        raw = self.raw_all(X)
        self.lo, self.hi = raw.min(0), raw.max(0)
        return self

    def raw_all(self, X: np.ndarray) -> np.ndarray:
        return np.stack([self._raw_one(m, X) for m in self._models()], axis=1)

    def _models(self) -> tuple[str, ...]:
        return getattr(self, "models", ("iforest", "ocsvm"))      # pickles from before `models`

    def normalised(self, w: np.ndarray, clip: bool = True) -> dict[str, np.ndarray]:
        """Per detector, min-max normalised with train min/max. clip=True cuts to [0, 1]
        (distillation target); clip=False keeps values above the train maximum (scoring)."""
        norm = (self.raw_all(self._flat(w)) - self.lo) / np.maximum(self.hi - self.lo, 1e-12)
        if clip:
            norm = np.clip(norm, 0.0, 1.0)
        return {m: norm[:, i] for i, m in enumerate(self._models())}

    def components(self, w: np.ndarray, clip: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """(s_if, s_oc) of an IF + OC-SVM branch, kept for the standalone baselines."""
        n = self.normalised(w, clip)
        return n["iforest"], n["ocsvm"]

    def score(self, w: np.ndarray, clip: bool = True) -> np.ndarray:
        return np.mean(list(self.normalised(w, clip).values()), axis=0)   # s_stat
