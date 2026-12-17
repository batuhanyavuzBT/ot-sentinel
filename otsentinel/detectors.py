"""Denetimsiz anomali dedektörleri. Arayüz: fit(X_normal) ; score(X) → yüksek = daha anormal."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor


def _subsample(X, n, seed):
    if len(X) <= n:
        return X
    return X[np.random.default_rng(seed).choice(len(X), n, replace=False)]


class ZScore:
    """Taban çizgisi: klasik limit alarmı (ham ve ortalama değerlerin en büyük |z| değeri)."""
    label = "Z-Score (taban)"

    def __init__(self, cols=(), **_):
        self.cols = list(cols)

    def fit(self, X):
        return self

    def score(self, X):
        return np.abs(X[:, self.cols]).max(axis=1)


class InvariantResidual:
    """Fiziksel tutarlılık dedektörü: en büyük 2 değişmez kalıntısının |z| ortalaması."""
    label = "Değişmez kalıntısı"

    def __init__(self, cols=(), **_):
        self.cols = list(cols)

    def fit(self, X):
        return self

    def score(self, X):
        A = np.abs(X[:, self.cols])
        k = min(2, A.shape[1])
        return np.sort(A, axis=1)[:, -k:].mean(axis=1)


class PCARecon:
    label = "PCA"

    def __init__(self, var=0.95, **_):
        self.m = PCA(n_components=var, svd_solver="full")

    def fit(self, X):
        self.m.fit(X)
        return self

    def score(self, X):
        return ((X - self.m.inverse_transform(self.m.transform(X))) ** 2).mean(axis=1)


class IForest:
    label = "Isolation Forest"

    def __init__(self, seed=0, **_):
        self.m = IsolationForest(n_estimators=200, max_samples=4096, random_state=seed, n_jobs=-1)

    def fit(self, X):
        self.m.fit(X)
        return self

    def score(self, X):
        return -self.m.score_samples(X)


class LOF:
    label = "LOF"

    def __init__(self, seed=0, max_train=20_000, **_):
        self.m = LocalOutlierFactor(n_neighbors=30, novelty=True, n_jobs=-1)
        self.seed, self.max_train = seed, max_train

    def fit(self, X):
        self.m.fit(_subsample(X, self.max_train, self.seed))
        return self

    def score(self, X):
        return -self.m.score_samples(X)


class AutoEncoder:
    """Darboğazlı MLP otokodlayıcı; skor = yeniden yapılandırma hatası."""
    label = "Autoencoder"

    def __init__(self, seed=0, max_train=60_000, **_):
        self.m = MLPRegressor(hidden_layer_sizes=(48, 12, 48), activation="tanh", max_iter=200,
                              early_stopping=True, n_iter_no_change=8, random_state=seed)
        self.seed, self.max_train = seed, max_train

    def fit(self, X):
        Xs = _subsample(X, self.max_train, self.seed)
        self.m.fit(Xs, Xs)
        return self

    def score(self, X):
        return ((X - self.m.predict(X)) ** 2).mean(axis=1)


REGISTRY = {"zscore": ZScore, "invariant": InvariantResidual, "pca": PCARecon, "iforest": IForest, "lof": LOF, "autoencoder": AutoEncoder}
