"""Sentinel: öznitelik → ölçekleme → dedektörler → eşik → topluluk skoru. Eğit / kaydet / yükle / skorla."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler

from .detectors import REGISTRY
from .features import FeatureBuilder

warnings.filterwarnings("ignore", message=".*encountered in matmul")   # macOS Accelerate yanlış uyarısı
warnings.filterwarnings("ignore", category=ConvergenceWarning)

ENSEMBLE = "Topluluk"


@dataclass
class Config:
    window: int = 12                 # 60 sn (5 sn'lik adımlarla)
    diff: int = 6
    smooth: int = 12                 # skor yumuşatma penceresi
    quantile: float = 0.9999         # eşik = doğrulama skorlarının bu yüzdeliği
    margin: float = 1.0              # tekil dedektör eşik çarpanı
    ensemble_margin: float = 1.5     # topluluk (üretim alarmı) eşiğindeki güvenlik payı
    detectors: tuple = ("zscore", "invariant", "pca", "iforest", "lof", "autoencoder")
    ensemble: tuple = ("invariant", "pca", "lof", "autoencoder")
    ensemble_rule: str = "maxmean"   # mean | top2 | max | maxmean
    use_invariants: bool = True
    lasso_alpha: float = 0.01
    min_r2: float = 0.8
    clip: float = 30.0               # ölçeklenmiş özniteliklerin kırpma sınırı
    seed: int = 0


def smooth(x: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(x).rolling(w, min_periods=1).mean().to_numpy()


@dataclass
class Sentinel:
    cfg: Config = field(default_factory=Config)

    def fit(self, train: pd.DataFrame, val_mask: np.ndarray) -> "Sentinel":
        """`val_mask` satırları yalnız eşik belirlemede kullanılır; modeller onları görmez."""
        c = self.cfg
        fit_mask = ~val_mask
        fit_mask[: 4 * c.window] = False
        self.fb = FeatureBuilder(c.window, c.diff, c.use_invariants, c.lasso_alpha, c.min_r2).fit(train, fit_mask)
        F = self.fb.transform(train)
        self.features = list(F.columns)
        self.scaler = StandardScaler().fit(F[fit_mask])
        # normalde hiç değişmeyen öznitelik (ör. program indirme sayacı): en küçük sapma bile güçlü sinyal
        self.scaler.scale_[self.scaler.var_ < 1e-12] = 0.05
        inv_cols = [k for k, f in enumerate(self.features) if f.endswith("|inv")]
        val_cols = [k for k, f in enumerate(self.features) if f.endswith(("|raw", "|mean", "|sum"))]
        keys = [k for k in c.detectors if k != "invariant" or inv_cols]
        self.ens_keys = [k for k in c.ensemble if k in keys]
        X = self._scale(F)
        Xfit, Xval = X[fit_mask], X[val_mask]
        self.models, self.thr, self.med = {}, {}, {}
        for key in keys:
            m = REGISTRY[key](seed=c.seed, cols=val_cols if key == "zscore" else inv_cols)
            m.fit(Xfit)
            s = smooth(m.score(Xval), c.smooth)
            self.models[key] = m
            self.thr[key] = float(np.quantile(s, c.quantile) * c.margin)
            self.med[key] = float(np.median(s))
        self.val_scores = {k: smooth(self.models[k].score(Xval), c.smooth) for k in self.ens_keys}
        self.thr[ENSEMBLE] = self.rule_threshold(c.ensemble_rule, c.ensemble_margin)
        return self

    def _scale(self, F: pd.DataFrame) -> np.ndarray:
        return np.clip(self.scaler.transform(F[self.features]), -self.cfg.clip, self.cfg.clip)

    def rule_threshold(self, rule: str, margin: float) -> float:
        """Verilen birleştirme kuralı için doğrulama verisinden alarm eşiği."""
        return float(np.quantile(self._ensemble(self.val_scores, rule), self.cfg.quantile) * margin)

    def _ensemble(self, scores: dict, rule: str | None = None) -> np.ndarray:
        """Üye skorlarını ortak ölçeğe getirir (medyan = 0, eşik = 1) ve kurala göre birleştirir."""
        N = np.array([(s - self.med[k]) / (self.thr[k] - self.med[k]) for k, s in scores.items()])
        rule = rule or getattr(self.cfg, "ensemble_rule", "mean")
        if rule == "max":
            return N.max(axis=0)
        if rule == "top2":                       # en yüksek iki üyenin ortalaması
            return np.sort(N, axis=0)[-2:].mean(axis=0)
        if rule == "maxmean":                    # en güçlü üye ile genel görüşün ortalaması
            return 0.5 * (N.max(axis=0) + N.mean(axis=0))
        return N.mean(axis=0)

    def score(self, df: pd.DataFrame):
        """→ (skorlar: ad → dizi, ölçeklenmiş öznitelik matrisi)."""
        X = self._scale(self.fb.transform(df))
        raw = {k: smooth(m.score(X), self.cfg.smooth) for k, m in self.models.items()}
        out = {self.models[k].label: s for k, s in raw.items()}
        out[ENSEMBLE] = self._ensemble({k: raw[k] for k in self.ens_keys})
        self.last_member_scores = {k: raw[k] for k in self.ens_keys}
        return out, X

    def thresholds(self) -> dict:
        return {self.models[k].label: v for k, v in self.thr.items() if k != ENSEMBLE} | {ENSEMBLE: self.thr[ENSEMBLE]}

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path) -> "Sentinel":
        return joblib.load(path)
