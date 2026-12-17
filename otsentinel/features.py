"""Öznitelik çıkarımı ve otomatik proses ilişkisi (değişmez) madenciliği.

Öznitelik adları `<tag>|<tür>` biçimindedir; alarm açıklaması bu addan varlığa geri gider.
  |raw   ham değer            |mean  kayan ortalama        |d    kısa dönem fark
  |hf    yüksek frekans gürültü seviyesi (donmuş / tekrarlanan sinyali yakalar)
  |sum   ağ sayaçlarının pencere toplamı (log1p)           |inv  ilişki kalıntısı
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

from .assets import CONTEXT_ASSET, LINKS, MODE_TAG, SP_INPUTS, TAGS, tags_of


class InvariantMiner:
    """Her analog etiketi diğer etiketlerden seyrek doğrusal modelle (Lasso) tahmin eder.

    Açıklayıcılar varlık topolojisiyle sınırlanır (aynı PLC + fiziksel komşuları + MES bağlamı);
    böylece ilişkiler yorumlanabilir kalır ve bir hücredeki sapma diğerine bulaşmaz.
    Modeller çalışma moduna (üretim / duruş) göre ayrı öğrenilir; mod bilgisiyle birlikte
    varyansın en az min_r2 kadarını açıklayan ilişkiler "proses değişmezi" olarak saklanır.
    Mod geçişinden sonraki kısa sürede ilişki tanımsız olduğundan kalıntı sıfırlanır. Çalışma anında kalıntı
    (gerçek − tahmin) fiziksel tutarsızlığı ölçer: sensör sahteciliği ya da gizli parametre
    değişikliği değerleri normal aralıkta bıraksa bile ilişkiyi bozar.
    """

    def __init__(self, window: int = 12, alpha: float = 0.01, min_r2: float = 0.8, step: int = 3,
                 blank: int = 60):
        self.window, self.alpha, self.min_r2, self.step, self.blank = window, alpha, min_r2, step, blank
        self.models: dict = {}
        self.table = pd.DataFrame()

    def _base(self, df):
        an, bi = tags_of("analog", df.columns), tags_of("binary", df.columns)
        b = df[an + bi].astype(float).rolling(self.window, min_periods=1).mean()
        # eğimler: birinci dereceden gecikmeli (ısıl) ilişkileri statik modelle yakalamak için
        slope = (b[an] - b[an].shift(self.window)).fillna(0.0).add_suffix("~egim")
        return pd.concat([b, slope], axis=1), an

    def _transition(self, mode: np.ndarray) -> np.ndarray:
        """Mod değişiminden sonraki `blank` adım (geçiş rejimi)."""
        changed = pd.Series(np.concatenate([[0], np.abs(np.diff(mode))]))
        return changed.rolling(self.blank, min_periods=1).max().to_numpy() > 0

    def fit(self, df: pd.DataFrame, mask: np.ndarray) -> "InvariantMiner":
        B, analog = self._base(df)
        mode = df[MODE_TAG].to_numpy().astype(int)
        mask = mask & ~self._transition(mode)
        rows = []
        for y in analog:
            near = {TAGS[y].asset, CONTEXT_ASSET, *LINKS.get(TAGS[y].asset, [])}
            xs = [c for c in B.columns if c.split("~")[0] not in (y, MODE_TAG)
                  and TAGS[c.split("~")[0]].asset in near]
            if y.endswith("_SP"):
                xs = [c for c in xs if TAGS[c.split("~")[0]].asset == CONTEXT_ASSET or c.endswith("_SP")
                      or c in SP_INPUTS.get(y, [])]
            entry, sse, sig = {"xs": xs}, 0.0, {}
            for m in (1, 0):
                idx = np.where(mask & (mode == m))[0][:: self.step]
                yv, X = B[y].to_numpy()[idx], B[xs].to_numpy()[idx]
                mu, sd = yv.mean(), yv.std()
                if sd < 1e-9:                                   # bu modda sabit
                    entry[m] = ("const", mu)
                    resid, r2, coef = yv - mu, np.nan, np.zeros(len(xs))
                else:
                    sc = StandardScaler().fit(X)
                    las = Lasso(alpha=self.alpha, max_iter=5000).fit(sc.transform(X), (yv - mu) / sd)
                    pred = las.predict(sc.transform(X)) * sd + mu
                    resid, coef = yv - pred, las.coef_
                    r2 = 1 - resid.var() / yv.var()
                    entry[m] = ("lasso", sc, las, mu, sd)
                sse += float((resid ** 2).sum())
                sig[m] = float(resid.std())
                if m == 1:
                    top = np.argsort(-np.abs(coef))[:3]
                    rows.append({"hedef": y, "R2_uretim": r2,
                                 "aciklayanlar": ", ".join(f"{xs[k]} ({coef[k]:+.2f})"
                                                           for k in top if abs(coef[k]) > 0.02)})
            allm = np.where(mask)[0][:: self.step]
            rows[-1]["R2"] = 1 - sse / max(float(((B[y].to_numpy()[allm] - B[y].to_numpy()[allm].mean()) ** 2).sum()), 1e-12)
            floor = max(sig[1], 1e-6 * max(abs(float(B[y].mean())), 1.0))
            entry["sigma"] = {1: floor, 0: max(sig[0], floor)}
            if rows[-1]["R2"] >= self.min_r2:
                self.models[y] = entry
        self.table = pd.DataFrame(rows)
        self.table["secildi"] = self.table["hedef"].isin(self.models)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        B, _ = self._base(df)
        mode = df[MODE_TAG].to_numpy().astype(int)
        blank = self._transition(mode)
        out = {}
        for y, e in self.models.items():
            X, yv = B[e["xs"]].to_numpy(), B[y].to_numpy()
            pred, sigma = np.empty(len(df)), np.empty(len(df))
            for m in (0, 1):
                sel = mode == m
                if not sel.any():
                    continue
                sigma[sel] = e["sigma"][m]
                if e[m][0] == "const":
                    pred[sel] = e[m][1]
                else:
                    _, sc, las, mu, sd = e[m]
                    pred[sel] = las.predict(sc.transform(X[sel])) * sd + mu
            out[f"{y}|inv"] = np.where(blank, 0.0, (yv - pred) / sigma)
        return pd.DataFrame(out, index=df.index)


class FeatureBuilder:
    def __init__(self, window: int = 12, diff: int = 6, use_invariants: bool = True,
                 lasso_alpha: float = 0.01, min_r2: float = 0.8):
        self.window, self.diff, self.use_invariants = window, diff, use_invariants
        self.miner = InvariantMiner(window, lasso_alpha, min_r2)

    def fit(self, df: pd.DataFrame, mask: np.ndarray) -> "FeatureBuilder":
        if self.use_invariants:
            self.miner.fit(df, mask)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        w, f = self.window, {}
        for c in tags_of("analog", df.columns):
            s = df[c]
            f[f"{c}|raw"] = s
            f[f"{c}|mean"] = s.rolling(w, min_periods=1).mean()
            f[f"{c}|d"] = s.diff(self.diff).fillna(0.0)
            f[f"{c}|hf"] = np.log(s.diff().rolling(2 * w, min_periods=2).std().bfill() + 1e-3)
        for c in tags_of("binary", df.columns):
            f[f"{c}|raw"] = df[c].astype(float)
        for c in tags_of("net_count", df.columns):
            f[f"{c}|sum"] = np.log1p(df[c].rolling(w, min_periods=1).sum())
        for c in tags_of("net_gauge", df.columns):
            f[f"{c}|mean"] = df[c].rolling(w, min_periods=1).mean()
        F = pd.DataFrame(f, index=df.index)
        if self.use_invariants:
            F = pd.concat([F, self.miner.transform(df)], axis=1)
        return F


def base_tag(feature: str) -> str:
    return feature.split("|")[0]
