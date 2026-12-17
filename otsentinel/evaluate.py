"""Nokta bazlı ve olay bazlı değerlendirme metrikleri."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from .alerts import segments
from .attacks import DT


def eval_mask(attack_id: np.ndarray, recovery_s: int = 900, warmup_s: int = 600) -> np.ndarray:
    """Saldırı bitiminden sonraki toparlanma süresi ve ısınma dönemi değerlendirme dışıdır."""
    m = np.ones(len(attack_id), bool)
    m[: warmup_s // DT] = False
    for a in sorted(set(attack_id[attack_id >= 0])):
        end = np.where(attack_id == a)[0][-1] + 1
        m[end: end + recovery_s // DT] = False
    return m


def evaluate(score, thr, y, attack_id, mask, grace_s: int = 60) -> tuple[dict, dict]:
    pred = score > thr
    p, r, f1, _ = precision_recall_fscore_support(y[mask], pred[mask], average="binary", zero_division=0)
    res = {"precision": p, "recall": r, "f1": f1,
           "roc_auc": roc_auc_score(y[mask], score[mask]),
           "pr_auc": average_precision_score(y[mask], score[mask])}
    delays = {}
    for a in sorted(set(attack_id[attack_id >= 0])):
        idx = np.where(attack_id == a)[0]
        hits = np.where(pred[idx[0]: min(idx[-1] + 1 + grace_s // DT, len(pred))])[0]
        delays[int(a)] = float(hits[0] * DT) if len(hits) else np.nan
    d = np.array(list(delays.values()))
    res["attacks_detected"] = int(np.sum(~np.isnan(d)))
    res["n_attacks"] = len(d)
    res["mean_delay_s"] = float(np.nanmean(d)) if res["attacks_detected"] else np.nan
    fa = sum(1 for s, e in segments(pred & mask) if y[s:e].sum() == 0)
    res["false_alarms_per_day"] = fa / (mask.sum() * DT / 86_400)
    return res, delays
