"""Alarm → olay (incident) dönüşümü: birleştirme, kök neden, varlık, önem ve aday ATT&CK tekniği."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .assets import ASSETS, TAGS
from .attacks import DT, TECHNIQUES
from .features import base_tag

SEVERITY = ["Düşük", "Orta", "Yüksek", "Kritik"]


def segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Ardışık True bloklarının [başlangıç, bitiş) indeksleri."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def _techniques(top: list[str]) -> list[str]:
    """Öne çıkan özniteliklerden aday teknik çıkarımı (sezgisel kural tabanı)."""
    def has(s):
        return any(s in f for f in top)
    net = [f for f in top if f.startswith("NET_")]
    plcs = {f.split("_")[1] for f in net if "UniqueSrc" in f or "ErrResp" in f}
    proc = [f for f in top if not f.startswith("NET_")]
    out = []
    if has("ProgDL"): out.append("T0843")
    if has("PktRate") and has("Latency"): out.append("T0814")
    if len(plcs) >= 2: out.append("T0846")
    if has("Latency") and "T0814" not in out: out.append("T0830")
    if has("WriteReq") and proc: out.append("T0855")
    if any("_SP|" in f and not f.endswith("|inv") for f in proc) or \
            any("_SP|inv" in f for f in proc): out.append("T0836")
    if has("WriteReq") and any(f.endswith("|d") or f.endswith("|hf") for f in proc): out.append("T0806")
    if any(f.endswith("|inv") for f in proc):
        out.append("T0831" if any(TAGS[base_tag(f)].kind == "binary" for f in proc) else "T0856")
    if any(f.endswith("|hf") for f in proc) and not out: out.append("T0832")
    return out[:3]


def build_incidents(score, thr, X, features, timestamps, min_rows: int = 3,
                    merge_gap_s: int = 600, top_k: int = 6, warmup_s: int = 600) -> list[dict]:
    alarm = score > thr
    alarm[: warmup_s // DT] = False
    segs = [(a, b) for a, b in segments(alarm)]
    merged = []
    for a, b in segs:                                   # yakın alarmları tek olayda birleştir
        if merged and a - merged[-1][1] <= merge_gap_s // DT:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    incidents = []
    for a, b in merged:
        if alarm[a:b].sum() < min_rows:
            continue
        rows = np.where(alarm[a:b])[0][:120] + a        # ilk 10 dk'lık alarm satırları
        contrib = np.abs(X[rows]).mean(axis=0)
        order = np.argsort(-contrib)[:top_k]
        top = [features[k] for k in order]
        weight = {}
        for k in order:                                 # varlık bazında katkı toplamı
            asset = TAGS[base_tag(features[k])].asset
            weight[asset] = weight.get(asset, 0.0) + float(contrib[k])
        ranked = sorted(weight, key=weight.get, reverse=True)
        primary = ASSETS[ranked[0]]
        peak = float(np.max(score[a:b]) / thr)
        sev_score = primary.criticality + min(3.0, np.log2(max(peak, 1.0)))
        sev = SEVERITY[int(np.digitize(sev_score, [4.0, 5.5, 7.0]))]
        tech = _techniques([features[k] for k in np.argsort(-contrib)[:12] if contrib[k] > 3])
        incidents.append({
            "id": f"INC-{len(incidents) + 1:03d}",
            "start": str(timestamps[a]), "end": str(timestamps[b - 1]),
            "start_idx": int(a), "end_idx": int(b),
            "duration_min": round((b - a) * DT / 60, 1),
            "severity": sev, "peak_ratio": round(peak, 2),
            "asset": primary.id, "asset_name": primary.name, "zone": primary.zone, "asset_ip": primary.ip,
            "related_assets": ranked[1:],
            "top_features": [{"feature": features[k], "z": round(float(contrib[k]), 1),
                              "desc": TAGS[base_tag(features[k])].desc} for k in order],
            "techniques": [{"id": t, "name": TECHNIQUES[t]} for t in tech],
        })
    return incidents


def match_incidents(incidents: list[dict], scenarios, n_rows: int, grace_s: int = 900) -> pd.DataFrame:
    """Olayları gerçek senaryolarla eşler; her olaya `true_scenario` alanını yazar."""
    g = grace_s // DT
    rows = []
    for inc in incidents:
        inc["true_scenario"] = None
    for s in scenarios:
        hit = [i for i in incidents if i["start_idx"] < s.i1 + g and i["end_idx"] > s.i0]
        for i in hit:
            i["true_scenario"] = i["true_scenario"] or s.sid
        first = hit[0] if hit else None
        assets = ([first["asset"]] + first["related_assets"][:1]) if first else []
        net_top = first and first["top_features"][0]["feature"].startswith("NET_")
        rows.append({
            "senaryo": s.sid, "teknik": s.technique, "hedef": s.asset, "baslik": s.title,
            "yakalandi": bool(first),
            "gecikme_s": max(0, (first["start_idx"] - s.i0) * DT) if first else np.nan,
            "onem": first["severity"] if first else "",
            "dogru_varlik": bool(first and (s.asset in assets or (s.asset == "*" and net_top))),
            "dogru_teknik": bool(first and s.technique in [t["id"] for t in first["techniques"]]),
            "olay": first["id"] if first else "",
        })
    return pd.DataFrame(rows)
