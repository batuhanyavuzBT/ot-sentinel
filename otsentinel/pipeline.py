"""Uçtan uca deney: veri üret → eğit → skorla → değerlendir → olay üret."""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pandas as pd

from .alerts import build_incidents, match_incidents
from .attacks import build_scenarios
from .evaluate import eval_mask, evaluate
from .plant import STEPS_PER_DAY, simulate
from .sentinel import ENSEMBLE, Config, Sentinel

VAL_DAYS = (3, 4)      # eğitim haftasının perşembe ve cuması yalnız eşik belirlemede kullanılır


def validation_mask(n: int) -> np.ndarray:
    day = np.arange(n) // STEPS_PER_DAY
    return np.isin(day, VAL_DAYS)


def make_data(seed: int, train_days: float = 7, test_days: float = 5):
    scenarios = build_scenarios(seed)
    train = simulate(train_days, seed=1000 + seed)
    test = simulate(test_days, seed=2000 + seed, scenarios=scenarios, start="2026-01-12")
    return train, test, scenarios


def run_once(seed: int = 0, cfg: Config | None = None, data=None, verbose: bool = True) -> dict:
    cfg = replace(cfg or Config(), seed=seed)
    train, test, scenarios = data or make_data(seed)
    t0 = time.time()
    sentinel = Sentinel(cfg).fit(train, validation_mask(len(train)))
    fit_s = time.time() - t0
    scores, X = sentinel.score(test)
    thr = sentinel.thresholds()
    y, aid = test["attack"].to_numpy(), test["attack_id"].to_numpy()
    mask = eval_mask(aid)

    rows, delays = [], {}
    for name, s in scores.items():
        res, d = evaluate(s, thr[name], y, aid, mask)
        rows.append({"model": name, **res})
        delays[name] = d
        if verbose:
            print(f"  {name:18s} F1={res['f1']:.3f}  PR-AUC={res['pr_auc']:.3f}  "
                  f"saldırı={res['attacks_detected']}/{res['n_attacks']}  "
                  f"YA/gün={res['false_alarms_per_day']:.1f}")
    incidents = build_incidents(scores[ENSEMBLE], thr[ENSEMBLE], X, sentinel.features,
                                test["timestamp"].to_numpy())
    matches = match_incidents(incidents, scenarios, len(test))
    false_inc = [i for i in incidents if i["true_scenario"] is None]
    # karşılaştırma: önceki birleştirme kuralı (üyelerin düz ortalaması, pay 1,25) aynı modellerle
    old = sentinel._ensemble(sentinel.last_member_scores, "mean")
    old_inc = build_incidents(old, sentinel.rule_threshold("mean", 1.25), X, sentinel.features,
                              test["timestamp"].to_numpy())
    old_m = match_incidents(old_inc, scenarios, len(test))
    summary = {
        "seed": seed,
        "senaryo_yakalanan": int(matches["yakalandi"].sum()), "senaryo_toplam": len(matches),
        "ort_gecikme_s": float(matches["gecikme_s"].mean()),
        "medyan_gecikme_s": float(matches["gecikme_s"].median()),
        "dogru_varlik": int(matches["dogru_varlik"].sum()),
        "dogru_teknik": int(matches["dogru_teknik"].sum()),
        "olay_sayisi": len(incidents), "yanlis_olay": len(false_inc),
        "ortalama_kurali_yakalanan": int(old_m["yakalandi"].sum()),
        "ortalama_kurali_yanlis_olay": sum(i["true_scenario"] is None for i in old_inc),
        "yanlis_olay_gun": len(false_inc) / (len(test) / STEPS_PER_DAY),
        "egitim_s": fit_s, "oznitelik_sayisi": len(sentinel.features),
        "degismez_sayisi": len(sentinel.fb.miner.models),
    }
    if verbose:
        print(f"  Olaylar: {summary['senaryo_yakalanan']}/{summary['senaryo_toplam']} senaryo, "
              f"{summary['yanlis_olay']} yanlış olay, doğru varlık {summary['dogru_varlik']}, "
              f"doğru teknik {summary['dogru_teknik']}  (eğitim {fit_s:.0f} sn)")
    return dict(train=train, test=test, scenarios=scenarios, sentinel=sentinel, scores=scores, thr=thr,
                X=X, results=pd.DataFrame(rows), delays=delays, incidents=incidents, matches=matches,
                summary=summary, mask=mask)
