"""Komut satırı arayüzü.

    python -m otsentinel run                 # tek tohum: veri + eğitim + tespit + pano
    python -m otsentinel benchmark           # çok tohumlu kıyaslama (ortalama ± std)
    python -m otsentinel simulate            # yalnız veri setini üret (data/)
    python -m otsentinel train               # historian dışa aktarımından model eğit
    python -m otsentinel detect              # kayıtlı modelle yeni veriyi skorla → olaylar.json
    python -m otsentinel live --scenario S02 # canlı izleme: veriyi akış olarak oynat + canlı pano
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .alerts import build_incidents
from .pipeline import make_data, run_once, validation_mask
from .sentinel import ENSEMBLE, Config, Sentinel


def _save_data(train, test, scenarios, d: Path):
    d.mkdir(parents=True, exist_ok=True)
    train.to_csv(d / "egitim_normal.csv.gz", index=False)
    test.to_csv(d / "test_saldirili.csv.gz", index=False)
    pd.DataFrame([s.to_dict() for s in scenarios]).to_csv(d / "senaryolar.csv", index=False)


def cmd_run(a):
    from .report import write_outputs
    print(f"1) Veri üretiliyor (tohum {a.seed})...")
    data = make_data(a.seed)
    _save_data(*data, Path(a.data))
    print("2) Eğitim ve tespit (pencere + proses değişmezi öznitelikleri):")
    r = run_once(a.seed, data=data)
    abl = None
    if not a.no_ablation:
        print("3) Ablasyon (yalnız pencere öznitelikleri):")
        abl = run_once(a.seed, cfg=replace(Config(), use_invariants=False), data=data)
    path = write_outputs(r, Path(a.out), abl)
    r["sentinel"].save(Path(a.out) / "model.joblib")
    print(f"\nPano: {path}")


def cmd_benchmark(a):
    from .report import fig_benchmark
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    per_model, per_run, per_scn = [], [], []
    for seed in a.seeds:
        print(f"Tohum {seed}:")
        r = run_once(seed)
        per_model.append(r["results"].assign(seed=seed))
        per_run.append(r["summary"])
        per_scn.append(r["matches"].assign(seed=seed))
    pm, pr = pd.concat(per_model), pd.DataFrame(per_run)
    pm.round(4).to_csv(out / "kiyaslama_tohum_bazinda.csv", index=False)
    pr.round(3).to_csv(out / "kiyaslama_olay_bazinda.csv", index=False)
    pd.concat(per_scn).to_csv(out / "kiyaslama_senaryo_bazinda.csv", index=False)
    agg = pm.groupby("model", sort=False).agg(["mean", "std"]).drop(columns="seed", level=0).round(3)
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.to_csv(out / "kiyaslama_ozet.csv")
    fig_benchmark(pm, out)
    cols = ["f1_mean", "f1_std", "pr_auc_mean", "attacks_detected_mean", "mean_delay_s_mean", "false_alarms_per_day_mean"]
    print("\nModel özeti (ortalama):"); print(agg[cols].to_string())
    print("\nOlay katmanı (topluluk):")
    print(pr[["seed", "senaryo_yakalanan", "medyan_gecikme_s", "yanlis_olay", "dogru_varlik", "dogru_teknik",
              "ortalama_kurali_yakalanan", "ortalama_kurali_yanlis_olay"]].to_string(index=False))


def cmd_simulate(a):
    _save_data(*make_data(a.seed), Path(a.data))
    print(f"Veri seti yazıldı: {a.data}/")


def cmd_train(a):
    train = pd.read_csv(a.train, parse_dates=["timestamp"])
    s = Sentinel(Config()).fit(train, validation_mask(len(train)))
    Path(a.model).parent.mkdir(parents=True, exist_ok=True)
    s.save(a.model)
    print(f"Model kaydedildi: {a.model}  ({len(s.features)} öznitelik, {len(s.fb.miner.models)} değişmez)")


def cmd_detect(a):
    s = Sentinel.load(a.model)
    df = pd.read_csv(a.input, parse_dates=["timestamp"])
    scores, X = s.score(df)
    inc = build_incidents(scores[ENSEMBLE], s.thresholds()[ENSEMBLE], X, s.features, df["timestamp"].to_numpy())
    Path(a.output).write_text(json.dumps(inc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(inc)} olay → {a.output}")
    for i in inc:
        print(f"  {i['id']} {i['start'][:16]} {i['severity']:7s} {i['asset']:8s} "
              f"{', '.join(t['id'] for t in i['techniques']) or '-':20s} {i['top_features'][0]['feature']}")


def cmd_live(a):
    from .attacks import DT
    from .live import LiveSession, serve
    if not Path(a.model).exists():
        raise SystemExit(f"Model bulunamadı: {a.model}. Önce çalıştırın:  python -m otsentinel run")
    s = Sentinel.load(a.model)
    df = pd.read_csv(a.input, parse_dates=["timestamp"])
    scn_path = Path(a.input).parent / "senaryolar.csv"
    scn = pd.read_csv(scn_path) if scn_path.exists() else None
    start = 0
    if a.start:
        start = int((df["timestamp"] >= pd.Timestamp(a.start)).to_numpy().argmax())
    elif a.scenario and scn is not None:
        row = scn[scn["sid"] == a.scenario.upper()]
        if row.empty:
            raise SystemExit(f"Senaryo bulunamadı: {a.scenario}. Seçenekler: {', '.join(scn['sid'])}")
        start = max(0, int(row["start_s"].iloc[0]) // DT - a.lead * 60 // DT)
    log = Path(a.log); log.parent.mkdir(parents=True, exist_ok=True)
    print(f"Oynatma {df['timestamp'].iloc[start]} anından başlıyor, hız {a.speed:g}×. Olay günlüğü: {log}")
    serve(LiveSession(s, df, start, a.speed, scenarios=scn, log_path=log), a.port)


def main():
    p = argparse.ArgumentParser(prog="otsentinel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("run"); x.add_argument("--seed", type=int, default=0); x.add_argument("--out", default="outputs")
    x.add_argument("--data", default="data"); x.add_argument("--no-ablation", action="store_true"); x.set_defaults(f=cmd_run)
    x = sub.add_parser("benchmark"); x.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    x.add_argument("--out", default="outputs"); x.set_defaults(f=cmd_benchmark)
    x = sub.add_parser("simulate"); x.add_argument("--seed", type=int, default=0); x.add_argument("--data", default="data")
    x.set_defaults(f=cmd_simulate)
    x = sub.add_parser("train"); x.add_argument("--train", default="data/egitim_normal.csv.gz")
    x.add_argument("--model", default="outputs/model.joblib"); x.set_defaults(f=cmd_train)
    x = sub.add_parser("detect"); x.add_argument("--model", default="outputs/model.joblib")
    x.add_argument("--input", default="data/test_saldirili.csv.gz"); x.add_argument("--output", default="outputs/olaylar.json")
    x.set_defaults(f=cmd_detect)
    x = sub.add_parser("live"); x.add_argument("--model", default="outputs/model.joblib")
    x.add_argument("--input", default="data/test_saldirili.csv.gz")
    x.add_argument("--scenario", help="bu senaryodan --lead dakika önce başla (ör. S02)")
    x.add_argument("--start", help='başlangıç zamanı, ör. "2026-01-13 08:30"')
    x.add_argument("--lead", type=int, default=15, help="senaryodan kaç dakika önce başlanacağı")
    x.add_argument("--speed", type=float, default=120, help="hızlandırma katsayısı (120 = saniyede 2 dakika)")
    x.add_argument("--port", type=int, default=8765); x.add_argument("--log", default="outputs/canli_olaylar.jsonl")
    x.set_defaults(f=cmd_live)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
