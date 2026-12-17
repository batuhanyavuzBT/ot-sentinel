"""Otomotiv fabrikası OT simülatörü (5 sn örnekleme).

Üç üretim hücresi + yardımcı tesis + PLC ağ trafiği:
  * Gövde atölyesi  : robotlu punta kaynak hücresi (akım, kuvvet, uç sıcaklığı, soğutma)
  * Boyahane        : kürleme fırını (PI sıcaklık kontrolü, brülör, fan, egzoz)
  * Montaj          : konveyör + DC sıkma istasyonu (tork / açı)
  * Yardımcı tesis  : basınçlı hava (kompresör histerezisi)
  * Ağ              : her PLC için 5 sn'lik pencerede protokol sayaçları

Vardiya düzeni (hafta içi 06–22, molalar, hafta sonu duruş) ve iki araç varyantı
birden çok "normal" çalışma modu üretir. Kontrolcüler RAPORLANAN değere göre çalışır;
bu nedenle sensör sahteciliği gerçek prosesi de bozar. Kaydedilen veri, historian'ın
ve ağ sensörünün gördüğü veridir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .assets import NET_PLCS, TAG_NAMES
from .attacks import DT, Scenario

STEPS_PER_DAY = 86_400 // DT


def _ou(rng, n, tau_s, sigma):
    """Durağan sapması `sigma` olan Ornstein-Uhlenbeck gürültüsü."""
    phi = 1 - DT / tau_s
    return lfilter([1.0], [1.0, -phi], rng.normal(0, sigma * np.sqrt(1 - phi ** 2), n))


def _schedule(n, rng):
    t = np.arange(n) * DT
    hour = (t % 86_400) / 3600
    weekday = ((t // 86_400) % 7) < 5
    brk = ((hour >= 10) & (hour < 10.25)) | ((hour >= 14) & (hour < 14.5)) | ((hour >= 18) & (hour < 18.25))
    run = weekday & (hour >= 6) & (hour < 22) & ~brk
    oven_on = weekday & (hour >= 4.5) & (hour < 22)
    variant = np.zeros(n, dtype=int)
    i, v = 0, int(rng.integers(0, 2))
    while i < n:                                   # 20–60 dk'lık parti büyüklükleri
        j = i + int(rng.integers(20, 61)) * 60 // DT
        variant[i:j] = v
        i, v = j, 1 - v
    maint = np.zeros(n, dtype=bool)                # mühendislik istasyonu bakım penceresi
    for d in range(n // STEPS_PER_DAY + 1):
        if d % 7 < 5 and rng.random() < 0.6:
            a = d * STEPS_PER_DAY + 14 * 3600 // DT
            maint[a: a + 1800 // DT] = True
    return hour, run, oven_on, variant, maint


def simulate(days: float, seed: int = 0, scenarios: list[Scenario] | None = None,
             start: str = "2026-01-05") -> pd.DataFrame:
    """`days` günlük veri üretir. `start` bir pazartesi olmalıdır."""
    rng = np.random.default_rng(seed)
    scenarios = scenarios or []
    n = int(days * STEPS_PER_DAY)
    hour, run, oven_on, variant, maint = _schedule(n, rng)

    att = np.full(n, -1, dtype=int)
    for k, s in enumerate(scenarios):
        att[s.i0:s.i1] = k
    kinds = [s.kind for s in scenarios]
    starts = [s.i0 for s in scenarios]

    Z = rng.normal(0, 1, (n, 20))
    ambient = 22 + 3 * np.sin(2 * np.pi * (hour - 15) / 24) + _ou(rng, n, 3600, 0.5)
    air_use = 1 + _ou(rng, n, 600, 0.08)

    col = {c: i for i, c in enumerate(TAG_NAMES)}
    out = np.zeros((n, len(TAG_NAMES)))

    # --- durum değişkenleri ---
    air_p, comp = 6.5, 0
    tip_t, wear, trip = ambient[0], rng.uniform(0, 1), False
    oven_t, integ, exh_t, fan_s = 120.0, 30.0, 82.0, 900.0
    conv = 0.0

    for i in range(n):
        kind = kinds[att[i]] if att[i] >= 0 else None
        j = i - starts[att[i]] if kind else 0
        r, v, z, amb = bool(run[i]), variant[i], Z[i], ambient[i]

        # ---------- yardımcı tesis: basınçlı hava ----------
        p_rep = air_p + 0.01 * z[0] + (0.45 * min(1.0, j / 480) if kind == "air_drift" else 0.0)
        if p_rep < 6.3: comp = 1
        elif p_rep > 6.8: comp = 0
        air_p += DT * (0.004 * comp - (0.0008 + 0.0017 * r) * air_use[i])

        # ---------- gövde: punta kaynak hücresi ----------
        weld = r and not trip
        sp = (9.5 + 0.7 * v) * (1 + 0.03 * wear) if weld else 0.0   # aşınma kompanzasyonu (stepper)
        i_true = sp * (0.88 if kind == "weld_calib" else 1.0)       # gizli kalibrasyon sapması
        i_rep = sp + 0.04 * z[1] if weld else 0.0                    # sensör nominal gösterir
        valve = 1 if (r or tip_t > amb + 8) else 0
        if kind == "cool_valve": valve = 0
        flow = 12.0 * valve + 0.4
        tip_t += DT * (0.00794 * i_true ** 2 - flow / 720 * (tip_t - amb))
        if tip_t > 140: trip = True                                   # aşırı sıcaklık kilitlemesi
        elif tip_t < 90: trip = False
        if weld:
            wear += DT / 7200
            if wear >= 1: wear = 0.0                                  # uç bileme
        out[i, col["BS1_WeldCurrent_SP"]] = sp
        out[i, col["BS1_WeldCurrent"]] = i_rep
        out[i, col["BS1_WeldForce"]] = 0.5 * air_p + 0.02 * z[2] if weld else 0.0
        out[i, col["BS1_TipTemp"]] = tip_t + 0.4 * z[3]
        out[i, col["BS1_TipWear"]] = 100 * wear
        out[i, col["BS1_CoolFlow"]] = flow + 0.15 * z[4]
        out[i, col["BS1_CoolTemp"]] = amb + 0.1 * z[5]
        out[i, col["BS1_CoolValve"]] = valve
        out[i, col["BS1_RobotCurrent"]] = 18 + 2 * v + 0.8 * z[6] if weld else 1.2 + 0.05 * z[6]
        out[i, col["BS1_CycleTime"]] = 54 + 3 * v + 0.4 * z[7] if weld else 0.0

        # ---------- boyahane: kürleme fırını ----------
        osp = 180.0 if oven_on[i] else 120.0
        t_rep = oven_t + 0.3 * z[8] - (15 * min(1.0, j / 120) if kind == "oven_spoof" else 0.0)
        err = osp - t_rep
        integ = float(np.clip(integ + err * DT * 0.0067, 0, 100))
        u = float(np.clip(4 * err + integ, 0, 100))
        fan_cmd = 1450.0 if oven_on[i] else 900.0
        if kind == "fan_bruteforce" and (j // 2) % 2 == 0: fan_cmd = 600.0
        fan_s += (fan_cmd - fan_s) * DT / 8
        oven_t += DT * (0.031 * u - 0.01 * (oven_t - 25) - 0.2 * r) / 20
        exh_t += DT / 120 * (25 + 0.55 * (oven_t - 25) + 0.01 * (1450 - fan_s) - exh_t)
        out[i, col["PO1_Temp_SP"]] = osp
        out[i, col["PO1_Temp"]] = t_rep
        out[i, col["PO1_BurnerValve"]] = u
        out[i, col["PO1_GasFlow"]] = 0.42 * u + 0.3 * z[9]
        out[i, col["PO1_ExhaustTemp"]] = exh_t + 0.4 * z[10]
        out[i, col["PO1_FanSpeed"]] = fan_s + 5 * z[11]
        out[i, col["PO1_Airflow"]] = 8.2 * fan_s + 40 * z[12]

        # ---------- montaj: konveyör + sıkma ----------
        csp = 4.5 if r else 0.0
        if kind == "conv_cmd" and r:
            csp = 4.5 * (1.15 if (j // 12) % 2 == 0 else 0.85)
        conv += (csp - conv) * DT / 10
        tsp = (110.0 + 10 * v) if r else 0.0
        if kind == "torque_param": tsp *= 0.94
        torque = tsp + 0.6 * z[13] if r else 0.0
        out[i, col["AS1_ConvSpeed_SP"]] = csp
        out[i, col["AS1_ConvSpeed"]] = conv + (0.03 * z[14] if conv > 0.05 else 0.0)
        out[i, col["AS1_ConvCurrent"]] = 3 + 2.2 * conv + 0.8 * v + 0.15 * z[15] if conv > 0.05 else 0.3 + 0.02 * z[15]
        out[i, col["AS1_Torque_SP"]] = tsp
        out[i, col["AS1_Torque"]] = torque
        out[i, col["AS1_Angle"]] = 38 + 0.25 * torque + 0.5 * z[16] if r else 0.0

        out[i, col["UT_AirPressure"]] = p_rep
        out[i, col["UT_CompressorOn"]] = comp

    out[:, col["MES_Running"]] = run
    out[:, col["MES_Variant"]] = variant
    _network(out, col, rng, run, variant, maint, scenarios)
    _view_attacks(out, col, scenarios)

    df = pd.DataFrame(out, columns=TAG_NAMES)
    df.insert(0, "timestamp", pd.Timestamp(start) + pd.to_timedelta(np.arange(n) * DT, unit="s"))
    df["attack"] = (att >= 0).astype(int)
    df["attack_id"] = att
    return df


def _network(out, col, rng, run, variant, maint, scenarios):
    """PLC başına ağ sayaçları: SCADA yoklaması + operatör yazmaları + saldırı izleri."""
    n = len(run)
    v_change = np.concatenate([[False], np.diff(variant) != 0])
    r_change = np.concatenate([[False], np.diff(run.astype(int)) != 0])
    net = {}
    for p in NET_PLCS:
        read = rng.poisson(50 + 5 * run, n).astype(float)
        write = rng.poisson(0.02, n).astype(float)
        write += r_change * rng.poisson(10, n)
        if p in ("BS1", "AS1"):
            write += v_change * rng.poisson(4, n)          # reçete değişimi
        net[p] = dict(read=read, write=write, err=rng.poisson(0.01, n).astype(float),
                      dl=np.zeros(n), src=2.0 + maint, lat=2.0 + rng.gamma(2, 0.15, n),
                      extra=rng.poisson(20, n).astype(float))

    for s in scenarios:
        a, b = s.i0, s.i1
        m = b - a
        tgt = s.asset.replace("PLC_", "")
        if s.kind == "scan":
            for p in NET_PLCS:
                net[p]["src"][a:b] += 1
                net[p]["err"][a:b] += rng.poisson(3, m)
                net[p]["read"][a:b] += rng.poisson(8, m)
        elif s.kind in ("weld_calib", "oven_spoof", "torque_param"):
            net[tgt]["write"][a:a + 3] += rng.poisson(5, 3)          # tek seferlik parametre yazması
        elif s.kind == "conv_cmd":
            net[tgt]["write"][a:b] += rng.poisson(1.5, m)
            net[tgt]["src"][a:b] += 1
        elif s.kind == "prog_download":
            net[tgt]["dl"][a:a + 3] = 1
            net[tgt]["src"][a:b] += 1
            net[tgt]["extra"][a:a + 12] += rng.poisson(400, 12)
        elif s.kind == "dos":
            net[tgt]["extra"][a:b] += rng.poisson(3000, m)
            net[tgt]["lat"][a:b] += 25 + rng.gamma(2, 4, m)
            net[tgt]["err"][a:b] += rng.poisson(5, m)
            net[tgt]["read"][a:b] *= 0.4
        elif s.kind == "mitm_replay":
            net[tgt]["lat"][a:b] += 3 + rng.gamma(2, 0.5, m)
        elif s.kind == "fan_bruteforce":
            net[tgt]["write"][a:b] += rng.poisson(2, m)

    for p in NET_PLCS:
        d = net[p]
        out[:, col[f"NET_{p}_ReadReq"]] = np.round(d["read"])
        out[:, col[f"NET_{p}_WriteReq"]] = d["write"]
        out[:, col[f"NET_{p}_ErrResp"]] = d["err"]
        out[:, col[f"NET_{p}_ProgDL"]] = d["dl"]
        out[:, col[f"NET_{p}_UniqueSrc"]] = d["src"]
        out[:, col[f"NET_{p}_Latency"]] = d["lat"]
        out[:, col[f"NET_{p}_PktRate"]] = 2 * (np.round(d["read"]) + d["write"]) + d["extra"]


def _view_attacks(out, col, scenarios):
    """Görünüm manipülasyonu: tekrar (replay) ve bayat veri. Gerçek proses etkilenmez."""
    for s in scenarios:
        a, b = s.i0, s.i1
        if s.kind == "mitm_replay":                         # 10 dk önceki veriyi yeniden oynat
            cols = [i for c, i in col.items() if c.startswith("AS1_")]
            lag = 600 // DT
            for c in cols:
                out[a:b, c] = out[a - lag:b - lag, c]
        elif s.kind == "dos":                               # yoklama cevapsız → son değer tutulur
            for c, i in col.items():
                if c.startswith("PO1_"):
                    out[a:b, i] = out[a - 1, i]
