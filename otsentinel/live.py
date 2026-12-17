"""Canlı izleme: veriyi akış hâlinde okuyup skorlar, olayları anında üretir ve canlı panoya sunar.

Gerçek tesiste `LiveMonitor.push()` historian / ağ sensörü bağlayıcısından gelen satırlarla beslenir;
burada kaynak olarak kayıtlı bir veri dosyası hızlandırılarak yeniden oynatılır.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

from .alerts import build_incidents
from .assets import ASSETS, TAG_NAMES
from .attacks import DT
from .sentinel import ENSEMBLE, Sentinel

STATIC = Path(__file__).parent / "static"

# Canlı şemada varlık başına gösterilen ölçümler: (etiket, başlık, ondalık, birim)
READOUTS = {
    "PLC_BS1": [("BS1_WeldCurrent", "Kaynak akımı", 2, "kA"), ("BS1_TipTemp", "Uç sıcaklığı", 1, "°C"),
                ("BS1_WeldForce", "Elektrot kuvveti", 2, "kN"), ("BS1_CoolFlow", "Soğutma debisi", 1, "L/dk")],
    "PLC_PO1": [("PO1_Temp", "Fırın sıcaklığı", 1, "°C"), ("PO1_ExhaustTemp", "Egzoz sıcaklığı", 1, "°C"),
                ("PO1_BurnerValve", "Brülör vanası", 0, "%"), ("PO1_FanSpeed", "Fan devri", 0, "rpm")],
    "PLC_AS1": [("AS1_ConvSpeed", "Konveyör hızı", 2, "m/dk"), ("AS1_Torque", "Sıkma torku", 1, "Nm"),
                ("AS1_Angle", "Sıkma açısı", 1, "°"), ("AS1_ConvCurrent", "Motor akımı", 1, "A")],
    "PLC_UT": [("UT_AirPressure", "Hat basıncı", 2, "bar")],
}


def _readouts(asset_id: str, row) -> list:
    if asset_id == "MES":
        return [["ÜRETİM", "AKTİF" if row["MES_Running"] else "DURUŞ"], ["VARYANT", "B" if row["MES_Variant"] else "A"]]
    out = [[title, f"{row[tag]:.{nd}f}".replace(".", ",") + " " + unit] for tag, title, nd, unit in READOUTS[asset_id]]
    if asset_id == "PLC_UT":
        out.append(["Kompresör", "ÇALIŞIYOR" if row["UT_CompressorOn"] else "BEKLEMEDE"])
    return out


class LiveMonitor:
    """Artımlı skorlayıcı. Yalnız yeni satırlar modellere verilir; pencere için kısa bir tampon tutulur."""

    def __init__(self, sentinel: Sentinel, buffer_rows: int = 240, capacity: int = 40_000):
        self.s = sentinel
        self.buffer_rows, self.cap = buffer_rows, capacity
        self.buf = pd.DataFrame(columns=TAG_NAMES, dtype=float)
        self.keys = list(sentinel.models)
        self.tails = {k: np.empty(0) for k in self.keys}             # yumuşatma için ham skor kuyruğu
        self.n = 0
        self.score = np.zeros(capacity)                              # topluluk skoru / eşik
        self.X = np.zeros((capacity, len(sentinel.features)), dtype=np.float32)
        self.ts = np.empty(capacity, dtype="datetime64[s]")
        self.members = {}
        self.offset = 0                                              # tampondan düşen satır sayısı

    def push(self, rows: pd.DataFrame) -> np.ndarray:
        """Yeni satırları işler; bu satırların topluluk skorunun eşiğe oranını döndürür."""
        s, m = self.s, len(rows)
        self.buf = pd.concat([self.buf, rows[TAG_NAMES].astype(float)], ignore_index=True).tail(self.buffer_rows)
        Xnew = s._scale(s.fb.transform(self.buf.reset_index(drop=True)))[-m:]
        w, smoothed = s.cfg.smooth, {}
        for k in self.keys:
            raw = np.concatenate([self.tails[k], s.models[k].score(Xnew)])
            smoothed[k] = pd.Series(raw).rolling(w, min_periods=1).mean().to_numpy()[-m:]
            self.tails[k] = raw[-(w - 1):]
        ens = s._ensemble({k: smoothed[k] for k in s.ens_keys}) / s.thr[ENSEMBLE]
        self.members = {s.models[k].label: float(smoothed[k][-1] / s.thr[k]) for k in self.keys}
        if self.n + m > self.cap:                                    # en eski yarıyı at
            h = self.cap // 2
            for a in (self.score, self.X, self.ts):
                a[: self.n - h] = a[h: self.n]
            self.n -= h
            self.offset += h
        sl = slice(self.n, self.n + m)
        self.score[sl], self.X[sl] = ens, Xnew
        self.ts[sl] = rows["timestamp"].to_numpy().astype("datetime64[s]")
        self.n += m
        return ens

    def incidents(self) -> list[dict]:
        n = self.n
        inc = build_incidents(self.score[:n], 1.0, self.X[:n], self.s.features, self.ts[:n])
        for i in inc:
            i["active"] = i["end_idx"] >= n - 120 // DT              # son 2 dk içinde alarm var
            i["id"] = f"INC-{self.offset + i['start_idx']:06d}"       # yeniden numaralanmayan kimlik
        return inc


class LiveSession:
    """Kayıtlı veriyi hızlandırarak oynatır, durumu `/state` için hazır tutar."""

    def __init__(self, sentinel: Sentinel, data: pd.DataFrame, start_idx: int = 0, speed: float = 300,
                 tick_rows: int = 6, scenarios: pd.DataFrame | None = None, log_path: Path | None = None):
        self.mon, self.data, self.i = LiveMonitor(sentinel), data, start_idx
        self.speed, self.tick_rows, self.scenarios, self.log_path = speed, tick_rows, scenarios, log_path
        self.lock, self.state, self.seen, self.done = threading.Lock(), {"status": "BAŞLIYOR"}, set(), False
        warm = max(0, start_idx - self.mon.buffer_rows)              # pencereleri doldurmak için ön yükleme
        if start_idx > warm:
            self.mon.buf = data.iloc[warm:start_idx][TAG_NAMES].astype(float).reset_index(drop=True)

    def step(self) -> bool:
        if self.i >= len(self.data):
            self.done = True
            return False
        rows = self.data.iloc[self.i: self.i + self.tick_rows]
        self.i += len(rows)
        ens = self.mon.push(rows)
        inc = self.mon.incidents()
        for i in inc:                                                # yeni olayları günlüğe yaz
            if i["id"] not in self.seen:
                self.seen.add(i["id"])
                line = {k: i[k] for k in ("id", "start", "severity", "asset", "zone", "asset_ip", "techniques")}
                line["top_feature"] = i["top_features"][0]["feature"]
                print(f"[ALARM] {i['start'][:19]} {i['severity']:7s} {i['asset']:8s} "
                      f"{', '.join(t['id'] for t in i['techniques']) or '-':18s} {line['top_feature']}", flush=True)
                if self.log_path:
                    with open(self.log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(line, ensure_ascii=False) + "\n")
        self._publish(rows, ens, inc)
        return True

    def _publish(self, rows, ens, inc):
        mon, n = self.mon, self.mon.n
        k = max(0, n - 3600 // DT)                                   # son 60 dk
        active = [i for i in inc if i["active"]]
        hot = {i["asset"] for i in active}
        related = {a for i in active for a in i["related_assets"][:1]} - hot
        truth = None
        if "attack_id" in rows and rows["attack_id"].iloc[-1] >= 0 and self.scenarios is not None:
            sc = self.scenarios.iloc[int(rows["attack_id"].iloc[-1])]
            truth = {"sid": sc["sid"], "title": sc["title"], "technique": sc["technique"], "asset": sc["asset"]}
        state = {
            "time": str(rows["timestamp"].iloc[-1])[:19], "speed": self.speed, "done": self.done,
            "status": "ALARM" if active else "NORMAL",
            "ratio": round(float(ens[-1]), 3),
            "series": [round(float(v), 3) for v in mon.score[k:n]],
            "series_t": [str(t)[11:19] for t in mon.ts[k:n]],
            "members": {a: round(b, 3) for a, b in mon.members.items()},
            "assets": [{"id": a.id, "name": a.name, "zone": a.zone, "readouts": _readouts(a.id, rows.iloc[-1]),
                        "state": "alarm" if a.id in hot else ("iliskili" if a.id in related else "normal")}
                       for a in ASSETS.values()],
            "incidents": [{"id": i["id"], "start": i["start"][:19].replace("T", " "), "duration_min": i["duration_min"],
                           "severity": i["severity"], "asset": i["asset"], "zone": i["zone"], "ip": i["asset_ip"],
                           "active": i["active"], "peak": i["peak_ratio"], "techniques": i["techniques"],
                           "features": i["top_features"][:3]} for i in reversed(inc[-12:])],
            "truth": truth,
        }
        with self.lock:
            self.state = state

    def run(self):
        while self.step():
            time.sleep(self.tick_rows * DT / self.speed)
        with self.lock:
            self.state = dict(self.state, done=True)


def serve(session: LiveSession, port: int = 8765):
    page = (STATIC / "canli.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/state"):
                with session.lock:
                    body = json.dumps(session.state, ensure_ascii=False).encode()
                ctype = "application/json; charset=utf-8"
            elif self.path in ("/", "/index.html"):
                body, ctype = page, "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=session.run, daemon=True).start()
    print(f"Canlı pano: http://localhost:{port}   (durdurmak için Ctrl+C)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
