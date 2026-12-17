"""Saldırı senaryosu kataloğu — MITRE ATT&CK for ICS teknikleriyle eşlenmiş."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

DT = 5  # saniye, örnekleme periyodu

TECHNIQUES = {
    "T0846": "Remote System Discovery",
    "T0836": "Modify Parameter",
    "T0856": "Spoof Reporting Message",
    "T0855": "Unauthorized Command Message",
    "T0843": "Program Download",
    "T0831": "Manipulation of Control",
    "T0814": "Denial of Service",
    "T0830": "Adversary-in-the-Middle",
    "T0832": "Manipulation of View",
    "T0806": "Brute Force I/O",
}


@dataclass
class Scenario:
    sid: str
    kind: str
    technique: str
    asset: str            # hedef varlık ("*" = çoklu)
    start_s: int
    duration_s: int
    title: str
    impact: str

    @property
    def i0(self) -> int:
        return self.start_s // DT

    @property
    def i1(self) -> int:
        return (self.start_s + self.duration_s) // DT

    def to_dict(self) -> dict:
        return asdict(self) | {"technique_name": TECHNIQUES[self.technique]}


def _at(day: int, hh: int, mm: int) -> int:
    return day * 86_400 + hh * 3600 + mm * 60


# (tür, teknik, varlık, gün, saat, dk, süre dk, başlık, etki)
_CATALOG = [
    ("scan", "T0846", "*", 0, 8, 30, 10, "Ağ keşfi: tüm PLC'lere tarama",
     "Saldırı öncesi keşif; proses etkilenmez"),
    ("weld_calib", "T0836", "PLC_BS1", 0, 11, 0, 40, "Kaynak akımı kalibrasyonu %12 düşürüldü (gizli)",
     "Zayıf punta kaynağı → gövde dayanımı / kalite sabotajı"),
    ("oven_spoof", "T0856", "PLC_PO1", 0, 15, 30, 45, "Fırın sıcaklık sensörü -15 °C sahte gösterildi",
     "Fırın gerçekte aşırı ısınır → boya kusuru, yangın riski"),
    ("conv_cmd", "T0855", "PLC_AS1", 1, 9, 0, 15, "Konveyöre yetkisiz hız komutları",
     "Hat dengesizliği, işçi güvenliği riski"),
    ("torque_param", "T0836", "PLC_AS1", 1, 16, 0, 30, "Sıkma torku parametresi %6 düşürüldü",
     "Emniyet kritik cıvatalar gevşek → geri çağırma riski"),
    ("prog_download", "T0843", "PLC_BS1", 2, 2, 30, 5, "Gece vardiyası dışında PLC'ye program indirme",
     "Kontrol mantığı değiştirildi (kalıcılık)"),
    ("cool_valve", "T0831", "PLC_BS1", 2, 7, 10, 15, "Değiştirilen mantık soğutma vanasını kapalı tutuyor",
     "Elektrot aşırı ısınır → ekipman hasarı, duruş"),
    ("dos", "T0814", "PLC_PO1", 2, 12, 0, 10, "Boyahane PLC'sine paket seli (DoS)",
     "İzleme kaybı, bayat veri"),
    ("mitm_replay", "T0830", "PLC_AS1", 3, 8, 0, 30, "Montaj hattında araya girme + veri tekrarı",
     "Operatör eski veriyi görür (görünüm manipülasyonu)"),
    ("air_drift", "T0856", "PLC_UT", 3, 15, 0, 60, "Hava basıncı sensöründe yavaş kayma (+0,45 bar)",
     "Gerçek basınç düşer → kaynak kuvveti düşer"),
    ("fan_bruteforce", "T0806", "PLC_PO1", 4, 9, 30, 10, "Fırın fanı çıkışı hızla aç/kapa yapıldı",
     "Mekanik yıpranma, hava debisi dalgalanması"),
]


def build_scenarios(seed: int = 0, jitter_min: int = 10) -> list[Scenario]:
    """Saldırı zamanları tohuma göre ±jitter kadar kaydırılır (ezber önlemek için)."""
    rng = np.random.default_rng(10_000 + seed)
    out = []
    for i, (kind, tech, asset, d, hh, mm, dur, title, impact) in enumerate(_CATALOG):
        j = int(rng.integers(-jitter_min, jitter_min + 1)) * 60
        out.append(Scenario(f"S{i+1:02d}", kind, tech, asset, _at(d, hh, mm) + j, dur * 60, title, impact))
    return out
