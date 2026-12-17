"""Varlık envanteri ve etiket (tag) sözlüğü.

Sistem sütun adlarına değil bu meta veriye bakar: başka bir tesise uyarlamak için
yalnızca ASSETS ve TAGS tablolarını değiştirmek yeterlidir.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Asset:
    id: str
    name: str
    zone: str
    purdue: int          # Purdue seviyesi (1 = temel kontrol, 3 = operasyon)
    criticality: int     # 1 (düşük) .. 5 (emniyet/kalite kritik)
    ip: str


ASSETS = {a.id: a for a in [
    Asset("PLC_BS1", "Punta kaynak hücresi PLC + robot R1", "Gövde atölyesi", 1, 5, "10.10.1.10"),
    Asset("PLC_PO1", "Boya kürleme fırını PLC", "Boyahane", 1, 4, "10.10.2.10"),
    Asset("PLC_AS1", "Montaj konveyörü + sıkma istasyonu PLC", "Montaj", 1, 5, "10.10.3.10"),
    Asset("PLC_UT", "Basınçlı hava kompresör PLC", "Yardımcı tesisler", 1, 3, "10.10.4.10"),
    Asset("MES", "Üretim yürütme sistemi (MES)", "Operasyon", 3, 2, "10.20.0.5"),
]}


@dataclass(frozen=True)
class Tag:
    name: str
    asset: str
    kind: str            # analog | binary | net_count | net_gauge
    unit: str
    desc: str


_T = [
    ("MES_Running", "MES", "binary", "", "Üretim aktif"),
    ("MES_Variant", "MES", "binary", "", "Araç varyantı (0=A, 1=B)"),
    ("BS1_WeldCurrent_SP", "PLC_BS1", "analog", "kA", "Kaynak akımı ayar değeri"),
    ("BS1_WeldCurrent", "PLC_BS1", "analog", "kA", "Kaynak akımı (ölçülen)"),
    ("BS1_WeldForce", "PLC_BS1", "analog", "kN", "Elektrot kuvveti"),
    ("BS1_TipTemp", "PLC_BS1", "analog", "°C", "Elektrot ucu sıcaklığı"),
    ("BS1_TipWear", "PLC_BS1", "analog", "%", "Elektrot aşınma sayacı"),
    ("BS1_CoolFlow", "PLC_BS1", "analog", "L/dk", "Soğutma suyu debisi"),
    ("BS1_CoolTemp", "PLC_BS1", "analog", "°C", "Soğutma suyu giriş sıcaklığı"),
    ("BS1_CoolValve", "PLC_BS1", "binary", "", "Soğutma vanası"),
    ("BS1_RobotCurrent", "PLC_BS1", "analog", "A", "Robot motor akımı"),
    ("BS1_CycleTime", "PLC_BS1", "analog", "sn", "Çevrim süresi"),
    ("PO1_Temp_SP", "PLC_PO1", "analog", "°C", "Fırın sıcaklık ayar değeri"),
    ("PO1_Temp", "PLC_PO1", "analog", "°C", "Fırın sıcaklığı"),
    ("PO1_BurnerValve", "PLC_PO1", "analog", "%", "Brülör vanası açıklığı"),
    ("PO1_GasFlow", "PLC_PO1", "analog", "m3/h", "Doğalgaz debisi"),
    ("PO1_ExhaustTemp", "PLC_PO1", "analog", "°C", "Egzoz sıcaklığı"),
    ("PO1_FanSpeed", "PLC_PO1", "analog", "rpm", "Sirkülasyon fanı devri"),
    ("PO1_Airflow", "PLC_PO1", "analog", "m3/h", "Fırın hava debisi"),
    ("AS1_ConvSpeed_SP", "PLC_AS1", "analog", "m/dk", "Konveyör hız ayar değeri"),
    ("AS1_ConvSpeed", "PLC_AS1", "analog", "m/dk", "Konveyör hızı"),
    ("AS1_ConvCurrent", "PLC_AS1", "analog", "A", "Konveyör motor akımı"),
    ("AS1_Torque_SP", "PLC_AS1", "analog", "Nm", "Sıkma torku ayar değeri"),
    ("AS1_Torque", "PLC_AS1", "analog", "Nm", "Sıkma torku (ölçülen)"),
    ("AS1_Angle", "PLC_AS1", "analog", "°", "Sıkma açısı"),
    ("UT_AirPressure", "PLC_UT", "analog", "bar", "Basınçlı hava hattı basıncı"),
    ("UT_CompressorOn", "PLC_UT", "binary", "", "Kompresör çalışıyor"),
]
NET_PLCS = ["BS1", "PO1", "AS1"]
_NET = [
    ("PktRate", "net_count", "pkt", "Paket sayısı"),
    ("ReadReq", "net_count", "adet", "Okuma isteği sayısı"),
    ("WriteReq", "net_count", "adet", "Yazma isteği sayısı"),
    ("ErrResp", "net_count", "adet", "Hata yanıtı sayısı"),
    ("ProgDL", "net_count", "adet", "Program indirme olayı"),
    ("UniqueSrc", "net_gauge", "adet", "Farklı kaynak IP sayısı"),
    ("Latency", "net_gauge", "ms", "Yanıt gecikmesi"),
]
for _p in NET_PLCS:
    for _n, _k, _u, _d in _NET:
        _T.append((f"NET_{_p}_{_n}", f"PLC_{_p}", _k, _u, f"{_d} (PLC_{_p})"))

TAGS = {t[0]: Tag(*t) for t in _T}
TAG_NAMES = list(TAGS)
MODE_TAG = "MES_Running"
# Fiziksel bağımlılıklar: bir varlığın etiketleri hangi komşu varlıklarla açıklanabilir
LINKS = {"PLC_BS1": ["PLC_UT"], "PLC_UT": ["PLC_BS1"]}
CONTEXT_ASSET = "MES"
# Ayar değerleri (…_SP) ölçümlerden değil reçeteden türetilir: yalnız MES bağlamı, diğer ayar
# değerleri ve burada bildirilen reçete girdileriyle açıklanır (ör. aşınma kompanzasyonu).
SP_INPUTS = {"BS1_WeldCurrent_SP": ["BS1_TipWear"]}


def tags_of(kind: str, columns=None) -> list[str]:
    return [t.name for t in TAGS.values() if t.kind == kind and (columns is None or t.name in columns)]


def asset_of(tag: str) -> Asset:
    return ASSETS[TAGS[tag].asset]
