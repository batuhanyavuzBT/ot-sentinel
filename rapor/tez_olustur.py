"""Tez formatındaki proje raporunu üretir:  python rapor/tez_olustur.py

Önce `python -m otsentinel run` ve `python -m otsentinel benchmark` çalıştırılmış olmalıdır;
rapordaki tüm sayılar ve çizelgeler outputs/ altındaki sonuç dosyalarından okunur.
Kapak bilgileri rapor/bilgiler.json dosyasından gelir.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from otsentinel.assets import ASSETS, TAGS, tags_of          # noqa: E402
from otsentinel.attacks import TECHNIQUES, build_scenarios   # noqa: E402
from otsentinel.sentinel import Config                       # noqa: E402
from tez_motor import LH, Tez, derle                         # noqa: E402

OUT, RAP = ROOT / "outputs", ROOT / "rapor"
B = json.loads((RAP / "bilgiler.json").read_text(encoding="utf-8"))


def tr(x, nd=2):
    return "–" if pd.isna(x) else f"{x:.{nd}f}".replace(".", ",")


# ------------------------------------------------------------------ sonuç verileri
bench = pd.read_csv(OUT / "kiyaslama_ozet.csv", index_col=0)
olay = pd.read_csv(OUT / "kiyaslama_olay_bazinda.csv")
scn = pd.read_csv(OUT / "kiyaslama_senaryo_bazinda.csv")
abl = pd.read_csv(OUT / "model_sonuclari.csv")
inv = pd.read_csv(OUT / "degismezler.csv")
ozet = json.loads((OUT / "ozet.json").read_text(encoding="utf-8"))
SC = build_scenarios(0)
CFG = Config()

N_SEED = len(olay)
N_SC = int(olay["senaryo_toplam"].iloc[0])
TOT, HIT = int(olay["senaryo_toplam"].sum()), int(olay["senaryo_yakalanan"].sum())
FALSE_INC = int(olay["yanlis_olay"].sum())
TEST_DAYS = 5 * N_SEED
OLD_HIT, OLD_FALSE = int(olay["ortalama_kurali_yakalanan"].sum()), int(olay["ortalama_kurali_yanlis_olay"].sum())
MED_DELAY = scn["gecikme_s"].median()
ASSET_OK, TECH_OK = int(olay["dogru_varlik"].sum()), int(olay["dogru_teknik"].sum())
per_sc = scn.groupby("senaryo").agg(oran=("yakalandi", "mean"), n=("yakalandi", "sum"),
                                    gecikme=("gecikme_s", "median"), varlik=("dogru_varlik", "sum"),
                                    teknik=("dogru_teknik", "sum"))
MISSED = per_sc[per_sc["n"] < N_SEED]
ens, ae, zs, ivr = (bench.loc[k] for k in ["Topluluk", "Autoencoder", "Z-Score (taban)", "Değişmez kalıntısı"])
a_inv = abl[abl["oznitelik"] == "pencere+degismez"].set_index("model")
a_raw = abl[abl["oznitelik"] == "pencere"].set_index("model")
N_INV = int(inv["secildi"].sum())


# ------------------------------------------------------------------ şemalar
def _box(ax, x, y, w, h, text, fc="#eaf2fd", ec="#257de0", fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#191919",
            fontweight="bold" if bold else "normal")


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.1))


def sema_mimari(path):
    fig, ax = plt.subplots(figsize=(9.2, 3.5)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")
    _box(ax, 0.1, 2.9, 2.2, 1.2, "Historian\n(proses etiketleri)", fc="#f3f3f3", ec="#666666")
    _box(ax, 0.1, 0.5, 2.2, 1.2, "Ağ sensörü\n(protokol sayaçları)", fc="#f3f3f3", ec="#666666")
    _box(ax, 3.0, 2.9, 2.3, 1.2, "Pencere\nöznitelikleri")
    _box(ax, 3.0, 0.5, 2.3, 1.2, "Proses değişmezi\nmadenciliği (Lasso)", fc="#fdeee6", ec="#f47230")
    _box(ax, 6.0, 1.7, 2.2, 1.2, "Dedektörler\nPCA · LOF · AE ·\nkalıntı", fs=8)
    _box(ax, 8.8, 2.9, 2.9, 1.2, "Topluluk skoru\n+ doğrulama eşiği")
    _box(ax, 8.8, 0.5, 2.9, 1.2, "Olay yönetimi: varlık,\nönem, ATT&CK tekniği", fc="#e6f6f2", ec="#00b894", bold=True)
    for a in [(2.3, 3.5, 3.0, 3.5), (2.3, 1.1, 3.0, 1.1), (2.3, 3.3, 3.0, 1.4), (5.3, 3.5, 6.0, 2.6), (5.3, 1.1, 6.0, 2.0),
              (8.2, 2.5, 8.8, 3.3), (10.25, 2.9, 10.25, 1.7)]:
        _arrow(ax, *a)
    ax.text(10.4, 2.3, "alarm", fontsize=8, color="#666666")
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def sema_tesis(path):
    fig, ax = plt.subplots(figsize=(9.2, 4.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 5.6); ax.axis("off")
    for y, t in [(4.35, "Seviye 3\nOperasyon"), (2.75, "Seviye 2\nDenetim"), (1.0, "Seviye 1\nTemel kontrol")]:
        ax.text(0.05, y + 0.45, t, fontsize=8, color="#666666", va="center")
    _box(ax, 4.6, 4.3, 2.8, 0.95, "MES (reçete, varyant,\nüretim durumu)", fc="#f3f3f3", ec="#666666")
    _box(ax, 2.2, 2.7, 2.4, 0.95, "SCADA / Historian", fc="#f3f3f3", ec="#666666")
    _box(ax, 5.0, 2.7, 2.0, 0.95, "HMI", fc="#f3f3f3", ec="#666666")
    _box(ax, 7.4, 2.7, 2.6, 0.95, "Mühendislik\nistasyonu (EWS)", fc="#f3f3f3", ec="#666666")
    _box(ax, 10.3, 2.7, 1.6, 0.95, "OT Sentinel\n(pasif izleme)", fc="#e6f6f2", ec="#00b894", bold=True, fs=8)
    xs = [1.5, 4.2, 6.9, 9.6]
    for x, (aid, lab) in zip(xs, [("PLC_BS1", "Gövde atölyesi\npunta kaynak hücresi"), ("PLC_PO1", "Boyahane\nkürleme fırını"),
                                  ("PLC_AS1", "Montaj\nkonveyör + sıkma"), ("PLC_UT", "Yardımcı tesis\nbasınçlı hava")]):
        _box(ax, x, 0.95, 2.3, 1.05, f"{aid}\n{lab}", fs=8)
        _arrow(ax, x + 1.15, 2.35, x + 1.15, 2.0)
    ax.plot([1.6, 11.9], [2.35, 2.35], color="#666666", lw=1.4)
    ax.text(1.6, 2.42, "Kontrol ağı (endüstriyel Ethernet)", fontsize=7.5, color="#666666")
    for x in [3.4, 6.0, 8.7, 11.1]:
        ax.plot([x, x], [2.35, 2.7], color="#666666", lw=1.1)
    _arrow(ax, 6.0, 4.3, 6.0, 3.65)
    _arrow(ax, 8.55, 0.95, 3.0, 0.95) if False else None
    ax.annotate("", xy=(3.8, 0.75), xytext=(9.6, 0.75), arrowprops=dict(arrowstyle="-|>", color="#f47230", lw=1.2, ls="--"))
    ax.text(6.7, 0.42, "basınçlı hava → elektrot kuvveti (fiziksel bağımlılık)", fontsize=7.5, color="#f47230", ha="center")
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------ içerik
def kapak(pdf: Tez):
    """Bölüm rapor şablonundaki kapak düzeni."""
    pdf.add_page()
    pdf.ln(8)
    pdf.set_font("T", "B", 14)
    for line in ["T.C.", B["universite"], B["fakulte"], B["bolum"]]:
        pdf.cell(0, 8.5, line, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(26)
    pdf.set_font("T", "B", 17)
    pdf.multi_cell(0, 9.5, B["baslik"], align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(22)
    pdf.set_font("T", "B", 13)
    pdf.cell(0, 8, B["ders"], align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(24)
    pdf.set_font("T", "", 12)
    for line in [f"Dersi Veren: {B['danisman']}", f"Hazırlayan: {B['ogrenci']}", f"NO: {B['numara']}"]:
        pdf.cell(0, 8, line, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(-48)
    pdf.set_font("T", "B", 12)
    pdf.cell(0, 8, B["tarih"], align="C", new_x="LMARGIN", new_y="NEXT")


def on_sayfalar(pdf: Tez):
    pdf.start_front()
    pdf.front_title("ÖZET")
    pdf.p(f"""Otomotiv fabrikalarında kaynak robotları, boya fırınları ve montaj hatları programlanabilir kontrolörlerle
    (PLC) yönetilir; bu operasyonel teknoloji (OT) ağlarına yönelik bir siber saldırı yalnızca üretimi durdurmakla kalmaz,
    fark edilmeden ürün kalitesini ve emniyetini de bozabilir. Bu çalışmada, saldırı örneği gerektirmeden yalnızca normal
    çalışma verisinden öğrenen, uçtan uca bir OT anomali tespit sistemi (OT Sentinel) geliştirilmiştir. Sistem; punta
    kaynak hücresi, boya kürleme fırını, montaj hattı ve basınçlı hava tesisinden oluşan bir otomotiv fabrikasının
    {len(tags_of('analog')) + len(tags_of('binary'))} proses etiketi ile {len(tags_of('net_count')) + len(tags_of('net_gauge'))}
    ağ sayacını 5 saniyelik çözünürlükte izler. Çalışmanın temel katkısı, etiketler arasındaki fiziksel ilişkileri
    (proses değişmezleri) varlık topolojisiyle kısıtlanmış seyrek regresyonla (Lasso) veriden otomatik olarak çıkaran ve
    bu ilişkilerin kalıntılarını öznitelik olarak kullanan veri madenciliği yaklaşımıdır. Kalıntılar, kayan pencere
    öznitelikleriyle birlikte PCA, Yerel Aykırılık Faktörü (LOF), otokodlayıcı ve kalıntı tabanlı dedektörlerden oluşan
    bir toplulukla skorlanmakta; alarmlar olaylara dönüştürülerek etkilenen varlık, önem derecesi ve aday MITRE ATT&CK
    for ICS tekniği ile zenginleştirilmektedir.""")
    pdf.p(f"""Sistem, MITRE ATT&CK for ICS tekniklerine eşlenmiş {N_SC} saldırı senaryosu içeren simülasyon verisi üzerinde,
    {N_SEED} bağımsız tohumla değerlendirilmiştir. Topluluk modeli toplam {TOT} saldırının {HIT} tanesini
    (%{tr(100 * HIT / TOT, 0)}) medyan {tr(MED_DELAY, 0)} saniye gecikmeyle yakalamış, {TEST_DAYS} günlük test verisinde
    {FALSE_INC} yanlış olay üretmiştir. Klasik limit alarmı (Z-skor) aynı saldırıların ortalama {tr(zs['attacks_detected_mean'], 1)}
    tanesini yakalayabilmiştir. Ablasyon deneyi, proses değişmezi özniteliklerinin topluluk F1 skorunu
    {tr(a_raw.loc['Topluluk', 'f1'])} değerinden {tr(a_inv.loc['Topluluk', 'f1'])} değerine çıkardığını ve ölçüm değerleri normal
    aralıkta kalan gizli saldırıların ancak bu öznitelikler sayesinde görünür olduğunu göstermiştir.""")
    pdf.p("**Anahtar Kelimeler:** Operasyonel teknoloji güvenliği, endüstriyel kontrol sistemleri, anomali tespiti, "
          "veri madenciliği, proses değişmezleri, otomotiv üretimi, MITRE ATT&CK for ICS.", align="L")

    pdf.front_title("ABSTRACT")
    pdf.p(f"""**{B['baslik_en']}**""", align="C")
    pdf.p(f"""In automotive plants, welding robots, paint ovens and assembly lines are driven by programmable logic
    controllers (PLCs). A cyber attack on these operational technology (OT) networks may not only halt production but
    also silently degrade product quality and safety. This study presents OT Sentinel, an end-to-end OT anomaly detection
    system that learns only from normal operation data and requires no attack samples. The system monitors
    {len(tags_of('analog')) + len(tags_of('binary'))} process tags and {len(tags_of('net_count')) + len(tags_of('net_gauge'))}
    network counters of a simulated automotive plant (spot-welding cell, paint curing oven, assembly line and compressed-air
    utility) at 5-second resolution. The main contribution is a data mining approach that automatically extracts physical
    relations between tags (process invariants) using sparse regression (Lasso) constrained by asset topology, and uses
    the residuals of these relations as features. Together with sliding-window features, the residuals are scored by an
    ensemble of PCA, Local Outlier Factor, an autoencoder and a residual-based detector; alarms are aggregated into
    incidents enriched with the affected asset, a severity level and candidate MITRE ATT&CK for ICS techniques.""")
    pdf.p(f"""The system was evaluated on simulated data containing {N_SC} attack scenarios mapped to MITRE ATT&CK for ICS,
    using {N_SEED} independent random seeds. The ensemble detected {HIT} of {TOT} attacks ({100 * HIT / TOT:.0f}%) with a
    median delay of {MED_DELAY:.0f} seconds and produced {FALSE_INC} false incidents over {TEST_DAYS} days of test data,
    whereas a classical limit alarm (z-score) detected {zs['attacks_detected_mean']:.1f} of {N_SC} attacks on average. An ablation
    study showed that invariant features raise the ensemble F1 score from {a_raw.loc['Topluluk', 'f1']:.2f} to
    {a_inv.loc['Topluluk', 'f1']:.2f}, and that stealthy attacks whose measurements remain within normal ranges become visible
    only through these features.""")
    pdf.p("**Keywords:** Operational technology security, industrial control systems, anomaly detection, data mining, "
          "process invariants, automotive manufacturing, MITRE ATT&CK for ICS.", align="L")

    pdf.index("İÇİNDEKİLER", pdf.known["toc"], leveled=True, in_toc=False)
    pdf.index("ŞEKİLLER DİZİNİ", pdf.known["fig"])
    pdf.index("ÇİZELGELER DİZİNİ", pdf.known["tab"])

    pdf.front_title("SİMGELER ve KISALTMALAR DİZİNİ")
    kis = [("AE", "Otokodlayıcı (Autoencoder)"), ("ATT&CK", "Adversarial Tactics, Techniques and Common Knowledge"),
           ("CRISP-DM", "Cross-Industry Standard Process for Data Mining"), ("DoS", "Hizmet engelleme (Denial of Service)"),
           ("EWS", "Mühendislik istasyonu (Engineering Workstation)"), ("HMI", "İnsan-makine arayüzü"),
           ("ICS", "Endüstriyel kontrol sistemi (Industrial Control System)"), ("IT", "Bilgi teknolojisi"),
           ("LOF", "Yerel Aykırılık Faktörü (Local Outlier Factor)"), ("MES", "Üretim yürütme sistemi"),
           ("OT", "Operasyonel teknoloji"), ("PCA", "Temel bileşenler analizi"), ("PLC", "Programlanabilir mantık denetleyici"),
           ("PR-AUC", "Kesinlik–duyarlılık eğrisi altındaki alan"), ("ROC-AUC", "ROC eğrisi altındaki alan"),
           ("SCADA", "Merkezi denetim ve veri toplama sistemi"), ("SIEM", "Güvenlik bilgi ve olay yönetimi"),
           ("SP", "Ayar değeri (setpoint)"), ("R²", "Belirlilik katsayısı"), ("σ", "Standart sapma"),
           ("z", "Standartlaştırılmış değer (z-skoru)")]
    pdf.tablo("", ["Kısaltma / Simge", "Açıklama"], [list(k) for k in kis],
              [28, 100], size=10.5, label="")


def bolum_giris(pdf: Tez):
    pdf.h1("GİRİŞ")
    pdf.p("""Operasyonel teknoloji (OT), fiziksel süreçleri izleyen ve yöneten donanım ve yazılımların bütünüdür:
    programlanabilir mantık denetleyiciler (PLC), robot kontrolörleri, SCADA sunucuları ve bunları birbirine bağlayan
    endüstriyel ağlar. Bilgi teknolojisi (IT) sistemlerinde öncelik verinin gizliliğiyken OT sistemlerinde öncelik
    sürecin kesintisiz ve emniyetli çalışmasıdır (Stouffer vd. 2023). Onlarca yıl boyunca dış dünyadan yalıtılmış
    çalışacağı varsayılarak tasarlanan bu sistemler, Endüstri 4.0 ile birlikte kurumsal ağlara, bulut servislerine ve
    tedarikçi bağlantılarına açılmış; kimlik doğrulaması içermeyen endüstriyel protokoller ve yıllarca
    güncellenemeyen kontrolörler saldırı yüzeyini büyütmüştür.""")
    pdf.p("""Stuxnet, bir saldırganın kontrol mantığını değiştirirken operatör ekranlarına normal değerler
    gösterebildiğini ortaya koymuştur (Langner 2011). 2015 yılındaki Ukrayna elektrik dağıtım saldırısı ise OT
    sistemlerine uzaktan erişimin doğrudan fiziksel sonuç doğurabildiğini göstermiştir (Lee vd. 2016). Otomotiv sektörü
    bu tehditten payını almıştır: 2017'deki WannaCry salgınında ve 2022'de bir tedarikçiye yönelik saldırıda büyük
    üreticilerin fabrikalarında üretimin durdurulduğu basına yansımıştır. Tam zamanında üretim yapan, yüzlerce robotun
    senkron çalıştığı bir otomotiv fabrikasında birkaç saatlik duruş dahi milyonlarca liralık kayba yol açar.""")
    pdf.p("""Üretimin durması görünür bir sonuçtur. Daha sinsi olan, kaliteye yönelik sabotajdır: punta kaynak
    akımının yüzde on düşürülmesi ya da emniyet kritik bir cıvatanın sıkma torkunun azaltılması hattı durdurmaz,
    alarm üretmez, ancak kusurlu araçların sahaya çıkmasına ve geri çağırmalara neden olabilir. Bu tür saldırılarda
    ölçülen değerler çoğu zaman normal çalışma aralığının içinde kalır; dolayısıyla klasik limit alarmları ve imza
    tabanlı saldırı tespit sistemleri yetersiz kalır.""")
    pdf.h2("Problem Tanımı")
    pdf.p("""Bu çalışmanın ele aldığı problem şudur: bir otomotiv fabrikasının proses verisi (sensör, aktüatör ve
    ayar değerleri) ile kontrol ağı trafiğinin özet sayaçları verildiğinde, siber saldırı kaynaklı anormal
    davranışlar, daha önce hiç saldırı örneği görülmeden, düşük yanlış alarm oranıyla ve operatöre eyleme
    dönüştürülebilir bilgi (hangi varlık, ne kadar önemli, olası saldırı tekniği) sunacak biçimde nasıl tespit
    edilebilir? Gerçek tesislerde etiketli saldırı verisi bulunmadığından problem, denetimsiz (tek sınıflı) bir veri
    madenciliği problemi olarak ele alınmıştır.""")
    pdf.h2("Amaç ve Kapsam")
    pdf.p("""Çalışmanın amacı, yukarıdaki problemi çözen ve bir güvenlik operasyon merkezinde kullanılabilecek
    olgunlukta, uçtan uca bir sistem tasarlamak, gerçeklemek ve nicel olarak değerlendirmektir. Kapsam; bir otomotiv
    fabrikasının üç üretim hücresi ile bir yardımcı tesisinin simülasyonu, veri hazırlama ve öznitelik çıkarımı,
    proses ilişkilerinin veriden madenlenmesi, beş farklı denetimsiz dedektörün karşılaştırılması, alarmların olaya
    dönüştürülmesi ve sonuçların çok tohumlu deneylerle raporlanmasıdır. Ağ paketlerinin derin incelenmesi ve
    saldırıya otomatik müdahale kapsam dışındadır; sistem pasif bir izleme çözümüdür.""")
    pdf.h2("Çalışmanın Katkıları")
    pdf.bullets([
        "**Topoloji kısıtlı proses değişmezi madenciliği:** Etiketler arasındaki fiziksel ilişkiler, çalışma moduna duyarlı "
        "seyrek regresyon modelleriyle normal veriden otomatik çıkarılmakta; açıklayıcı değişkenler varlık envanterindeki "
        "komşuluklarla sınırlandırılarak yorumlanabilir ve yerelleştirilebilir kalıntılar elde edilmektedir.",
        "**Proses ve ağ verisinin birlikte kullanımı:** Fiziksel süreç ölçümleri ile PLC bazlı protokol sayaçları tek bir "
        "öznitelik uzayında birleştirilmiş, böylece hem ağ keşfi gibi süreci etkilemeyen hem de ağda iz bırakmayan "
        "saldırılar aynı sistemle yakalanmıştır.",
        "**Alarmdan olaya:** Ham alarmlar birleştirilerek olaylara dönüştürülmüş; her olay için kök neden öznitelikleri, "
        "etkilenen varlık, önem derecesi ve aday MITRE ATT&CK for ICS tekniği üretilmiştir.",
        "**Otomotiv odaklı açık deney ortamı:** Punta kaynak, boya fırını ve sıkma istasyonunu içeren, on bir saldırı "
        "senaryolu, tohumla yeniden üretilebilir bir simülatör ve değerlendirme düzeni sunulmuştur.",
    ])
    pdf.h2("Raporun Düzeni")
    pdf.p("""İkinci bölümde OT güvenliği ve anomali tespitiyle ilgili temel kavramlar, literatür ve kullanılan
    teknolojiler açıklanmıştır. Üçüncü bölümde sistemden beklenen gereksinimler ve bunlara karşılık alınan tasarım
    kararları verilmiştir. Dördüncü bölümde sistem mimarisi, simüle edilen tesis, veri seti ve saldırı senaryoları;
    beşinci bölümde öznitelik çıkarımı, proses değişmezi madenciliği, dedektörler ve olay yönetimi anlatılmıştır.
    Altıncı bölümde test ve değerlendirme sonuçları sunulmuş, yedinci bölümde sonuçlar tartışılarak sınırlılıklar ve
    sisteme eklenebilecekler belirtilmiştir.""")


def bolum_literatur(pdf: Tez):
    pdf.h1("TEMEL KAVRAMLAR")
    pdf.h2("OT Mimarisi ve Güvenlik Çerçeveleri")
    pdf.p("""Endüstriyel tesislerin ağ mimarisi genellikle Purdue referans modeliyle tanımlanır (Williams 1994).
    Modelde sıfırıncı seviye fiziksel süreci (sensörler, aktüatörler), birinci seviye temel kontrolü (PLC ve robot
    kontrolörleri), ikinci seviye denetimi (SCADA, HMI), üçüncü seviye üretim operasyonlarını (MES), üst seviyeler
    ise kurumsal sistemleri kapsar. NIST SP 800-82 (Stouffer vd. 2023) ve IEC 62443 standart ailesi (IEC 2018), bu
    seviyelerin bölgelere ayrılmasını ve bölgeler arası trafiğin denetlenmesini önerir. Ancak bölgelendirme tek başına
    yeterli değildir: yetkili bir mühendislik istasyonu ele geçirildiğinde saldırgan meşru kanalları kullanır. Bu
    nedenle sürecin kendisini izleyen tespit mekanizmaları savunmanın tamamlayıcı katmanıdır.""")
    pdf.p("""MITRE ATT&CK for ICS bilgi tabanı, gerçek olaylarda gözlenen saldırgan davranışlarını taktik ve teknik
    düzeyinde sınıflandırır (Alexander vd. 2020). Parametre değiştirme (T0836), raporlama mesajını sahteleme (T0856),
    yetkisiz komut mesajı (T0855) ve program indirme (T0843) gibi teknikler, bu çalışmadaki saldırı senaryolarının ve
    olay raporlarının ortak dilini oluşturmaktadır.""")
    pdf.h2("Endüstriyel Kontrol Sistemlerinde Anomali Tespiti")
    pdf.p("""Anomali tespiti, verinin çoğunluğunun uyduğu örüntüden sapan gözlemlerin bulunmasıdır (Chandola vd.
    2009). Endüstriyel kontrol sistemlerinde çalışmalar ağırlıklı olarak su arıtma ve dağıtım test düzeneklerinden elde
    edilen veri setleri üzerinde yürütülmüştür. SWaT test düzeneği (Mathur ve Tippenhauer 2016) ve bu düzenekten
    toplanan veri seti (Goh vd. 2017), 51 etiketli bir su arıtma sürecinde 36 saldırı içerir ve alanın fiilî
    kıyaslama verisi olmuştur. BATADAL yarışması su dağıtım şebekelerindeki saldırıların tespitini konu almış
    (Taormina vd. 2018); HAI veri seti ise türbin, kazan ve su arıtma süreçlerini donanım döngüde simülasyonla
    birleştirmiştir (Shin vd. 2020). Otomotiv üretim hücrelerine ait, saldırı etiketli açık bir veri seti
    bulunmamaktadır; bu durum bu çalışmada simülasyon kullanılmasının başlıca gerekçesidir.""")
    pdf.p("""Yöntem açısından literatür iki ana kola ayrılır. Birinci kol, genel amaçlı denetimsiz öğrenme
    yöntemlerini süreç verisine uygular: tek sınıflı destek vektör makineleri ve derin sinir ağları (Inoue vd. 2017),
    evrişimli ağlar (Kravchik ve Shabtai 2018) ve yeniden yapılandırma hatasına dayalı otokodlayıcılar (Sakurada ve
    Yairi 2014). İkinci kol, sürecin fiziğinden yararlanır: Adepu ve Mathur (2016), tasarım belgelerinden elle
    çıkarılan proses değişmezlerinin ihlalini saldırı göstergesi olarak kullanmış; Feng vd. (2019) ise değişmezlerin
    veriden sistematik biçimde üretilmesi için bir çerçeve önermiştir. Bu çalışma iki kolu birleştirmekte, değişmezleri
    veriden madenleyip kalıntılarını genel amaçlı dedektörlere öznitelik olarak vermektedir.""")
    pdf.h2("Kullanılan Denetimsiz Yöntemler")
    pdf.p("""**Temel bileşenler analizi (PCA)** veriyi, varyansın büyük bölümünü taşıyan düşük boyutlu bir alt uzaya
    izdüşürür; normal gözlemler bu alt uzaydan küçük hatayla geri kurulurken değişkenler arası korelasyon yapısını
    bozan gözlemlerin yeniden yapılandırma hatası büyür. **Yalıtım ormanı (Isolation Forest)** rastgele bölmelerle
    kurulan ağaçlarda aykırı noktaların köke daha yakın yalıtıldığı gözlemine dayanır (Liu vd. 2008). **Yerel
    Aykırılık Faktörü (LOF)**, bir noktanın yerel yoğunluğunu komşularınınkiyle karşılaştırır ve farklı yoğunlukta
    kümeler içeren verilerde bağlamsal aykırılıkları yakalayabilir (Breunig vd. 2000). **Otokodlayıcı**, girdisini
    dar bir gizli katmandan geçirerek yeniden üretmeyi öğrenen bir sinir ağıdır (Hinton ve Salakhutdinov 2006);
    PCA'nın doğrusal olmayan genellemesi olarak düşünülebilir.""")
    pdf.p("""**Lasso regresyonu**, en küçük kareler amaç fonksiyonuna katsayıların mutlak değerleri toplamını ceza
    olarak ekler ve böylece katsayıların çoğunu tam olarak sıfıra indirerek değişken seçimi yapar (Tibshirani 1996).
    Bu özellik, bir etiketin yalnızca fiziksel olarak ilişkili olduğu birkaç etiketle açıklanmasını sağladığı için
    proses değişmezi madenciliğine uygundur.""")
    pdf.h2("Literatürdeki Boşluk")
    pdf.p("""İncelenen çalışmalar üç noktada sınırlıdır. Birincisi, hemen hepsi sürekli süreçler (su, enerji) üzerinedir;
    vardiya, mola ve ürün varyantı gibi çok sayıda çalışma modu içeren kesikli üretim süreçleri az çalışılmıştır.
    İkincisi, çoğu çalışma nokta bazlı F1 skoru raporlamakla yetinir; alarmın hangi varlığı işaret ettiği ve operatöre
    ne söylediği değerlendirilmez. Üçüncüsü, süreç verisi ile ağ verisi genellikle ayrı sistemlerde ele alınır. Bu
    çalışma, otomotiv üretimine özgü çok modlu bir süreçte bu üç boşluğu birlikte hedeflemektedir.""")


    pdf.h2("Kullanılan Teknolojiler")
    pdf.p("""Sistem tümüyle açık kaynak araçlarla geliştirilmiştir. Kullanılan teknolojiler ve sistemdeki görevleri
    aşağıda verilmiştir.""")
    pdf.bullets([
        "**Python (3.11 ve üzeri):** Sistemin tamamının yazıldığı dildir. Veri bilimi kütüphanelerinin olgunluğu ve "
        "kodun okunabilirliği nedeniyle seçilmiştir.",
        "**NumPy ve pandas:** Zaman serisi verisinin tutulması, kayan pencere istatistikleri ve tablo işlemleri için "
        "kullanılmıştır. Veri CSV biçiminde saklanır ve pandas veri çerçevesi olarak işlenir.",
        "**scikit-learn (Pedregosa vd. 2011):** Lasso regresyonu, temel bileşenler analizi, Isolation Forest, yerel "
        "aykırılık faktörü ve çok katmanlı algılayıcı (otokodlayıcı) bu kütüphaneden alınmıştır.",
        "**SciPy:** Sayısal yardımcı işlevler için kullanılmıştır.",
        "**Matplotlib:** Rapordaki şekillerin ve HTML panodaki grafiklerin üretiminde kullanılmıştır.",
        "**joblib:** Eğitilmiş modelin diske kaydedilip canlı izleme ve skorlama sırasında geri yüklenmesini sağlar.",
        "**Python standart kütüphanesi (http.server, threading, json):** Canlı izleme sunucusu ek bir web çatısı "
        "kullanılmadan bu modüllerle yazılmıştır; ekran tarafı düz HTML, CSS ve JavaScript'tir.",
        "**pytest ve GitHub Actions:** Birim testleri pytest ile yazılmıştır; testler kod deposuna her gönderimde "
        "GitHub Actions üzerinde iki Python sürümüyle otomatik çalışır.",
        "**fpdf2:** Bu rapor, sonuç dosyalarından fpdf2 kütüphanesiyle otomatik olarak üretilmektedir; böylece "
        "metindeki sayılar ile deney çıktıları arasında tutarsızlık oluşmaz.",
        "**Git ve GitHub:** Sürüm denetimi ve kodun paylaşımı için kullanılmıştır.",
    ])


def bolum_yontem(pdf: Tez):
    pdf.h1("GEREKSİNİMLER VE TASARIM KARARLARI")
    pdf.p("""Bu bölümde sistemden beklenenler ve bu beklentilere karşılık alınan tasarım kararları özetlenmiştir.""")
    pdf.h2("İşlevsel Gereksinimler")
    pdf.bullets([
        "Sistem yalnızca normal çalışma verisiyle eğitilebilmeli, saldırı örneğine ihtiyaç duymamalıdır.",
        "Proses ölçümleri ile ağ sayaçlarını birlikte değerlendirmeli; değerleri normal aralıkta kalan gizli "
        "manipülasyonları da yakalayabilmelidir.",
        "Art arda gelen alarmları tek bir olayda birleştirmeli; her olay için etkilenen varlığı, kök neden "
        "sinyallerini, önem derecesini ve aday saldırı tekniğini raporlamalıdır.",
        "Hem kayıtlı veriyi toplu olarak hem de akan veriyi satır satır skorlayabilmeli, sonuçları bir ekranda "
        "gösterebilmeli ve olayları başka sistemlere aktarılabilir biçimde (JSON) yazabilmelidir.",
    ])
    pdf.h2("İşlevsel Olmayan Gereksinimler")
    pdf.bullets([
        "**Düşük yanlış alarm:** Operatörün alarmlara güvenini korumak için yanlış olay sayısı haftada birin altında "
        "kalmalıdır.",
        "**Hızlı tespit:** Belirgin saldırılar bir dakika içinde fark edilmelidir.",
        "**Açıklanabilirlik:** Her alarm, hangi sinyalin beklenen davranıştan saptığını gösterebilmelidir.",
        "**Pasiflik:** Sistem kontrol ağına yazmamalı, yalnızca dinlemelidir; üretimi etkileme riski olmamalıdır.",
        "**Yeniden üretilebilirlik:** Tüm deneyler rastgele tohumla tekrarlanabilmeli, rapordaki sayılar koddan "
        "üretilmelidir.",
        "**Hafiflik:** Eğitim ve skorlama sıradan bir dizüstü bilgisayarda, ekran kartı gerektirmeden çalışmalıdır.",
    ])
    pdf.h2("Tasarım Kararları")
    pdf.bullets([
        "**Denetimsiz öğrenme.** Gerçek tesislerde etiketli saldırı verisi bulunmadığı için tek sınıflı yaklaşım "
        "seçilmiş, eşikler de etiket kullanılmadan ayrılmış doğrulama günlerinden belirlenmiştir.",
        "**Proses değişmezleri.** Çok kipli üretim verisinde genel amaçlı dedektörler tek başına yetersiz kaldığı için "
        "sinyaller arasındaki fiziksel ilişkiler açıkça modellenmiş ve kalıntıları özniteliğe dönüştürülmüştür.",
        "**Topoloji kısıtı.** Bir sinyal yalnızca aynı varlıktaki ve fiziksel olarak bağlı varlıklardaki sinyallerle "
        "açıklanır. Bu karar hem sahte ilişkileri engeller hem de alarmın kök nedenini doğrudan verir.",
        "**Topluluk.** Tek bir dedektörün yanlış alarmlarını bastırmak için dört dedektörün skoru birleştirilmiştir.",
        "**Derin öğrenme yerine klasik yöntemler.** Hafiflik ve açıklanabilirlik gereksinimleri nedeniyle küçük bir "
        "otokodlayıcı dışında derin model kullanılmamıştır.",
        "**Simülasyon verisi.** Bir otomotiv tesisinden gerçek veri ve saldırı kaydı elde edilemediği için tesis ve "
        "saldırılar simüle edilmiştir; bu kararın sonuçları Sınırlılıklar başlığında tartışılmıştır.",
        "**Modüler yapı.** Simülatör, öznitelik üretimi, dedektörler, olay katmanı ve arayüz ayrı modüllerdir; gerçek "
        "bir tesise uyarlama yalnızca varlık ve etiket envanterinin değiştirilmesini gerektirir.",
    ])
    pdf.h1("SİSTEM MİMARİSİ")
    pdf.p("""Çalışma, veri madenciliği projeleri için yaygın süreç modeli olan CRISP-DM'in (Wirth ve Hipp 2000)
    adımlarına göre yürütülmüştür: iş probleminin anlaşılması (Bölüm 1), verinin anlaşılması ve hazırlanması
    (Bölüm 4 ve Bölüm 5.1), modelleme (Bölüm 5.2–5.4), değerlendirme (Bölüm 5.5 ve Bölüm 6) ve yaygınlaştırma (komut
    satırı aracı, kayıtlı model, HTML pano ve canlı izleme ekranı). Sistemin genel mimarisi Şekil 4.1'de verilmiştir. Yazılım Python dilinde,
    scikit-learn kütüphanesi (Pedregosa vd. 2011) kullanılarak geliştirilmiştir.""")
    pdf.fig(RAP / "sema_mimari.png", "OT Sentinel sisteminin veri akışı ve bileşenleri.")
    pdf.h2("Simüle Edilen Tesis ve Varlık Envanteri")
    pdf.p("""Saldırı etiketli açık bir otomotiv OT veri seti bulunmadığından ve gerçek bir fabrikada saldırı denemesi
    yapılamayacağından, tesis fiziksel denklemlere dayalı bir simülatörle modellenmiştir. Simülatör dört varlığı
    kapsar (Şekil 4.2, Çizelge 4.1):""")
    pdf.bullets([
        "**Gövde atölyesi – punta kaynak hücresi:** Kaynak akımı araç varyantına ve elektrot aşınmasına göre ayarlanır "
        "(aşınma kompanzasyonu). Elektrot ucu sıcaklığı, akımın karesiyle orantılı ısınma ve soğutma suyu debisiyle orantılı "
        "soğuma içeren birinci dereceden bir ısıl modelle hesaplanır; 140 °C üzerinde aşırı sıcaklık kilitlemesi devreye girer. "
        "Elektrot kuvveti basınçlı hava hattının basıncına bağlıdır.",
        "**Boyahane – kürleme fırını:** Fırın sıcaklığı oransal-integral (PI) kontrolcüyle brülör vanası üzerinden 180 °C'de "
        "tutulur; üretim dışında 120 °C'ye düşürülür. Egzoz sıcaklığı fırın sıcaklığını gecikmeyle izler.",
        "**Montaj – konveyör ve sıkma istasyonu:** Konveyör hızı sabit ayar değerini izler; sıkma torku varyanta göre "
        "110 veya 120 Nm'dir ve sıkma açısı torkla doğrusal ilişkilidir.",
        "**Yardımcı tesis – basınçlı hava:** Kompresör 6,3–6,8 bar arasında histerezisli çalışır; tüketim üretim durumuna bağlıdır.",
    ])
    pdf.p("""Üretim hafta içi 06.00–22.00 arasında iki vardiya hâlinde sürer; üç mola ve hafta sonu duruşu vardır. Araç
    varyantı 20–60 dakikalık partiler hâlinde değişir. Bu düzen, verinin tek bir normal davranış yerine birçok çalışma
    modu içermesine yol açar ve problemi su arıtma gibi sürekli süreçlere göre zorlaştırır. Kontrolcüler gerçek
    değeri değil raporlanan değeri kullanır; dolayısıyla bir sensör sahteciliği yalnızca ekranı değil süreci de bozar.""")
    pdf.fig(RAP / "sema_tesis.png", "Simüle edilen tesisin Purdue seviyelerine göre yerleşimi ve izleme noktası.")
    pdf.tablo("Varlık envanteri.", ["Varlık", "Tanım", "Bölge", "Purdue", "Kritiklik"],
              [[a.id, a.name, a.zone, a.purdue, f"{a.criticality}/5"] for a in ASSETS.values()],
              [16, 52, 28, 12, 14], ["L", "L", "L", "C", "C"])
    pdf.h2("Veri Seti")
    n_an, n_bi = len(tags_of("analog")), len(tags_of("binary"))
    n_net = len(tags_of("net_count")) + len(tags_of("net_gauge"))
    pdf.p(f"""Veri 5 saniyelik örnekleme periyoduyla üretilmiştir. Her tohum için 7 günlük (120.960 satır) saldırısız
    eğitim verisi ve 5 günlük (86.400 satır) saldırı içeren test verisi oluşturulur. Veri {n_an} analog ve {n_bi} ikili
    proses etiketi ile üç PLC'nin her biri için yedişer olmak üzere {n_net} ağ sayacından oluşur (Çizelge 4.2). Ağ
    sayaçları, kontrol ağını pasif dinleyen bir sensörün 5 saniyelik pencerelerde ürettiği özetlerdir: paket sayısı,
    okuma ve yazma isteği sayıları, hata yanıtları, program indirme olayları, farklı kaynak adresi sayısı ve yanıt
    gecikmesi. Normal trafikte SCADA yoklaması, varyant değişimlerindeki reçete yazmaları ve bakım penceresinde
    mühendislik istasyonu bağlantısı modellenmiştir. Test verisinde saldırı altındaki satırların oranı yaklaşık
    yüzde 3,8'dir; bu dengesizlik gerçek duruma uygundur.""")
    pdf.tablo("Veri setindeki etiket grupları.", ["Grup", "Adet", "Örnek etiketler"], [
        ["Analog proses etiketi", n_an, "BS1_WeldCurrent, BS1_TipTemp, PO1_Temp, AS1_Torque, UT_AirPressure"],
        ["İkili proses etiketi", n_bi, "MES_Running, MES_Variant, BS1_CoolValve, UT_CompressorOn"],
        ["Ağ sayacı", len(tags_of("net_count")), "NET_BS1_WriteReq, NET_PO1_PktRate, NET_BS1_ProgDL"],
        ["Ağ göstergesi", len(tags_of("net_gauge")), "NET_AS1_Latency, NET_BS1_UniqueSrc"],
    ], [34, 12, 84], ["L", "C", "L"])
    pdf.h2("Saldırı Senaryoları")
    pdf.p(f"""Test verisine, her biri bir MITRE ATT&CK for ICS tekniğine karşılık gelen {N_SC} saldırı senaryosu
    yerleştirilmiştir (Çizelge 4.3). Senaryolar bilinçli olarak farklı zorluk düzeylerinde seçilmiştir: ağ keşfi ve
    paket seli yalnızca ağ verisinde iz bırakır; kaynak kalibrasyonu ve hava basıncı kayması gibi gizli saldırılarda
    raporlanan değerler nominal görünür ve ağda neredeyse hiç iz yoktur. Saldırı başlangıç zamanları her tohumda
    ±10 dakika rastgele kaydırılmıştır.""")
    pdf.tablo("Saldırı senaryoları ve MITRE ATT&CK for ICS eşlemesi.", ["No", "Teknik", "Hedef", "Senaryo", "Süre"],
              [[s.sid, f"{s.technique} {TECHNIQUES[s.technique]}", s.asset.replace("*", "Tümü"), s.title,
                f"{s.duration_s // 60} dk"] for s in SC], [9, 36, 15, 60, 10], size=8.5)
    pdf.h1("YÖNTEMLER")
    pdf.p("""Bu bölümde ham veriden alarm kararına kadar uygulanan veri madenciliği adımları sırasıyla açıklanmıştır.""")
    pdf.h2("Veri Hazırlama ve Öznitelik Çıkarımı")
    pdf.p(f"""Ham etiketlerden, yalnızca geçmiş değerleri kullanan (nedensel) kayan pencere öznitelikleri üretilir
    (Çizelge 5.1). Pencere uzunluğu {CFG.window * 5} saniyedir. Analog etiketler için ham değer, pencere ortalaması,
    kısa dönem fark ve yüksek frekans gürültü düzeyi hesaplanır. Gürültü düzeyi özniteliği, ardışık farkların pencere
    içindeki standart sapmasının logaritmasıdır; dondurulmuş ya da yeniden oynatılan bir sinyalde doğal sensör
    gürültüsü kaybolduğu için bu öznitelik çöker. Ağ sayaçları pencere içinde toplanıp logaritmik dönüştürülür.
    Tüm öznitelikler eğitim verisinin ortalama ve standart sapmasıyla standartlaştırılır ve ±{tr(CFG.clip, 0)} aralığına
    kırpılır. Eğitimde hiç değişmeyen öznitelikler (örneğin program indirme sayacı) için ölçek küçük bir sabit alınır;
    böylece normalde hiç görülmeyen bir olayın en küçük sapması bile güçlü bir sinyale dönüşür.""")
    pdf.tablo("Öznitelik aileleri.", ["Ek", "Kaynak", "Tanım", "Yakaladığı durum"], [
        ["|raw", "Analog, ikili", "Ham değer", "Aralık dışı değerler"],
        ["|mean", "Analog, ağ göstergesi", "60 sn kayan ortalama", "Kalıcı seviye kaymaları"],
        ["|d", "Analog", "30 sn önceki değere göre fark", "Ani değişimler, salınım"],
        ["|hf", "Analog", "Ardışık farkların log standart sapması", "Donmuş / tekrarlanan sinyal"],
        ["|sum", "Ağ sayacı", "60 sn toplamının log(1+x) dönüşümü", "Trafik hacmi ve türündeki sapma"],
        ["|inv", "Analog", "Proses değişmezi kalıntısı (Bölüm 5.2)", "Fiziksel tutarsızlık, gizli saldırı"],
    ], [12, 30, 48, 40])
    pdf.h2("Proses Değişmezi Madenciliği")
    pdf.p("""Bir proses değişmezi, sistem normal çalıştığı sürece etiketler arasında geçerli kalan ilişkidir: elektrot
    kuvveti hava basıncıyla, sıkma açısı torkla, doğalgaz debisi brülör vanası açıklığıyla orantılıdır. Saldırgan bir
    sensör değerini sahtelediğinde ya da bir parametreyi gizlice değiştirdiğinde tek tek değerler normal aralıkta
    kalabilir, ancak ilişki bozulur. Bu çalışmada değişmezler elle yazılmamış, normal veriden aşağıdaki yöntemle
    çıkarılmıştır.""")
    pdf.p("""Her analog etiket y için, diğer etiketlerin 60 saniyelik ortalamalarından ve eğimlerinden oluşan x
    vektörüyle bir Lasso regresyon modeli kurulur:""")
    pdf.eq("ŷ = b0 + Σ bj·xj ,      min  ||y – ŷ||² / 2n + α Σ |bj|")
    pdf.p(f"""Burada α düzenlileştirme katsayısıdır (α = {tr(CFG.lasso_alpha)}; değişkenler standartlaştırılmıştır).
    Yöntemin dört tasarım kararı vardır:""")
    pdf.bullets([
        "**Topoloji kısıtı.** Bir etiketin açıklayıcıları, varlık envanterine göre aynı PLC'ye, fiziksel olarak bağlı komşu "
        "varlığa (örneğin kaynak hücresi için basınçlı hava tesisi) ve MES bağlam etiketlerine ait olanlarla sınırlandırılır. "
        "Kısıt olmadığında Lasso, tesadüfen eş zamanlı değişen farklı hücrelerin etiketlerini seçmekte ve bir hücredeki "
        "saldırı diğer hücrelerin kalıntılarına bulaşmaktadır.",
        "**Mod duyarlılığı.** Üretim ve duruş modları için ayrı modeller öğrenilir; çünkü ilişkilerin katsayıları moda göre "
        "değişir. Mod geçişini izleyen beş dakikada ilişki tanımsız olduğundan kalıntı sıfırlanır.",
        "**Ayar değeri kuralı.** Ayar değerleri (SP) ölçümlerden değil reçeteden türediğinden yalnızca MES bağlamı ve "
        "diğer ayar değerleriyle açıklanır. Aksi hâlde bir ayar değeri kendi ölçümüyle açıklanır ve saldırganın ayar "
        "değerini değiştirmesi tutarlı görünür.",
        "**Eğim açıklayıcıları.** Isıl süreçlerdeki birinci dereceden gecikmeleri statik bir modelle yakalayabilmek için "
        "etiketlerin pencere eğimleri de açıklayıcı olarak eklenir.",
    ])
    pdf.p(f"""Modeller mod bilgisiyle birlikte hedef etiketin varyansının en az yüzde {tr(100 * CFG.min_r2, 0)}'ini
    açıklıyorsa (R² ≥ {tr(CFG.min_r2, 1)}) ilişki değişmez olarak kabul edilir. Çalışma anında kalıntı, ilgili modun
    eğitim kalıntısı standart sapmasına bölünerek standartlaştırılır:""")
    pdf.eq("r = ( y – ŷ ) / σ_mod")
    pdf.p("""Elde edilen r değerleri, |inv ekiyle diğer özniteliklere eklenir. Kalıntının hangi etikete ait olduğu
    bilindiğinden, bir alarmın kök nedeni doğrudan ilgili varlığa bağlanabilir.""")
    pdf.h2("Anomali Dedektörleri ve Topluluk")
    pdf.p("""Altı dedektör karşılaştırılmıştır (Çizelge 5.2). Hepsi yalnızca normal veriyle eğitilir ve her zaman adımı
    için bir anomali skoru üretir. Z-skor dedektörü, sahada yaygın olan sabit limit alarmlarını temsil eden taban
    çizgisidir. Değişmez kalıntısı dedektörü yalnızca |inv özniteliklerine bakan basit bir fiziksel tutarlılık
    ölçütüdür. Hesap yükünü sınırlamak için LOF 20.000, otokodlayıcı 60.000 rastgele eğitim satırıyla eğitilmiştir.""")
    pdf.tablo("Karşılaştırılan dedektörler ve ayarları.", ["Dedektör", "Anomali skoru", "Ayarlar"], [
        ["Z-skor (taban)", "Ham ve ortalama özniteliklerin en büyük |z| değeri", "–"],
        ["Değişmez kalıntısı", "En büyük iki |inv kalıntısının ortalaması", "–"],
        ["PCA", "Yeniden yapılandırma hatası (ortalama kare)", "Varyansın %95'ini taşıyan bileşenler"],
        ["Isolation Forest", "Ortalama yalıtım derinliğine dayalı skor", "200 ağaç, ağaç başına 4.096 örnek"],
        ["LOF", "Yerel aykırılık faktörü", "k = 30 komşu, yenilik (novelty) kipi"],
        ["Otokodlayıcı", "Yeniden yapılandırma hatası (ortalama kare)", "48–12–48 gizli nöron, tanh, erken durdurma"],
    ], [28, 56, 46])
    pdf.p(f"""Skorlar {CFG.smooth * 5} saniyelik kayan ortalamayla yumuşatılır. Alarm eşiği etiket kullanılmadan
    belirlenir: eğitim haftasının iki günü (perşembe ve cuma) modellere gösterilmez ve eşik, bu doğrulama günlerindeki
    yumuşatılmış skorların yüzde {tr(100 * CFG.quantile, 2)}'lik dilimi olarak alınır. Topluluk skoru; değişmez
    kalıntısı, PCA, LOF ve otokodlayıcı skorlarının ortak ölçeğe getirilip birleştirilmesiyle hesaplanır:""")
    pdf.eq("z(m) = ( s(m) – med(m) ) / ( eşik(m) – med(m) )")
    pdf.eq("s(topluluk) = ( maks z(m) + ortalama z(m) ) / 2")
    pdf.p(f"""Burada s(m), med(m) ve eşik(m), m'inci dedektörün skoru ile bu skorun doğrulama verisindeki medyanı ve eşiğidir. Böylece her dedektör
    için 0 tipik normal davranışı, 1 kendi alarm sınırını ifade eder. Yalnızca ortalama alındığında tek bir dedektörün
    gördüğü saldırı diğerlerinin düşük skorlarıyla sönümlenebilir; yalnızca en büyük değer alındığında ise tek bir
    dedektörün hatası doğrudan alarma dönüşür. Kullanılan kural bu ikisinin ortasıdır. Üretim alarmı topluluk skorundan üretilir ve
    eşiğine yüzde {tr(100 * (CFG.ensemble_margin - 1), 0)} güvenlik payı eklenir.""")
    pdf.h2("Olay Yönetimi ve Kök Neden Analizi")
    pdf.p("""Bir güvenlik operasyon merkezi için ardışık yüzlerce alarm satırı değil, tek bir açıklanmış olay
    anlamlıdır. Bu nedenle topluluk alarmları şu adımlarla olaya dönüştürülür: (i) aralarında on dakikadan az boşluk
    bulunan alarm blokları birleştirilir; (ii) olayın ilk on dakikasındaki alarm satırlarında standartlaştırılmış
    özniteliklerin ortalama mutlak değeri hesaplanır ve en yüksek altı öznitelik kök neden olarak raporlanır;
    (iii) bu öznitelikler etiket sözlüğü üzerinden varlıklara bağlanır ve katkı toplamı en yüksek varlık olayın birincil
    varlığı olur; (iv) önem derecesi, varlığın kritikliği ile skorun eşiği aşma oranının logaritması toplanarak dört
    düzeyde (düşük, orta, yüksek, kritik) belirlenir; (v) öne çıkan öznitelik türlerinden kural tabanlı olarak aday
    ATT&CK tekniği önerilir. Örneğin program indirme sayacının öne çıkması T0843'ü, gecikme artışının paket hacmi
    olmadan görülmesi T0830'u, ağ izi olmadan yalnızca ilişki kalıntısının büyümesi T0856'yı işaret eder. Olaylar
    JSON biçiminde dışa aktarılır ve bir SIEM sistemine beslenebilir.""")
    pdf.h2("Değerlendirme Ölçütleri ve Deney Düzeni")
    pdf.p("""Değerlendirme iki düzeyde yapılmıştır. **Nokta bazında** her zaman adımı için kesinlik, duyarlılık ve F1
    skoru ile eşikten bağımsız ROC-AUC ve PR-AUC hesaplanmıştır. Saldırı bittikten sonraki 15 dakika, süreç henüz
    normale dönmediği için nokta metriklerinin dışında tutulmuştur. **Olay bazında** yakalanan senaryo sayısı, saldırı
    başlangıcından ilk alarma kadar geçen tespit gecikmesi, hiçbir saldırıyla örtüşmeyen yanlış olay sayısı, olayın
    doğru varlığa atfedilip atfedilmediği ve önerilen tekniklerin gerçek tekniği içerip içermediği ölçülmüştür.""")
    pdf.p(f"""Tasarım kararları ve hiperparametreler ayrı geliştirme tohumlarında (100–102) belirlenmiştir. Raporlanan
    sonuçlar {N_SEED} tohumdan (0–{N_SEED - 1}) elde edilmiştir; her tohumda eğitim verisi, test verisi, gürültü ve
    saldırı zamanları farklıdır. Bir noktayı açıkça belirtmek gerekir: topluluk birleştirme kuralı, 0–4 numaralı
    tohumların sonuçları görüldükten sonra (düz ortalamadan yukarıdaki kurala) değiştirilmiştir. Yeni kural yalnızca
    geliştirme tohumlarında seçilmiş ve 0–4 sonuçlarına bakılarak ayarlanmamıştır; yine de tam anlamıyla görülmemiş
    veri yalnızca 5–9 numaralı tohumlardır. Bu nedenle iki kuralın sonuçları Bulgular bölümünde yan yana verilmiştir. Proses değişmezi
    özniteliklerinin katkısını ölçmek için aynı veri üzerinde bu öznitelikler çıkarılarak bir ablasyon deneyi
    yapılmıştır.""")


def bolum_bulgular(pdf: Tez):
    pdf.h1("TEST VE DEĞERLENDİRME")
    pdf.h2("Madenlenen Proses Değişmezleri")
    sel = inv[inv["secildi"]]
    pdf.p(f"""Madenleme adımı {len(inv)} analog etiketin {N_INV} tanesi için değişmez üretmiştir (Çizelge 6.1). Bulunan
    ilişkiler sürecin fiziğiyle örtüşmektedir: elektrot kuvveti hava basıncıyla, sıkma açısı torkla, tork ayar değeri
    araç varyantıyla, kaynak akımı ayar değeri varyant ve elektrot aşınmasıyla açıklanmıştır. Açıklayıcı sütunu boş
    olan etiketler (örneğin fan devri) ilgili modda sabit bir değer etrafında dalgalanmaktadır; bu durumda değişmez,
    "üretimde fan devri sabittir" biçimindeki mod koşullu bir sabitlik kuralıdır. Elektrot aşınma sayacı ve hava basıncı
    gibi kendi iç dinamiğiyle (testere dişi) değişen etiketler eşiği geçememiş ve elenmiştir.""")
    pdf.tablo("Madenlenen proses değişmezleri (tohum 0). Katsayılar standartlaştırılmış değişkenler içindir.",
              ["Hedef etiket", "R²", "Başlıca açıklayıcılar (katsayı)"],
              [[r.hedef, tr(r.R2, 3), (r.aciklayanlar if isinstance(r.aciklayanlar, str) else "mod koşullu sabit").replace("~egim", " eğimi")]
               for r in sel.itertuples()], [34, 12, 84], ["L", "R", "L"], size=8.5)
    pdf.h2("Dedektörlerin Karşılaştırılması")
    best = bench["f1_mean"].idxmax()
    pdf.p(f"""Çizelge 6.2 ve Şekil 6.1, {N_SEED} tohum üzerinden dedektörlerin ortalama başarımını vermektedir. Topluluk
    modeli ortalama {tr(ens['f1_mean'])} F1 skoru ve {tr(ens['pr_auc_mean'])} PR-AUC ile {N_SC} senaryonun ortalama
    {tr(ens['attacks_detected_mean'], 1)} tanesini yakalamış, günde ortalama {tr(ens['false_alarms_per_day_mean'], 1)} yanlış
    alarm üretmiştir. Tekil dedektörler içinde otokodlayıcı en yüksek senaryo kapsamına ulaşmış
    ({tr(ae['attacks_detected_mean'], 1)}/{N_SC}), ancak tohumlar arasında belirgin değişkenlik göstermiştir (F1 standart
    sapması {tr(ae['f1_std'])}). Değişmez kalıntısı dedektörü, yalnızca iki satırlık bir hesap olmasına karşın
    {tr(ivr['f1_mean'])} F1 skoruna ve tohumlar arasında en kararlı sonuca (standart sapma {tr(ivr['f1_std'])}) ulaşmıştır;
    fakat süreci etkilemeyen ağ saldırılarını tanımı gereği göremez. Topluluk bu iki dedektörün güçlü yanlarını
    birleştirmekte ve yanlış alarmı en düşük düzeye indirmektedir.""")
    pdf.p(f"""Taban çizgisi olan Z-skor dedektörü ortalama {tr(zs['attacks_detected_mean'], 1)} senaryoyu yakalayabilmiştir;
    bunlar değerlerin açıkça normal aralığın dışına çıktığı saldırılardır. Isolation Forest hiçbir tohumda eşiği aşan
    kararlı bir skor üretememiştir. Bunun nedeni, çok modlu veride nadir fakat normal olan durumların (vardiya geçişleri,
    fırın ısınması) yalıtım derinliği açısından saldırılardan ayırt edilememesidir. LOF yüksek PR-AUC
    ({tr(bench.loc['LOF', 'pr_auc_mean'])}) değerine karşın düşük F1 vermiştir; bu, skor sıralamasının iyi ancak doğrulama
    verisinden belirlenen eşiğin bu dedektör için fazla temkinli olduğunu göstermektedir.""")
    rows = [[m, f"{tr(r.precision_mean)} ± {tr(r.precision_std)}", f"{tr(r.recall_mean)} ± {tr(r.recall_std)}",
             f"{tr(r.f1_mean)} ± {tr(r.f1_std)}", tr(r.roc_auc_mean), tr(r.pr_auc_mean),
             f"{tr(r.attacks_detected_mean, 1)}/{N_SC}", tr(r.mean_delay_s_mean, 0), tr(r.false_alarms_per_day_mean, 1)]
            for m, r in bench.iterrows()]
    pdf.tablo(f"Dedektörlerin {N_SEED} tohum üzerinden başarımı (ortalama ± standart sapma).",
              ["Dedektör", "Kesinlik", "Duyarlılık", "F1", "ROC-AUC", "PR-AUC", "Senaryo", "Gecikme (sn)", "YA/gün"],
              rows, [26, 18, 18, 18, 15, 13, 14, 15, 13], ["L"] + ["R"] * 8, size=8,
              note="Gecikme: yakalanan senaryolarda ortalama tespit gecikmesi. YA/gün: günlük yanlış alarm bloğu sayısı.")
    pdf.fig(OUT / "fig7_kiyaslama.png", f"Dedektörlerin {N_SEED} tohumdaki ortalama başarımı; çubuk uçlarındaki çizgiler standart sapmadır.")
    pdf.fig(OUT / "fig3_roc_pr.png", "Tohum 0 için ROC ve kesinlik–duyarlılık eğrileri.")
    pdf.h2("Senaryo Bazında Tespit")
    easy = per_sc[per_sc["n"] == N_SEED]
    miss_txt = "; ".join(f"{sid} ({next(s.title for s in SC if s.sid == sid).split(':')[0].split('(')[0].strip()}) {int(r.n)}/{N_SEED}"
                         for sid, r in MISSED.iterrows())
    pdf.p(f"""Çizelge 6.3, topluluk modelinin ürettiği olayların senaryo bazındaki dökümünü vermektedir. {len(easy)} senaryo
    {N_SEED} tohumun tamamında yakalanmıştır. Yetkisiz komut, soğutma vanası manipülasyonu, paket seli ve çıkışın zorlanması
    gibi süreçte ya da ağda belirgin iz bırakan saldırılar yarım dakika içinde tespit edilmiştir. Sensör kayması
    türündeki yavaş saldırılarda gecikme doğal olarak daha uzundur; çünkü sapma dakikalar içinde büyümektedir."""
          + (f""" Her tohumda yakalanamayan senaryolar şunlardır: {miss_txt}. Kaçakların tümü 1 ve 3 numaralı tohumlardadır.
          Bu senaryoların ortak özelliği, yalnızca birkaç öznitelikte iz bırakmalarıdır. Şekil 6.3'te görüldüğü gibi
          tohum 0'da ağ keşfini topluluk üyelerinden yalnızca otokodlayıcı yakalamıştır; böyle durumlarda topluluk tek
          bir üyenin skoruna bağlı kalmakta ve o üyenin eğitimindeki değişkenlik doğrudan sonuca yansımaktadır.""" if len(MISSED) else ""))
    pdf.tablo(f"Senaryo bazında tespit sonuçları (topluluk modeli, {N_SEED} tohum).",
              ["No", "Teknik", "Hedef", "Yakalanan", "Medyan gecikme", "Doğru varlık", "Doğru teknik"],
              [[s.sid, s.technique, s.asset.replace("*", "Tümü"), f"{int(per_sc.loc[s.sid, 'n'])}/{N_SEED}",
                (f"{tr(per_sc.loc[s.sid, 'gecikme'], 0)} sn" if per_sc.loc[s.sid, 'n'] else "–"),
                f"{int(per_sc.loc[s.sid, 'varlik'])}/{N_SEED}", f"{int(per_sc.loc[s.sid, 'teknik'])}/{N_SEED}"] for s in SC],
              [10, 16, 20, 18, 24, 20, 20], ["L", "L", "L", "C", "R", "C", "C"])
    pdf.fig(OUT / "fig4_tespit_gecikmesi.png", "Tohum 0 için dedektör ve senaryo bazında tespit gecikmesi.")
    pdf.fig(OUT / "fig2_anomali_skorlari.png", "Tohum 0 test haftasında dedektör skorlarının eşiğe oranı; kırmızı bantlar saldırı aralıklarıdır.")
    pdf.h2("Olay Katmanının Başarımı")
    pdf.p(f"""Olay katmanı {N_SEED} tohumda toplam {TEST_DAYS} günlük test verisi üzerinde {int(olay['olay_sayisi'].sum())}
    olay üretmiştir; bunların {FALSE_INC} tanesi yanlış olaydır (Çizelge 6.4). Yakalanan {HIT} saldırının
    {ASSET_OK} tanesinde olay doğru varlığa atfedilmiş, {TECH_OK} tanesinde önerilen aday teknikler gerçek tekniği
    içermiştir. Varlık atfındaki tek sistematik hata hava basıncı sensörü kaymasıdır: sistem bu saldırıyı, etkisinin
    gözlendiği kaynak hücresine (elektrot kuvveti kalıntısı) atfetmektedir. Hava basıncı kendi başına bir değişmezle
    açıklanamadığı için bu beklenen bir sonuçtur ve operatörü yine de doğru fiziksel zincire yönlendirmektedir.
    Teknik önerisindeki hatalar iki senaryoda toplanmaktadır: gizli kalibrasyon değişikliği (S02, T0836) ve kontrol
    manipülasyonu (S07, T0831). Her ikisi de ağda iz bırakmadığından sistem bunları yalnızca süreç verisine bakarak
    raporlama sahteciliğinden (T0856) ayırt edememektedir.""")
    pdf.p(f"""Topluluk kuralının etkisi sınırlı kalmıştır. Aynı modeller üzerinde düz ortalama kuralı {TOT} saldırının
    {OLD_HIT} tanesini {OLD_FALSE} yanlış olayla, kullanılan kural ise {HIT} tanesini {FALSE_INC} yanlış olayla
    yakalamıştır. Kural değişikliğinden sonra üretilen 5–9 numaralı tohumlarda iki kural da tüm saldırıları yakalamış,
    yeni kural bir yanlış olay üretmiştir. Dolayısıyla kaçan saldırıların asıl nedeni birleştirme kuralı değil, ilgili
    tohumlarda üye dedektörlerin bu saldırılara verdiği zayıf skorlardır.""")
    pdf.tablo("Tohum bazında olay katmanı sonuçları (topluluk modeli).",
              ["Tohum", "Yakalanan senaryo", "Medyan gecikme (sn)", "Yanlış olay", "Doğru varlık", "Doğru teknik"],
              [[int(r.seed), f"{int(r.senaryo_yakalanan)}/{int(r.senaryo_toplam)}", tr(r.medyan_gecikme_s, 0),
                int(r.yanlis_olay), int(r.dogru_varlik), int(r.dogru_teknik)] for r in olay.itertuples()]
              + [["Toplam", f"{HIT}/{TOT}", tr(MED_DELAY, 0), FALSE_INC, ASSET_OK, TECH_OK]],
              [16, 26, 28, 20, 20, 20], ["C"] * 6)
    pdf.h2("Ablasyon: Proses Değişmezlerinin Katkısı")
    pdf.p(f"""Şekil 6.5, tohum 0 verisinde proses değişmezi öznitelikleri çıkarıldığında ne olduğunu göstermektedir.
    Değişmezler olmadan topluluk {int(a_raw.loc['Topluluk', 'attacks_detected'])} senaryoyu yakalayıp
    {tr(a_raw.loc['Topluluk', 'f1'])} F1 skoruna ulaşırken, değişmezlerle {int(a_inv.loc['Topluluk', 'attacks_detected'])}
    senaryoyu yakalayıp {tr(a_inv.loc['Topluluk', 'f1'])} F1 skoruna çıkmaktadır. Otokodlayıcıda F1
    {tr(a_raw.loc['Autoencoder', 'f1'])} değerinden {tr(a_inv.loc['Autoencoder', 'f1'])} değerine, PCA'da
    {tr(a_raw.loc['PCA', 'f1'])} değerinden {tr(a_inv.loc['PCA', 'f1'])} değerine yükselmiştir. Yalnızca ham değerlere
    bakan Z-skor dedektörü tanımı gereği değişmemiştir. Bu sonuç, çalışmanın ana savını desteklemektedir: çok modlu
    bir üretim sürecinde genel amaçlı dedektörlerin başarımını belirleyen etken modelin türünden çok, fiziksel
    ilişkilerin özniteliklere açıkça yansıtılmasıdır.""")
    pdf.fig(OUT / "fig5_ablasyon.png", "Proses değişmezi özniteliklerinin dedektör başarımına etkisi (tohum 0).")
    pdf.h2("Vaka İncelemesi: Gizli Kaynak Kalibrasyonu Saldırısı")
    pdf.p(f"""S02 senaryosunda saldırgan, kaynak kontrolcüsünün kalibrasyonunu değiştirerek gerçek kaynak akımını yüzde
    12 düşürmekte, raporlanan akım ise nominal görünmeye devam etmektedir. Sonuç, dayanımı düşük punta kaynaklarıdır.
    Şekil 6.6'nın üst panelinde görüldüğü gibi saldırı sırasında elektrot ucu sıcaklığı yaklaşık 7 °C düşmekte, fakat
    normal üretimde gözlenen aralığın içinde kalmaktadır; bu nedenle hiçbir limit alarmı tetiklenmez. Alt panelde ise
    uç sıcaklığını akım ayar değeri ve soğutma suyu sıcaklığından tahmin eden değişmezin kalıntısı bir dakika içinde
    kırpma sınırına (–30σ) ulaşmaktadır. Sistem bu olayı {int(per_sc.loc['S02', 'varlik'])}/{N_SEED} tohumda doğru varlığa, kaynak hücresi PLC'sine atfetmiştir. Aday teknik olarak ise
    raporlama sahteciliğini (T0856) önermiştir; gerçek teknik parametre değişikliğidir (T0836) ve bu ayrım ağ izi
    olmadan yapılamamaktadır.""")
    pdf.fig(OUT / "fig6_vaka_gizli_saldiri.png", "S02 saldırısında elektrot ucu sıcaklığı (üst) ve ilgili proses değişmezinin kalıntısı (alt).", w=125)
    pdf.fig(OUT / "fig1_proses_sinyalleri.png", "Tohum 0 test haftasında seçili proses ve ağ sinyalleri.")


def yazilim_testleri(pdf: Tez):
    pdf.h2("Yazılım Testleri")
    pdf.p("""Yazılımın doğruluğu on birim testiyle denetlenmektedir. Testler şunları kapsar: simülatörün aynı tohumla
    aynı veriyi üretmesi, saldırı etiketlerinin senaryo aralıklarıyla örtüşmesi, proses değişmezlerinin fiziksel
    olarak beklenen ilişkileri bulması, gizli kalibrasyon saldırısında raporlanan akımın nominal kalması, özniteliklerin
    gelecekteki veriyi kullanmaması, olay katmanının alarmları doğru varlığa ve tekniğe bağlaması ve canlı (akış) kipinde üretilen skorların
    toplu skorlamayla birebir aynı olması. Testler her kod gönderiminde GitHub Actions üzerinde Python 3.11 ve 3.13
    ile otomatik çalışmakta ve geçmektedir.""")


def bolum_sonuc(pdf: Tez):
    pdf.h1("SONUÇ VE EKLENEBİLİRLER")
    pdf.p(f"""Bu çalışmada, bir otomotiv fabrikasının OT ortamı için yalnızca normal çalışma verisinden öğrenen bir
    anomali tespit sistemi geliştirilmiş ve on bir saldırı senaryosu üzerinde değerlendirilmiştir. Sistem, geliştirme
    sürecinde kullanılmayan {N_SEED} tohumda {TOT} saldırının {HIT} tanesini yakalamış ve {TEST_DAYS} günlük test
    verisinde {FALSE_INC} yanlış olay üretmiştir. Elde edilen bulgular üç başlıkta özetlenebilir.""")
    pdf.p("""**Fiziksel ilişkiler modelden önemlidir.** Ablasyon deneyi, aynı dedektörlerin proses değişmezi
    öznitelikleri olmadan belirgin biçimde daha az saldırı yakaladığını göstermiştir. Değerleri normal aralıkta kalan
    gizli saldırılar ancak ilişki kalıntılarıyla görünür olmaktadır. Yalnızca kalıntılara bakan iki satırlık dedektörün
    karmaşık modellerle yarışması, veri madenciliğinde öznitelik mühendisliğinin belirleyici rolünü bir kez daha
    doğrulamaktadır.""")
    pdf.p("""**Çok modlu süreçler genel amaçlı yöntemleri zorlar.** Vardiya geçişleri ve fırın ısınması gibi nadir ama
    normal durumlar, Isolation Forest ve limit alarmı gibi yöntemleri etkisiz bırakmıştır. Mod duyarlı modelleme ve
    eşiğin doğrulama günlerinden belirlenmesi bu sorunu büyük ölçüde gidermiştir. Sürekli süreçler için önerilen
    yöntemlerin kesikli üretime doğrudan taşınamayacağı sonucuna varılmıştır.""")
    pdf.p("""**Tespit tek başına yeterli değildir.** Alarmın olaya dönüştürülüp varlık, önem ve teknik bilgisiyle
    zenginleştirilmesi sistemin kullanılabilirliğini belirler. Topoloji kısıtlı değişmezler burada ikinci bir yarar
    sağlamıştır: kalıntı hangi etikete aitse kök neden de odur. Bununla birlikte teknik önerisi sezgisel kurallara
    dayanmaktadır ve yalnızca aday niteliğindedir.""")
    pdf.h2("Sınırlılıklar")
    pdf.bullets([
        "**Veri simülasyondur.** Simülatör temel fiziği ve vardiya düzenini içerse de gerçek bir tesisteki sensör arızaları, "
        "plansız duruşlar, bakım çalışmaları ve reçete güncellemeleri modellenmemiştir. Gerçek veride yanlış alarm oranının "
        "burada raporlanandan yüksek olması beklenir.",
        "**Saldırılar da simülasyondur** ve sistemi tasarlayan kişi tarafından yazılmıştır. Senaryolar farklı zorluklarda "
        "seçilmiş ve ayarlar ayrı bir tohumda dondurulmuş olsa da, bağımsız bir kırmızı takımın tasarlayacağı saldırılar "
        "daha zor olabilir.",
        "**Tohumlar arası değişkenlik vardır.** Ağ keşfi, program indirme ve hava basıncı kayması bazı tohumlarda "
        "kaçırılmıştır; eşik iki günlük doğrulama verisinin uç değerlerine, otokodlayıcı ise eğitimin rastgeleliğine duyarlıdır.",
        "**Değişmezler statik ve doğrusaldır.** Gecikmeli ve doğrusal olmayan ilişkiler yalnızca eğim açıklayıcılarıyla "
        "yaklaşık olarak yakalanmaktadır; mod geçişlerini izleyen beş dakikada kalıntı dedektörü kördür.",
        "**Ağ verisi özet sayaçlardır.** Paket içeriği (yazılan adres ve değer) incelenmemektedir.",
        "**Saldırgan sistemi bilmiyor varsayılmıştır.** Değişmezleri bilen ve birden çok sensörü tutarlı biçimde "
        "sahteleyen bir saldırgan kalıntı tabanlı tespiti atlatabilir.",
    ])
    pdf.h2("Eklenebilirler")
    pdf.p("""Yöntemin HAI ve SWaT gibi gerçek test düzeneği verilerinde sınanması ilk adımdır; sistem etiket sözlüğü
    ve varlık envanteri üzerinden tanımlandığı için bu uyarlama yalnızca meta verinin değiştirilmesini gerektirir.
    Değişmez modellerinin gecikmeli girdilerle (ARX) genişletilmesi, eşiğin uç değer kuramıyla daha kararlı
    belirlenmesi, ağ tarafında protokol alanlarının (fonksiyon kodu, yazılan adres) özniteliklere eklenmesi ve
    operatör geri bildirimiyle yanlış alarmların azaltılması diğer geliştirme yönleridir.""")


KAYNAKLAR = [
    "Adepu, S. and Mathur, A., 2016. Using process invariants to detect cyber attacks on a water treatment system. "
    "In: ICT Systems Security and Privacy Protection (IFIP SEC 2016), IFIP AICT 471, Springer, 91–104.",
    "Alexander, O., Belisle, M. and Steele, J., 2020. MITRE ATT&CK for Industrial Control Systems: Design and Philosophy. "
    "The MITRE Corporation, McLean, VA.",
    "Breunig, M.M., Kriegel, H.-P., Ng, R.T. and Sander, J., 2000. LOF: Identifying density-based local outliers. "
    "Proceedings of the ACM SIGMOD International Conference on Management of Data, 93–104.",
    "Chandola, V., Banerjee, A. and Kumar, V., 2009. Anomaly detection: A survey. ACM Computing Surveys, 41(3), 1–58.",
    "Feng, C., Palleti, V.R., Mathur, A. and Chana, D., 2019. A systematic framework to generate invariants for anomaly "
    "detection in industrial control systems. Network and Distributed System Security Symposium (NDSS).",
    "Goh, J., Adepu, S., Junejo, K.N. and Mathur, A., 2017. A dataset to support research in the design of secure water "
    "treatment systems. In: Critical Information Infrastructures Security (CRITIS 2016), LNCS 10242, Springer, 88–99.",
    "Hinton, G.E. and Salakhutdinov, R.R., 2006. Reducing the dimensionality of data with neural networks. Science, "
    "313(5786), 504–507.",
    "IEC, 2018. IEC 62443: Security for industrial automation and control systems. International Electrotechnical "
    "Commission, Geneva.",
    "Inoue, J., Yamagata, Y., Chen, Y., Poskitt, C.M. and Sun, J., 2017. Anomaly detection for a water treatment system "
    "using unsupervised machine learning. IEEE International Conference on Data Mining Workshops (ICDMW), 1058–1065.",
    "Kravchik, M. and Shabtai, A., 2018. Detecting cyber attacks in industrial control systems using convolutional neural "
    "networks. Proceedings of the Workshop on Cyber-Physical Systems Security and Privacy (CPS-SPC), 72–83.",
    "Langner, R., 2011. Stuxnet: Dissecting a cyberwarfare weapon. IEEE Security & Privacy, 9(3), 49–51.",
    "Lee, R.M., Assante, M.J. and Conway, T., 2016. Analysis of the Cyber Attack on the Ukrainian Power Grid. "
    "E-ISAC and SANS Industrial Control Systems, Washington, DC.",
    "Liu, F.T., Ting, K.M. and Zhou, Z.-H., 2008. Isolation forest. IEEE International Conference on Data Mining (ICDM), 413–422.",
    "Mathur, A.P. and Tippenhauer, N.O., 2016. SWaT: A water treatment testbed for research and training on ICS security. "
    "International Workshop on Cyber-physical Systems for Smart Water Networks (CySWater), 31–36.",
    "Pedregosa, F., Varoquaux, G., Gramfort, A. et al., 2011. Scikit-learn: Machine learning in Python. Journal of Machine "
    "Learning Research, 12, 2825–2830.",
    "Sakurada, M. and Yairi, T., 2014. Anomaly detection using autoencoders with nonlinear dimensionality reduction. "
    "Proceedings of the 2nd Workshop on Machine Learning for Sensory Data Analysis (MLSDA), 4–11.",
    "Shin, H.-K., Lee, W., Yun, J.-H. and Kim, H., 2020. HAI 1.0: HIL-based augmented ICS security dataset. 13th USENIX "
    "Workshop on Cyber Security Experimentation and Test (CSET 20).",
    "Stouffer, K., Pease, M., Tang, C., Zimmerman, T., Pillitteri, V., Lightman, S., Hahn, A., Saravia, S., Sherule, A. and "
    "Thompson, M., 2023. Guide to Operational Technology (OT) Security. NIST Special Publication 800-82 Rev. 3, "
    "National Institute of Standards and Technology, Gaithersburg, MD.",
    "Taormina, R., Galelli, S., Tippenhauer, N.O. et al., 2018. Battle of the Attack Detection Algorithms: Disclosing cyber "
    "attacks on water distribution networks. Journal of Water Resources Planning and Management, 144(8), 04018048.",
    "Tibshirani, R., 1996. Regression shrinkage and selection via the lasso. Journal of the Royal Statistical Society: "
    "Series B, 58(1), 267–288.",
    "Williams, T.J., 1994. The Purdue enterprise reference architecture. Computers in Industry, 24(2–3), 141–158.",
    "Wirth, R. and Hipp, J., 2000. CRISP-DM: Towards a standard process model for data mining. Proceedings of the 4th "
    "International Conference on the Practical Applications of Knowledge Discovery and Data Mining, 29–39.",
]


def son_sayfalar(pdf: Tez):
    pdf.h1("KAYNAKLAR", numbered=False)
    for k in KAYNAKLAR:
        pdf.set_font("T", "", 11.5)
        pdf.multi_cell(0, LH * 0.9, k, align="J", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(LH / 3)
    pdf.h1("EKLER", numbered=False)
    pdf.set_font("T", "B", 12)
    pdf.cell(0, LH, "Ek 1. Yazılımın Çalıştırılması", new_x="LMARGIN", new_y="NEXT")
    pdf.p("""Sistem Python 3.11 ve üzeri sürümlerde çalışır. Depo indirildikten sonra bağımlılıklar kurulur ve aşağıdaki
    komutlar sırasıyla çalıştırılır. İlk komut veri setini üretir, modelleri eğitir, test verisini skorlar ve
    outputs klasörüne sonuç dosyalarını, şekilleri ve HTML panoyu yazar. İkinci komut çok tohumlu kıyaslamayı,
    üçüncü komut birim testlerini çalıştırır; dördüncü komut bu raporu sonuç dosyalarından yeniden üretir. Beşinci
    komut kayıtlı veriyi akış hâlinde oynatarak canlı izleme ekranını http://localhost:8765 adresinde açar.""")
    pdf.set_font("Courier", "", 10)
    for line in ["pip install -r requirements.txt", "python -m otsentinel run", "python -m otsentinel benchmark",
                 "python -m pytest", "python rapor/tez_olustur.py", "python -m otsentinel live --scenario S02"]:
        pdf.cell(0, 5.5, "    " + line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(LH / 2)
    pdf.set_font("T", "", 12)
    pdf.p("""Eğitilmiş model outputs/model.joblib dosyasına kaydedilir. Yeni bir veri dosyası aşağıdaki komutla
    skorlanarak olaylar JSON biçiminde üretilebilir.""")
    pdf.set_font("Courier", "", 10)
    pdf.cell(0, 5.5, "    python -m otsentinel detect --input <dosya.csv>", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(LH / 2)
    pdf.set_font("T", "", 12)
    pdf.set_font("T", "B", 12)
    pdf.cell(0, LH, "Ek 2. Kaynak Kodun Yapısı", new_x="LMARGIN", new_y="NEXT")
    pdf.tablo("Yazılım modülleri.", ["Dosya", "İçerik"], [
        ["otsentinel/assets.py", "Varlık envanteri, etiket sözlüğü, fiziksel komşuluklar"],
        ["otsentinel/plant.py", "Otomotiv fabrikası ve ağ trafiği simülatörü"],
        ["otsentinel/attacks.py", "ATT&CK eşlemeli saldırı senaryosu kataloğu"],
        ["otsentinel/features.py", "Pencere öznitelikleri ve proses değişmezi madenciliği"],
        ["otsentinel/detectors.py", "Z-skor, kalıntı, PCA, Isolation Forest, LOF, otokodlayıcı"],
        ["otsentinel/sentinel.py", "Eğitim, eşik belirleme, topluluk skoru, model kaydı"],
        ["otsentinel/alerts.py", "Olay oluşturma, kök neden, önem ve teknik önerisi"],
        ["otsentinel/evaluate.py", "Nokta ve olay bazlı değerlendirme ölçütleri"],
        ["otsentinel/report.py", "Şekiller ve HTML güvenlik panosu"],
        ["otsentinel/live.py", "Akış kipinde skorlama ve canlı izleme ekranı"],
        ["tests/test_core.py", "Birim testleri"],
    ], [42, 88], label="Çizelge E.1")
    pdf.ln(LH)
    if pdf.will_page_break(LH * 5):
        pdf.add_page()
    pdf.set_font("T", "B", 12)
    pdf.cell(0, LH, "Kaynak Kod (GitHub)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("T", "", 12)
    pdf.multi_cell(0, LH, f"Bu çalışmada geliştirilen tüm kaynak kodlar aşağıdaki adreste yer almaktadır:\n{B['github']}",
                   align="L", new_x="LMARGIN", new_y="NEXT")


def build(pdf: Tez):
    pdf.set_title(B["baslik"])
    pdf.set_author(B["ogrenci"])
    kapak(pdf)
    on_sayfalar(pdf)
    pdf.start_body()
    for f in (bolum_giris, bolum_literatur, bolum_yontem, bolum_bulgular, yazilim_testleri, bolum_sonuc, son_sayfalar):
        f(pdf)


if __name__ == "__main__":
    sema_mimari(RAP / "sema_mimari.png")
    sema_tesis(RAP / "sema_tesis.png")
    out = RAP / "OT_Sentinel_Proje_Raporu.pdf"
    pdf = derle(build, out, passes=4)
    eksik = [k for k, v in B.items() if isinstance(v, str) and v.startswith("[")]
    print(f"Rapor yazıldı: {out}  ({pdf.page_no()} sayfa)")
    if eksik:
        print("UYARI: rapor/bilgiler.json içinde doldurulmamış alanlar var:", ", ".join(eksik))
