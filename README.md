# OT Sentinel

[![testler](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

Otomotiv üretim tesisleri için **denetimsiz anomali tespitine dayalı OT (operasyonel teknoloji) güvenlik izleme sistemi**. Veri madenciliği dersi dönem projesidir.

Sistem yalnızca normal çalışma verisinden öğrenir; saldırı örneği görmeden, proses ölçümleri ile ağ sayaçlarındaki sapmaları yakalar, alarmları olaylara dönüştürür ve her olay için etkilenen varlığı, kök neden sinyallerini ve aday MITRE ATT&CK for ICS tekniğini raporlar.

> **Veri hakkında:** Gerçek bir fabrikadan veri kullanılmamıştır. Tesis ve saldırılar bu depodaki simülatörle üretilir (`otsentinel/plant.py`, `otsentinel/attacks.py`). Sonuçlar bu simülasyon için geçerlidir.

## Ne yapıyor?

| Katman | İçerik |
|---|---|
| Tesis simülatörü | Punta kaynak hücresi, boya kürleme fırını, montaj konveyörü ve sıkma istasyonu, basınçlı hava; vardiya, mola, hafta sonu ve iki ürün varyantı. 5 sn örnekleme, 27 proses etiketi + 21 ağ sayacı |
| Saldırı senaryoları | 11 senaryo (ağ taraması, kalibrasyon değiştirme, sensör sahteciliği, yetkisiz komut, program yükleme, DoS, tekrar oynatma vb.), ATT&CK for ICS teknikleriyle eşli |
| Öznitelikler | Pencere ortalaması, fark, donmuş sinyal göstergesi, ağ sayaç toplamları ve **süreç değişmezi kalıntıları** |
| Süreç değişmezleri | Topoloji kısıtlı, çalışma kipine duyarlı Lasso modelleri: her sinyal fiziksel komşularından tahmin edilir, tahmin hatası özniteliğe dönüşür |
| Dedektörler | Z-skor (taban), değişmez kalıntısı, PCA yeniden oluşturma hatası, Isolation Forest, LOF, otokodlayıcı ve bunların topluluğu |
| Olay katmanı | Alarm birleştirme, kök neden sinyalleri, varlık ataması, önem derecesi, teknik önerisi, JSON çıktısı |
| Canlı izleme | Veriyi akış olarak skorlayan mod ve kendini yenileyen operatör ekranı |

## Kurulum

Python 3.11 veya üstü gerekir.

```bash
pip install -r requirements.txt
```

## Çalıştırma

Veriyi üretir, modeli eğitir, değerlendirir; grafikleri ve `outputs/pano.html` raporunu yazar (birkaç dakika sürer):

```bash
python -m otsentinel run
```

Canlı izleme (önce `run` çalışmış olmalı). S02 saldırısından 15 dakika öncesinden başlayıp veriyi 120 kat hızla oynatır; ekran `http://localhost:8765` adresinde açılır:

```bash
python -m otsentinel live --scenario S02
```

On bağımsız rastgele tohumla kıyaslama (uzun sürer):

```bash
python -m otsentinel benchmark
```

Testler:

```bash
python -m pytest -q
```

Diğer komutlar: `simulate` (yalnız veri üretir), `train` (yalnız model eğitir), `detect` (kayıtlı modelle bir dosyayı skorlar ve `olaylar.json` yazar).

## Sonuçlar

On bağımsız tohum (her biri 7 gün eğitim, 5 gün test, 11 saldırı) üzerinden olay düzeyinde sonuç:

| Tohumlar | Yakalanan saldırı | Yanlış olay | Doğru varlık | Doğru teknik | Medyan gecikme |
|---|---|---|---|---|---|
| 5–9 | 55 / 55 | 1 (25 test günü) | 50 / 55 | 46 / 55 | 20 sn |
| 0–4 | 51 / 55 | 0 (25 test günü) | 47 / 51 | 41 / 51 | 25 sn |
| **Toplam** | **106 / 110 (%96)** | **1 (50 test günü)** | 97 / 106 | 87 / 106 | |

Kaçan dört saldırı 1 ve 3 numaralı tohumlardadır: ağ taraması (iki kez), mesai dışı program indirme ve basınç sensöründe yavaş kayma. Yavaş kayma senaryosunda varlık ataması, kalibrasyon değiştirme ve soğutma vanası senaryolarında teknik önerisi çoğunlukla yanlıştır.

Topluluk kuralı 0–4 numaralı tohumların sonuçları görüldükten sonra değiştirilmiştir; tam anlamıyla görülmemiş veri 5–9 numaralı tohumlardır. Eski kural (düz ortalama) aynı modellerle 105 / 110 saldırıyı 0 yanlış olayla yakalar.

Dedektörlerin nokta düzeyinde karşılaştırması (on tohumun ortalaması):

| Dedektör | F1 | PR-AUC | Yakalanan saldırı (11 üzerinden) | Yanlış alarm / gün |
|---|---|---|---|---|
| Z-skor (taban) | 0,31 | 0,30 | 4,3 | 0,2 |
| Değişmez kalıntısı | 0,86 | 0,84 | 8,0 | 0,8 |
| PCA | 0,61 | 0,66 | 8,0 | 1,4 |
| Isolation Forest | 0,00 | 0,12 | 0,0 | 1,0 |
| LOF | 0,59 | 0,94 | 8,3 | 0,9 |
| Otokodlayıcı | 0,91 | 0,97 | 10,5 | 0,7 |
| **Topluluk** | **0,92** | **0,97** | **10,6** | **0,02** |

Topluluğun tek dedektörlere göre asıl kazancı yanlış alarm sayısındadır. Değişmez öznitelikleri çıkarıldığında topluluğun F1 değeri 0 numaralı tohumda 0,95'ten 0,51'e düşer.

Kaçan senaryolar ve sistemin sınırları için proje raporuna bakınız (`rapor/`).

![Anomali skorları](outputs/fig2_anomali_skorlari.png)

![Değişmez özniteliklerinin katkısı](outputs/fig5_ablasyon.png)

## Yöntem notları

- **Eşikler** eğitim haftasının iki günü ayrılarak belirlenir (0,9999 kantil ve güvenlik payı); test verisi eşik seçiminde kullanılmaz.
- **Topluluk kuralı:** her üyenin skoru kendi eşiğine göre ölçeklenir; topluluk skoru en güçlü üye ile üyelerin ortalamasının ortalamasıdır. Kural 100–102 numaralı geliştirme tohumlarında seçilmiş, sonuçlar seçimde hiç kullanılmamış tohumlarla raporlanmıştır.
- **Olay eşleştirme:** bir senaryo, başlangıcından bitişinden 15 dakika sonrasına kadar bir olay başlarsa yakalanmış sayılır.

## Dizin yapısı

```
otsentinel/
  assets.py      varlık ve etiket envanteri, tesis topolojisi
  plant.py       tesis simülatörü
  attacks.py     saldırı senaryoları ve ATT&CK eşlemesi
  features.py    öznitelik üretimi ve süreç değişmezi madenciliği
  detectors.py   anomali dedektörleri
  sentinel.py    eğitim, eşikleme, topluluk skoru
  alerts.py      olay üretimi ve kök neden analizi
  evaluate.py    nokta ve olay bazlı ölçütler
  pipeline.py    uçtan uca deney
  report.py      grafikler ve HTML rapor
  live.py        canlı izleme sunucusu
  static/        canlı izleme ekranı
tests/           birim testleri
rapor/           proje raporu ve üretim betikleri
outputs/         örnek çıktı (grafikler, tablolar, olaylar)
```

## Lisans

MIT — bkz. [LICENSE](LICENSE).
