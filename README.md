# Evrimsel CSP Çözücü — Kaynak Kod ve Sonuçlar

EFC413 Yapay Zeka ve Uzman Sistemler · Proje 04
Ekip: Assia Abo Shar, Youmna Hawaj, Hala Jnad, Fatima Sams Aldien

Geri izlemeli bir CSP çözücüsünün değişken seçme kuralı, üç özellik üzerinde ağırlıklı
bir skor olarak genetik algoritma (GA) ile öğrenilir ve BT, BT+FC, BT+MAC, BT+MAC+MRV,
MRV+Degree ve eşit bütçeli rastgele arama ile karşılaştırılır. Ayrıntılar proje raporundadır.

## Çalıştırma

```bash
pip install numpy pandas scipy matplotlib
python make_data.py         # data/train (8) ve data/test (15) örnekleri
python run_experiments.py   # GA, RS ve 4 ablasyon varyantı × 10 seed; tüm test yöntemleri (~35 dk, 2 çekirdek)
python run_scalability.py   # öğrenilen ağırlıklar data/scale (26 örnek) üzerinde (~1 dk)
python analysis.py          # tablolar, %95 güven aralıkları, testler ve grafikler (results/)
```

Tüm sonuçlar `results/` klasöründe hazırdır; yeniden çalıştırmak gerekmez.
Notebook'lar (0–4) Jupyter'de bu klasörden veya Google Colab'da açılıp "Run all" ile çalışır.

## Dosyalar

| Dosya | İçerik | Sorumlu |
|---|---|---|
| `interfaces.py` | ortak sözleşme: CSP sınıfı, Result, RunRecord, FEATURE_NAMES | tüm ekip |
| `solver.py` | geri izleme, MRV, MRV+Degree, LCV, değişken özellikleri | Assia Abo Shar |
| `ga.py` | ağırlıklı seçici, uygunluk, GA, rastgele arama | Youmna Hawaj |
| `problems.py`, `forward_checking.py` | N-Queens, graf renklendirme, Sudoku; FC ve MAC (AC-3) | Hala Jnad |
| `run_experiments.py`, `run_scalability.py`, `analysis.py` | deneyler, istatistik, grafikler | Fatima Sams Aldien |
| `make_data.py` | sabit seed'lerle örnek üretimi | — |
| `data/` | eğitim, test ve ölçeklenebilirlik örnekleri (JSON) | |
| `results/` | tüm çalıştırmalar (CSV), özetler, testler, öğrenilen ağırlıklar, grafikler | |
| `0_interfaces.ipynb` … `4_experiments_Fatma.ipynb` | her üyenin bölümünü gösteren notebook'lar | |

## Ana sonuçlar (15 test örneği, düğüm limiti 20.000, GA/RS için 10 seed)

| Yöntem | Çözülen | Ortalama düğüm [%95 güven aralığı] |
|---|---|---|
| BT+FC | %33 | 14.197 [9.744–17.834] |
| BT+MAC+MRV | %93 | 1.762 [128–4.664] |
| BT+MAC+MRV+DEG | %100 | 179 [90–307] |
| BT+MAC+RS | %100 | 148 [121–178] |
| BT+MAC+GA | %100 | 152 [126–182] |

GA ile MRV+Degree arasında (p = 0,75) ve GA ile rastgele arama arasında (p = 0,065)
anlamlı fark yoktur (Wilcoxon).
