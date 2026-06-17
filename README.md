# Kariyer Başarı Skoru Tahmini

Öğrenci profilinden (akademik/beceri/proje/mülakat sinyalleri + bir mentor değerlendirme
metni) **kariyer başarı skorunu (0–100)** tahmin eden çözüm. Metrik **MSE**.

Çözüm üç farklı model ailesini birleştiriyor: gradient boosting, bir tabular foundation
model (TabPFN) ve tablo satırını + mentor metnini **birlikte** okuyan bir LLM. Bunları
zaman-kaymasına duyarlı bir stacking katmanıyla harmanlıyoruz.

## Problem

| | |
|---|---|
| Görev | Regresyon, hedef ∈ [0, 100] |
| Metrik | MSE |
| Girdi | 39 sayısal + 5 kategorik kolon + 1 Türkçe metin (`mentor_feedback_text`) |
| Hedef | `career_success_score` |

Veride pipeline'ı şekillendiren iki özellik var:

1. **Zaman kayması.** Test seti son yıllarda yoğunlaşıyor, eğitim ise tüm yıllara yayılı.
   Geç yıllarda hedefin dağılımı da genişliyor. Bu yüzden hem validasyon hem stacking
   **yıl-frekansına göre ağırlıklı** yapılıyor (test dağılımına hizalamak için).
2. **Sansürlü hedef.** Öğrencilerin azımsanmayacak bir kısmı tam 100 alıyor (sert tavan).
   Tahminleri [0, 100]'e clip'liyoruz ve tavanı ayrıca kalibre ediyoruz.

## Mimari

```
                 ┌─────────────────────────────────────────────┐
ham veri ─┬─ önişleme ─┬─ feature engineering (tablo) ──────────┤
          │            └─ metin feature (encoder topluluğu) ────┤
          │                                                     │
          ├──────────────► LightGBM / CatBoost / LGBM-Huber ────┤
          ├──────────────► TabPFN (metinli + metinsiz) ─────────┤   ağırlıklı
          └─ serileştir ─► LLM regresör (8 görüş ortalaması) ────┤──► Ridge ──► clip ──► tavan
                           (Qwen3-4B + LoRA)        │   stack          kalibrasyonu
                                                                 └─────────────────────────────► tahmin
```

Üç paradigma (boosting, tabular foundation model, LLM) farklı hatalar yapıyor; bunları
ortalamak/stack'lemek tek bir aileden daha sağlam. LLM, tablo satırını ve metni aynı
bağlamda gören tek bileşen — tek bir skalere sıkıştırılınca kaybolan etkileşimleri yakalıyor.

## Klasör yapısı

```
career_success_prediction/
├── README.md
├── requirements.txt
├── config.py                 # yollar, kolon grupları, hiperparametreler
├── main.py                   # uçtan uca akış
└── src/
    ├── data.py               # yükleme + önişleme
    ├── features.py           # tablo feature engineering
    ├── validation.py         # fold'lar + ağırlıklı MSE (zaman kayması)
    ├── text_features.py      # encoder topluluğu -> OOF metin feature
    ├── llm_regressor.py       # LLM regresör (regresyon & decoding head, çok-görüş)
    ├── base_models.py        # gradient boosting + TabPFN, OOF tahminler
    └── stacking.py           # Ridge stacking + tavan kalibrasyonu
```

## Kurulum

```bash
pip install -r requirements.txt
```

Başlıca bağımlılıklar: `lightgbm`, `catboost`, `tabpfn`, `transformers`, `peft`, `torch`,
`scikit-learn`, `sentencepiece`. Encoder ve LLM kısımları için GPU önerilir.

## Veri formatı

`train.csv` ve `test.csv` dosyalarını `config.py`'deki yola koyun. Beklenen kolonlar:

- `student_id` — kimlik (modellemeden önce atılır)
- `application_year` — zaman ağırlığı için
- 39 sayısal + 5 kategorik kolon
- `mentor_feedback_text` — serbest metin değerlendirme
- `career_success_score` — hedef (sadece train)

## Pipeline aşamaları

### Önişleme (`src/data.py`)
Ağaç ve foundation modeller ham veriyi iyi sindirdiği için bilinçli olarak minimal:
- Kategorikler pandas `category` dtype olarak bırakılıyor (elle encode yok).
- Eksik değerler **NaN olarak bırakılıyor** — ağaçlar bunu kendi yönlendiriyor, eksiklik
  paterni de bilgi taşıyor (feature engineering'de bayrak olarak veriliyor).
- Ağaçlar için outlier/normalizasyon yok; tahminler her zaman [0, 100]'e clip'leniyor.

### EDA (validasyon ağırlıkları + notebook)
Üç tasarım kararı EDA'dan çıkıyor:
- Zaman kayması → yıl-ağırlıklı validasyon ve stacking.
- Sansürlü tavan → post-processing'de tavan kalibrasyonu.
- Sinyalin büyük kısmı metinde → sadece-sayısal model belirgin şekilde geride kalıyor,
  mentor metni farkı kapatıyor; bu yüzden metni dikkatle modelliyoruz.

### Feature engineering (`src/features.py`)
Ağacın kendi türetemeyeceği şeyleri ekliyoruz:
- Beceri kolonları üzerinde satır-içi agregatlar (mean / std / max / top-k).
- Rol-fit: hedef role ait becerilerin ortalaması ve genel ortalamaya göre fark.
- Oran ve etkileşimler (örn. `project_quality × interview`).
- Yıl etkileşimleri ve yıl-içi z-skorları (transductive, hedef kullanmaz) — zaman kayması için.
- MNAR kolonlar için eksiklik bayrakları.
- Metin meta-feature'ı: encoder topluluğunun OOF tahmini.

### Metin feature (`src/text_features.py`)
Fine-tune edilmiş Türkçe encoder topluluğu (mDeBERTa, turkish-e5, ConvBERT) metinden
skoru tahmin ediyor (mean-pooling + lineer head). OOF tahminleri tek bir skalere
ortalanıp tablo modeline veriliyor. Ham embedding kullanmıyoruz (bozuyor); sadece skaler
OOF tahmin. Hedefe bağlı her şey sızıntı olmasın diye OOF üretiliyor.

### Modeller (`src/base_models.py`, `src/llm_regressor.py`)

Gradient boosting — LightGBM, CatBoost ve Huber-kayıplı LightGBM, her biri çok seed'le
bagged, 5-fold OOF.

TabPFN — tablo foundation model, iki varyantta (metin feature'lı ve metinsiz) → dekorele görüş.

LLM regresör — her öğrencinin tüm satırı + mentor metni tek string'e serileştirilip
**Qwen3-4B + LoRA**'ya veriliyor; pooled gizli durum üzerine bir head skoru tahmin ediyor.
Erken füzyon, modelin metin–tablo etkileşimini kullanmasını sağlıyor. Varyans için
birden çok **görüş** ortalanıyor; görüşler üç eksende farklılaşıyor:
- pooling — son-token / maskeli ortalama
- serileştirme — `anahtar:değer` / doğal-dil
- head — skaler regresyon head'i (Smooth-L1) ve bir **decoding head** (101 skor kutusu
  üzerinde dağılım, cross-entropy; tahmin = beklenen değer)

### Stacking (`src/stacking.py`)
Altı üye (3 boosting + 2 TabPFN + 1 LLM ortalaması) zaman ağırlıklı **non-negatif Ridge**
ile birleştiriliyor; ağırlıklar OOF tahminlerden belirleniyor (sızıntısız).

### Tavan kalibrasyonu (post-processing)
Küçük bir sınıflandırıcı üye tahminlerinden `P(skor = 100)`'ü kestiriyor. Yüksek olasılıklı
satırlar tavana itiliyor: `pred + α · P(100) · (100 − pred)`. Bu, sansürlü maksimumun
sistematik düşük tahminini düzeltiyor. Son olarak [0, 100]'e clip.

### Validasyon (`src/validation.py`)
Tüm kararlar **yıl-frekans ağırlıklı MSE** ile (ağırlık `= P_test(yıl) / P_train(yıl)`) —
offline metriği zaman-kaymalı test setine hizalıyor. Stacking cross-fit ediliyor ve
ağırlık stabilitesi birden çok fold-seed ile kontrol ediliyor.

## Çalıştırma

```bash
python main.py            # tüm pipeline'ı koşar, submission.csv yazar
```

Aşamalar ayrı da koşulabilir (metin/LLM OOF tahminlerini bir kez cache'leyip stacking'i
tekrar tekrar denemek gibi). Toggle'lar ve yollar `config.py`'de.