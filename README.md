# TILDA-400: Leakage-free comparison of CNN, ViT, hybrid and Vision Mamba

Bitirme projesi kodu ve sonuçları. TILDA-400 kumaş kusuru veri setinde (25.600 adet 64×64 parça, 5 sınıf) beş derin
öğrenme modeli **veri sızıntısı olmayan** bir bölmeyle, aynı protokolle ve üçer tohumla karşılaştırılmıştır.

*English summary: five models (EfficientNet-B0 from scratch and pretrained, ViT-Tiny, CoAtNet-0, Vim-Tiny) are
compared on TILDA-400 with a fabric-grouped split. Re-photographed fabrics were detected across image IDs, giving
111 independent groups. A random patch split, as used in prior work, inflates Macro-F1 from 0.737 to 0.912.*

## Neden bu proje?

TILDA-400'de her görüntü 64 parçaya bölünmüştür. Parçalar rastgele bölünürse aynı kumaşın parçaları hem eğitim hem
test kümesine düşer ve model kusur yerine kumaşı tanıyarak yüksek skor alır. Ayrıca aynı fiziksel kumaşın farklı
görüntü numaralarıyla yeniden fotoğraflandığı görülmüştür (ör. 191 ve 203 birebir aynı). Bu yüzden:

1. 79.800 görüntü çifti döndürme taraması + faz korelasyonu + NCC ile karşılaştırıldı (`find_recaptures.py`),
2. eşleşen 671 çift union-find ile birleştirilerek **111 bağımsız kumaş grubu** elde edildi,
3. bölme bu gruplara göre StratifiedGroupKFold ile yapıldı (`make_splits.py` → `tilda_splits.csv`).

## Sonuçlar (test, 3 tohum, ortalama ± std)

| Model | Parametre | Macro-F1 | %95 GA (grup bootstrap) | Accuracy | T4, batch 32 (görüntü/sn) |
|---|---:|---|---|---|---:|
| EfficientNet-B0 (sıfırdan) | 4,0 M | 0,592 ± 0,033 | [0,468; 0,627] | 0,935 | 1.658 |
| **EfficientNet-B0 (transfer)** | 4,0 M | **0,737 ± 0,001** | [0,600; 0,810] | **0,955** | 1.686 |
| ViT-Tiny | 5,5 M | 0,689 ± 0,058 | [0,549; 0,770] | 0,946 | 2.616 |
| CoAtNet-0 (hibrit) | 26,7 M | 0,700 ± 0,073 | [0,562; 0,744] | 0,949 | 583 |
| Vim-Tiny (Vision Mamba) | 7,0 M | 0,673 ± 0,001 | [0,550; 0,740] | 0,945 | 248 |

**Bölme yönteminin etkisi** (aynı model: transfer EfficientNet-B0, aynı ayarlar):

| Bölme | Test kumaşlarının eğitimde de bulunma oranı | Macro-F1 |
|---|---:|---|
| Rastgele parça | %100 | 0,912 ± 0,004 |
| Yalnızca görüntü numarası | %75 | 0,862 ± 0,010 |
| Kumaş grubu (bu çalışma) | %0 | 0,737 ± 0,001 |

![Model karşılaştırması](sonuclar/sekil1_model_macro_f1.png)
![Bölme yönteminin etkisi](sonuclar/sekil2_bolme_sizintisi.png)

Tüm tablolar ve şekiller (`.csv`, `.md`, `.png`, `.pdf`): [`sonuclar/`](sonuclar/).

## Protokol

224 px girdi, yalnızca eğitimde veri artırma (çevirme, küçük afin, parlaklık/kontrast), karekök ters frekanslı
ağırlıklı çapraz entropi, AdamW (wd 0,05), 2 epoch ısınma + kosinüs, gradyan kırpma, fp16 AMP, 40 epoch, en iyi
ağırlık doğrulama Macro-F1'e göre. Tohumlar 42, 1, 2. Güven aralıkları test kümesindeki 17 bağımsız kumaş grubu
üzerinden bootstrap ile; hızlar tek bir Colab oturumunda aynı Tesla T4'te ölçülmüştür.

Not: 40 epoch / erken durdurmasız eğitim kararı, 8 epoch sabırlı ön denemeler görüldükten sonra alınmıştır; ön
deneme sonuçları raporlanmamıştır.

## Dosyalar

| Dosya | Görev |
|---|---|
| `tilda_data.py` | Veri yükleme, sızıntı kontrolü, dönüşümler, kayıp fonksiyonları |
| `find_recaptures.py`, `make_splits.py` | Yeniden çekim tespiti ve gruplu bölme |
| `train.py` | CNN / ViT / hibrit eğitim ve test (`--model --seed --epochs --patience --splits-csv --eval-only`) |
| `vim_tiny.py`, `train_vim.py`, `build_selective_scan.py` | Vision Mamba modeli ve mamba-ssm CUDA çekirdeğinin derlenip doğrulanması (Linux/Colab) |
| `make_leak_splits.py` | Sızıntı deneyi bölmeleri (`leak_splits/`) |
| `tahmin_kaydet.py`, `analiz.py`, `ozet.py` | Test tahminleri, bootstrap güven aralıkları, tablolar ve şekiller |
| `colab/` | ViT/hibrit, Vim ve hız testi notebook'ları |
| `runs_final/`, `runs_final_colab/`, `runs_leak/` | Her eğitimin `results.json`, `history.csv` ve log dosyaları |
| `preds/` | 15 final modelin test logit'leri |

## Çalıştırma

```bash
pip install -r requirements.txt   # torch/torchvision CUDA sürümü için requirements.txt içindeki nota bakın
```

Veri seti bu depoda yoktur. TILDA-400'ü indirip sınıf klasörlerini (`good`, `hole`, `objects`, `oil spot`,
`thread error`) içeren klasörün yolunu `--data-root` ile veya `TILDA_DATA_ROOT` ortam değişkeniyle verin.

```bash
python train.py --model cnn_transfer --seed 42 --epochs 40 --patience 40 --out runs_final/seed42
python ozet.py          # tüm sonuçların özeti
python analiz.py        # güven aralıkları, tablolar ve şekiller (preds/ gerekir)
```

Model ağırlıkları (`best.pt`) boyut nedeniyle depoya eklenmemiştir.
