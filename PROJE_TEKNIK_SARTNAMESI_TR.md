# Algebraic Invariants ve GNN Embedding’leri ile Geleneksel Sınıflandırıcı Analizi

Bu çalışma, GNN ile öğrenilen yerel temsilleri, spektral cebirsel invariant’larla birleştirip
GDA / SVM / Lojistik Regresyon üzerinde karşılaştırmalı analiz üretir.

## Kapsam
- Yerel temsil: 2 katmanlı GCN embedding
- Küresel temsil: Normalleştirilmiş Laplasyen özdeğerlerinden türetilen invariant’lar
- Füzyon: `z = [h_v || x_alg]`
- Sınıflandırıcılar: GDA, SVM(RBF), Logistic Regression
- Çıktılar:
  - Görsel karşılaştırma (`outputs/comparison_<dataset>.png`)
  - Metinsel karşılaştırma (`outputs/comparison_<dataset>.md`)
  - Ham metrikler (`outputs/comparison_<dataset>.json`)

## Çalıştırma

```bash
python hybrid_gnn_algebraic_comparison.py --dataset Texas --epochs 200 --k-eigs 8
```

## Veri Setleri
- Heterofilik: `Texas`, `Cornell`, `Wisconsin` (WebKB)
- Homofilik: `Cora`, `CiteSeer`, `PubMed` (Planetoid)

## Notlar
- Spektral boşluk (λ₂) ve ilk `k` özdeğer, küresel yapıyı temsil etmek için kullanılır.
- Sonuçlar Accuracy ve Macro-F1 üzerinden raporlanır.
