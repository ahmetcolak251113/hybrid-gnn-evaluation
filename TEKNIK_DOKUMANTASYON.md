# Cebirsel Çizge Algoritmaları — Teknik Dokümantasyon

> **Proje:** Hybrid GNN + Algebraic Invariant Karşılaştırmalı Analiz  
> **Amaç:** GNN ile öğrenilen düğüm/çizge temsillerini, spektral cebirsel değişmezlerle (invariant) birleştirip geleneksel sınıflandırıcılar üzerinde performans karşılaştırması yapmak.

---

## İçindekiler

1. [Matematiksel Altyapı](#1-matematiksel-altyapı)
2. [Proje Dosya Yapısı](#2-proje-dosya-yapısı)
3. [Dosya Detayları](#3-dosya-detayları)
4. [Çalıştırma Talimatları](#4-çalıştırma-talimatları)
5. [Veri Akış Şeması](#5-veri-akış-şeması)

---

## 1. Matematiksel Altyapı

### 1.1 Çizge Temsili

Bir çizge `G = (V, E)` olarak tanımlanır:
- `V`: düğüm kümesi, `|V| = n`
- `E`: kenar kümesi

**Komşuluk Matrisi (Adjacency Matrix)** `A`:

```
A[i,j] = 1   eğer (i, j) ∈ E
A[i,j] = 0   aksi halde
```

Proje yönsüz çizge varsayar: `A = max(A, Aᵀ)`, köşegen sıfırlanır: `A[i,i] = 0`.

### 1.2 Normalleştirilmiş Laplasyen (Normalized Laplacian)

Derece matrisi `D`:

```
D[i,i] = Σⱼ A[i,j]    (i. düğümün derecesi)
```

Normalleştirilmiş Laplasyen `L_norm`:

```
L_norm = I - D^{-1/2} · A · D^{-1/2}
```

Burada:
- `I`: birim matris (`n × n`)
- `D^{-1/2}`: derece matrisinin ters karekökü, `D^{-1/2}[i,i] = 1/√D[i,i]`
- İzole düğümler için (derece = 0): `D^{-1/2}[i,i] = 0`

**Kodda karşılığı** (`load_data.py`, satır 24–36):

```python
# Komşuluk matrisini oluştur
adj = sparse.coo_matrix((values, (row, col)), shape=(n, n)).tocsr()
adj = adj.maximum(adj.T)        # Simetrik yap
adj.setdiag(0)                   # Köşegeni sıfırla
adj.eliminate_zeros()

# Derece hesapla
deg = np.asarray(adj.sum(axis=1)).flatten()

# D^{-1/2} hesapla (izole düğümler korunur)
inv_sqrt_deg = np.zeros_like(deg, dtype=float)
mask = deg > 0
inv_sqrt_deg[mask] = 1.0 / np.sqrt(deg[mask])
d_inv = sparse.diags(inv_sqrt_deg)

# L_norm = I - D^{-1/2} A D^{-1/2}
lap = sparse.eye(n, dtype=float) - d_inv @ adj @ d_inv
```

### 1.3 Spektral Ayrıştırma (Eigendecomposition)

Laplasyen'in özdeğer ayrıştırması:

```
L_norm · uₖ = λₖ · uₖ
```

- `λ₀ ≤ λ₁ ≤ ... ≤ λ_{n-1}` — özdeğerler
- `λ₀ = 0` (her zaman, bağlı çizgeler için)
- `λ₁` — **Fiedler değeri (spektral boşluk)**: çizgenin bağlantılılık ölçüsü

Proje ilk `k` (varsayılan: 8) en küçük özdeğeri alır:

```
x_alg = [λ₀, λ₁, ..., λ_{k-1}]   ∈ ℝ^k
```

**Hesaplama stratejisi:**

| Koşul | Yöntem | Açıklama |
|-------|--------|----------|
| `n ≤ k` | `np.linalg.eigh(L.toarray())` | Yoğun matris, tam ayrıştırma |
| `n > k` | `scipy.sparse.linalg.eigsh(L, k, which="SM")` | Seyrek matris, en küçük `k` özdeğer (ARPACK) |

Özdeğer vektörü `k` boyutuna **zero-padding** ile doldurulur.

### 1.4 GCN (Graph Convolutional Network)

İki katmanlı GCN propagasyonu:

```
H⁽¹⁾ = ReLU(Â · X · W₁)       (1. katman)
H⁽²⁾ = Â · H⁽¹⁾ · W₂          (2. katman — embedding)
```

Burada:
- `Â = D̃^{-1/2} · Ã · D̃^{-1/2}` — normalize komşuluk (self-loop ekli)
- `Ã = A + I` — self-loop'lu komşuluk
- `D̃[i,i] = Σⱼ Ã[i,j]`
- `W₁ ∈ ℝ^{d_in × h}`, `W₂ ∈ ℝ^{h × d_out}` — öğrenilebilir ağırlıklar

Dropout `p=0.5` birinci katman sonrasında uygulanır.

Çizge sınıflandırma için: `z_graph = mean_pool(H⁽²⁾)`.

### 1.5 GIN (Graph Isomorphism Network)

GIN katman güncellemesi:

```
h_v⁽ℓ+1⁾ = MLP⁽ℓ⁾((1 + ε) · h_v⁽ℓ⁾ + Σ_{u ∈ N(v)} h_u⁽ℓ⁾)
```

Her MLP: `Linear → BatchNorm → ReLU → Linear`.

GIN, Weisfeiler-Leman (WL) testine denk güçte olup, GCN'den daha güçlü yapısal ayrım sağlar.

### 1.6 Hibrit Özellik Füzyonu

Üç özellik seti karşılaştırılır:

| Set | Formül | Boyut |
|-----|--------|-------|
| **GNN** | `z = h_v⁽²⁾` veya `z = mean_pool(H⁽²⁾)` | `d_out` |
| **Algebraic** | `x_alg = [λ₀, ..., λ_{k-1}]` | `k` |
| **Hybrid** | `z_hybrid = [z ‖ x_alg]` (konkatenasyon) | `d_out + k` |

### 1.7 Sınıflandırıcılar

#### Lojistik Regresyon (LogReg)

```
P(y=c | x) = softmax(Wx + b)
Kayıp = -Σ yᵢ log P(yᵢ | xᵢ)
```

`StandardScaler` ile normalize edilir. `max_iter=4000`.

#### SVM-RBF

```
K(xᵢ, xⱼ) = exp(-γ ‖xᵢ - xⱼ‖²)
```

Karar fonksiyonu: `f(x) = Σ αᵢ yᵢ K(xᵢ, x) + b`. `γ = 1/(n_features · Var(X))`.

#### GDA (Quadratic Discriminant Analysis)

Her sınıf `c` için:

```
P(x | y=c) = N(x; μ_c, Σ_c)
P(y=c | x) ∝ P(x | y=c) · P(y=c)
```

`reg_param` ile kovaryans matrisine `reg_param · I` eklenerek regularize edilir. Başarısız olursa `reg_param` 10x artırılarak 7 kez denenir.

### 1.8 Değerlendirme Metrikleri

**Accuracy:**
```
Accuracy = Doğru tahmin sayısı / Toplam örnek sayısı
```

**F1-Macro:**
```
F1_c = 2 · (Precision_c · Recall_c) / (Precision_c + Recall_c)
F1_macro = (1/C) · Σ F1_c
```

---

## 2. Proje Dosya Yapısı

```
algebraic_graph_algorithms_project/
├── .gitignore                              # Git dışı tutulan dosyalar
├── requirements.txt                        # Python bağımlılıkları
├── PROJE_TEKNIK_SARTNAMESI_TR.md           # Kısa proje şartnamesi
├── load_data.py                            # Veri yükleme + cebirsel özellik çıkarımı
├── hybrid_gnn_algebraic_comparison.py      # Ana deney betiği (GNN + sınıflandırma)
├── generate_reports.py                     # Görsel rapor üretici
├── data/                                   # Veri setleri (otomatik indirilir)
│   ├── Texas/                              # WebKB Texas veri seti
│   ├── ZINC/                               # ZINC12k molekül veri seti
│   └── ogbg/                               # OGB-MolHIV veri seti
├── outputs/                                # Sonuç çıktıları
│   ├── comparison_texas.json               # Texas sonuçları (JSON)
│   ├── comparison_texas_results.xlsx       # Texas sonuçları (Excel)
│   ├── comparison_texas_accuracy.png       # Accuracy bar grafiği
│   ├── comparison_texas_f1_macro.png       # F1-Macro bar grafiği
│   └── comparison_zinc12k.json             # ZINC12k sonuçları (JSON)
└── .venv/                                  # Python sanal ortamı
```

---

## 3. Dosya Detayları

### 3.1 `load_data.py` — Veri Yükleme ve Cebirsel Özellik Çıkarımı

**Amaç:** Veri setlerini yüklemek ve her çizgeye normalleştirilmiş Laplasyen özdeğerlerini eklemek.

**Sınıf: `AddAlgebraicFeatures`**

| Parametre | Varsayılan | Açıklama |
|-----------|-----------|----------|
| `k_eigs` | 8 | Çıkarılacak özdeğer sayısı |

**İşlem adımları:**
1. `edge_index`'ten seyrek komşuluk matrisi oluştur
2. Simetrik yap (`A = max(A, Aᵀ)`) ve köşegeni sıfırla
3. Derece matrisinden `D^{-1/2}` hesapla
4. `L_norm = I - D^{-1/2} A D^{-1/2}` oluştur
5. En küçük `k` özdeğeri hesapla (ARPACK veya dense)
6. `data.x_alg` alanına ata

**Fonksiyon: `load_data(name, root, k_eigs)`**

Desteklenen veri setleri:

| İsim | Kaynak | Görev Tipi | Açıklama |
|------|--------|-----------|----------|
| `ogbg-molhiv` | OGB | graph | HIV aktivite tahmini (molekül) |
| `zinc` / `zinc12k` | ZINC | graph | Molekül özellik regresyonu |
| `cora`, `citeseer`, `pubmed` | Planetoid | node | Atıf ağı düğüm sınıflandırma |
| `texas`, `cornell`, `wisconsin` | WebKB | node | Web sayfası sınıflandırma (heterofilik) |

### 3.2 `hybrid_gnn_algebraic_comparison.py` — Ana Deney Betiği

**Amaç:** GNN modellerini eğitmek, embedding'leri çıkarmak ve geleneksel sınıflandırıcılarla değerlendirmek.

#### Yardımcı Fonksiyonlar

| Fonksiyon | Açıklama |
|-----------|----------|
| `get_device(force_cpu)` | MPS → CUDA → CPU sırasıyla cihaz seçimi |
| `empty_cache(device)` | MPS/CUDA bellek temizliği |
| `set_seed(seed)` | Tekrarlanabilirlik için tüm RNG'leri sabitle |
| `_safe_x(data, device)` | `data.x` yoksa `ones(n,1)` üret |
| `_flat_mask(mask, split_idx)` | WebKB `[N,10]` → `[N]` maske dönüşümü |

#### Model Sınıfları

**`GCNEncoder`** — 2 katmanlı Graph Convolutional Network:
- Katman 1: `GCNConv(in → hidden)` + ReLU + Dropout(0.5)
- Katman 2: `GCNConv(hidden → out)`
- Çıktı: `(embedding, logits)`

**`GINEncoder`** — 2 katmanlı Graph Isomorphism Network:
- Her katmanda `GINConv(MLP)`, MLP = `Linear → BN → ReLU → Linear`
- Dropout(0.5) katmanlar arası
- Çıktı: `(embedding, logits)`

#### `train_and_extract(...)` — Eğitim ve Embedding Çıkarımı

**Çizge görevi (`task_type == "graph"`):**
1. `DataLoader` ile mini-batch eğitim
2. Cross-entropy kaybı ile `epochs` kadar eğit
3. Eğitim sonrası tüm çizgelerin `(z, x_alg, y)` çıktılarını topla

**Düğüm görevi (`task_type == "node"`):**
1. Tek çizge üzerinde `train_mask` ile eğit
2. Tam çizge üzerinde embedding çıkar
3. `x_alg` tek vektörü tüm düğümlere genişlet (`expand`)
4. `(z, x_alg, y, train_mask, test_mask)` döndür

#### `evaluate_feature_sets(...)` — Sınıflandırma Değerlendirmesi

3 özellik seti × 3 sınıflandırıcı = **9 kombinasyon** test edilir.

Çizge görevleri için otomatik `train_test_split(0.8/0.2, stratified)` uygulanır.

#### `parse_args()` — Komut Satırı Argümanları

| Argüman | Varsayılan | Açıklama |
|---------|-----------|----------|
| `--dataset` | Texas | Veri seti adı |
| `--epochs` | 200 | GNN eğitim epoch sayısı |
| `--hidden-dim` | 64 | GNN gizli katman boyutu |
| `--embed-dim` | 32 | GNN çıktı embedding boyutu |
| `--k-eigs` | 8 | Laplasyen özdeğer sayısı |
| `--batch-size` | 32 | Mini-batch boyutu |
| `--seed` | 42 | Rastgelelik tohumu |
| `--lr` | 0.01 | Öğrenme oranı |
| `--weight-decay` | 5e-4 | L2 regularizasyon |
| `--encoders` | GCN | Virgülle ayrılmış encoder listesi |
| `--quick` | - | Hızlı mod: epochs=50, hidden=16, embed=8 |
| `--force-cpu` | - | Tüm hesaplamayı CPU'da yap |
| `--gin-on-cpu` | - | GIN'i CPU'da, GCN'i MPS'te çalıştır |
| `--output-dir` | outputs | Çıktı dizini |
| `--logreg-max-iter` | 4000 | LogReg maks iterasyon |
| `--gda-reg-param` | 0.01 | GDA regularizasyon parametresi |
| `--split-idx` | 0 | WebKB split indeksi (0–9) |

### 3.3 `generate_reports.py` — Görsel Rapor Üretici

**Amaç:** JSON sonuç dosyasından Excel tablosu ve bar grafikleri üretmek.

**İşlem adımları:**
1. `--results-file` argümanıyla JSON dosyasını oku
2. `pandas.DataFrame`'e dönüştür
3. Excel dosyası oluştur (`.xlsx`)
4. Seaborn `catplot` ile Accuracy bar grafiği çiz ve kaydet
5. Seaborn `catplot` ile F1-Macro bar grafiği çiz ve kaydet

**Çıktı dosyaları:** Giriş dosyasıyla aynı dizine `_results.xlsx`, `_accuracy.png`, `_f1_macro.png` olarak kaydedilir.

### 3.4 `requirements.txt` — Bağımlılıklar

Temel kütüphaneler:

| Paket | Sürüm | Kullanım |
|-------|-------|----------|
| `torch` | 2.11.0 | Derin öğrenme çatısı |
| `torch-geometric` | 2.7.0 | Çizge sinir ağları (GCN, GIN, DataLoader) |
| `scikit-learn` | 1.8.0 | Sınıflandırıcılar (LogReg, SVM, GDA) |
| `scipy` | 1.17.1 | Seyrek matris, özdeğer hesaplama |
| `numpy` | 2.4.4 | Sayısal hesaplama |
| `pandas` | 3.0.2 | Veri çerçevesi işlemleri |
| `matplotlib` | 3.10.8 | Grafik çizimi |
| `seaborn` | 0.13.2 | İstatistiksel görselleştirme |
| `ogb` | 1.3.6 | Open Graph Benchmark veri setleri |
| `openpyxl` | 3.1.5 | Excel dosyası yazımı |

### 3.5 `.gitignore`

```
__pycache__/    # Python bytecode
data/           # İndirilen veri setleri (büyük dosyalar)
*.pt            # PyTorch model dosyaları
*.pth           # PyTorch ağırlık dosyaları
.env            # Ortam değişkenleri
.DS_Store       # macOS meta dosyası
```

---

## 4. Çalıştırma Talimatları

### 4.1 Ortam Kurulumu

```bash
# 1. Sanal ortam oluştur
python3 -m venv .venv

# 2. Sanal ortamı aktive et
source .venv/bin/activate

# 3. Bağımlılıkları kur
pip install -r requirements.txt
```

### 4.2 Deney Çalıştırma

#### Texas Veri Seti (Düğüm Sınıflandırma — Heterofilik)

```bash
python hybrid_gnn_algebraic_comparison.py \
    --dataset Texas \
    --epochs 200 \
    --k-eigs 8 \
    --encoders GCN
```

#### ZINC12k Veri Seti (Çizge Sınıflandırma)

```bash
python hybrid_gnn_algebraic_comparison.py \
    --dataset zinc12k \
    --epochs 200 \
    --k-eigs 8 \
    --encoders GCN,GIN \
    --gin-on-cpu
```

#### Cora Veri Seti (Düğüm Sınıflandırma — Homofilik)

```bash
python hybrid_gnn_algebraic_comparison.py \
    --dataset Cora \
    --epochs 200 \
    --encoders GCN
```

#### Hızlı Test Modu

```bash
python hybrid_gnn_algebraic_comparison.py \
    --dataset Texas \
    --quick \
    --encoders GCN
```

### 4.3 Rapor Üretme

```bash
# Texas sonuçlarından rapor üret
python generate_reports.py \
    --results-file outputs/comparison_texas.json

# ZINC12k sonuçlarından rapor üret
python generate_reports.py \
    --results-file outputs/comparison_zinc12k.json
```

**Üretilen dosyalar:**
- `outputs/comparison_texas_results.xlsx` — Excel tablosu
- `outputs/comparison_texas_accuracy.png` — Accuracy bar grafiği
- `outputs/comparison_texas_f1_macro.png` — F1-Macro bar grafiği

---

## 5. Veri Akış Şeması

```
┌──────────────────────────────────────────────────────────────────┐
│                        load_data.py                              │
│                                                                  │
│  Veri Seti (Texas/Cora/ZINC/...)                                │
│       │                                                          │
│       ▼                                                          │
│  AddAlgebraicFeatures                                            │
│       │                                                          │
│       ├── edge_index → Adjacency Matrix (A)                     │
│       ├── A = max(A, Aᵀ), diag(A) = 0                          │
│       ├── D = diag(sum(A))                                       │
│       ├── L_norm = I - D^{-1/2} A D^{-1/2}                     │
│       ├── eigsh(L_norm, k=8) → [λ₀, λ₁, ..., λ₇]              │
│       └── data.x_alg = [λ₀, ..., λ₇]                           │
│                                                                  │
│  Çıktı: (dataset, task_type)                                    │
└──────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│               hybrid_gnn_algebraic_comparison.py                 │
│                                                                  │
│  1) train_and_extract()                                          │
│     ├── GCN/GIN eğitimi (Adam, CrossEntropy, epochs=200)        │
│     ├── Embedding çıkarımı → x_gnn ∈ ℝ^{n × d_out}            │
│     └── Cebirsel özellikler → x_alg ∈ ℝ^{n × k}               │
│                                                                  │
│  2) evaluate_feature_sets()                                      │
│     ├── GNN:       x_gnn                                        │
│     ├── Algebraic: x_alg                                        │
│     ├── Hybrid:    [x_gnn ‖ x_alg]                              │
│     │                                                            │
│     └── Her set için:                                            │
│         ├── LogReg  → accuracy, f1_macro                        │
│         ├── SVM-RBF → accuracy, f1_macro                        │
│         └── GDA     → accuracy, f1_macro                        │
│                                                                  │
│  Çıktı: outputs/comparison_<dataset>.json                       │
└──────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│                     generate_reports.py                           │
│                                                                  │
│  JSON → DataFrame → Excel (.xlsx)                               │
│                   → Accuracy bar chart (.png)                    │
│                   → F1-Macro bar chart (.png)                    │
└──────────────────────────────────────────────────────────────────┘
```

---

## Mevcut Sonuçlar

### Texas Veri Seti (GCN Encoder)

| Özellik Seti | Sınıflandırıcı | Accuracy | F1-Macro |
|-------------|----------------|----------|----------|
| GNN | LogReg | 0.3784 | 0.1556 |
| GNN | SVM-RBF | 0.4324 | 0.1702 |
| Algebraic | LogReg | 0.6486 | 0.1967 |
| Algebraic | SVM-RBF | 0.6486 | 0.1967 |

### ZINC12k Veri Seti (GCN vs GIN)

| Encoder | Özellik Seti | Sınıflandırıcı | Accuracy | F1-Macro |
|---------|-------------|----------------|----------|----------|
| GCN | Hybrid | SVM-RBF | 0.7350 | 0.7153 |
| GIN | Hybrid | SVM-RBF | **0.7965** | **0.7843** |
| GIN | GNN | LogReg | 0.7845 | 0.7704 |

**Gözlem:** Hibrit füzyon (`[GNN ‖ Algebraic]`) her iki encoder için de tek başına GNN'den daha yüksek performans sağlamaktadır. GIN encoder, GCN'den tutarlı olarak üstündür.
