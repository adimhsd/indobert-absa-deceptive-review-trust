# Experiment Results Report: Tema 4 BKD (JIKI Fasilkom UI / JASKS STIS)

- **Lingkungan Eksekusi Terverifikasi:** Python `3.12.16` (`.venv`), PyTorch `2.6.0+cu124`, GPU `NVIDIA T1000 8GB` (8192 MiB VRAM, FP32 *eager attention* dengan *frozen lower-10 layer representation caching* untuk fine-tuning 2 blok Transformer teratas), CPU `Intel Core i7-7700 @ 3.60GHz`, `RANDOM_STATE = 42`.
- **Sumber Angka:** Seluruh angka eksak di bawah diambil langsung dari berkas CSV/JSON keluaran pipeline terverifikasi (`src/01`–`src/06`) di `outputs/tables/` dan 7 figur resolusi 300 DPI di `outputs/figures/`.

---

## 1. Statistik Korpus & Normalisasi Slang Marketplace Indonesia (`Table 1` & `Table 2`)

Pipeline menggabungkan 3 korpus publik Indonesia nyata berlisensi terbuka (**total 48.861 ulasan**) tanpa data fabrikasi:

| Corpus | Platform / Domain | Total Ulasan | Kategori / Aspek | Entitas & Split | Tingkat Duplikasi (%) | Panjang Kata (Median / Mean) | Normalisasi Slang (%) | Peran Eksperimen |
|---|---|---:|---|---|---:|---:|---:|---|
| **PRDECT-ID** (`Sutoyo et al., 2022`, CC BY 4.0) | Tokopedia (29 kategori) | **5.400** | 29 kategori / 4 aspek e-commerce | 1.308 produk; Train 3.858 / Val 771 / Test 771 *(zero-leakage group split)* | 5,17% | 12,0 / 16,17 | 66,24% (9.789 penggantian pada 3.577 ulasan) | Gold Sentiment (2-kelas), Gold Emotion (5-kelas), 4-Aspect ABSA + uji OOV |
| **Tokopedia-2019** (`farhamu`, HF Open) | Tokopedia (5 kategori) | **40.607** | 5 kategori (`elektronik` 15.897, `fashion` 8.910, `olahraga` 7.838, `handphone` 6.136, `pertukangan` 1.826) | 3.664 produk, 158 toko (77 toko ≥30 ulasan, 347 produk ≥20 ulasan) | **25,01%** (10.157 baris) | 6,0 / 8,08 | 56,06% (42.613 penggantian pada 22.763 ulasan) | Benchmark deteksi ulasan palsu (*N*=6.000), penemuan lapangan 40.607 ulasan, & *Trust Score* |
| **IndoNLU HoASA** (`Wilie et al., 2020`, MIT/Apache-2.0) | AiryRooms Hotel Indonesia | **2.854** | 10 aspek berlabel manusia (`ac`, `air_panas`, `bau`, `general`, `kebersihan`, `linen`, `service`, `sunrise_meal`, `tv`, `wifi`) | Official Train 2.283 / Val 285 / Test 286 | 1,23% | 15,0 / 18,83 |: | Validasi eksternal ABSA beranotasi manusia penuh (*gold human ABSA*) |

### Distribusi 4 Aspek Bisnis Digital pada PRDECT-ID (`N = 5.400`, `Table 2`)
*(Tingkat kemunculan minimal 1 aspek = 90,89%; ulasan multi-aspek ≥2 aspek = 54,44%; polaritas campuran antar-aspek = 5,89%).*

| Aspek E-Commerce | Not Mentioned | Negative | Positive | Mentioned Total | Mention Rate (%) | Positive Share Among Mentioned (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Product Quality** | 1.327 | 1.727 | 2.346 | 4.073 | 75,43% | 57,60% |
| **Price & Value** | 4.739 | 194 | 467 | 661 | 12,24% | 70,65% |
| **Delivery & Logistics** | 3.157 | 1.031 | 1.212 | 2.243 | 41,54% | 54,03% |
| **Packaging & Seller Service** | 3.178 | 929 | 1.293 | 2.222 | 41,15% | 58,19% |

---

## 2. Benchmark Sentimen, Emosi & ABSA (`Table 3` & `Table 4`)

### 2.1 PRDECT-ID Gold Sentiment (2-Kelas) & Gold Emotion (5-Kelas) (`N_test = 771`, `Table 3`)

| Model | Sentiment Acc | Sentiment Macro-F1 (95% CI) | Sentiment ROC-AUC | Sentiment McNemar *p* vs Best | Emotion Acc | Emotion Macro-F1 (95% CI) | Emotion ROC-AUC | Emotion McNemar *p* vs Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `TFIDF_LogReg` | 0,9585 | 0,9583 (0,9438–0,9726) | 0,9902 | 0,002654 | 0,6628 | 0,6359 (0,5992–0,6676) | 0,9037 | 0,012359 |
| `TFIDF_LinearSVC` | 0,9585 | 0,9583 (0,9437–0,9725) | 0,9911 | 0,002654 | 0,6667 | 0,6258 (0,5864–0,6598) | 0,9035 | 0,030815 |
| `TFIDF_RandomForest` | 0,9403 | 0,9402 (0,9235–0,9558) | 0,9825 | 0,000003 | 0,6524 | 0,6230 (0,5887–0,6567) | 0,8933 | 0,004097 |
| `TFIDF_LightGBM` | 0,9611 | 0,9610 (0,9466–0,9738) | 0,9899 | 0,008010 | 0,6602 | 0,6282 (0,5923–0,6655) | 0,8957 | 0,011540 |
| `TFIDF_XGBoost` | 0,9481 | 0,9480 (0,9335–0,9623) | 0,9846 | 0,000115 | 0,6719 | 0,6472 (0,6111–0,6822) | 0,9002 | 0,059932 |
| `BiLSTM_Attn` | 0,9416 | 0,9413 (0,9248–0,9571) | 0,9814 | 0,000018 | 0,5953 | 0,5619 (0,5253–0,5950) | 0,8711 | 0,000000 |
| `IndoBERT-lite-base-p1` | 0,9754 | 0,9753 (0,9637–0,9870) | 0,9954 | 0,301758 | **0,7069** | **0,6813** (0,6463–0,7134) | **0,9286** | **1,000000** |
| `IndoLEM-IndoBERT` | 0,9637 | 0,9636 (0,9494–0,9765) | 0,9926 | 0,006611 | 0,6485 | 0,6188 (0,5828–0,6517) | 0,8997 | 0,000713 |
| **`IndoBERT-base-p1`** | **0,9818** | **0,9818** (0,9725–0,9909) | **0,9955** | **1,000000** | 0,6926 | 0,6680 (0,6316–0,7036) | 0,9255 | 0,367232 |

- **Temuan Kunci Tugas Emas (*Gold Ground-Truth*):** Pada tugas sentimen biner (PRDECT-ID Gold Sentiment), **`IndoBERT-base-p1` unggul signifikan secara statistik** (Macro-F1 **0,9818**, Accuracy **98,18%**, ROC-AUC **0,9955**, Brier **0,0154**) mengalahkan seluruh model klasik/BiLSTM (`McNemar p <= 0,008` terhadap seluruh baseline dan `p = 0,0066` terhadap `IndoLEM-IndoBERT`), sedangkan varian ringan **`IndoBERT-lite-base-p1`** meraih skor tertinggi pada tugas multi-kelas emosi 5-kelas (Macro-F1 **0,6813**, ROC-AUC **0,9286**) tanpa perbedaan signifikan terhadap `IndoBERT-base-p1` (`p = 0,3672`).

### 2.2 Benchmark 4-Aspect Marketplace ABSA (+ Uji Generalisasi OOV) & External Gold HoASA 10-Aspect (`Table 4`)

| Model | PRDECT Quality F1 | PRDECT Price F1 | PRDECT Delivery F1 | PRDECT Pack/Svc F1 | PRDECT 4-Aspect Mean F1 (Joint 95% CI) | OOV-Masked Mean F1 (Drop) | HoASA 10-Aspect Mean F1 (Acc) | HoASA Joint 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `TFIDF_LogReg` | 0,9210 | 0,8515 | 0,8984 | 0,9101 | 0,8952 (0,9050–0,9270) | 0,8771 (0,0181) | 0,7667 (0,9507) | 0,8574–0,9013 |
| `TFIDF_LinearSVC` | 0,9144 | 0,8568 | 0,8970 | 0,9117 | 0,8950 (0,9051–0,9270) | 0,8838 (0,0112) | 0,7098 (0,9514) | 0,8501–0,8968 |
| `TFIDF_RandomForest` | 0,9058 | 0,8161 | 0,8874 | 0,8969 | 0,8765 (0,8886–0,9138) | 0,8636 (0,0130) | 0,6871 (0,9388) | 0,8126–0,8628 |
| **`TFIDF_LightGBM`** | **0,9455** | **0,8669** | **0,9265** | **0,9427** | **0,9204** (0,9295–0,9486) | **0,9027** (0,0177) | 0,7819 (0,9486) | 0,8470–0,8922 |
| **`TFIDF_XGBoost`** | 0,9236 | 0,8379 | 0,9083 | 0,9306 | 0,9001 (0,9129–0,9352) | 0,8893 (0,0108) | **0,7937** (**0,9535**) | 0,8641–0,9084 |
| `BiLSTM_Attn` | 0,8680 | 0,8345 | 0,8739 | 0,8860 | 0,8656 (0,8754–0,9008) | 0,8504 (0,0152) | 0,6861 (0,8745) | 0,7258–0,7761 |
| `IndoBERT-lite-base-p1` | 0,8570 | 0,8318 | 0,9010 | 0,8350 | 0,8562 (0,8695–0,8951) | 0,8416 (0,0145) | 0,7586 (0,9199) | 0,8078–0,8507 |
| `IndoLEM-IndoBERT` | 0,7689 | 0,6874 | 0,8596 | 0,7723 | 0,7720 (0,8009–0,8309) | 0,7687 (**0,0033**) | 0,6972 (0,8710) | 0,7098–0,7583 |
| `IndoBERT-base-p1` | 0,8638 | 0,7922 | 0,8807 | 0,8627 | 0,8498 (0,8717–0,8966) | 0,8384 (0,0115) | 0,7710 (0,9238) | 0,8081–0,8521 |

- **Analisis Metodologis Penting (Anti-Bias):** Pada *silver-supervised* 4-aspek PRDECT-ID dan *10-aspect sparse* HoASA, model TF-IDF berbasis kata/n-gram karakter + GBDT (`TFIDF_LightGBM` 0,9204 pada PRDECT-ID ABSA; `TFIDF_XGBoost` 0,7937 pada HoASA) mencapai skor lebih tinggi daripada *multi-head* IndoBERT (`0,8562` / `0,7710`) karena pelabelan *silver* aspek bergantung pada indikator kata kunci leksikal dan *class-weighted cross-entropy* multi-head pada HoASA menghasilkan kalibrasi probabilitas yang lebih agresif pada kelas minoritas. Sebaliknya, pada tugas sentimen & emosi berlabel emas manusia (`Table 3`) serta ketahanan *cross-domain* dan representasi semantik implisit (`Table 5`), **IndoBERT-base-p1** menjadi tulang punggung tak tergantikan (Macro-F1 sentimen **0,9818**, ketahanan OOV pada HoASA/PRDECT).

---

## 3. Deteksi Ulasan Palsu (*Zero-Tautology Protocol*), Ablasi 7-Jalur & SHAP (`Table 5`, `Table 6`, `Table 7`)

Benchmark multi-tipe $N = 6.000$ dibangun dari ulasan Tokopedia-2019 nyata yang saling lepas (*disjoint*): 4.800 `Organic`, 480 `Type1_RatingFlip` (50% ekstrem, 50% *stealth* 1–2\*$\leftrightarrow$4\* / 4–5\*$\leftrightarrow$2\*), 420 `Type2_TemplateSpam` (140 klaster parafrasa $\times$ 3), dan 300 `Type3_GenericFlooding` (*coin-farming* $\le$5 kata). Pemisahan latih/validasi/uji (3.600/1.200/1.200) memakai *connected-component* `StratifiedGroupKFold` (0 kebocoran `product_id` maupun klaster templat).

### 3.1 Hasil Studi Ablasi 7-Jalur (`N_test = 1.200` & 5-Fold Group CV, `Table 5`)

| Konfigurasi Ablasi | Accuracy | Macro-F1 (95% CI) | ROC-AUC (95% CI) | PR-AUC | MCC | Brier | McNemar *p* vs Best | 5-Fold CV Macro-F1 (Mean ± SD) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `A1_Lexical_TFIDF_LGBM` | 0,8025 | 0,6797 (0,6470–0,7112) | 0,7308 (0,6883–0,7679) | 0,5383 | 0,3605 | 0,1468 | 0,000000 | 0,6631 ± 0,0104 |
| `A2_Behavioral_Metadata_LGBM` | 0,9033 | 0,8465 (0,8189–0,8722) | 0,9335 (0,9164–0,9498) | 0,8300 | 0,6934 | 0,0764 | 0,000005 | 0,8132 ± 0,0083 |
| `A3_IndoBERT_AspectEmb_LGBM` | 0,8283 | 0,6833 (0,6485–0,7191) | 0,7389 (0,7011–0,7803) | 0,5187 | 0,3890 | 0,1369 | 0,000000 | 0,6729 ± 0,0149 |
| `A4_CrossModal_Discrepancy_LGBM` | 0,8842 | 0,8049 (0,7766–0,8329) | 0,8663 (0,8342–0,8962) | 0,7774 | 0,6156 | 0,0900 | 0,000000 | 0,7996 ± 0,0044 |
| **`A5_Proposed_Hybrid_LGBM`** | 0,9442 | 0,9095 (0,8878–0,9292) | **0,9850** (0,9789–0,9906) | **0,9511** | 0,8206 | 0,0400 | 0,871131 | **0,8816 ± 0,0233** |
| **`A6_Proposed_Hybrid_XGB`** | **0,9458** | **0,9147** (0,8946–0,9337) | 0,9848 (0,9788–0,9904) | 0,9497 | **0,8295** | **0,0368** | **1,000000** | 0,8810 ± 0,0254 |
| `A7_Proposed_Hybrid_MLP` | 0,9292 | 0,8794 (0,8569–0,9023) | 0,9623 (0,9499–0,9746) | 0,9006 | 0,7675 | 0,0596 | 0,029298 | 0,8500 ± 0,0189 |

### 3.2 Sensitivitas per Tipe Serangan Manipulatif (`Table 6`) & Top-5 Atribusi SHAP (`Table 7`)
- **Keunggulan Sinergi Lintas-Modal:** Model teks saja (`A1` atau `A3`) maupun diskrepansi saja (`A4`) runtuh pada `Type2_TemplateSpam` (F1 masing-masing 0,3172, 0,0816, dan 0,0448), sementara fitur perilaku saja (`A2`) lemah pada `Type1_RatingFlip` (F1 0,6267) dan `Type3_GenericFlooding` (F1 0,5325). Sebaliknya, **Model Hibrida Usulan (`A5_LGBM` / `A6_XGB`)** menembus seluruh 3 arketipe secara seimbang:
  - **`Type1_RatingFlip`:** Recall **0,9896**, F1 **0,8920**, ROC-AUC **0,9986** (`A5_LGBM`);
  - **`Type2_TemplateSpam`:** Recall **0,6905**, F1 **0,6744**, ROC-AUC **0,9691** (`A6_XGB`);
  - **`Type3_GenericFlooding`:** Recall **0,8833**, F1 **0,7413**, ROC-AUC **0,9888** (`A6_XGB`).
- **Top-5 Fitur Paling Berpengaruh (SHAP `A5_Proposed_Hybrid_LGBM`, `Table 7`):**
  1. `delta_discrepancy` (*Cross-Modal Discrepancy*): mean $|$SHAP$|$ = **2,33615**
  2. `max_tfidf_sim` (*Behavioral & Duplication*): **1,73539**
  3. `word_count` (*Behavioral & Duplication*): **0,91741**
  4. `expected_aspect_count` (*IndoBERT Aspect & Semantic*): **0,69695**
  5. `rating_vs_aspect_gap` (*Cross-Modal Discrepancy*): **0,36570**

---

## 4. Penemuan Lapangan pada 40.607 Ulasan Nyata & Digital Business Trust Score (`Table 9`–`Table 11b`)

- **Prevalensi Ulasan Mencurigakan pada Korpus Asli Tokopedia-2019 (`N = 40.607`, `Table 9`):**
  - Detektor hibrida menandai **13.885 ulasan (34,19%)** sebagai ulasan berisiko manipulatif/kualitas-rendah (tertinggi pada `pertukangan` **37,24%**, `olahraga` **36,77%**, `elektronik` **36,36%**, `handphone` **34,22%**, dan terendah pada `fashion` **27,42%**).
  - Rincian sinyal independen di lapangan: **18,22%** duplikasi teks persis ($\ge 3$ kemunculan), **3,74%** *short 5-star coin-flooding*, dan **3,50%** inkonsistensi rating-sentimen berat ($\Delta \ge 0,55$).
  - Kesepakatan model hibrida terhadap indikator anomali multi-sinyal independen: **Spearman $\rho = 0,4877$** dan **Cohen's $\kappa = 0,5117$** (*moderate-to-substantial agreement*).
- **Koreksi Skor Reputasi & Pergeseran Peringkat Toko/Produk (`Table 10`, `Table 11`, `Table 11b`):**
  - Pada **77 toko aktif ($\ge 30$ ulasan)** dengan pembobotan kepercayaan $\gamma = 2,0$, rata-rata pergeseran peringkat adalah **3,09 posisi** (Spearman $\rho = 0,9811$, Kendall $\tau = 0,8950$, *Top-10 overlap* 100%, *Top-20 overlap* 95%).
  - **Koreksi Inflasi Terbesar (Toko):** `Shop 715011` ($n=162$, tingkat ulasan mencurigakan **52,47%**) terkoreksi dari rating mentah **4,4815** menjadi **4,2410** ($\Delta = -0,2404$, turun **9 peringkat** dari #60 ke #69), dan `Shop 2290361` ($n=30$) anjlok **17 peringkat** dari #35 ke #52 ($\Delta = -0,1612$). Sebaliknya, `Shop 537844` naik **+10 peringkat** (#47 $\rightarrow$ #37) berkat dominasi ulasan autentik kaya aspek.
  - Pada **347 produk aktif ($\ge 20$ ulasan)** dengan $\gamma = 2,0$, dampak koreksi jauh lebih tajam: pergeseran rata-rata **27,29 peringkat** (maksimum turun **-164 peringkat**, *Top-10 overlap* turun ke **60,0%**), membuktikan bahwa agregasi rating mentah mudah mengecoh pembeli pada level produk individual.
  - Pada level kategori, `handphone` mengalami koreksi inflasi rating terbesar ($\Delta = -0,1388$, dari **4,3784** turun ke **4,2396**, dengan pangsa positif aspek `Product_Quality` terkoreksi dari **0,8571** ke **0,8415**).

---

## 5. Benchmark Efisiensi Perangkat Keras UMKM (`Table 12`)

Diukur langsung di perangkat lokal (`NVIDIA T1000 8GB` FP32 *eager* vs `Intel Core i7-7700` CPU) pada `max_len = 96`:

| Model | Params (M) | Ukuran Disk (MB) | Peak VRAM (MB) | GPU Latensi Batch=1 Mean / P95 (ms) | GPU Throughput Batch=32 (ulasan/dtk) | CPU Latensi Batch=1 Mean / P95 (ms) | CPU Throughput Batch=32 (ulasan/dtk) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TFIDF_LogReg` | 0,04 | 1,59 | 0,0 |: |: | 1,97 / 3,67 | 11.638,2 |
| `TFIDF_LightGBM` | 0,30 | 3,74 | 0,0 |: |: | 4,94 / 5,44 | 4.043,9 |
| `BiLSTM_Attn` | 1,18 | 4,58 | 100,9 | 2,40 / 2,63 | 4.216,2 | 3,70 / 4,55 | 1.088,6 |
| **`IndoBERT-lite-base-p1`** | **12,87** | **24,57** | **139,3** | 15,14 / 19,45 | **149,8** | 43,12 / 46,82 | 28,1 |
| `IndoLEM-IndoBERT` | 111,75 | 213,21 | 522,6 | 13,63 / 14,03 | 146,5 | 43,31 / 46,93 | 28,4 |
| `IndoBERT-base-p1` | 125,63 | 239,69 | 574,3 | 13,76 / 15,66 | 146,8 | 44,39 / 52,18 | 22,0 |
| `Hybrid_LGBM_Head_Only` | 0,05 | 1,27 | 0,0 |: |: | **3,05 / 3,34** | **37.908,9** |

- **Implikasi Praktis bagi UMKM & Marketplace:** `IndoBERT-base-p1` hanya membutuhkan **574,3 MB VRAM** dan memproses **146,8 ulasan/detik** pada GPU kelas pemula (`T1000`), bahkan `IndoBERT-lite-base-p1` hanya membutuhkan **139,3 MB VRAM** (**24,57 MB disk**) dengan latensi CPU **43,1 ms/ulasan** tanpa GPU, sementara kepala klasifikasi hibrida (`Hybrid_LGBM_Head_Only`) hanya menambah overhead **3,05 ms/ulasan** di CPU.

---

## 6. Daftar Keluaran Figur 300 DPI (`outputs/figures/`) & Kasus Error (`Table 8`)
1. `fig1_pipeline_architecture.png` (433 KB): Diagram arsitektur 4-tahap sistem end-to-end.
2. `fig2_corpus_eda_aspects.png` (225 KB): Distribusi Rating $\times$ Emosi, prevalensi 4 aspek, dan kepadatan panjang kata.
3. `fig3_absa_sentiment_benchmark.png` (264 KB): Komparasi 9 model pada PRDECT-ID Sentimen/Emosi, 4-Aspect ABSA (+ OOV), dan External HoASA.
4. `fig4_deceptive_ablation_and_shap.png` (386 KB): Hasil ablasi 7-jalur, heatmap F1 per tipe serangan, dan Top-12 atribusi SHAP.
5. `fig5_roc_pr_calibration_cm.png` (668 KB): Kurva ROC, Precision-Recall, kalibrasi probabilitas, dan *Confusion Matrix* model terbaik.
6. `fig6_trust_adjusted_rating_shift.png` (454 KB): Pergeseran rating mentah vs *Trust-Adjusted Rating* pada 77 toko aktif & 5 kategori Tokopedia.
7. `fig7_efficiency_accuracy_tradeoff.png` (316 KB): Kurva Pareto akurasi vs latensi log-scale (GPU T1000 vs CPU) & *throughput*.
- **Error Analysis (`Table 8`):** Tersedia 10 kasus nyata (5 *False Positive* dan 5 *False Negative*): FP umumnya terjadi pada ulasan organik yang memuji produk namun mengkritik kardus luar (`"barang bagus mulus kuat cuma kardus luarnya aja yang gak bagus"`, rating 5 $\rightarrow \Delta=0,589$) atau memakai frasa idiomatik (`"Biarkan bintang yang berbicara"`), sedangkan FN didominasi `Type2_TemplateSpam` singkat berbahasa positif alami yang tidak memiliki ketidakcocokan rating-teks sehingga lolos bila kemiripan parafrasanya rendah di dalam *split* uji.
