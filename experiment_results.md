# Experiment Results Report: Theme 4 (J.UCS, Scopus Q3)

- **Target Venue:** *Journal of Universal Computer Science (J.UCS)*, Graz University of Technology consortium (Scopus Q3, Diamond Open Access, no APC)
- **Authors:** Adi Muhamad Muhsidi (Corresponding Author, Universitas Kuningan, Indonesia), Fahmi Yusuf (Universitas Kuningan, Indonesia), Satria Abadi (Universiti Pendidikan Sultan Idris, Malaysia)
- **Verified Execution Environment:** Python `3.12.16` (`.venv`), PyTorch `2.6.0+cu124`, GPU `NVIDIA T1000 8GB` (8192 MiB VRAM, FP32 eager attention with frozen lower-10 layer representation caching for fine-tuning the top 2 Transformer blocks), CPU `Intel Core i7-7700 @ 3.60GHz`, `RANDOM_STATE = 42`.
- **Source of Truth:** Every numerical metric below is extracted directly from verified pipeline output files (`src/01` to `src/06`) in `outputs/tables/` alongside seven 300-DPI figures in `outputs/figures/`.

---

## 1. Corpus Audit & Colloquial Normalization (`Table 1` & `Table 2`)

The pipeline integrates three open, checksum-verified real-world Indonesian review corpora (**48,861 total reviews**) with zero synthetic fabrication:

| Corpus | Platform / Domain | Total Reviews | Categories / Aspects | Entities & Split | Dup. Rows (%) | Word Length (Median / Mean) | Slang Norm. (%) | Primary Experimental Role |
|---|---|---:|---|---|---:|---:|---:|---|
| **PRDECT-ID** (`Sutoyo et al., 2022`, CC BY 4.0) | Tokopedia (29 categories) | **5,400** | 29 categories / 4 marketplace aspects | 1,308 products; Train 3,858 / Val 771 / Test 771 *(zero-leakage group split)* | 5.17% | 12.0 / 16.17 | 66.24% (9,789 substitutions across 3,577 reviews) | Gold Sentiment (2-class), Gold Emotion (5-class), 4-Aspect ABSA + OOV masking |
| **Tokopedia-2019** (`farhamu`, HF Open) | Tokopedia (5 categories) | **40,607** | 5 categories (`elektronik` 15,897, `fashion` 8,910, `olahraga` 7,838, `handphone` 6,136, `pertukangan` 1,826) | 3,664 products, 158 shops (77 shops >= 30 reviews, 347 products >= 20 reviews) | **25.01%** (10,157 rows) | 6.0 / 8.08 | 56.06% (42,613 substitutions across 22,763 reviews) | Deceptive ablation benchmark (*N*=6,000), real-corpus discovery (40,607), & Trust Score |
| **IndoNLU HoASA** (`Wilie et al., 2020`, MIT/Apache-2.0) | AiryRooms Hotel Indonesia | **2,854** | 10 human-annotated aspects (`ac`, `air_panas`, `bau`, `general`, `kebersihan`, `linen`, `service`, `sunrise_meal`, `tv`, `wifi`) | Official Train 2,283 / Val 285 / Test 286 | 1.23% | 15.0 / 18.83 | N/A | External gold human-annotated multi-aspect validation |

### Four-Aspect Digital Business Distribution on PRDECT-ID (`N = 5,400`, `Table 2`)
*(Minimum one-aspect coverage = 90.89%; multi-aspect reviews >= 2 aspects = 54.44%; mixed opposing polarities = 5.89%).*

| Digital Business Aspect | Not Mentioned | Negative | Positive | Mentioned Total | Mention Rate (%) | Positive Share Among Mentioned (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Product Quality** | 1,327 | 1,727 | 2,346 | 4,073 | 75.43% | 57.60% |
| **Price & Value** | 4,739 | 194 | 467 | 661 | 12.24% | 70.65% |
| **Delivery & Logistics** | 3,157 | 1,031 | 1,212 | 2,243 | 41.54% | 54.03% |
| **Packaging & Seller Service** | 3,178 | 929 | 1,293 | 2,222 | 41.15% | 58.19% |

---

## 2. Sentiment, Emotion & Multi-Aspect ABSA Benchmarks (`Table 3` & `Table 4`)

### 2.1 PRDECT-ID Gold Sentiment (2-Class) & Gold Emotion (5-Class) (`N_test = 771`, `Table 3`)

| Model | Sentiment Acc | Sentiment Macro-F1 (95% CI) | Sentiment ROC-AUC | Sentiment McNemar *p* vs Best | Emotion Acc | Emotion Macro-F1 (95% CI) | Emotion ROC-AUC | Emotion McNemar *p* vs Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `TFIDF_LogReg` | 0.9585 | 0.9583 (0.9438-0.9726) | 0.9902 | 0.002654 | 0.6628 | 0.6359 (0.5992-0.6676) | 0.9037 | 0.012359 |
| `TFIDF_LinearSVC` | 0.9585 | 0.9583 (0.9437-0.9725) | 0.9911 | 0.002654 | 0.6667 | 0.6258 (0.5864-0.6598) | 0.9035 | 0.030815 |
| `TFIDF_RandomForest` | 0.9403 | 0.9402 (0.9235-0.9558) | 0.9825 | 0.000003 | 0.6524 | 0.6230 (0.5887-0.6567) | 0.8933 | 0.004097 |
| `TFIDF_LightGBM` | 0.9611 | 0.9610 (0.9466-0.9738) | 0.9899 | 0.008010 | 0.6602 | 0.6282 (0.5923-0.6655) | 0.8957 | 0.011540 |
| `TFIDF_XGBoost` | 0.9481 | 0.9480 (0.9335-0.9623) | 0.9846 | 0.000115 | 0.6719 | 0.6472 (0.6111-0.6822) | 0.9002 | 0.059932 |
| `BiLSTM_Attn` | 0.9416 | 0.9413 (0.9248-0.9571) | 0.9814 | 0.000018 | 0.5953 | 0.5619 (0.5253-0.5950) | 0.8711 | 0.000000 |
| `IndoBERT-lite-base-p1` | 0.9754 | 0.9753 (0.9637-0.9870) | 0.9954 | 0.301758 | **0.7069** | **0.6813** (0.6463-0.7134) | **0.9286** | **1.000000** |
| `IndoLEM-IndoBERT` | 0.9637 | 0.9636 (0.9494-0.9765) | 0.9926 | 0.006611 | 0.6485 | 0.6188 (0.5828-0.6517) | 0.8997 | 0.000713 |
| **`IndoBERT-base-p1`** | **0.9818** | **0.9818** (0.9725-0.9909) | **0.9955** | **1.000000** | 0.6926 | 0.6680 (0.6316-0.7036) | 0.9255 | 0.367232 |

- **Gold Ground-Truth Summary:** On binary sentiment classification (PRDECT-ID Gold Sentiment), **`IndoBERT-base-p1` achieves statistically significant superiority** (Macro-F1 **0.9818**, Accuracy **98.18%**, ROC-AUC **0.9955**, Brier **0.0154**), outperforming all classical/BiLSTM baselines (`McNemar p <= 0.0080`) and `IndoLEM-IndoBERT` (`p = 0.0066`), whereas compact **`IndoBERT-lite-base-p1`** achieves the highest five-class emotion Macro-F1 (**0.6813**, ROC-AUC **0.9286**) without a statistically significant gap against `IndoBERT-base-p1` (`p = 0.3672`).

### 2.2 Four-Aspect Marketplace ABSA (+ OOV Generalization) & External Gold HoASA 10-Aspect (`Table 4`)

| Model | PRDECT Quality F1 | PRDECT Price F1 | PRDECT Delivery F1 | PRDECT Pack/Svc F1 | PRDECT 4-Aspect Mean F1 (Joint 95% CI) | OOV-Masked Mean F1 (Drop) | HoASA 10-Aspect Mean F1 (Acc) | HoASA Joint 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `TFIDF_LogReg` | 0.9210 | 0.8515 | 0.8984 | 0.9101 | 0.8952 (0.9050-0.9270) | 0.8771 (0.0181) | 0.7667 (0.9507) | 0.8574-0.9013 |
| `TFIDF_LinearSVC` | 0.9144 | 0.8568 | 0.8970 | 0.9117 | 0.8950 (0.9051-0.9270) | 0.8838 (0.0112) | 0.7098 (0.9514) | 0.8501-0.8968 |
| `TFIDF_RandomForest` | 0.9058 | 0.8161 | 0.8874 | 0.8969 | 0.8765 (0.8886-0.9138) | 0.8636 (0.0130) | 0.6871 (0.9388) | 0.8126-0.8628 |
| **`TFIDF_LightGBM`** | **0.9455** | **0.8669** | **0.9265** | **0.9427** | **0.9204** (0.9295-0.9486) | **0.9027** (0.0177) | 0.7819 (0.9486) | 0.8470-0.8922 |
| **`TFIDF_XGBoost`** | 0.9236 | 0.8379 | 0.9083 | 0.9306 | 0.9001 (0.9129-0.9352) | 0.8893 (0.0108) | **0.7937** (**0.9535**) | 0.8641-0.9084 |
| `BiLSTM_Attn` | 0.8680 | 0.8345 | 0.8739 | 0.8860 | 0.8656 (0.8754-0.9008) | 0.8504 (0.0152) | 0.6861 (0.8745) | 0.7258-0.7761 |
| `IndoBERT-lite-base-p1` | 0.8570 | 0.8318 | 0.9010 | 0.8350 | 0.8562 (0.8695-0.8951) | 0.8416 (0.0145) | 0.7586 (0.9199) | 0.8078-0.8507 |
| `IndoLEM-IndoBERT` | 0.7689 | 0.6874 | 0.8596 | 0.7723 | 0.7720 (0.8009-0.8309) | 0.7687 (**0.0033**) | 0.6972 (0.8710) | 0.7098-0.7583 |
| `IndoBERT-base-p1` | 0.8638 | 0.7922 | 0.8807 | 0.8627 | 0.8498 (0.8717-0.8966) | 0.8384 (0.0115) | 0.7710 (0.9238) | 0.8081-0.8521 |

- **Anti-Bias Architectural Trade-off:** On silver-supervised 4-aspect PRDECT-ID and sparse 10-aspect HoASA (`58.3%-92.3%` `neut` cells), word/char n-gram TF-IDF GBDTs (`TFIDF_LightGBM` **0.9204**; `TFIDF_XGBoost` **0.7937**) surpass top-2-layer fine-tuned multi-head IndoBERT (`0.8562` / `0.7710`) due to lexical clause anchoring and aggressive minority-class weighting across ten concurrent Transformer heads. Conversely, Transformers suffer smaller OOV-masking drops (`IndoLEM-IndoBERT` **0.0033**, `IndoBERT-base-p1` **0.0115** vs. `TFIDF_LightGBM` **0.0177**) and supply calibrated sentiment (`0.9955` AUC, `0.0154` Brier) plus 768-d `[CLS]` embeddings essential for Stage C cross-modal deception detection.

---

## 3. Deceptive Review Detection (*Zero-Tautology Protocol*), 7-Way Ablation & SHAP (`Table 5`, `Table 6`, `Table 7`)

Controlled multi-archetype benchmark $N = 6,000$ built from disjoint real Tokopedia-2019 reviews: `4,800` `Organic`, `480` `Type1_RatingFlip` (50% extreme, 50% stealth 1-2*<->4* / 4-5*<->2*), `420` `Type2_TemplateSpam` (140 paraphrase clusters x 3), and `300` `Type3_GenericFlooding` (<= 5 words). Splits (`3,600 / 1,200 / 1,200`) enforce connected-component `StratifiedGroupKFold` (zero `product_id` or template overlap).

### 3.1 Seven-Way Ablation Study (`N_test = 1,200` & 5-Fold Group CV, `Table 5`)

| Ablation Configuration | Accuracy | Macro-F1 (95% CI) | ROC-AUC (95% CI) | PR-AUC | MCC | Brier | ECE | McNemar *p* vs Best | 5-Fold CV Macro-F1 (Mean ± SD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A1_Lexical_TFIDF_LGBM` | 0.8025 | 0.6797 (0.6470-0.7112) | 0.7308 (0.6883-0.7679) | 0.5383 | 0.3605 | 0.1468 | 0.0431 | 0.000000 | 0.6631 ± 0.0104 |
| `A2_Behavioral_Metadata_LGBM` | 0.9033 | 0.8465 (0.8189-0.8722) | 0.9335 (0.9164-0.9498) | 0.8300 | 0.6934 | 0.0764 | 0.0254 | 0.000005 | 0.8132 ± 0.0083 |
| `A3_IndoBERT_AspectEmb_LGBM` | 0.8283 | 0.6833 (0.6485-0.7191) | 0.7389 (0.7011-0.7803) | 0.5187 | 0.3890 | 0.1369 | 0.0549 | 0.000000 | 0.6729 ± 0.0149 |
| `A4_CrossModal_Discrepancy_LGBM` | 0.8842 | 0.8049 (0.7766-0.8329) | 0.8663 (0.8342-0.8962) | 0.7774 | 0.6156 | 0.0900 | 0.0420 | 0.000000 | 0.7996 ± 0.0044 |
| **`A5_Proposed_Hybrid_LGBM`** | 0.9442 | 0.9095 (0.8878-0.9292) | **0.9850** (0.9789-0.9906) | **0.9511** | 0.8206 | 0.0400 | 0.0280 | 0.871131 | **0.8816 ± 0.0233** |
| **`A6_Proposed_Hybrid_XGB`** | **0.9458** | **0.9147** (0.8946-0.9337) | 0.9848 (0.9788-0.9904) | 0.9497 | **0.8295** | **0.0368** | **0.0154** | **1.000000** | 0.8810 ± 0.0254 |
| `A7_Proposed_Hybrid_MLP` | 0.9292 | 0.8794 (0.8569-0.9023) | 0.9623 (0.9499-0.9746) | 0.9006 | 0.7675 | 0.0596 | 0.0525 | 0.029298 | 0.8500 ± 0.0189 |

### 3.2 Per-Attack-Type Sensitivity (`Table 6`) & Top-5 SHAP Attributions (`Table 7`)
- **Cross-Modal Synergy:** Unimodal text (`A1`, `A3`) and discrepancy-only (`A4`) detectors fail on `Type2_TemplateSpam` (F1 = `0.3172`, `0.0816`, and `0.0448`), while behavioral signals alone (`A2`) degrade on `Type1_RatingFlip` (F1 `0.6267`) and `Type3_GenericFlooding` (F1 `0.5325`). The proposed 85-feature hybrids overcome every unimodal blind spot:
  - **`Type1_RatingFlip`:** Recall **0.9896**, F1 **0.8920**, ROC-AUC **0.9986** (`A5_LGBM`);
  - **`Type2_TemplateSpam`:** Recall **0.6905**, F1 **0.6744**, ROC-AUC **0.9691** (`A6_XGB`);
  - **`Type3_GenericFlooding`:** Recall **0.8833**, F1 **0.7413**, ROC-AUC **0.9888** (`A6_XGB`).
- **Top-5 Global SHAP Attributions (`A5_Proposed_Hybrid_LGBM`, `Table 7`):**
  1. `delta_discrepancy` (*Cross-Modal Discrepancy*): mean $|$SHAP$|$ = **2.33615**
  2. `max_tfidf_sim` (*Behavioral & Duplication*): **1.73539**
  3. `word_count` (*Behavioral & Duplication*): **0.91741**
  4. `expected_aspect_count` (*IndoBERT Aspect & Semantic*): **0.69695**
  5. `rating_vs_aspect_gap` (*Cross-Modal Discrepancy*): **0.36570**

---

## 4. Real-Corpus Discovery (40,607 Reviews) & Digital Business Trust Score (`Table 9` to `Table 12`)

- **Out-of-Sample Deceptive Prevalence (`N = 40,607` Tokopedia-2019 Reviews, `Table 9`):**
  - The hybrid detector flags **13,885 reviews (34.19%)** as suspicious ($p_{\text{dec}} \ge 0.5$, corpus mean `0.3356`), peaking in `pertukangan` (**37.24%**), `olahraga` (**36.77%**), and `elektronik` (**36.36%**), followed by `handphone` (**34.22%**) and `fashion` (**27.42%**).
  - Independent non-model signal rates: **18.22%** exact duplicates (>= 3 occurrences), **3.74%** short 5-star flooding, and **3.50%** severe rating-sentiment discrepancy ($\Delta \ge 0.55$).
  - Agreement with independent multi-signal consensus: **Spearman $\rho = 0.4877$** and **Cohen's $\kappa = 0.5117$** (per-category ranges $\rho = 0.4187\text{-}0.5206$, $\kappa = 0.4646\text{-}0.5534$).
- **Trust-Adjusted Reputation & Ranking Corrections (`Table 10`, `Table 11`, `Table 12`):**
  - Across **77 active shops (>= 30 reviews)** at $\gamma = 2.0$, mean absolute rank shift is **3.09 positions** (Spearman $\rho = 0.9811$, Kendall $\tau = 0.8950$, Top-10 overlap **100.0%**, Top-20 overlap **95.0%**).
  - **Largest Shop Inflation Drops & Authenticity Gains:** `Shop 715011` ($n=162$, **52.47%** suspicious) adjusts from **4.4815** to **4.2410** ($\Delta R = -0.2404$, dropping **9 ranks** from #60 to #69); `Shop 2290361` ($n=30$) drops **17 ranks** (#35 to #52, $\Delta R = -0.1612$). Conversely, authentic aspect-rich `Shop 537844` climbs **+10 ranks** (#47 to #37, $\Delta R = +0.0449$).
  - Across **347 active products (>= 20 reviews)** at $\gamma = 2.0$, mean shift reaches **27.29 ranks** (max drop **-164**, max gain **+142**, Top-10 overlap falling to **60.0%**), exposing pronounced product-level rating distortion.
  - Across categories (`Table 12`), `handphone` exhibits the steepest inflation adjustment ($\Delta R = -0.1388$, dropping from **4.3784** to **4.2396**, with `Product_Quality` positive share adjusting from **0.8571** to **0.8415**).

---

## 5. MSME Hardware Deployment Benchmark (`Table 13`)

Measured locally on `NVIDIA T1000 8GB` (FP32 eager) versus `Intel Core i7-7700` CPU at `max_len = 96`:

| Model | Params (M) | Disk (MB) | Peak VRAM (MB) | GPU Latency B=1 Mean / P95 (ms) | GPU Throughput B=32 (rev/s) | CPU Latency B=1 Mean / P95 (ms) | CPU Throughput B=32 (rev/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TFIDF_LogReg` | 0.04 | 1.59 | 0.0 | - | - | 1.97 / 3.67 | 11,638.2 |
| `TFIDF_LightGBM` | 0.30 | 3.74 | 0.0 | - | - | 4.94 / 5.44 | 4,043.9 |
| `BiLSTM_Attn` | 1.18 | 4.58 | 100.9 | 2.40 / 2.63 | 4,216.2 | 3.70 / 4.55 | 1,088.6 |
| **`IndoBERT-lite-base-p1`** | **12.87** | **24.57** | **139.3** | 15.14 / 19.45 | **149.8** | 43.12 / 46.82 | 28.1 |
| `IndoLEM-IndoBERT` | 111.75 | 213.21 | 522.6 | 13.63 / 14.03 | 146.5 | 43.31 / 46.93 | 28.4 |
| `IndoBERT-base-p1` | 125.63 | 239.69 | 574.3 | 13.76 / 15.66 | 146.8 | 44.39 / 52.18 | 22.0 |
| `Hybrid_LGBM_Head_Only` | 0.05 | 1.27 | 0.0 | - | - | **3.05 / 3.34** | **37,908.9** |

- **Practical MSME Implication:** `IndoBERT-base-p1` requires only **574.3 MB VRAM** (**13.76 ms** GPU / **44.39 ms** CPU single-review latency, **146.8 rev/s** batched GPU), while `IndoBERT-lite-base-p1` compresses footprint to **139.3 MB VRAM** (**24.57 MB disk**, **43.12 ms** CPU), and the `Hybrid_LGBM_Head_Only` classifier adds merely **3.05 ms/review** CPU overhead.

---

## 6. Publication Figures (`outputs/figures/`, 300 DPI) & Error Analysis (`Table 8`)
1. `fig1_pipeline_architecture.png`: End-to-end 4-stage methodology pipeline with verified entity counts.
2. `fig2_corpus_eda_aspects.png`: Rating x Emotion stacked counts, 4-aspect prevalence, and word-length density.
3. `fig3_absa_sentiment_benchmark.png`: 9-model comparison across PRDECT-ID sentiment/emotion, 4-aspect ABSA (+ OOV), and external HoASA.
4. `fig4_deceptive_ablation_and_shap.png`: 7-way ablation, per-archetype F1 heatmap, and top-12 `TreeExplainer` SHAP attributions.
5. `fig5_roc_pr_calibration_cm.png`: ROC, Precision-Recall, 8-bin calibration reliability curves, and `A6_Proposed_Hybrid_XGB` confusion matrix.
6. `fig6_trust_adjusted_rating_shift.png`: Raw vs. Trust-Adjusted Rating shifts across 77 active shops and 5 Tokopedia categories.
7. `fig7_efficiency_accuracy_tradeoff.png`: Pareto accuracy vs. log-scale GPU/CPU latency and batch-32 MSME throughput.
- **Error Analysis (`Table 8`):** Ten concrete test cases (5 False Positives, 5 False Negatives) demonstrate that FPs arise on authentic mixed-aspect reviews praising the item while faulting outer packaging (`"barang bagus mulus kuat cuma kardus luarnya aja yang gak bagus,"`, 5 stars, $\Delta = 0.5885$) or idiomatic phrases (`"Biarkan bintang yang berbicara"`), whereas FNs occur on fluent `Type2_TemplateSpam` praising multiple aspects coherently with zero discrepancy ($\Delta \le 0.0001$) and low split-local lexical similarity.
