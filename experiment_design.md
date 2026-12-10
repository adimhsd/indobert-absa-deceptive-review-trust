# Experiment Design: Theme 4 (JIKI Fasilkom UI, SINTA 2)

**Working Title:** *IndoBERT-Based Aspect Sentiment Analysis and Deceptive Review Detection for Digital Business Trust in Indonesian E-Commerce Marketplaces*  
**Target Venue:** *Jurnal Ilmu Komputer dan Informasi (JIKI)*, Faculty of Computer Science, Universitas Indonesia (SINTA 2, Diamond Open Access Rp 0)  
**Secondary Target:** *Jurnal Aplikasi Statistika & Komputasi Statistik (JASKS)*, Politeknik Statistika STIS (SINTA 2, Rp 0)  
**Authors:** Adi Muhamad Muhsidi (Corresponding Author), Qona'ah El Hasan, Arief Surya Lesmana, Muhamad Rifaldi (*Department of Digital Business, Faculty of Economics and Business, Universitas Kuningan, Indonesia*)

---

## 1. Multi-Corpus Data Curation & Provenance

To simultaneously guarantee (i) human-verified gold supervision in Indonesian e-commerce, (ii) gold human-annotated multi-aspect evaluation without label circularity, and (iii) large-scale shop/product marketplace discovery for Digital Business Trust scoring, we curate **three open, HTTP 200-accessible, real-world Indonesian review corpora** with zero synthetic fabrication:

| Corpus | Role in Pipeline | Official Source / DOI / License | Volume & Entities | Labels Available |
| :--- | :--- | :--- | :--- | :--- |
| **PRDECT-ID** | Primary Gold Sentiment, Emotion, 4-Aspect Marketplace ABSA + OOV Generalization | Sutoyo et al. (2022), *Data in Brief* 44:108554, DOI `10.1016/j.dib.2022.108554`, Mendeley `10.17632/574v66hf2v.1` (CC BY 4.0; HuggingFace mirror `ZakyF/PRDECT-ID`) | 5,400 Tokopedia reviews, 29 categories, 1,308 products | Gold `Sentiment` (Pos/Neg), Gold 5-class `Emotion` (Happy, Love, Sadness, Fear, Anger), 1–5 Star Rating |
| **IndoNLU HoASA** | External Gold Human-Annotated Multi-Aspect Benchmark | Wilie et al. (2020), *AACL-IJCNLP*, DOI `10.18653/v1/2020.aacl-main.85` (`IndoNLP/indonlu` `hoasa_absa-airy`, MIT/Apache-2.0) | 2,854 hotel reviews (`2,283` train / `285` val / `286` test) | Gold 10-aspect 3-class human labels (`neut`, `neg`, `pos`; 9 rare `neg_pos` mixed cells mapped conservatively to `neg`) |
| **Tokopedia-2019** | Out-of-Domain Deceptive Ablation, 40,607 Real Discovery & Trust-Adjusted Rating | HuggingFace Open Dataset `farhamu/tokopedia-product-reviews-2019` | 40,607 Tokopedia reviews, 5 categories, 3,664 products, 158 shops (77 shops $\ge 30$ reviews) | Star Rating (1–5), `shop_id`, `product_id`, `sold`, category, raw review text |

All raw files are SHA-256 checksummed and logged in `outputs/tables/dataset_audit.json`.

---

## 2. Stage A: Indonesian Slang Normalization, Behavioral Signals & Leakage-Free Splits

### 2.1 Colloquial & Marketplace Slang Normalization
Indonesian marketplace reviews contain heavy colloquial contractions, character elongations, and HTML entities (`&#40;`). We apply a two-track representation:
1. **Raw text preservation (`raw_text`)** for extracting genuine stylistic/behavioral signals prior to cleaning: character length, word count, average word length, uppercase ratio, exclamation/question mark counts, repeated punctuation runs (`!!`, `??`, `...`), digit ratio, Unicode emoji count, elongation frequency, type-token ratio, and intra-review repeated bigram ratio.
2. **Normalized text (`clean_text`)** for neural/lexical modeling via HTML unescaping, URL stripping, elongation collapsing (`bagusssss` $\rightarrow$ `bagus`), and a curated **135-term Indonesian e-commerce slang dictionary** (`bgus/bgs` $\rightarrow$ `bagus`, `bgt` $\rightarrow$ `banget`, `gak/ga/gk/nggak/tdk` $\rightarrow$ `tidak`, `brg` $\rightarrow$ `barang`, `cepet/cpt` $\rightarrow$ `cepat`, `ori` $\rightarrow$ `original`, `kw` $\rightarrow$ `palsu`, `packing/paking` $\rightarrow$ `kemasan`, `rapih` $\rightarrow$ `rapi`, `sampe/nyampe` $\rightarrow$ `sampai`, etc.).

### 2.2 Corpus-Level Duplication & Shop Metadata Signals
To capture coordinated astroturfing without label leakage:
- `exact_dup_count`: frequency of identical normalized alphanumeric strings within the active split/corpus.
- `max_tfidf_sim`: maximum cosine similarity to any distinct review in the active partition using L2-normalized word (1–2 gram) TF-IDF vectors.
- `shop_dup_rate_loo`: leave-one-out duplicate rate of the merchant (`shop_id`) computed exclusively from other reviews in that shop.
- `rating_extremity`, `rating_minus_shop_mean`, `rating_minus_prod_mean`, and `log_sold`.

### 2.3 Calibrated Clause-Level 4-Aspect ABSA Labeling & OOV Masking
For PRDECT-ID, we map marketplace feedback onto four core Digital Business dimensions: `Product_Quality`, `Price_Value`, `Delivery_Logistics`, and `Packaging_Service`, each taking $\{0=\text{Not\_Mentioned}, 1=\text{Negative}, 2=\text{Positive}\}$:
- Sentences are segmented into clauses at punctuation and Indonesian contrastive conjunctions (*tapi, namun, padahal, cuma, hanya, sayang, meskipun*).
- Opinion polarity inside each clause incorporates a **3-token Indonesian negation-scope inverter** (*tidak, bukan, belum, kurang, tanpa, jangan, anti*).
- When an aspect clause has neutral lexical polarity without contrastive conjunctions, polarity is calibrated against PRDECT-ID's human-verified Gold `Sentiment`; contrastive multi-aspect sentences retain independent opposite polarities per clause.
- **Anti-Circularity Validation:** We construct an explicit **Lexicon-Masked OOV Test Set** (`clean_text_oov_masked`) replacing 20% of held-out trigger keywords per aspect with `[MASK]` at test time to verify semantic generalization beyond surface rules, alongside full validation on human-annotated **IndoNLU HoASA (10 aspects)**.

### 2.4 Leakage-Free Group-Aware Partitioning
On PRDECT-ID, reviews sharing identical normalized text (`text_group_id`) are grouped and split via 7-fold `StratifiedGroupKFold` (`5` train / `1` val / `1` test $\approx 71.4\% / 14.3\% / 14.3\%$), stratified by `Emotion × Sentiment`. Zero group overlap across splits is programmatically asserted.

---

## 3. Stage B: Text-Only ABSA, Sentiment & Emotion Modeling

To prevent target leakage, `Customer Rating` is **strictly excluded** from all Stage B models. We benchmark **9 models**:
- **6 Non-Transformer Baselines:** TF-IDF (word 1–2 + char_wb 3–5) paired with `LogisticRegression`, calibrated `LinearSVC`, `RandomForest`, `LightGBM`, and `XGBoost`; plus a GPU-trained 2-layer `BiLSTM_Attn` (word embeddings + additive attention pooling, multi-head classification).
- **3 Indonesian Transformer Architectures:** `IndoBERT-base-p1` (`indobenchmark/indobert-base-p1`, 124.4M params), `IndoBERT-lite-base-p1` (`indobenchmark/indobert-lite-base-p1`, ALBERT architecture with WordPiece `BertTokenizer`, 11.7M params), and `IndoLEM-IndoBERT` (`indolem/indobert-base-uncased`, 110.6M params).

For multi-aspect ABSA, each Transformer extracts a concatenated `[CLS || MeanPool]` representation projected via GELU + dropout into $M$ parallel classification heads ($M=4$ for PRDECT-ID; $M=10$ for HoASA), trained jointly using class-weighted cross-entropy loss:
$$\mathcal{L}_{\text{ABSA}} = \frac{1}{M}\sum_{k=1}^{M} \mathcal{L}_{\text{CE}}\big(\hat{y}^{(k)}, y^{(k)};\, \mathbf{w}^{(k)}\big)$$

---

## 4. Stage C: Zero-Tautology Deceptive Review Detection & 7-Way Ablation

### 4.1 Cross-Dataset Inference & Cross-Modal Formulation
The PRDECT-ID fine-tuned `IndoBERT-base-p1` Sentiment and 4-Aspect ABSA models are run strictly **out-of-domain** over all 40,607 reviews of `Tokopedia-2019` (zero training overlap). For each review $i$ with star rating $R_i \in \{1..5\}$, normalized rating $R_{\text{norm},i} = (R_i - 1)/4 \in [0,1]$, IndoBERT positive probability $P_{\text{pos},i}$, and aspect probabilities $(p_{\text{none},i,k}, p_{\text{neg},i,k}, p_{\text{pos},i,k})$, we compute:
- **Cross-Modal Rating-Sentiment Discrepancy:** $\Delta_i = |R_{\text{norm},i} - P_{\text{pos},i}|$ and signed gap $R_{\text{norm},i} - P_{\text{pos},i}$.
- **Sentiment Entropy:** $H_i = -\sum_{c \in \{\text{neg},\text{pos}\}} p_{c,i}\log_2 p_{c,i}$.
- **Expected Aspect Density & Contradiction:** $M_i = \sum_{k=1}^{4}(1 - p_{\text{none},i,k})$, mean aspect polarity, aspect polarity dispersion, minimum co-occurring max-positive/max-negative aspect probability, and `rating_vs_aspect_gap`.

### 4.2 Controlled Multi-Type Attack Benchmark & Anti-Leakage Protocol (N = 6,000)
From real Tokopedia-2019 reviews, we sample `4,800` organic baseline reviews ($y=0$, `exact_dup_count <= 2`, `word_count >= 2`, `delta_discrepancy < 0.60`, retaining natural concise reviews and boundary noise) and construct `1,200` disjoint attack reviews ($y=1$, $20\%$ prevalence) spanning three realistic marketplace manipulation archetypes with explicit boundary overlap:
1. **Type 1: Cross-Modal Rating-Polarity Manipulation ($n=480$):** 50% strong inversions (1–2★ negative flipped to 5★; 5★ positive flipped to 1★) and 50% stealth inversions (1–2★ $\rightarrow$ 4★; 4–5★ $\rightarrow$ 2★), with all rating-dependent cross-modal and shop-deviation signals recomputed.
2. **Type 2: Paraphrased / Near-Duplicate Astroturfing Spam ($n=420$):** 140 distinct real duplicate spam templates from Tokopedia-2019 expanded into 3-review shill clusters with colloquial synonym swapping (*bagus* $\leftrightarrow$ *mantap*, *cepat* $\leftrightarrow$ *cepet*, *barang* $\leftrightarrow$ *brg*), token trimming, and punctuation/emoji jitter so surface exact-duplicate matching alone cannot separate them.
3. **Type 3: Generic Non-Aspect Coin-Farming Flooding ($n=300$):** Verbatim ultra-short 5★ reviews ($\le 5$ words, low aspect density $< 0.90$) drawn from Tokopedia-2019, overlapping in raw word length with genuine concise aspect-bearing feedback.

All samples are grouped via union-find connected components over `(product_id, template_cluster_id)` and split using 5-fold `StratifiedGroupKFold` (`3` train / `1` val / `1` test). Corpus duplication features (`exact_dup_count`, `max_tfidf_sim`, `shop_dup_rate_loo`) and `TruncatedSVD(32)` projections of 768-d `CLS` embeddings are computed **strictly within each split/fold** to prevent any cross-split leakage.

### 4.3 Seven-Configuration Ablation & Real-Corpus Audit
We evaluate `A1_Lexical_TFIDF_LGBM`, `A2_Behavioral_Metadata_LGBM`, `A3_IndoBERT_AspectEmb_LGBM`, `A4_CrossModal_Discrepancy_LGBM`, `A5_Proposed_Hybrid_LGBM`, `A6_Proposed_Hybrid_XGB`, and `A7_Proposed_Hybrid_MLP`, reporting per-attack-type recall/F1, `TreeExplainer` SHAP modality attribution, real False Positive/Negative case studies, and full discovery scoring across all **40,607 real uncurated Tokopedia-2019 reviews** validated against independent heuristic consensus flags (Spearman $\rho$, Cohen's $\kappa$).

---

## 5. Stage D & E: Digital Business Trust Score, Statistical Tests & Hardware Benchmark

### 5.1 Trust-Adjusted Aspect & Shop Rating
Each review $i$ receives a continuous trust weight parameterized by penalty exponent $\gamma \in \{1.0, 2.0, 3.0\}$ (primary $\gamma=2.0$) and aspect informativeness bonus:
$$w_i(\gamma) = \big(1 - p_{\text{dec}}(i)\big)^{\gamma} \cdot \left(1 + 0.25 \cdot \frac{\sum_{k=1}^{4} (1 - p_{\text{none},i,k})}{4}\right)$$
We compute `Raw_Rating` vs `Trust_Adjusted_Rating` and per-aspect positive shares across all **77 active shops ($\ge 30$ reviews)**, **347 active products ($\ge 20$ reviews)**, and all categories, quantifying ranking reordering via Spearman $\rho$, Kendall $\tau$, mean/max rank shift, and Top-10/Top-20 overlap.

### 5.2 Statistical Testing & UMKM Deployment Benchmark
- **Metrics:** Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Weighted-F1, ROC-AUC, PR-AUC, MCC, Brier Score, and 10-bin ECE.
- **Inference & Hypothesis Tests:** 1,000-resample Bootstrap 95% CI, paired McNemar tests on exact test instances, and paired Wilcoxon signed-rank tests across 5-fold CV.
- **Hardware Profiling:** Exact parameter counts, disk footprint (MB), peak CUDA VRAM (MB), single-review online latency (`batch=1` mean & p95 ms/review), and `batch=32` throughput (reviews/s) measured on **NVIDIA T1000 8GB** vs **Intel Core i7-7700 CPU**.

---

## 6. Methodological Boundaries & Transparency
1. PRDECT-ID lacks native human aspect spans; hence Stage B marketplace 4-aspect supervision uses calibrated clause-level silver labels, rigorously mitigated by (a) testing on an OOV Lexicon-Masked split and (b) validating on external human-annotated IndoNLU HoASA (10 aspects).
2. Tokopedia-2019 lacks ground-truth deceptive labels; hence Stage C combines a zero-tautology controlled benchmark (`N=6,000`) for precision/recall/AUC ablation with an out-of-sample discovery audit over all `40,607` uncurated reviews cross-checked by independent non-model anomaly consensus.
