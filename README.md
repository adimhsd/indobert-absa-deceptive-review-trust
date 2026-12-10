# Cross-Modal Aspect Sentiment Analysis and Deceptive Review Detection for Trust-Adjusted Rating in Colloquial E-Commerce Marketplaces

Official reproducibility repository containing the experimental pipeline, benchmark corpora, evaluation tables, `TreeExplainer` SHAP attribution summaries, publication figures, and verified references accompanying the manuscript submitted to the **Journal of Universal Computer Science (J.UCS)**:

> **Cross-Modal Aspect Sentiment Analysis and Deceptive Review Detection for Trust-Adjusted Rating in Colloquial E-Commerce Marketplaces**  
> **Adi Muhamad Muhsidi*** (ORCID: [0009-0000-7024-9942](https://orcid.org/0009-0000-7024-9942), `adi.muhamad@uniku.ac.id`)  
> *Department of Digital Business, Faculty of Economics and Business, Universitas Kuningan, Kuningan, Indonesia*  
> **Fahmi Yusuf** (ORCID: [0000-0002-6535-9650](https://orcid.org/0000-0002-6535-9650), `fahmionline@uniku.ac.id`)  
> *Department of Information Systems, Faculty of Computer Science, Universitas Kuningan, Kuningan, Indonesia*  
> **Satria Abadi** (ORCID: [0000-0001-7355-9428](https://orcid.org/0000-0001-7355-9428), `satriaabadi@meta.upsi.edu.my`)  
> *Faculty of Computing and Meta-Technology, Universiti Pendidikan Sultan Idris, Tanjong Malim, Malaysia*

---

## Overview

Electronic word-of-mouth in colloquial, low- and medium-resource e-commerce marketplaces suffers from pervasive informal slang, mixed-aspect reviews, and coordinated rating manipulation that distort merchant credibility rankings. This repository implements a four-stage, leakage-free computational framework validated across **48,861 real marketplace and benchmark reviews** (Indonesian used as a high-noise empirical testbed for transferable cross-modal governance):

1. **Stage 1 (Multi-Corpus Curation & Colloquial Normalization):** Integrates three public datasets (`PRDECT-ID`, `5,400` reviews; `IndoNLU HoASA`, `2,854` human-annotated hotel reviews; and `Tokopedia-2019`, `40,607` marketplace reviews) with a dual-track pipeline preserving raw stylistic markers alongside a 195-entry marketplace slang dictionary, calibrated four-aspect clause labeling (`Product_Quality`, `Price_Value`, `Delivery_Logistics`, `Packaging_Service`), anti-circularity out-of-vocabulary (OOV) keyword masking, and group-aware `StratifiedGroupKFold` splits.
2. **Stage 2 (Text-Only Sentiment, Emotion, and ABSA Benchmarking):** Evaluates nine models (`TFIDF_LogReg`, `TFIDF_LinearSVC`, `TFIDF_RandomForest`, `TFIDF_LightGBM`, `TFIDF_XGBoost`, `BiLSTM_Attn`, `IndoBERT-lite-base-p1`, `IndoLEM-IndoBERT`, and `IndoBERT-base-p1`) across human-verified gold sentiment, five-class emotion, four-aspect marketplace ABSA (plus OOV masking), and external human-annotated ten-aspect HoASA.
3. **Stage 3 (Zero-Tautology Cross-Modal Deceptive Detection & SHAP):** Fuses 10 cross-modal rating-sentiment discrepancy signals, 22 behavioral/duplication signals, and 53 `IndoBERT-base-p1` aspect-semantic features (`85` features total) under connected-component `StratifiedGroupKFold` across three manipulation archetypes (`Type1_RatingFlip`, `Type2_TemplateSpam`, `Type3_GenericFlooding`), audited with seven-way ablation, `TreeExplainer` SHAP attribution, ten-case error analysis, and full discovery scoring on `40,607` uncurated reviews.
4. **Stage 4 (Trust-Adjusted Rating & Hardware Profiling):** Applies continuous credibility weights (`gamma = 2.0`) across `77` active shops (`>= 30` reviews), `347` active products (`>= 20` reviews), and five marketplace categories, and benchmarks GPU (`NVIDIA T1000 8GB`) and CPU (`Intel Core i7-7700`) inference latency.

---

## Key Verified Results

| Benchmark / Stage | Leading Model / Setting | Verified Result | Source Table |
|---|---|---:|---|
| PRDECT-ID Gold Sentiment (2-class, `N_test = 771`) | `IndoBERT-base-p1` | `0.9818` Macro-F1 (`0.9955` ROC-AUC, `0.0154` Brier) | `outputs/tables/table3_sentiment_emotion_benchmark.csv` |
| PRDECT-ID Gold Emotion (5-class, `N_test = 771`) | `IndoBERT-lite-base-p1` | `0.6813` Macro-F1 (`0.9286` ROC-AUC) | `outputs/tables/table3_sentiment_emotion_benchmark.csv` |
| PRDECT-ID 4-Aspect ABSA (Mean F1) | `TFIDF_LightGBM` | `0.9204` Macro-F1 (`0.9027` OOV-masked) | `outputs/tables/table4_absa_marketplace_and_hoasa.csv` |
| External Gold HoASA (10-Aspect, `N_test = 286`) | `TFIDF_XGBoost` | `0.7937` Macro-F1 (`0.9535` Accuracy) | `outputs/tables/table4_absa_marketplace_and_hoasa.csv` |
| Deceptive Detection Ablation (`N_test = 1,200`) | `A6_Proposed_Hybrid_XGB` | `0.9147` Macro-F1 (`0.9848` ROC-AUC, `0.0154` ECE) | `outputs/tables/table5_deceptive_ablation.csv` |
| Deceptive Detection Ablation (5-Fold CV) | `A5_Proposed_Hybrid_LGBM` | `0.9095` test F1 (`0.9850` ROC-AUC, `0.8816 +/- 0.0233` CV) | `outputs/tables/table5_deceptive_ablation.csv` |
| Uncurated Tokopedia-2019 Audit (`N = 40,607`) | `A5_Proposed_Hybrid_LGBM` | `34.19%` flagged (`13,885`), Spearman `0.4877`, Kappa `0.5117` | `outputs/tables/table9_real_corpus_suspicious_prevalence.csv` |
| Shop & Product Trust Correction (`gamma = 2.0`) | Continuous Trust Weight | Shop max `-0.2404` stars (`-17` rank shift); Product mean `27.29` rank shift | `outputs/tables/table10_trust_score_shops.csv`, `table11_trust_sensitivity_ranking.csv` |
| Hardware Latency (`max_len = 96`, `batch = 1`) | `IndoBERT-base-p1` / `IndoBERT-lite` | `13.76 ms` GPU T1000 / `43.12-44.39 ms` CPU i7-7700 | `outputs/tables/table12_efficiency_benchmark.csv` |

---

## Repository Structure

```text
data/
  raw/                 Public benchmark CSVs with SHA-256 verification (PRDECT-ID, Tokopedia-2019, HoASA)
  processed/           Processed parquet tables and PRDECT-ID [CLS] embeddings
src/                   Modular pipeline scripts (config.py, 01_ingest_and_audit.py .. 06_generate_figures.py, run_all.py)
outputs/
  figures/             Seven 300-DPI publication figures (fig1..fig7.png)
  models/              Saved BiLSTM, TF-IDF, hybrid LightGBM checkpoints, and prediction archives (.npz)
  tables/              Verified CSV/JSON result tables (table1..table12, dataset_audit.json, run_manifest.json)
qa/                    Automated J.UCS numerical parity and audit scripts
references/            Complete verified BibTeX (.bib) and RIS (.ris) bibliography
experiment_design.md   Detailed anti-leakage protocol and cross-modal mathematical design
experiment_results.md  Full empirical results breakdown
requirements.txt       Pinned Python 3.12.16 dependencies
push_to_github.ps1     Helper script for syncing repository updates
```

> **Note on Large Binary Artifacts:** The six fine-tuned Transformer PyTorch checkpoints (`absa_Indo*.pt`, `sent_Indo*.pt`, ranging from `24.55 MB` to `239.69 MB`) and the full 40,607-row embedding matrix (`tokopedia_2019_cls_emb.npy`, `59.48 MB`) are excluded via `.gitignore` to comply with GitHub file-size limits. Running `python src/03_train_indobert_models.py` (or `python src/run_all.py`) deterministically regenerates all checkpoints and embeddings (`RANDOM_STATE = 42`) from public HuggingFace models (`indobenchmark/indobert-base-p1`, `indobenchmark/indobert-lite-base-p1`, `indolem/indobert-base-uncased`).

---

## Reproducing the Pipeline

Tested on Python `3.12.16`, PyTorch `2.6.0+cu124` (`NVIDIA T1000 8GB` GPU) and `Intel Core i7-7700` CPU with `RANDOM_STATE = 42`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/run_all.py
```

On Linux/macOS bash, activate the environment with `source .venv/bin/activate` before installing requirements and executing `python src/run_all.py`.

---

## Datasets and Licenses

- **PRDECT-ID:** Sutoyo et al. (2022), *Data in Brief* 44:108554, DOI: [`10.1016/j.dib.2022.108554`](https://doi.org/10.1016/j.dib.2022.108554) / Mendeley Data [`10.17632/574v66hf2v.1`](https://doi.org/10.17632/574v66hf2v.1) (CC BY 4.0; mirror `ZakyF/PRDECT-ID`).
- **IndoNLU HoASA:** Wilie et al. (2020), *AACL-IJCNLP*, DOI: [`10.18653/v1/2020.aacl-main.85`](https://doi.org/10.18653/v1/2020.aacl-main.85) (`IndoNLP/indonlu`, `hoasa_absa-airy`, MIT / Apache-2.0).
- **Tokopedia Product Reviews 2019:** Public open research dataset (`farhamu/tokopedia-product-reviews-2019` on HuggingFace).
- **Repository Source Code:** Released under the [MIT License](LICENSE).
