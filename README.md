# Analisis Sentimen Aspek Lintas-Modal dan Deteksi Ulasan Palsu untuk Pemeringkatan Terkalibrasi Kepercayaan di Marketplace E-Commerce Berbahasa Kolokial

Repositori reproduktibilitas resmi yang memuat alur eksperimen, korpus tolok ukur, tabel evaluasi, ringkasan atribusi SHAP `TreeExplainer`, figur publikasi, dan referensi terverifikasi untuk artikel ilmiah yang diajukan ke **Journal of Universal Computer Science (J.UCS)**:

> **Cross-Modal Aspect Sentiment Analysis and Deceptive Review Detection for Trust-Adjusted Rating in Colloquial E-Commerce Marketplaces**  
> **Adi Muhamad Muhsidi*** (ORCID: [0009-0000-7024-9942](https://orcid.org/0009-0000-7024-9942), `adi.muhamad@uniku.ac.id`)  
> *Program Studi Bisnis Digital, Fakultas Ekonomi dan Bisnis, Universitas Kuningan, Kuningan, Indonesia*  
> **Fahmi Yusuf** (ORCID: [0000-0002-6535-9650](https://orcid.org/0000-0002-6535-9650), `fahmionline@uniku.ac.id`)  
> *Program Studi Sistem Informasi, Fakultas Ilmu Komputer, Universitas Kuningan, Kuningan, Indonesia*  
> **Satria Abadi** (ORCID: [0000-0001-7355-9428](https://orcid.org/0000-0001-7355-9428), `satriaabadi@meta.upsi.edu.my`)  
> *Fakultas Komputasi dan Meta-Teknologi, Universiti Pendidikan Sultan Idris, Tanjong Malim, Malaysia*

---

## Ringkasan Penelitian

Komunikasi elektronik dari mulut ke mulut (*electronic word-of-mouth* / e-WOM) di lokapasar (*marketplace*) *e-commerce* berbahasa kolokial bersumber daya rendah dan menengah menghadapi kendala maraknya bahasa gaul informal, ulasan multi-aspek campuran, serta manipulasi rating terkoordinasi yang mendistorsi kredibilitas peringkat pedagang. Repositori ini mengimplementasikan kerangka kerja komputasional empat tahap yang bebas kebocoran data (*leakage-free*) dan divalidasi pada **48.861 ulasan nyata marketplace dan korpus tolok ukur** (menggunakan bahasa Indonesia sebagai lingkungan uji empiris berderau tinggi untuk tata kelola lintas-modal yang dapat dipindahkan secara arsitektural):

1. **Tahap 1 (Kurasi Multi-Korpus & Normalisasi Bahasa Kolokial):** Mengintegrasikan tiga dataset publik (`PRDECT-ID`, `5.400` ulasan; `IndoNLU HoASA`, `2.854` ulasan hotel beranotasi manusia; dan `Tokopedia-2019`, `40.607` ulasan marketplace) dengan alur dua jalur yang menjaga penanda gaya penulisan mentah bersama kamus slang marketplace berisi 195 entri, pelabelan klausa empat aspek terkalibrasi (`Product_Quality`, `Price_Value`, `Delivery_Logistics`, `Packaging_Service`), penyembunyian kata kunci *out-of-vocabulary* (OOV) anti-sirkularitas, serta partisi sadar-kelompok `StratifiedGroupKFold`.
2. **Tahap 2 (Tolok Ukur Sentimen, Emosi, dan ABSA Berbasis Teks Saja):** Mengevaluasi sembilan model (`TFIDF_LogReg`, `TFIDF_LinearSVC`, `TFIDF_RandomForest`, `TFIDF_LightGBM`, `TFIDF_XGBoost`, `BiLSTM_Attn`, `IndoBERT-lite-base-p1`, `IndoLEM-IndoBERT`, dan `IndoBERT-base-p1`) pada tugas sentimen emas berlabel manusia, emosi lima kelas, ABSA marketplace empat aspek (beserta uji penyembunyian OOV), serta HoASA sepuluh aspek beranotasi manusia eksternal.
3. **Tahap 3 (Deteksi Ulasan Palsu Lintas-Modal Bebas Tautologi & Keterjelasan SHAP):** Memadukan 10 sinyal diskrepansi rating-sentimen lintas-modal, 22 sinyal perilaku dan duplikasi, serta 53 fitur aspek-semantik `IndoBERT-base-p1` (total `85` fitur) di bawah `StratifiedGroupKFold` komponen terhubung pada tiga arketipe manipulasi (`Type1_RatingFlip`, `Type2_TemplateSpam`, `Type3_GenericFlooding`), diaudit lewat ablasi tujuh jalur, atribusi `TreeExplainer` SHAP, analisis sepuluh kasus kesalahan, dan penilaian penemuan penuh pada `40.607` ulasan mentah.
4. **Tahap 4 (Trust-Adjusted Rating & Pemrofilan Perangkat Keras):** Menerapkan bobot kredibilitas kontinu (`gamma = 2,0`) pada `77` toko aktif (`>= 30` ulasan), `347` produk aktif (`>= 20` ulasan), dan lima kategori marketplace, serta mengukur latensi inferensi GPU (`NVIDIA T1000 8GB`) dan CPU (`Intel Core i7-7700`).

---

## Hasil Utama Terverifikasi

| Tolok Ukur / Tahap | Model / Setelan Unggulan | Hasil Terverifikasi | Berkas Sumber Tabel |
|---|---|---:|---|
| Sentimen Emas PRDECT-ID (2-kelas, `N_test = 771`) | `IndoBERT-base-p1` | `0,9818` Macro-F1 (`0,9955` ROC-AUC, `0,0154` Brier) | `outputs/tables/table3_sentiment_emotion_benchmark.csv` |
| Emosi Emas PRDECT-ID (5-kelas, `N_test = 771`) | `IndoBERT-lite-base-p1` | `0,6813` Macro-F1 (`0,9286` ROC-AUC) | `outputs/tables/table3_sentiment_emotion_benchmark.csv` |
| ABSA 4-Aspek PRDECT-ID (Rerata F1) | `TFIDF_LightGBM` | `0,9204` Macro-F1 (`0,9027` saat OOV disembunyikan) | `outputs/tables/table4_absa_marketplace_and_hoasa.csv` |
| HoASA Emas Eksternal (10-Aspek, `N_test = 286`) | `TFIDF_XGBoost` | `0,7937` Macro-F1 (`0,9535` Accuracy) | `outputs/tables/table4_absa_marketplace_and_hoasa.csv` |
| Ablasi Deteksi Ulasan Palsu (`N_test = 1.200`) | `A6_Proposed_Hybrid_XGB` | `0,9147` Macro-F1 (`0,9848` ROC-AUC, `0,0154` ECE) | `outputs/tables/table5_deceptive_ablation.csv` |
| Ablasi Deteksi Ulasan Palsu (CV 5-Lipatan) | `A5_Proposed_Hybrid_LGBM` | `0,9095` uji F1 (`0,9850` ROC-AUC, `0,8816 ± 0,0233` CV) | `outputs/tables/table5_deceptive_ablation.csv` |
| Audit Tokopedia-2019 Mentah (`N = 40.607`) | `A5_Proposed_Hybrid_LGBM` | `34,19%` ditandai (`13.885`), Spearman `0,4877`, Kappa `0,5117` | `outputs/tables/table9_real_corpus_suspicious_prevalence.csv` |
| Koreksi Trust Toko & Produk (`gamma = 2,0`) | Bobot Trust Kontinu | Toko maks `-0,2404` bintang (geser `-17` peringkat); Produk rerata `27,29` geser peringkat | `outputs/tables/table10_trust_score_shops.csv`, `outputs/tables/table11_trust_sensitivity_ranking.csv` |
| Latensi Perangkat Keras (`max_len = 96`, `batch = 1`) | `IndoBERT-base-p1` / `IndoBERT-lite` | `13,76 ms` GPU T1000 / `43,12-44,39 ms` CPU i7-7700 | `outputs/tables/table12_efficiency_benchmark.csv` |

---

## Visualisasi Hasil Analisis & Pemodelan

### 1. Arsitektur Pipeline IndoBERT-ABSA & Deteksi Ulasan Palsu Lintas-Modal

![Arsitektur Pipeline IndoBERT-ABSA dan Deteksi Ulasan Palsu Lintas-Modal](outputs/figures/fig1_pipeline_architecture.png)

Pipeline empat tahap bebas kebocoran data pada `48.861` ulasan memadukan normalisasi slang bahasa Indonesia (`195` entri), model Multi-Head `IndoBERT-base-p1` ABSA, ekstraksi diskrepansi lintas-modal dan sinyal perilaku, serta kalibrasi *Trust-Adjusted Rating* untuk toko dan kategori marketplace.

### 2. Tolok Ukur Sembilan Model pada Sentimen, Emosi, ABSA, & HoASA

![Tolok Ukur Sembilan Model pada Sentimen, Emosi, ABSA 4-Aspek, dan HoASA 10-Aspek](outputs/figures/fig3_absa_sentiment_benchmark.png)

`IndoBERT-base-p1` memimpin sentimen emas (`0,9818` Macro-F1) dan `IndoBERT-lite-base-p1` unggul pada emosi 5-kelas (`0,6813` Macro-F1), sedangkan model gradien leksikal `TFIDF_LightGBM` (`0,9204` PRDECT-ID 4-aspek) dan `TFIDF_XGBoost` (`0,7937` HoASA 10-aspek) tetap tangguh pada sinyal kata kunci maupun uji penyembunyian OOV.

### 3. Studi Ablasi Deteksi Ulasan Palsu, F1 per Arketipe, & SHAP Top-12

![Studi Ablasi Deteksi Ulasan Palsu, F1 per Arketipe, dan Atribusi SHAP Top-12](outputs/figures/fig4_deceptive_ablation_and_shap.png)

Ablasi tujuh jalur membuktikan bahwa integrasi lintas-modal (`A6_Proposed_Hybrid_XGB` `0,9147` Macro-F1 dan `A5_Proposed_Hybrid_LGBM` `0,9095` Macro-F1 / `0,9850` ROC-AUC) melampaui fitur tunggal di seluruh tiga arketipe manipulasi, dengan fitur diskrepansi (`delta_discrepancy`) dan kemiripan teks (`max_tfidf_sim`) mendominasi atribusi `TreeExplainer` SHAP.

### 4. Kurva ROC, Precision-Recall, Kalibrasi, & Confusion Matrix

![Kurva ROC, Precision-Recall, Kalibrasi, dan Confusion Matrix Detektor Ulasan Palsu](outputs/figures/fig5_roc_pr_calibration_cm.png)

Kurva diskriminasi, reliabilitas kalibrasi (`ECE = 0,0154`), dan matriks konfusi pada `N = 1.200` ulasan uji menunjukkan `A6_Proposed_Hybrid_XGB` mencapai tingkat kesalahan positif rendah (`30` FP / `3,1%`) dan *recall* deteksi ulasan manipulatif tinggi (`205` TP / `85,4%`).

### 5. Pergeseran Rating Toko & Koreksi Inflasi Rating Kategori Tokopedia

![Pergeseran Rating Toko dan Koreksi Inflasi Rating Kategori Tokopedia](outputs/figures/fig6_trust_adjusted_rating_shift.png)

Penerapan bobot kepercayaan kontinu (`gamma = 2,0`) pada `40.607` ulasan Tokopedia-2019 mendeteksi `34,19%` ulasan mencurigakan dan mengoreksi inflasi rating hingga `-0,2404` bintang (`-17` peringkat) pada `77` toko aktif, dengan koreksi rata-rata kategori terbesar di segmen Handphone (`-0,14` bintang).

**Figur pendukung lainnya di [`outputs/figures/`](outputs/figures/):** [Eksplorasi Korpus & Distribusi Aspek (`fig2_corpus_eda_aspects.png`)](outputs/figures/fig2_corpus_eda_aspects.png) dan [Trade-off Akurasi vs Latensi GPU/CPU UMKM (`fig7_efficiency_accuracy_tradeoff.png`)](outputs/figures/fig7_efficiency_accuracy_tradeoff.png).

---

## Struktur Repositori

```text
data/
  raw/                 CSV tolok ukur publik terverifikasi SHA-256 (PRDECT-ID, Tokopedia-2019, HoASA)
  processed/           Tabel parquet terproses dan penyematan [CLS] PRDECT-ID
src/                   Skrip alur modular (config.py, 01_ingest_and_audit.py .. 06_generate_figures.py, run_all.py)
outputs/
  figures/             Tujuh figur publikasi 300-DPI (fig1..fig7.png)
  models/              Checkpoint BiLSTM, TF-IDF, LightGBM hibrida tersimpan, dan arsip prediksi (.npz)
  tables/              Tabel hasil CSV/JSON terverifikasi (table1..table12, dataset_audit.json, run_manifest.json)
qa/                    Skrip audit paritas numerik dan format otomatis untuk J.UCS
references/            Daftar pustaka BibTeX (.bib) dan RIS (.ris) lengkap yang terverifikasi DOI
experiment_design.md   Rincian protokol anti-kebocoran dan formulasi matematis lintas-modal
experiment_results.md  Uraian lengkap seluruh hasil empiris terverifikasi
requirements.txt       Daftar dependensi Python 3.12.16 terkunci
```

> **Catatan Terkait Berkas Biner Berukuran Besar:** Enam *checkpoint* PyTorch Transformer hasil *fine-tuning* (`absa_Indo*.pt`, `sent_Indo*.pt`, berukuran antara `24,55 MB` hingga `239,69 MB`) serta matriks penyematan penuh `40.607` baris (`tokopedia_2019_cls_emb.npy`, `59,48 MB`) dikecualikan melalui `.gitignore` agar mematuhi batas ukuran berkas GitHub. Menjalankan `python src/03_train_indobert_models.py` (atau `python src/run_all.py`) akan membangun ulang seluruh *checkpoint* dan penyematan tersebut secara deterministik (`RANDOM_STATE = 42`) dari model publik HuggingFace (`indobenchmark/indobert-base-p1`, `indobenchmark/indobert-lite-base-p1`, `indolem/indobert-base-uncased`).

---

## Cara Menjalankan dan Mereproduksi Pipeline

Teruji pada Python `3.12.16`, PyTorch `2.6.0+cu124` (GPU `NVIDIA T1000 8GB`) dan CPU `Intel Core i7-7700` dengan `RANDOM_STATE = 42`. Buat dan aktifkan lingkungan virtual Python (`.venv`) sesuai terminal yang digunakan:

1. **Buat lingkungan virtual:**
   ```bash
   python -m venv .venv
   ```
   - **Git Bash (Windows):** `source .venv/Scripts/activate`
   - **Windows CMD:** `.venv\Scripts\activate.bat`
   - **Windows PowerShell:** `.venv\Scripts\Activate.ps1`
   - **Linux / macOS:** `source .venv/bin/activate`

2. **Pasang dependensi dan jalankan pipeline lengkap:**
   ```bash
   pip install -r requirements.txt
   python src/run_all.py
   ```

### Sinkronisasi Manual ke GitHub (Git Bash / CMD)

Untuk menyinkronkan pembaruan repositori ke GitHub secara manual melalui Git Bash atau terminal CMD:

```bash
git status
git add -A
git commit -m "Perbarui artefak eksperimen dan dokumentasi"
git push origin main
```

---

## Dataset dan Lisensi

- **PRDECT-ID:** Sutoyo et al. (2022), *Data in Brief* 44:108554, DOI: [`10.1016/j.dib.2022.108554`](https://doi.org/10.1016/j.dib.2022.108554) / Mendeley Data [`10.17632/574v66hf2v.1`](https://doi.org/10.17632/574v66hf2v.1) (lisensi CC BY 4.0; cermin `ZakyF/PRDECT-ID`).
- **IndoNLU HoASA:** Wilie et al. (2020), *AACL-IJCNLP*, DOI: [`10.18653/v1/2020.aacl-main.85`](https://doi.org/10.18653/v1/2020.aacl-main.85) (`IndoNLP/indonlu`, `hoasa_absa-airy`, lisensi MIT / Apache-2.0).
- **Tokopedia Product Reviews 2019:** Dataset riset publik terbuka (`farhamu/tokopedia-product-reviews-2019` di HuggingFace).
- **Kode Sumber Repositori:** Dirilis di bawah [Lisensi MIT](LICENSE).
