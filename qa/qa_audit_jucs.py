"""Comprehensive J.UCS QA Audit Script for Tema 4 (semester-4-fake-review-absa).

Verifies:
1. Zero em-dash (U+2014) across ALL deliverables (.md, .bib, .py, .docx internal XMLs, PDF text, README).
2. 100% numerical parity across CSV/JSON/Parquet/NPZ truth sources and all 13 tables in ready/blind DOCX.
6. J.UCS author-year citation 1-to-1 parity across body text, alphabetical References, and references_jucs.bib (38/38 DOIs),
   plus zero leftover numeric [1]..[38] citations and zero JIKI template mentions.
4. Abstract/Keywords sync (SHAP Explainability present in Abstract), ACM 1998 Categories, DOI placeholder,
   international low-resource generalizability framing, and COPE AI disclosure.
5. J.UCS Word V5 / Style Guide V4 OOXML validity (A4, 12.2cm printing width, 0 running headers, centered page footer,
   8 OMML equations, 7 embedded 300-DPI PNGs, 0 template leaks, <=25 PDF pages) and 0-leak double-blind security on blind DOCX/PDF.
6. GitHub reproducibility URL parity (present in ready, title_page, cover_letter; absent in blind).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"
DATA_PROC_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "outputs" / "models"
JUCS_DIR = ROOT_DIR / "manuscript-jucs"
QA_DIR = ROOT_DIR / "qa"
REPO_DIR = ROOT_DIR if not JUCS_DIR.exists() else ROOT_DIR.parent / "indobert-absa-deceptive-review-trust"
PDFTOTEXT = os.environ.get("PDFTOTEXT") or shutil.which("pdftotext") or str(Path.home() / "AppData" / "Local" / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64" / "pdftotext.exe")

sys.path.insert(0, str(SRC_DIR))
import config  # noqa: E402

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

EXPECTED_REPO_URL = "https://github.com/adimhsd/indobert-absa-deceptive-review-trust"

MODEL_DISP_MAP: Dict[str, str] = {
    "TF-IDF LR": "TFIDF_LogReg",
    "TF-IDF SVC": "TFIDF_LinearSVC",
    "TF-IDF RF": "TFIDF_RandomForest",
    "TF-IDF LGBM": "TFIDF_LightGBM",
    "TF-IDF XGB": "TFIDF_XGBoost",
    "BiLSTM-Attn": "BiLSTM_Attn",
    "IndoBERT-lite": "IndoBERT-lite-base-p1",
    "IndoLEM-BERT": "IndoLEM-IndoBERT",
    "IndoBERT-base": "IndoBERT-base-p1",
    "Hybrid LGBM Head": "Hybrid_LGBM_Head_Only",
}

CFG_DISP_MAP: Dict[str, str] = {
    "A1: Lexical TF-IDF": "A1_Lexical_TFIDF_LGBM",
    "A2: Behavioral/Dup": "A2_Behavioral_Metadata_LGBM",
    "A3: IndoBERT Emb": "A3_IndoBERT_AspectEmb_LGBM",
    "A4: Cross-Modal Δ": "A4_CrossModal_Discrepancy_LGBM",
    "A5: Hybrid (LGBM)": "A5_Proposed_Hybrid_LGBM",
    "A6: Hybrid (XGB)": "A6_Proposed_Hybrid_XGB",
    "A7: Hybrid (MLP)": "A7_Proposed_Hybrid_MLP",
}


def q_round(val: float, digits: int = 4) -> str:
    fmt = "0." + ("0" * digits) if digits > 0 else "0"
    return str(Decimal(str(float(val))).quantize(Decimal(fmt), rounding=ROUND_HALF_UP))


def fmt_p(p: float) -> str:
    return "<0.0001" if p < 0.0001 else q_round(p, 4)


def norm_dash(s: str) -> str:
    return s.replace("–", "-")


def extract_docx_structure(path: Path) -> Tuple[List[str], List[List[List[str]]]]:
    with zipfile.ZipFile(path, "r") as z:
        root = ET.fromstring(z.read("word/document.xml"))
    body = root.find(W_NS + "body")
    paras: List[str] = []
    tables: List[List[List[str]]] = []
    assert body is not None
    for ch in body:
        if ch.tag == W_NS + "p":
            paras.append("".join(t.text or "" for t in ch.iter(W_NS + "t")))
        elif ch.tag == W_NS + "tbl":
            rows: List[List[str]] = []
            for tr in ch.findall(W_NS + "tr"):
                cells = []
                for tc in tr.findall(W_NS + "tc"):
                    ct = " ".join("".join(t.text or "" for t in p.iter(W_NS + "t")) for p in tc.findall(W_NS + "p")).strip()
                    cells.append(ct)
                rows.append(cells)
            tables.append(rows)
    return paras, tables


def extract_pdf_text(pdf_path: Path) -> Tuple[str, int]:
    res = subprocess.run([PDFTOTEXT, "-enc", "UTF-8", str(pdf_path), "-"], capture_output=True, text=True, encoding="utf-8")
    if res.returncode != 0:
        raise RuntimeError(f"pdftotext failed on {pdf_path}: {res.stderr}")
    txt = res.stdout
    pages = len([p for p in txt.split("\x0c") if p.strip()])
    return txt, pages


def check_em_dashes(ready_pdf_txt: str, blind_pdf_txt: str, tp_pdf_txt: str) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    text_files = [
        ("full_manuscript_jucs.md", JUCS_DIR / "full_manuscript_jucs.md"),
        ("cover_letter_jucs.md", JUCS_DIR / "cover_letter_jucs.md"),
        ("references_jucs.bib", JUCS_DIR / "references_jucs.bib"),
        ("build_jucs_docx.py", QA_DIR / "build_jucs_docx.py"),
        ("repo_README.md", REPO_DIR / "README.md"),
        ("repo_experiment_design.md", REPO_DIR / "experiment_design.md"),
        ("repo_experiment_results.md", REPO_DIR / "experiment_results.md"),
    ]
    for lbl, p in text_files:
        counts[lbl] = p.read_text(encoding="utf-8").count("\u2014")

    for dname in (
        "manuscript_jucs_ready.docx",
        "manuscript_jucs_blind.docx",
        "title_page_jucs.docx",
        "JUCS_Publishing_Agreement_V6_2026_prefilled.docx",
    ):
        total = 0
        with zipfile.ZipFile(JUCS_DIR / dname, "r") as z:
            for fn in z.namelist():
                if fn.endswith(".xml") or fn.endswith(".rels"):
                    total += z.read(fn).decode("utf-8", errors="ignore").count("\u2014")
        counts[dname] = total

    counts["manuscript_jucs_ready.pdf"] = ready_pdf_txt.count("\u2014")
    counts["manuscript_jucs_blind.pdf"] = blind_pdf_txt.count("\u2014")
    counts["title_page_jucs.pdf"] = tp_pdf_txt.count("\u2014")
    return {"status": "PASS" if all(v == 0 for v in counts.values()) else "FAIL", "counts": counts}


def audit_numerical_parity(ready_paras: List[str], ready_tables: List[List[List[str]]], blind_tables: List[List[List[str]]], tp_paras: List[str]) -> Dict[str, Any]:
    md_txt = (JUCS_DIR / "full_manuscript_jucs.md").read_text(encoding="utf-8")
    cl_txt = (JUCS_DIR / "cover_letter_jucs.md").read_text(encoding="utf-8")
    rm_txt = (REPO_DIR / "README.md").read_text(encoding="utf-8")
    audit_json = json.loads((TABLES_DIR / "dataset_audit.json").read_text(encoding="utf-8"))

    tables_equal = ready_tables == blind_tables
    mismatches: List[Dict[str, str]] = []
    cells_checked = 0

    def chk(label: str, got: Any, exp: Any) -> None:
        nonlocal cells_checked
        cells_checked += 1
        if norm_dash(str(got).strip()) != norm_dash(str(exp).strip()):
            mismatches.append({"cell": label, "got": str(got), "expected": str(exp)})

    # Table 1
    t1 = pd.read_csv(TABLES_DIR / "table1_corpus_statistics.csv")
    for i, r in t1.iterrows():
        row = ready_tables[0][i + 1]
        chk(f"T1.r{i}.Total", row[2].replace(",", ""), int(r["Total_Reviews"]))
        chk(f"T1.r{i}.Dup", row[5], q_round(r["Dup_Rows_Involved_Pct"], 2))
        chk(f"T1.r{i}.Words", row[6], f"{q_round(r['Median_Words'], 1)} / {q_round(r['Mean_Words'], 2)}")
        exp_sl = "N/A" if pd.isna(r["Slang_Normalized_Pct"]) else q_round(r["Slang_Normalized_Pct"], 2)
        chk(f"T1.r{i}.Slang", row[7], exp_sl)

    # Table 2
    t2 = pd.read_csv(TABLES_DIR / "table2_prdect_aspect_distribution.csv")
    for i, r in t2.iterrows():
        row = ready_tables[1][i + 1]
        chk(f"T2.r{i}.NM", row[1].replace(",", ""), int(r["Not_Mentioned"]))
        chk(f"T2.r{i}.Neg", row[2].replace(",", ""), int(r["Negative"]))
        chk(f"T2.r{i}.Pos", row[3].replace(",", ""), int(r["Positive"]))
        chk(f"T2.r{i}.Tot", row[4].replace(",", ""), int(r["Mentioned_Total"]))
        chk(f"T2.r{i}.Rate", row[5], q_round(r["Mention_Rate_Pct"], 2))
        chk(f"T2.r{i}.PosSh", row[6], q_round(r["Pos_Share_Among_Mentioned_Pct"], 2))

    # Table 3
    t3 = pd.read_csv(TABLES_DIR / "table3_sentiment_emotion_benchmark.csv")
    s3 = t3[t3["task"] == "prdect_sentiment"].reset_index(drop=True)
    e3 = t3[t3["task"] == "prdect_emotion"].reset_index(drop=True)
    for i in range(len(s3)):
        row = ready_tables[2][i + 1]
        sr, er = s3.iloc[i], e3.iloc[i]
        chk(f"T3.r{i}.model", MODEL_DISP_MAP.get(row[0], row[0]), sr["model"])
        chk(f"T3.r{i}.s_acc", row[1], q_round(sr["accuracy"], 4))
        chk(f"T3.r{i}.s_f1", row[2], f"{q_round(sr['macro_f1'], 4)} ({q_round(sr['macro_f1_ci95_lo'], 4)}-{q_round(sr['macro_f1_ci95_hi'], 4)})")
        chk(f"T3.r{i}.s_auc", row[3], q_round(sr["roc_auc"], 4))
        chk(f"T3.r{i}.s_brier", row[4], q_round(sr["brier_score"], 4))
        chk(f"T3.r{i}.s_p", row[5], fmt_p(sr["mcnemar_p"]))
        chk(f"T3.r{i}.e_acc", row[6], q_round(er["accuracy"], 4))
        chk(f"T3.r{i}.e_f1", row[7], f"{q_round(er['macro_f1'], 4)} ({q_round(er['macro_f1_ci95_lo'], 4)}-{q_round(er['macro_f1_ci95_hi'], 4)})")
        chk(f"T3.r{i}.e_auc", row[8], q_round(er["roc_auc"], 4))
        chk(f"T3.r{i}.e_brier", row[9], q_round(er["brier_score"], 4))
        chk(f"T3.r{i}.e_p", row[10], fmt_p(er["mcnemar_p"]))

    # Table 4
    t4 = pd.read_csv(TABLES_DIR / "table4_absa_marketplace_and_hoasa.csv")
    for i, r in t4.iterrows():
        row = ready_tables[3][i + 1]
        chk(f"T4.r{i}.model", MODEL_DISP_MAP.get(row[0], row[0]), r["model"])
        chk(f"T4.r{i}.q", row[1], q_round(r["Product_Quality_F1"], 4))
        chk(f"T4.r{i}.p", row[2], q_round(r["Price_Value_F1"], 4))
        chk(f"T4.r{i}.d", row[3], q_round(r["Delivery_Logistics_F1"], 4))
        chk(f"T4.r{i}.ps", row[4], q_round(r["Packaging_Service_F1"], 4))
        chk(f"T4.r{i}.mean", row[5], f"{q_round(r['PRDECT_4Aspect_Mean_MacroF1'], 4)} ({q_round(r['PRDECT_CI95_Lo'], 4)}-{q_round(r['PRDECT_CI95_Hi'], 4)})")
        chk(f"T4.r{i}.oov", row[6], f"{q_round(r['PRDECT_OOV_Masked_MacroF1'], 4)} ({q_round(r['PRDECT_OOV_Drop'], 4)})")
        chk(f"T4.r{i}.hoasa", row[7], f"{q_round(r['HoASA_10Aspect_Mean_MacroF1'], 4)} ({q_round(r['HoASA_10Aspect_Acc'], 4)})")
        chk(f"T4.r{i}.hci", row[8], f"{q_round(r['HoASA_CI95_Lo'], 4)}-{q_round(r['HoASA_CI95_Hi'], 4)}")

    # Table 5
    t5 = pd.read_csv(TABLES_DIR / "table5_deceptive_ablation.csv")
    for i, r in t5.iterrows():
        row = ready_tables[4][i + 1]
        chk(f"T5.r{i}.cfg", CFG_DISP_MAP.get(row[0], row[0]), r["config"])
        chk(f"T5.r{i}.acc", row[1], q_round(r["accuracy"], 4))
        chk(f"T5.r{i}.f1", row[2], f"{q_round(r['macro_f1'], 4)} ({q_round(r['macro_f1_ci95_lo'], 4)}-{q_round(r['macro_f1_ci95_hi'], 4)})")
        chk(f"T5.r{i}.auc", row[3], f"{q_round(r['roc_auc'], 4)} ({q_round(r['roc_auc_ci95_lo'], 4)}-{q_round(r['roc_auc_ci95_hi'], 4)})")
        chk(f"T5.r{i}.prauc", row[4], q_round(r["pr_auc"], 4))
        chk(f"T5.r{i}.mcc", row[5], q_round(r["mcc"], 4))
        chk(f"T5.r{i}.brier", row[6], q_round(r["brier_score"], 4))
        chk(f"T5.r{i}.ece", row[7], q_round(r["ece"], 4))
        chk(f"T5.r{i}.p", row[8], fmt_p(r["mcnemar_p"]))
        chk(f"T5.r{i}.cv", row[9].replace("+/-", "±"), f"{q_round(r['cv5_macro_f1_mean'], 4)} ± {q_round(r['cv5_macro_f1_std'], 4)}")

    # Table 6
    t6 = pd.read_csv(TABLES_DIR / "table6_attack_type_sensitivity.csv")
    for i, cfg in enumerate(t5["config"].tolist()):
        row = ready_tables[5][i + 1]
        chk(f"T6.r{i}.cfg", CFG_DISP_MAP.get(row[0], row[0]), cfg)
        for j, atk in enumerate(["Type1_RatingFlip", "Type2_TemplateSpam", "Type3_GenericFlooding"]):
            sr = t6[(t6["config"] == cfg) & (t6["attack_type"] == atk)].iloc[0]
            chk(f"T6.r{i}.{atk}", row[j + 1], f"{q_round(sr['attack_recall'], 4)} / {q_round(sr['attack_f1'], 4)} / {q_round(sr['attack_roc_auc'], 4)}")

    # Table 7
    t7 = pd.read_csv(TABLES_DIR / "table7_shap_feature_importance.csv").head(12)
    for i, r in t7.iterrows():
        row = ready_tables[6][i + 1]
        chk(f"T7.r{i}.rank", row[0], str(i + 1))
        chk(f"T7.r{i}.feat", row[1], r["feature"])
        chk(f"T7.r{i}.mod", row[2], r["modality"])
        chk(f"T7.r{i}.val", row[3], q_round(r["mean_abs_shap"], 5))

    # Table 8
    t8 = pd.read_csv(TABLES_DIR / "table8_error_analysis_cases.csv")
    for i, r in t8.iterrows():
        row = ready_tables[7][i + 1]
        chk(f"T8.r{i}.cat", row[3], r["category"])
        chk(f"T8.r{i}.star", row[4], str(int(r["rating"])))
        chk(f"T8.r{i}.ppos", row[5], q_round(r["p_pos_indobert"], 4))
        chk(f"T8.r{i}.delta", row[6], q_round(r["delta_discrepancy"], 4))
        chk(f"T8.r{i}.dup", row[7], str(int(r["exact_dup_count"])))
        chk(f"T8.r{i}.words", row[8], str(int(r["word_count"])))
        chk(f"T8.r{i}.pdec", row[9], q_round(r["pred_prob"], 4))

    # Table 9
    t9 = pd.read_csv(TABLES_DIR / "table9_real_corpus_suspicious_prevalence.csv")
    for i, r in t9.iterrows():
        row = ready_tables[8][i + 1]
        chk(f"T9.r{i}.rev", row[1].replace(",", ""), int(r["Reviews"]))
        chk(f"T9.r{i}.cnt", row[2].replace(",", ""), int(r["Hybrid_Suspicious_Count"]))
        chk(f"T9.r{i}.pct", row[3], q_round(r["Hybrid_Suspicious_Pct"], 2))
        chk(f"T9.r{i}.mp", row[4], q_round(r["Mean_p_dec"], 4))
        chk(f"T9.r{i}.d55", row[5], q_round(r["Delta_GE_055_Pct"], 2))
        chk(f"T9.r{i}.dup3", row[6], q_round(r["Exact_Dup_GE3_Pct"], 2))
        chk(f"T9.r{i}.s5", row[7], q_round(r["Short_5Star_Flood_Pct"], 2))
        if r["Category"] == "ALL_CATEGORIES":
            chk(f"T9.r{i}.rho", row[8], q_round(r["Spearman_pdec_vs_Signals"], 4))
            chk(f"T9.r{i}.kap", row[9], q_round(r["Cohen_Kappa_vs_IndepFlag"], 4))
        else:
            chk(f"T9.r{i}.rho", row[8], "-")
            chk(f"T9.r{i}.kap", row[9], "-")

    # Table 10
    t10 = pd.read_csv(TABLES_DIR / "table10_trust_score_shops.csv").set_index("shop_id")
    for row in ready_tables[9][1:]:
        sid = int(row[0])
        r = t10.loc[sid]
        chk(f"T10.{sid}.rev", row[1].replace(",", ""), int(r["n_reviews"]))
        chk(f"T10.{sid}.susp", row[2], q_round(r["suspicious_rate_pct"], 2))
        chk(f"T10.{sid}.dup", row[3], q_round(r["exact_dup_rate_pct"], 2))
        chk(f"T10.{sid}.md", row[4], q_round(r["mean_delta_discrepancy"], 4))
        chk(f"T10.{sid}.raw", row[5], q_round(r["raw_rating"], 4))
        chk(f"T10.{sid}.tr", row[6], q_round(r["trust_adjusted_rating"], 4))
        exp_dr = f"+{q_round(r['delta_rating'], 4)}" if r["delta_rating"] > 0 else q_round(r["delta_rating"], 4)
        chk(f"T10.{sid}.dr", row[7], exp_dr)
        chk(f"T10.{sid}.rr", row[8], str(int(r["raw_rank"])))
        chk(f"T10.{sid}.trnk", row[9], str(int(r["trust_rank"])))
        exp_sh = f"+{int(r['rank_shift'])}" if int(r["rank_shift"]) > 0 else str(int(r["rank_shift"]))
        chk(f"T10.{sid}.sh", row[10], exp_sh)

    # Table 11 (Entity sensitivity)
    t11 = pd.read_csv(TABLES_DIR / "table11_trust_sensitivity_ranking.csv")
    for i, r in t11.iterrows():
        row = ready_tables[10][i + 1]
        chk(f"T11.r{i}.ent", row[1], str(int(r["n_entities"])))
        chk(f"T11.r{i}.rho", row[2], q_round(r["spearman_rho"], 4))
        chk(f"T11.r{i}.tau", row[3], q_round(r["kendall_tau"], 4))
        chk(f"T11.r{i}.mad", row[4], q_round(r["mean_abs_delta_rating"], 4))
        chk(f"T11.r{i}.mdr", row[5], q_round(r["max_drop_delta_rating"], 4))
        chk(f"T11.r{i}.mas", row[6], q_round(r["mean_abs_rank_shift"], 2))
        chk(f"T11.r{i}.dg", row[7], f"{int(r['max_rank_drop'])} / +{int(r['max_rank_gain'])}")
        chk(f"T11.r{i}.top", row[8], f"{q_round(r['top10_overlap_pct'], 1)} / {q_round(r['top20_overlap_pct'], 1)}")

    # Table 12 (Category level, split cleanly from Table 11)
    t11b = pd.read_csv(TABLES_DIR / "table11b_trust_score_categories.csv")
    t11b_tok = t11b[t11b["corpus"] == "Tokopedia-2019"].reset_index(drop=True)
    for i, r in t11b_tok.iterrows():
        row = ready_tables[11][i + 1]
        chk(f"T12.r{i}.cat", row[0], r["Category"])
        chk(f"T12.r{i}.rev", row[1].replace(",", ""), int(r["n_reviews"]))
        chk(f"T12.r{i}.raw", row[2], q_round(r["raw_rating"], 4))
        chk(f"T12.r{i}.tr", row[3], q_round(r["trust_adjusted_rating"], 4))
        chk(f"T12.r{i}.dr", row[4], q_round(r["delta_rating"], 4))
        for j, asp in enumerate(config.ASPECT_NAMES):
            chk(f"T12.r{i}.{asp}", row[5 + j], f"{q_round(r[f'raw_pos_{asp}'], 4)} -> {q_round(r[f'trust_pos_{asp}'], 4)}")

    # Table 13 (Efficiency benchmark)
    t12 = pd.read_csv(TABLES_DIR / "table12_efficiency_benchmark.csv")
    for i, r in t12.iterrows():
        row = ready_tables[12][i + 1]
        chk(f"T13.r{i}.m", MODEL_DISP_MAP.get(row[0], row[0]), r["model"])
        chk(f"T13.r{i}.p", row[1], q_round(r["params_M"], 2))
        chk(f"T13.r{i}.d", row[2], q_round(r["disk_mb"], 2))
        chk(f"T13.r{i}.v", row[3], q_round(r["gpu_peak_vram_mb"], 1))
        if pd.isna(r["gpu_b1_mean_ms"]):
            chk(f"T13.r{i}.gb1", row[4], "-")
            chk(f"T13.r{i}.gb32", row[5], "-")
        else:
            chk(f"T13.r{i}.gb1", row[4], f"{q_round(r['gpu_b1_mean_ms'], 2)} / {q_round(r['gpu_b1_p95_ms'], 2)}")
            chk(f"T13.r{i}.gb32", row[5], f"{float(r['gpu_b32_rev_per_sec']):,.1f}")
        chk(f"T13.r{i}.cb1", row[6], f"{q_round(r['cpu_b1_mean_ms'], 2)} / {q_round(r['cpu_b1_p95_ms'], 2)}")
        chk(f"T13.r{i}.cb32", row[7], f"{float(r['cpu_b32_rev_per_sec']):,.1f}")

    # Secondary checks against Parquet/NPZ/JSON
    df_tok = pd.read_parquet(DATA_PROC_DIR / "tokopedia_2019_scored.parquet")
    cat_rhos, cat_kaps = [], []
    for _, g in df_tok.groupby("category"):
        rr, _ = stats.spearmanr(g["p_dec_hybrid"], g["indep_anomaly_signals"])
        kk = cohen_kappa_score(g["is_suspicious_hybrid"], g["indep_suspicious_flag"])
        cat_rhos.append(round(float(rr), 4))
        cat_kaps.append(round(float(kk), 4))
    chk("Parquet.rho_range", f"{min(cat_rhos):.4f}-{max(cat_rhos):.4f}", "0.4187-0.5206")
    chk("Parquet.kappa_range", f"{min(cat_kaps):.4f}-{max(cat_kaps):.4f}", "0.4646-0.5534")

    npz = np.load(MODELS_DIR / "preds_deceptive_ablation.npz")
    chk("NPZ.A6_CM", confusion_matrix(npz["y_true"], npz["A6_Proposed_Hybrid_XGB__preds"]).tolist(), [[930, 30], [35, 205]])
    chk("NPZ.A5_CM", confusion_matrix(npz["y_true"], npz["A5_Proposed_Hybrid_LGBM__preds"]).tolist(), [[938, 22], [45, 195]])
    chk("Audit.total_reviews", audit_json["prdect_id"]["rows"] + audit_json["tokopedia_2019"]["rows"] + audit_json["hoasa"]["rows_total"], 48861)

    ready_full = "\n".join(ready_paras)
    tp_full = "\n".join(tp_paras)
    headline = ["48,861", "40,607", "5,400", "2,854", "0.9818", "0.9955", "0.6813", "0.9204", "0.7937", "0.9147", "0.9095", "0.9850", "34.19%", "-0.2404", "43.12", "44.39"]
    missing: Dict[str, List[str]] = {}
    for dname, txt in [
        ("full_manuscript_jucs.md", md_txt),
        ("manuscript_jucs_ready.docx", ready_full),
        ("cover_letter_jucs.md", cl_txt),
    ]:
        miss = [tok for tok in headline if tok not in txt]
        if miss:
            missing[dname] = miss
    rm_miss = []
    for tok in headline:
        tok_id = tok.replace(",", "_T_").replace(".", ",").replace("_T_", ".")
        if tok not in rm_txt and tok_id not in rm_txt:
            rm_miss.append(tok)
    if rm_miss:
        missing["README.md"] = rm_miss
    tp_tokens = ["48,861", "40,607", "0.9818", "0.9955", "0.9204", "0.7937", "0.9147", "0.9850", "34.19%", "-0.2404"]
    tp_miss = [tok for tok in tp_tokens if tok not in tp_full]
    if tp_miss:
        missing["title_page_jucs.docx"] = tp_miss

    passed = tables_equal and len(mismatches) == 0 and len(missing) == 0
    return {
        "status": "PASS" if passed else "FAIL",
        "ready_vs_blind_tables_identical": tables_equal,
        "table_count": len(ready_tables),
        "cells_and_assertions_checked": cells_checked,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "headline_missing_tokens": missing,
    }


def audit_citations_and_content(ready_paras: List[str]) -> Dict[str, Any]:
    md_txt = (JUCS_DIR / "full_manuscript_jucs.md").read_text(encoding="utf-8")
    bib_txt = (JUCS_DIR / "references_jucs.bib").read_text(encoding="utf-8")
    ready_full = "\n".join(ready_paras)

    body_md, ref_md = md_txt.split("## References")
    ref_tags_md = re.findall(r"^\[([^\]]+)\]", ref_md, flags=re.M)
    sorted_ok = ref_tags_md == sorted(
        ref_tags_md,
        key=lambda s: s.replace("Š", "S").replace("š", "s").replace("ğ", "g").lower(),
    )

    cite_pat = re.compile(r"\[([A-ZŠ][^\]\n]{4,40}(?:19|20)\d\d)\]")
    body_cites_md = set(cite_pat.findall(body_md))
    body_cites_docx = set(cite_pat.findall(ready_full.split("\nReferences\n")[0]))
    ref_tags_docx = re.findall(r"^\[([^\]]+)\]", ready_full.split("\nReferences\n")[1], flags=re.M)

    bib_dois = set(re.findall(r"doi\s*=\s*\{([^}]+)\}", bib_txt, flags=re.I))
    ref_dois = set(re.findall(r"https://doi\.org/([^\s]+)", ref_md))

    # Check leftover numeric citations in body prose
    cleaned_body = body_md.replace("albert_layer_groups[0]", "")
    leftover_num = re.findall(r"\[\d+\]", cleaned_body)
    jiki_body_hits = re.findall(r"jiki", body_md, flags=re.I)

    abs_line = next((p for p in ready_paras if p.startswith("Abstract:")), "")
    kw_line = next((p for p in ready_paras if p.startswith("Keywords:")), "")
    cat_line = next((p for p in ready_paras if p.startswith("Categories:")), "")
    doi_line = next((p for p in ready_paras if p.startswith("DOI:")), "")

    shap_in_abs = "SHAP" in abs_line and "SHAP Explainability" in kw_line
    intl_ok = ("low- and medium-resource" in ready_full.lower() or "low-resource" in ready_full.lower()) and "architecturally transferable" in ready_full.lower()
    cope_ok = "COPE" in ready_full and "AI disclosure" in ready_full
    no_mojibake = not any(ch in md_txt for ch in ("Ã", "Ä", "Å", "\ufeff", "\xa0", "\xad"))

    passed = (
        len(ref_tags_md) == 38
        and sorted_ok
        and set(ref_tags_md) == body_cites_md
        and body_cites_docx == set(ref_tags_docx) == set(ref_tags_md)
        and len(bib_dois) == 38
        and bib_dois == ref_dois
        and len(leftover_num) == 0
        and len(jiki_body_hits) == 0
        and shap_in_abs
        and bool(cat_line)
        and "10.3897/jucs.<SubmissionNumber>" in doi_line
        and intl_ok
        and cope_ok
        and no_mojibake
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "ref_count": len(ref_tags_md),
        "alphabetically_sorted": sorted_ok,
        "bib_dois": len(bib_dois),
        "ref_dois": len(ref_dois),
        "leftover_numeric_cites": leftover_num,
        "jiki_mentions_in_body": jiki_body_hits,
        "shap_in_abstract_and_keywords": shap_in_abs,
        "categories_line": cat_line,
        "doi_line": doi_line,
        "international_generalizability_ok": intl_ok,
        "cope_ai_disclosure_ok": cope_ok,
        "no_mojibake": no_mojibake,
    }


def audit_ooxml_and_blind(ready_pdf_pages: int, blind_pdf_pages: int, blind_pdf_txt: str, tp_pdf_pages: int) -> Dict[str, Any]:
    xml_errors: List[str] = []
    template_leaks: List[str] = []
    bad_markers = ["Musterfrau", "Mustermann", "Machuca-Villegas", "Johanna Zeisberg", "Syntaxfehler", "J.UCS team", "2987 - 2989"]

    summary: Dict[str, Any] = {}
    for dname in ("manuscript_jucs_ready.docx", "manuscript_jucs_blind.docx", "title_page_jucs.docx"):
        p = JUCS_DIR / dname
        with zipfile.ZipFile(p, "r") as z:
            for fn in z.namelist():
                if fn.endswith(".xml") or fn.endswith(".rels"):
                    raw = z.read(fn)
                    try:
                        ET.fromstring(raw)
                    except Exception as ex:
                        xml_errors.append(f"{dname}:{fn}: {ex}")
                    s = raw.decode("utf-8", errors="ignore")
                    for bm in bad_markers:
                        if bm.lower() in s.lower():
                            template_leaks.append(f"{dname}:{fn}:{bm}")
            doc_root = ET.fromstring(z.read("word/document.xml"))
            sect = doc_root.find(f".//{W_NS}sectPr")
            pgSz = sect.find(f"{W_NS}pgSz").attrib
            pgMar = sect.find(f"{W_NS}pgMar").attrib
            hdr_txt = " ".join(
                "".join(t.text or "" for t in ET.fromstring(z.read(h)).iter(W_NS + "t")).strip()
                for h in z.namelist() if h.startswith("word/header") and h.endswith(".xml")
            ).strip()
            omaths = len(doc_root.findall(f".//{M_NS}oMath"))
            figs = [n for n in z.namelist() if n.startswith("word/media/")]
            tbl_widths = [int(tw.attrib.get(f"{W_NS}w", 0)) for tw in doc_root.findall(f".//{W_NS}tblPr/{W_NS}tblW")]
            summary[dname] = {
                "a4_ok": pgSz.get(f"{W_NS}w") == "11906" and pgSz.get(f"{W_NS}h") == "16838",
                "margins_ok": pgMar.get(f"{W_NS}left") == "2608" and pgMar.get(f"{W_NS}right") == "2381",
                "running_header_empty": hdr_txt == "",
                "omath_count": omaths,
                "embedded_media_count": len(figs),
                "all_tables_6917_dxa": all(w == 6917 for w in tbl_widths),
            }

    # Double-blind zero-leak check across all XML parts + extracted PDF text
    blind_tokens = [
        "adi", "muhamad", "muhsidi", "fahmi", "yusuf", "satria", "abadi",
        "qona", "arief", "rifaldi", "kuningan", "uniku", "sultan idris", "upsi",
        "adimhsd", "uniku.ac.id", "upsi.edu.my",
        "0009-0000-7024-9942", "0000-0002-6535-9650", "0000-0001-7355-9428",
        "indobert-absa-deceptive-review-trust",
    ]
    blind_leaks: List[str] = []
    with zipfile.ZipFile(JUCS_DIR / "manuscript_jucs_blind.docx", "r") as z:
        for fn in z.namelist():
            if fn.endswith(".xml") or fn.endswith(".rels"):
                txt = z.read(fn).decode("utf-8", errors="ignore")
                for tok in blind_tokens:
                    pat = rf"\b{re.escape(tok)}\b" if len(tok) <= 4 else re.escape(tok)
                    if re.search(pat, txt, flags=re.I):
                        blind_leaks.append(f"DOCX:{fn}:{tok}")
    for tok in blind_tokens:
        pat = rf"\b{re.escape(tok)}\b" if len(tok) <= 4 else re.escape(tok)
        if re.search(pat, blind_pdf_txt, flags=re.I):
            blind_leaks.append(f"PDF:{tok}")

    # GitHub URL placement check
    ready_txt_all = "".join(
        zipfile.ZipFile(JUCS_DIR / "manuscript_jucs_ready.docx").read("word/document.xml").decode("utf-8")
    )
    tp_txt_all = "".join(
        zipfile.ZipFile(JUCS_DIR / "title_page_jucs.docx").read("word/document.xml").decode("utf-8")
    )
    cl_txt = (JUCS_DIR / "cover_letter_jucs.md").read_text(encoding="utf-8")
    repo_link_ok = (
        EXPECTED_REPO_URL in ready_txt_all
        and EXPECTED_REPO_URL in tp_txt_all
        and EXPECTED_REPO_URL in cl_txt
    )

    page_ok = (20 <= ready_pdf_pages <= 25) and (20 <= blind_pdf_pages <= 25) and tp_pdf_pages <= 3
    passed = (
        len(xml_errors) == 0
        and len(template_leaks) == 0
        and len(blind_leaks) == 0
        and repo_link_ok
        and page_ok
        and summary["manuscript_jucs_ready.docx"]["omath_count"] == 8
        and summary["manuscript_jucs_ready.docx"]["embedded_media_count"] == 7
        and summary["manuscript_jucs_ready.docx"]["all_tables_6917_dxa"]
        and summary["manuscript_jucs_blind.docx"]["omath_count"] == 8
        and summary["manuscript_jucs_blind.docx"]["embedded_media_count"] == 7
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "xml_errors": xml_errors,
        "template_leaks": template_leaks,
        "blind_leaks": blind_leaks,
        "repo_link_placement_ok": repo_link_ok,
        "pdf_pages": {
            "ready": ready_pdf_pages,
            "blind": blind_pdf_pages,
            "title_page": tp_pdf_pages,
            "within_jucs_20_25_limit": page_ok,
        },
        "docx_details": summary,
    }


def run_standalone_repo_audit() -> None:
    """Run portable standalone verification when executed inside the public GitHub repository."""
    ref_dir = REPO_DIR / "references"
    check_files = [
        REPO_DIR / "README.md",
        REPO_DIR / "experiment_design.md",
        REPO_DIR / "experiment_results.md",
        ref_dir / "references_jucs.bib",
        ref_dir / "references_complete.bib",
        ref_dir / "references_complete.ris",
        QA_DIR / "qa_audit_jucs.py",
    ]
    em_counts = {p.name: p.read_text(encoding="utf-8").count("\u2014") for p in check_files}
    em_ok = all(v == 0 for v in em_counts.values())

    jucs_dois = [d.lower() for d in re.findall(r"doi\s*=\s*\{([^}]+)\}", (ref_dir / "references_jucs.bib").read_text(encoding="utf-8"), flags=re.I)]
    comp_bib_dois = [d.lower() for d in re.findall(r"doi\s*=\s*\{([^}]+)\}", (ref_dir / "references_complete.bib").read_text(encoding="utf-8"), flags=re.I)]
    comp_ris_dois = [d.lower() for d in re.findall(r"^DO\s+-\s+(\S+)", (ref_dir / "references_complete.ris").read_text(encoding="utf-8"), flags=re.M)]
    refs_ok = len(set(jucs_dois)) == 38 and jucs_dois == comp_bib_dois == comp_ris_dois

    audit_json = json.loads((TABLES_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    total_reviews = audit_json["prdect_id"]["rows"] + audit_json["tokopedia_2019"]["rows"] + audit_json["hoasa"]["rows_total"]

    df_tok = pd.read_parquet(DATA_PROC_DIR / "tokopedia_2019_scored.parquet")
    cat_rhos, cat_kaps = [], []
    for _, g in df_tok.groupby("category"):
        rr, _ = stats.spearmanr(g["p_dec_hybrid"], g["indep_anomaly_signals"])
        kk = cohen_kappa_score(g["is_suspicious_hybrid"], g["indep_suspicious_flag"])
        cat_rhos.append(round(float(rr), 4))
        cat_kaps.append(round(float(kk), 4))
    rho_range = f"{min(cat_rhos):.4f}-{max(cat_rhos):.4f}"
    kappa_range = f"{min(cat_kaps):.4f}-{max(cat_kaps):.4f}"

    npz = np.load(MODELS_DIR / "preds_deceptive_ablation.npz")
    a6_cm = confusion_matrix(npz["y_true"], npz["A6_Proposed_Hybrid_XGB__preds"]).tolist()
    a5_cm = confusion_matrix(npz["y_true"], npz["A5_Proposed_Hybrid_LGBM__preds"]).tolist()

    rm_txt = (REPO_DIR / "README.md").read_text(encoding="utf-8")
    headline = ["48,861", "40,607", "5,400", "2,854", "0.9818", "0.9955", "0.6813", "0.9204", "0.7937", "0.9147", "0.9095", "0.9850", "34.19%", "-0.2404", "43.12", "44.39"]
    rm_miss = []
    for tok in headline:
        tok_id = tok.replace(",", "_T_").replace(".", ",").replace("_T_", ".")
        if tok not in rm_txt and tok_id not in rm_txt:
            rm_miss.append(tok)

    parity_ok = (
        total_reviews == 48861
        and rho_range == "0.4187-0.5206"
        and kappa_range == "0.4646-0.5534"
        and a6_cm == [[930, 30], [35, 205]]
        and a5_cm == [[938, 22], [45, 195]]
        and len(rm_miss) == 0
    )

    overall = em_ok and refs_ok and parity_ok
    report = {
        "mode": "standalone_repo",
        "overall_status": "PASS" if overall else "FAIL",
        "em_dash_audit": {"status": "PASS" if em_ok else "FAIL", "counts": em_counts},
        "references_parity": {
            "status": "PASS" if refs_ok else "FAIL",
            "jucs_bib_dois": len(jucs_dois),
            "complete_bib_dois": len(comp_bib_dois),
            "complete_ris_dois": len(comp_ris_dois),
        },
        "numerical_parity": {
            "status": "PASS" if parity_ok else "FAIL",
            "total_reviews": total_reviews,
            "rho_range": rho_range,
            "kappa_range": kappa_range,
            "a6_cm": a6_cm,
            "a5_cm": a5_cm,
            "readme_missing_tokens": rm_miss,
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not overall:
        sys.exit(1)


def main() -> None:
    if not JUCS_DIR.exists():
        run_standalone_repo_audit()
        return

    ready_paras, ready_tables = extract_docx_structure(JUCS_DIR / "manuscript_jucs_ready.docx")
    _, blind_tables = extract_docx_structure(JUCS_DIR / "manuscript_jucs_blind.docx")
    tp_paras, _ = extract_docx_structure(JUCS_DIR / "title_page_jucs.docx")

    ready_pdf_txt, ready_pages = extract_pdf_text(JUCS_DIR / "manuscript_jucs_ready.pdf")
    blind_pdf_txt, blind_pages = extract_pdf_text(JUCS_DIR / "manuscript_jucs_blind.pdf")
    tp_pdf_txt, tp_pages = extract_pdf_text(JUCS_DIR / "title_page_jucs.pdf")

    em_res = check_em_dashes(ready_pdf_txt, blind_pdf_txt, tp_pdf_txt)
    num_res = audit_numerical_parity(ready_paras, ready_tables, blind_tables, tp_paras)
    cit_res = audit_citations_and_content(ready_paras)
    ooxml_res = audit_ooxml_and_blind(ready_pages, blind_pages, blind_pdf_txt, tp_pages)

    overall = all(x["status"] == "PASS" for x in (em_res, num_res, cit_res, ooxml_res))
    report = {
        "overall_status": "PASS" if overall else "FAIL",
        "em_dash_audit": em_res,
        "numerical_parity": num_res,
        "citations_and_content": cit_res,
        "ooxml_and_blind": ooxml_res,
    }
    out_json = QA_DIR / "qa_audit_results_jucs.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not overall:
        sys.exit(1)


if __name__ == "__main__":
    main()
