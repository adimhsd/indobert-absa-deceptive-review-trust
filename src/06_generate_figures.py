"""Stage F: Generate 7 publication-grade 300 DPI figures (100% English, J.UCS & grayscale-safe)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

from config import (
    ASPECT_NAMES,
    DATA_PROC_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    TABLES_DIR,
)

# Okabe-Ito colorblind-safe palette + distinct line styles for grayscale printing
COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "amber": "#E69F00",
    "dark": "#222222",
    "grey": "#666666",
    "lightgrey": "#E8ECEF",
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 12.5,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    }
)


def fig1_pipeline_architecture() -> None:
    """Figure 1: End-to-End Methodology Diagram grounded with exact dataset counts."""
    audit = json.loads((TABLES_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    n_prd = audit["prdect_id"]["rows"]
    n_tok = audit["tokopedia_2019"]["rows"]
    n_shops = audit["tokopedia_2019"]["shops"]
    n_hoa = audit["hoasa"]["rows_total"]

    fig, ax = plt.subplots(figsize=(13.6, 5.6))
    ax.set_xlim(0, 107)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc="#F7FAFC", ec="#0072B2", lw=1.6, title_fc="#0072B2"):
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(box)
        header = FancyBboxPatch(
            (x, y + h - 4.4), w, 4.4, boxstyle="round,pad=0.6,rounding_size=1.0",
            facecolor=title_fc, edgecolor=ec, linewidth=1.0
        )
        ax.add_patch(header)
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="center", color="white", fontsize=9.2, fontweight="bold")
        ax.text(x + w / 2, y + (h - 4.4) / 2, body, ha="center", va="center", color="#1A202C", fontsize=8.3, linespacing=1.35)

    def arrow(x1, y1, x2, y2, lbl="", lx=None, ly=None):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#2D3748", lw=1.6, mutation_scale=13)
        )
        if lbl:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 if ly is None else ly
            ax.text(
                tx, ty, lbl, ha="center", va="center", fontsize=7.6, color="#1A202C", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E0", lw=0.6, alpha=0.96)
            )

    # Stage 1: Corpora
    draw_box(
        1.2, 27.8, 20.0, 16.5,
        "1. Public Corpora & Slang Norm",
        f"• PRDECT-ID (N={n_prd:,})\n  Gold Sentiment & Emotion\n• HoASA (N={n_hoa:,})\n  Gold 10-Aspect Benchmark\n• Tokopedia-2019 (N={n_tok:,})\n  {n_shops} shops, 3,664 products\n• 195-entry ID Slang Norm",
        fc="#F0F7FB", ec=COLORS["blue"], title_fc=COLORS["blue"]
    )

    # Stage 2A: Multi-Head IndoBERT
    draw_box(
        28.5, 27.8, 21.0, 16.5,
        "2A. Multi-Head IndoBERT ABSA",
        "• Fine-tuned on PRDECT-ID\n  (Zero Leakage Group Split)\n• Outputs:\n  - Sentiment P_pos, Entropy\n  - 4 Aspects: Quality, Price,\n    Delivery, Packaging/Service\n  - CLS Representation (768-d)",
        fc="#F2FBF7", ec=COLORS["green"], title_fc=COLORS["green"]
    )

    # Stage 2B: Cross-Modal + Behavioral Signals
    draw_box(
        28.5, 3.5, 21.0, 17.5,
        "2B. Cross-Modal & Behavioral",
        "• Rating-Sentiment Gap:\n  Δ = |R_norm − P_pos(IndoBERT)|\n• Aspect Contradiction & Gap\n• Behavioral Signals:\n  word_count, intra_repeat,\n  caps/punct/emoji, LOO shop\n  dup rate, TF-IDF max_sim",
        fc="#FFF8F0", ec=COLORS["orange"], title_fc=COLORS["orange"]
    )

    # Stage 3: Hybrid Deceptive Detector
    draw_box(
        57.5, 15.8, 20.0, 18.0,
        "3. Hybrid Deceptive Detector",
        "• Zero-Tautology Protocol\n  (N=6,000 Group-Split + CV)\n• 3 Attack Archetypes:\n  Rating-Flip, Template-Spam,\n  Generic Coin-Flooding\n• 7-Way Ablation + SHAP\n• Outputs p_dec(i) in [0,1]",
        fc="#FDF4FA", ec=COLORS["purple"], title_fc=COLORS["purple"]
    )

    # Stage 4: Digital Business Trust Score
    draw_box(
        85.0, 15.8, 20.5, 18.0,
        "4. Digital Business Trust Score",
        "• Trust Weight w_i(γ=2):\n  (1 − p_dec)^γ · (1 + 0.25·M_i/4)\n• Raw vs Trust-Adjusted:\n  Shop Ratings (77 active)\n  4-Aspect Positive Shares\n• Rank Shift & Top-K Audit\n• GPU/CPU MSME Latency",
        fc="#F7F8FA", ec=COLORS["dark"], title_fc=COLORS["dark"]
    )

    # Arrows
    arrow(21.8, 36.0, 27.9, 36.0, "Clean\nText", lx=24.85, ly=36.0)
    arrow(11.2, 27.2, 27.9, 12.2, "Raw + Meta", lx=19.2, ly=19.8)
    arrow(39.0, 27.2, 39.0, 21.6, "P_pos & Aspects", lx=39.0, ly=24.4)
    arrow(50.1, 35.0, 56.9, 27.5, "SVD-32\n+ Aspect", lx=53.5, ly=31.4)
    arrow(50.1, 12.2, 56.9, 21.8, "Δ +\nBehavioral", lx=53.5, ly=16.8)
    arrow(78.1, 24.8, 84.4, 24.8, "p_dec(i)", lx=81.25, ly=24.8)

    ax.set_title("Proposed IndoBERT-ABSA and Cross-Modal Deceptive Review Detection Pipeline", pad=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_pipeline_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig2_corpus_eda_aspects() -> None:
    """Figure 2: 3-Panel EDA: Rating x Emotion, Aspect Mention Comparison, Word Length & Shop Duplication."""
    df_p = pd.read_parquet(DATA_PROC_DIR / "prdect_id_processed.parquet")
    df_t = pd.read_parquet(DATA_PROC_DIR / "tokopedia_2019_scored.parquet")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # Panel (a): PRDECT-ID Star Rating x Gold Emotion stacked bar
    ax = axes[0]
    emo_order = ["Happy", "Love", "Sadness", "Fear", "Anger"]
    emo_colors = [COLORS["green"], COLORS["sky"], COLORS["amber"], COLORS["purple"], COLORS["orange"]]
    ct = pd.crosstab(df_p["Customer Rating"], df_p["Emotion"]).reindex(columns=emo_order, fill_value=0)
    bottom = np.zeros(len(ct))
    for emo, col in zip(emo_order, emo_colors):
        vals = ct[emo].to_numpy()
        ax.bar(ct.index.astype(str), vals, bottom=bottom, label=emo, color=col, edgecolor="white", linewidth=0.5)
        bottom += vals
    ax.set_title("(a) PRDECT-ID Rating vs. Gold Emotion")
    ax.set_xlabel("Customer Star Rating")
    ax.set_ylabel("Number of Reviews")
    ax.legend(frameon=False, loc="upper center", ncol=2)

    # Panel (b): 4-Aspect Mention Rates (PRDECT-ID Silver vs Tokopedia-2019 IndoBERT Expected)
    ax = axes[1]
    short_names = ["Quality", "Price", "Delivery", "Pack/Svc"]
    prd_rates = [100.0 * (df_p[f"aspect_{a}"] > 0).mean() for a in ASPECT_NAMES]
    tok_rates = [100.0 * (df_t[f"aspect_ment_{a}"] >= 0.5).mean() for a in ASPECT_NAMES]
    x = np.arange(len(ASPECT_NAMES))
    w = 0.36
    b1 = ax.bar(x - w / 2, prd_rates, w, label="PRDECT-ID (N=5,400)", color=COLORS["blue"], hatch="//", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, tok_rates, w, label="Tokopedia-2019 (N=40,607)", color=COLORS["orange"], hatch="..", edgecolor="black", linewidth=0.6)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_ylim(0, max(max(prd_rates), max(tok_rates)) + 14)
    ax.set_title("(b) Marketplace Aspect Mention Rate")
    ax.set_ylabel("Mention Prevalence (%)")
    ax.legend(frameon=False, loc="upper right")

    # Panel (c): Word Count CDF & Exact Duplication Rate in Tokopedia-2019 by Rating
    ax = axes[2]
    wc_p = np.clip(df_p["word_count"].to_numpy(), 0, 50)
    wc_t = np.clip(df_t["word_count"].to_numpy(), 0, 50)
    ax.hist(wc_p, bins=25, density=True, histtype="step", linewidth=2.0, linestyle="-", color=COLORS["blue"], label="PRDECT-ID (med=12)")
    ax.hist(wc_t, bins=25, density=True, histtype="step", linewidth=2.0, linestyle="--", color=COLORS["orange"], label="Tokopedia-2019 (med=6)")
    ax.axvline(4.0, color=COLORS["dark"], linestyle=":", linewidth=1.2)
    ax.text(4.6, ax.get_ylim()[1] * 0.85, "≤4 words\n(coin-flood zone)", fontsize=7.8, color=COLORS["dark"])
    ax.set_title("(c) Review Word Length Density")
    ax.set_xlabel("Word Count (capped at 50)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, loc="upper right")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_corpus_eda_aspects.png", bbox_inches="tight")
    plt.close(fig)


def fig3_absa_sentiment_benchmark() -> None:
    """Figure 3: 3-Panel Model Benchmark (Sentiment/Emotion, 4-Aspect + OOV, HoASA 10-Aspect)."""
    t3 = pd.read_csv(TABLES_DIR / "table3_sentiment_emotion_benchmark.csv")
    t4 = pd.read_csv(TABLES_DIR / "table4_absa_marketplace_and_hoasa.csv")

    short_lbl = {
        "TFIDF_LogReg": "TF-IDF+LR",
        "TFIDF_LinearSVC": "TF-IDF+SVC",
        "TFIDF_RandomForest": "TF-IDF+RF",
        "TFIDF_LightGBM": "TF-IDF+LGBM",
        "TFIDF_XGBoost": "TF-IDF+XGB",
        "BiLSTM_Attn": "BiLSTM+Attn",
        "IndoBERT-lite-base-p1": "IndoBERT-lite",
        "IndoLEM-IndoBERT": "IndoLEM-BERT",
        "IndoBERT-base-p1": "IndoBERT-base",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.1))

    # Panel (a): Sentiment & Emotion Macro-F1
    ax = axes[0]
    s_df = t3[t3["task"] == "prdect_sentiment"].set_index("model")
    e_df = t3[t3["task"] == "prdect_emotion"].set_index("model")
    models = list(s_df.index)
    y = np.arange(len(models))
    h = 0.36
    ax.barh(y - h / 2, s_df["macro_f1"], h, color=COLORS["blue"], label="Gold Sentiment (2-cls)", edgecolor="black", linewidth=0.5)
    ax.barh(y + h / 2, e_df["macro_f1"], h, color=COLORS["amber"], hatch="///", label="Gold Emotion (5-cls)", edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([short_lbl.get(m, m) for m in models])
    ax.set_xlim(0.4, 1.02)
    ax.set_xlabel("Test Macro-F1")
    ax.set_title("(a) PRDECT-ID Sentiment & Emotion")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    # Panel (b): PRDECT-ID 4-Aspect ABSA Standard vs OOV Lexicon-Masked
    ax = axes[1]
    t4_i = t4.set_index("model").loc[models]
    ax.barh(y - h / 2, t4_i["PRDECT_4Aspect_Mean_MacroF1"], h, color=COLORS["green"], label="Standard 4-Aspect ABSA", edgecolor="black", linewidth=0.5)
    ax.barh(y + h / 2, t4_i["PRDECT_OOV_Masked_MacroF1"], h, color=COLORS["orange"], hatch="..", label="OOV Lexicon-Masked Test", edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(["" for _ in models])
    ax.set_xlim(0.4, 1.02)
    ax.set_xlabel("Mean 4-Aspect Macro-F1")
    ax.set_title("(b) Marketplace ABSA & OOV Generalization")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    # Panel (c): External Gold HoASA 10-Aspect ABSA with 95% CI
    ax = axes[2]
    vals = t4_i["HoASA_10Aspect_Mean_MacroF1"].to_numpy()
    ci_lo = t4_i["HoASA_CI95_Lo"].to_numpy()
    ci_hi = t4_i["HoASA_CI95_Hi"].to_numpy()
    err_lo = np.maximum(0.0, vals - ci_lo)
    err_hi = np.maximum(0.0, ci_hi - vals)
    bar_cols = [COLORS["purple"] if "Indo" in m else COLORS["sky"] for m in models]
    bars = ax.barh(y, vals, 0.58, color=bar_cols, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=7.8)
    ax.set_yticks(y)
    ax.set_yticklabels(["" for _ in models])
    ax.set_xlim(0.3, 0.92)
    ax.set_xlabel("Mean 10-Aspect Macro-F1 (Joint 95% CI in Table 4)")
    ax.set_title("(c) External Gold HoASA (10-Aspect)")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_absa_sentiment_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def fig4_deceptive_ablation_and_shap() -> None:
    """Figure 4: 7-Way Ablation, Per-Attack-Type Heatmap, and Top-12 SHAP Attribution."""
    t5 = pd.read_csv(TABLES_DIR / "table5_deceptive_ablation.csv")
    t6 = pd.read_csv(TABLES_DIR / "table6_attack_type_sensitivity.csv")
    t7 = pd.read_csv(TABLES_DIR / "table7_shap_feature_importance.csv").head(12)

    ab_short = {
        "A1_Lexical_TFIDF_LGBM": "A1: Lexical TF-IDF",
        "A2_Behavioral_Metadata_LGBM": "A2: Behavioral/Dup",
        "A3_IndoBERT_AspectEmb_LGBM": "A3: IndoBERT Emb+Asp",
        "A4_CrossModal_Discrepancy_LGBM": "A4: Cross-Modal Δ",
        "A5_Proposed_Hybrid_LGBM": "A5: Hybrid (LGBM)",
        "A6_Proposed_Hybrid_XGB": "A6: Hybrid (XGB)",
        "A7_Proposed_Hybrid_MLP": "A7: Hybrid (MLP)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.1))

    # Panel (a): Ablation Macro-F1 & ROC-AUC with 95% CI
    ax = axes[0]
    y = np.arange(len(t5))
    h = 0.36
    f1_v = t5["macro_f1"].to_numpy()
    auc_v = t5["roc_auc"].to_numpy()
    ax.barh(y - h / 2, f1_v, h, xerr=[np.maximum(0.0, f1_v - t5["macro_f1_ci95_lo"]), np.maximum(0.0, t5["macro_f1_ci95_hi"] - f1_v)],
            capsize=2.2, color=COLORS["blue"], label="Macro-F1", edgecolor="black", linewidth=0.5)
    ax.barh(y + h / 2, auc_v, h, xerr=[np.maximum(0.0, auc_v - t5["roc_auc_ci95_lo"]), np.maximum(0.0, t5["roc_auc_ci95_hi"] - auc_v)],
            capsize=2.2, color=COLORS["orange"], hatch="//", label="ROC-AUC", edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([ab_short.get(c, c) for c in t5["config"]])
    ax.invert_yaxis()
    ax.set_xlim(0.45, 1.03)
    ax.set_xlabel("Score (±95% Bootstrap CI)")
    ax.set_title("(a) Deceptive Detection Ablation")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    # Panel (b): Per-Attack-Type F1 Heatmap
    ax = axes[1]
    piv = t6.pivot(index="config", columns="attack_type", values="attack_f1").loc[t5["config"]]
    piv = piv[["Type1_RatingFlip", "Type2_TemplateSpam", "Type3_GenericFlooding"]]
    im = ax.imshow(piv.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Rating\nFlip", "Template\nSpam", "Generic\nFlood"])
    ax.set_yticks(np.arange(len(piv)))
    ax.set_yticklabels([ab_short.get(c, c) for c in piv.index], fontsize=8)
    for r in range(piv.shape[0]):
        for c in range(piv.shape[1]):
            val = piv.iloc[r, c]
            txt_c = "white" if val > 0.62 else "black"
            ax.text(c, r, f"{val:.3f}", ha="center", va="center", color=txt_c, fontsize=8.3, fontweight="bold")
    ax.set_title("(b) F1 by Manipulation Archetype")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel (c): Top-12 Mean |SHAP| Importance
    ax = axes[2]
    mod_colors = {
        "Cross-Modal Discrepancy": COLORS["orange"],
        "Behavioral & Duplication": COLORS["blue"],
        "IndoBERT Aspect & Semantic": COLORS["green"],
    }
    t7_plot = t7.iloc[::-1].reset_index(drop=True)
    cols = [mod_colors.get(m, COLORS["grey"]) for m in t7_plot["modality"]]
    ax.barh(np.arange(len(t7_plot)), t7_plot["mean_abs_shap"], color=cols, edgecolor="black", linewidth=0.5)
    ax.set_yticks(np.arange(len(t7_plot)))
    ax.set_yticklabels(t7_plot["feature"], fontsize=8.2)
    ax.set_xlabel("Mean |SHAP Value| (Log-Odds Impact)")
    ax.set_title("(c) Top-12 SHAP Attribution (Hybrid LGBM)")
    handles = [mpatches.Patch(color=c, label=lbl) for lbl, c in mod_colors.items()]
    ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=7.6)
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_deceptive_ablation_and_shap.png", bbox_inches="tight")
    plt.close(fig)


def fig5_roc_pr_calibration_cm() -> None:
    """Figure 5: 2x2 ROC, PR, Calibration Curves (5 distinct line styles) & Confusion Matrix."""
    npz = np.load(MODELS_DIR / "preds_deceptive_ablation.npz")
    y_true = npz["y_true"]

    curve_specs = [
        ("A5_Proposed_Hybrid_LGBM", "A5: Hybrid (LGBM)", COLORS["blue"], "-", 2.2),
        ("A6_Proposed_Hybrid_XGB", "A6: Hybrid (XGB)", COLORS["green"], "--", 2.0),
        ("A4_CrossModal_Discrepancy_LGBM", "A4: Cross-Modal Δ", COLORS["orange"], "-.", 1.9),
        ("A2_Behavioral_Metadata_LGBM", "A2: Behavioral/Dup", COLORS["purple"], ":", 2.1),
        ("A1_Lexical_TFIDF_LGBM", "A1: Lexical TF-IDF", COLORS["grey"], (0, (5, 2, 1, 2)), 1.7),
    ]
    t5 = pd.read_csv(TABLES_DIR / "table5_deceptive_ablation.csv").set_index("config")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6))

    # (a) ROC
    ax = axes[0, 0]
    for cfg, lbl, col, ls, lw in curve_specs:
        probs = npz[f"{cfg}__probs"][:, 1]
        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_v = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AUC={roc_v:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.35, linewidth=1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("(a) ROC Curves (Deceptive Detection)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.grid(alpha=0.3, linestyle=":")

    # (b) PR
    ax = axes[0, 1]
    for cfg, lbl, col, ls, lw in curve_specs:
        probs = npz[f"{cfg}__probs"][:, 1]
        prec, rec, _ = precision_recall_curve(y_true, probs)
        pr_v = t5.loc[cfg, "pr_auc"]
        ax.plot(rec, prec, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AP={pr_v:.3f})")
    ax.axhline(y_true.mean(), color="black", linestyle=":", alpha=0.5, label=f"Prevalence ({y_true.mean():.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("(b) Precision-Recall Curves")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.grid(alpha=0.3, linestyle=":")

    # (c) Calibration Curve
    ax = axes[1, 0]
    markers = ["o", "s", "^", "D", "v"]
    for (cfg, lbl, col, ls, lw), mk in zip(curve_specs, markers):
        probs = npz[f"{cfg}__probs"][:, 1]
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=8, strategy="uniform")
        brier = t5.loc[cfg, "brier_score"]
        ece = t5.loc[cfg, "ece"]
        ax.plot(mean_pred, frac_pos, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6,
                label=f"{lbl} (Brier={brier:.3f}, ECE={ece:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfectly Calibrated")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Deceptive Reviews")
    ax.set_title("(c) Calibration Reliability (8 Uniform Bins)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower right", fontsize=6.0, handlelength=1.5, borderaxespad=0.2)
    ax.grid(alpha=0.3, linestyle=":")

    # (d) Confusion Matrix of best Hybrid model
    ax = axes[1, 1]
    best_cfg = str(t5.sort_values("macro_f1", ascending=False).index[0])
    preds = npz[f"{best_cfg}__preds"]
    cm = confusion_matrix(y_true, preds)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Organic", "Pred: Deceptive"])
    ax.set_yticklabels(["True: Organic", "True: Deceptive"])
    for r in range(2):
        for c in range(2):
            tc = "white" if cm[r, c] > cm.max() * 0.5 else "black"
            ax.text(c, r, f"{cm[r, c]}\n({cm_pct[r, c]:.1f}%)", ha="center", va="center", color=tc, fontsize=10, fontweight="bold")
    ax.set_title(f"(d) Confusion Matrix ({best_cfg})")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_roc_pr_calibration_cm.png", bbox_inches="tight")
    plt.close(fig)


def fig6_trust_adjusted_rating_shift() -> None:
    """Figure 6: Digital Business Trust Score Impact on Real Tokopedia Shops & Categories."""
    shops = pd.read_csv(TABLES_DIR / "table10_trust_score_shops.csv")
    cats = pd.read_csv(TABLES_DIR / "table11b_trust_score_categories.csv")
    cats_tok = cats[cats["corpus"] == "Tokopedia-2019"].sort_values("delta_rating")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9))

    # Panel (a): 77 Active Shops Raw vs Trust-Adjusted Rating scatter
    ax = axes[0]
    sc = ax.scatter(
        shops["raw_rating"],
        shops["trust_adjusted_rating"],
        s=np.clip(np.sqrt(shops["n_reviews"]) * 12, 28, 340),
        c=shops["suspicious_rate_pct"],
        cmap="YlOrRd",
        alpha=0.85,
        edgecolors="black",
        linewidth=0.6,
    )
    lo = min(shops["raw_rating"].min(), shops["trust_adjusted_rating"].min()) - 0.1
    hi = max(shops["raw_rating"].max(), shops["trust_adjusted_rating"].max()) + 0.08
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="No Adjustment (y = x)")

    # Annotate top 2 inflated drops & top 1 authentic riser cleanly
    top_drops = shops.sort_values("delta_rating").head(2)
    for _, row in top_drops.iterrows():
        if row["raw_rating"] < 4.2:
            tx, ty = row["raw_rating"] + 0.16, row["trust_adjusted_rating"] - 0.02
        else:
            tx, ty = row["raw_rating"] - 0.34, row["trust_adjusted_rating"] - 0.22
        ax.annotate(
            f"Shop {int(row['shop_id'])}\n(Δ={row['delta_rating']:+.2f}, rank {int(row['rank_shift'])})",
            xy=(row["raw_rating"], row["trust_adjusted_rating"]),
            xytext=(tx, ty),
            fontsize=7.6,
            arrowprops=dict(arrowstyle="->", color=COLORS["orange"], lw=1.0),
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS["orange"], alpha=0.9),
        )
    top_riser = shops.sort_values("rank_shift", ascending=False).head(1)
    for _, row in top_riser.iterrows():
        ax.annotate(
            f"Shop {int(row['shop_id'])}\n(rank +{int(row['rank_shift'])})",
            xy=(row["raw_rating"], row["trust_adjusted_rating"]),
            xytext=(row["raw_rating"] - 0.42, row["trust_adjusted_rating"] + 0.14),
            fontsize=7.6,
            arrowprops=dict(arrowstyle="->", color=COLORS["green"], lw=1.0),
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS["green"], alpha=0.9),
        )

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Raw Mean Star Rating")
    ax.set_ylabel("Trust-Adjusted Rating (γ = 2.0)")
    ax.set_title("(a) Shop Rating Shift (77 Active Tokopedia Shops)")
    cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Suspicious Rate (%)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.3, linestyle=":")

    # Panel (b): Category-level Raw vs Trust-Adjusted Rating & Quality Aspect Shift
    ax = axes[1]
    x = np.arange(len(cats_tok))
    w = 0.36
    b1 = ax.bar(x - w / 2, cats_tok["raw_rating"], w, color=COLORS["sky"], label="Raw Star Rating", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, cats_tok["trust_adjusted_rating"], w, color=COLORS["blue"], hatch="//", label="Trust-Adjusted Rating", edgecolor="black", linewidth=0.6)
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.6)
    for b, d in zip(b2, cats_tok["delta_rating"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}\n({d:+.2f})", ha="center", va="bottom", fontsize=7.1, color=COLORS["orange"])
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in cats_tok["Category"]])
    ax.set_ylim(4.0, 5.18)
    ax.set_ylabel("Rating Score (1–5 Scale)")
    ax.set_title("(b) Category Rating Inflation Correction (N=40,607)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", ncol=2)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_trust_adjusted_rating_shift.png", bbox_inches="tight")
    plt.close(fig)


def fig7_efficiency_accuracy_tradeoff() -> None:
    """Figure 7: Pareto Accuracy vs Latency (GPU T1000 & CPU i7-7700) & Batch Throughput."""
    eff = pd.read_csv(TABLES_DIR / "table12_efficiency_benchmark.csv")
    eff_b = eff[eff["absa_macro_f1"].notna()].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.7))

    # Panel (a): Pareto Macro-F1 vs Single-Review Latency (CPU & GPU)
    ax = axes[0]
    label_pos = {
        ("TFIDF_LogReg", "cpu"): (2.25, 0.901, "left"),
        ("TFIDF_LightGBM", "cpu"): (5.6, 0.921, "left"),
        ("BiLSTM_Attn", "gpu"): (2.35, 0.876, "center"),
        ("BiLSTM_Attn", "cpu"): (4.15, 0.857, "left"),
        ("IndoBERT-lite-base-p1", "gpu"): (16.5, 0.870, "center"),
        ("IndoBERT-base-p1", "gpu"): (12.2, 0.834, "center"),
        ("IndoBERT-lite-base-p1", "cpu"): (41.0, 0.873, "center"),
        ("IndoBERT-base-p1", "cpu"): (45.0, 0.829, "center"),
        ("IndoLEM-IndoBERT", "gpu"): (13.6, 0.785, "center"),
        ("IndoLEM-IndoBERT", "cpu"): (43.3, 0.785, "center"),
    }
    for _, r in eff_b.iterrows():
        sz = np.clip(r["params_M"] * 3.0 + 45.0, 55, 420)
        ax.scatter(r["cpu_b1_mean_ms"], r["absa_macro_f1"], s=sz, color=COLORS["orange"], marker="o", alpha=0.85, edgecolors="black", linewidth=0.7)
        if not np.isnan(r["gpu_b1_mean_ms"]):
            ax.scatter(r["gpu_b1_mean_ms"], r["absa_macro_f1"], s=sz, color=COLORS["blue"], marker="^", alpha=0.85, edgecolors="black", linewidth=0.7)
            ax.plot([r["gpu_b1_mean_ms"], r["cpu_b1_mean_ms"]], [r["absa_macro_f1"], r["absa_macro_f1"]], color="#999999", linestyle=":", linewidth=1.0)

        short = r["model"].replace("-base-p1", "").replace("TFIDF_", "TFIDF+")
        cx, cy, cha = label_pos[(r["model"], "cpu")]
        ax.text(cx, cy, f"{short}\n(CPU)", fontsize=7.2, va="center", ha=cha)
        if not np.isnan(r["gpu_b1_mean_ms"]):
            gx, gy, gha = label_pos[(r["model"], "gpu")]
            ax.text(gx, gy, f"{short}\n(GPU)", fontsize=7.2, va="center", ha=gha)

    ax.set_xscale("log")
    ax.set_xlim(1.3, 85.0)
    ax.set_ylim(0.755, 0.935)
    ax.set_xlabel("Single-Review Latency (ms/review, log scale)")
    ax.set_ylabel("PRDECT-ID 4-Aspect Macro-F1")
    ax.set_title("(a) Accuracy vs. Online Latency (GPU T1000 vs. CPU)")
    h_gpu = plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=COLORS["blue"], markeredgecolor="black", markersize=8, label="NVIDIA T1000 GPU")
    h_cpu = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["orange"], markeredgecolor="black", markersize=8, label="Intel i7-7700 CPU")
    ax.legend(handles=[h_gpu, h_cpu], frameon=False, loc="lower left")
    ax.grid(alpha=0.35, linestyle=":")

    # Panel (b): Batch-32 Throughput (reviews/sec) & Model Size
    ax = axes[1]
    y = np.arange(len(eff_b))
    h = 0.36
    cpu_thr = eff_b["cpu_b32_rev_per_sec"].to_numpy()
    gpu_thr = np.nan_to_num(eff_b["gpu_b32_rev_per_sec"].to_numpy(), nan=0.0)
    ax.barh(y - h / 2, gpu_thr, h, color=COLORS["blue"], label="GPU T1000 (reviews/s)", edgecolor="black", linewidth=0.5)
    ax.barh(y + h / 2, cpu_thr, h, color=COLORS["orange"], hatch="//", label="CPU i7-7700 (reviews/s)", edgecolor="black", linewidth=0.5)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{m}\n({p:.1f}M params)" for m, p in zip(eff_b["model"], eff_b["params_M"])], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Batch-32 Throughput (reviews/sec, log scale)")
    ax.set_title("(b) MSME Batch Processing Throughput")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig7_efficiency_accuracy_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    print("[06] Rendering 7 publication-grade 300 DPI figures...")
    fig1_pipeline_architecture()
    fig2_corpus_eda_aspects()
    fig3_absa_sentiment_benchmark()
    fig4_deceptive_ablation_and_shap()
    fig5_roc_pr_calibration_cm()
    fig6_trust_adjusted_rating_shift()
    fig7_efficiency_accuracy_tradeoff()
    print(f"[06] All 7 figures generated in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
