"""Stage A: Multi-corpus ingestion, audit, slang normalization, aspect labeling, and leakage-free splits."""

from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize as sk_normalize

from config import (
    ASPECT_KEYWORDS,
    ASPECT_NAMES,
    CONTRASTIVE_WORDS,
    DATA_PROC_DIR,
    DATA_RAW_DIR,
    DATASET_URLS,
    HOASA_ASPECTS,
    NEGATION_WORDS,
    NEG_OPINION_WORDS,
    POS_OPINION_WORDS,
    RANDOM_STATE,
    TABLES_DIR,
    mask_oov_aspect_keywords,
    normalize_indonesian_text,
    set_all_seeds,
    sha256_file,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?;,\n]+|\b(?:" + "|".join(sorted(CONTRASTIVE_WORDS, key=len, reverse=True)) + r")\b"
)
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U00002600-\U000027BF"
    "\U0001FA00-\U0001FAFF"
    "]",
    flags=re.UNICODE,
)


def download_datasets() -> Dict[str, Dict]:
    """Download public HTTP 200 datasets if not already cached locally and record SHA-256."""
    records: Dict[str, Dict] = {}
    for key, meta in DATASET_URLS.items():
        out_path = DATA_RAW_DIR / meta["filename"]
        if not out_path.exists() or out_path.stat().st_size == 0:
            req = urllib.request.Request(meta["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                data = resp.read()
            if status != 200 or len(data) == 0:
                raise RuntimeError(f"Failed downloading {key} from {meta['url']}: HTTP {status}")
            out_path.write_bytes(data)
        records[key] = {
            "url": meta["url"],
            "local_path": str(out_path),
            "bytes": int(out_path.stat().st_size),
            "sha256": sha256_file(out_path),
            "doi": meta["doi"],
            "license": meta["license"],
            "source": meta["source"],
        }
    return records


def extract_behavioral_features(raw_series: pd.Series, clean_series: pd.Series, slang_hits: np.ndarray, elong_hits: np.ndarray) -> pd.DataFrame:
    """Compute surface behavioral, stylistic, repetition, and corpus-duplication signals."""
    raw_list = raw_series.fillna("").astype(str).tolist()
    clean_list = clean_series.fillna("").astype(str).tolist()
    n = len(raw_list)

    char_len = np.zeros(n, dtype=np.float32)
    word_count = np.zeros(n, dtype=np.float32)
    avg_word_len = np.zeros(n, dtype=np.float32)
    upper_ratio = np.zeros(n, dtype=np.float32)
    excl_count = np.zeros(n, dtype=np.float32)
    quest_count = np.zeros(n, dtype=np.float32)
    repeated_punct_count = np.zeros(n, dtype=np.float32)
    digit_ratio = np.zeros(n, dtype=np.float32)
    emoji_count = np.zeros(n, dtype=np.float32)
    type_token_ratio = np.zeros(n, dtype=np.float32)
    intra_repeat_ratio = np.zeros(n, dtype=np.float32)
    slang_density = np.zeros(n, dtype=np.float32)

    for i, (rtxt, ctxt) in enumerate(zip(raw_list, clean_list)):
        clen = max(len(rtxt), 1)
        char_len[i] = float(len(rtxt))
        words = _WORD_RE.findall(ctxt)
        wc = len(words)
        word_count[i] = float(wc)
        avg_word_len[i] = float(np.mean([len(w) for w in words])) if wc > 0 else 0.0
        upper_chars = sum(1 for ch in rtxt if ch.isupper())
        alpha_chars = sum(1 for ch in rtxt if ch.isalpha())
        upper_ratio[i] = float(upper_chars / max(alpha_chars, 1))
        excl_count[i] = float(rtxt.count("!"))
        quest_count[i] = float(rtxt.count("?"))
        repeated_punct_count[i] = float(len(re.findall(r"([!?.])\1+", rtxt)))
        digit_chars = sum(1 for ch in rtxt if ch.isdigit())
        digit_ratio[i] = float(digit_chars / clen)
        emoji_count[i] = float(len(_EMOJI_RE.findall(rtxt)))
        if wc > 0:
            uniq = len(set(words))
            type_token_ratio[i] = float(uniq / wc)
            if wc >= 2:
                bigrams = [f"{words[j]}_{words[j+1]}" for j in range(wc - 1)]
                intra_repeat_ratio[i] = float(1.0 - len(set(bigrams)) / len(bigrams))
            else:
                intra_repeat_ratio[i] = 0.0
            slang_density[i] = float(slang_hits[i] / wc)
        else:
            type_token_ratio[i] = 0.0
            intra_repeat_ratio[i] = 0.0
            slang_density[i] = 0.0

    # Exact duplicate count & normalized hash group
    norm_keys = [re.sub(r"[^a-z0-9]+", " ", c).strip() for c in clean_list]
    key_series = pd.Series(norm_keys)
    freq_map = key_series.value_counts().to_dict()
    exact_dup_count = np.array([freq_map.get(k, 1) for k in norm_keys], dtype=np.int32)

    return pd.DataFrame(
        {
            "char_len": char_len,
            "word_count": word_count,
            "avg_word_len": avg_word_len,
            "upper_ratio": upper_ratio,
            "excl_count": excl_count,
            "quest_count": quest_count,
            "repeated_punct_count": repeated_punct_count,
            "digit_ratio": digit_ratio,
            "emoji_count": emoji_count,
            "elongation_count": elong_hits.astype(np.float32),
            "type_token_ratio": type_token_ratio,
            "intra_repeat_ratio": intra_repeat_ratio,
            "slang_density": slang_density,
            "exact_dup_count": exact_dup_count,
            "norm_key": norm_keys,
        }
    )


def compute_within_corpus_max_sim(texts: List[str], block_size: int = 2000) -> np.ndarray:
    """Fast chunked sparse cosine similarity to nearest distinct-row review in corpus."""
    n = len(texts)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25000, sublinear_tf=True)
    X = vec.fit_transform(texts)
    if X.shape[1] == 0:
        return np.zeros(n, dtype=np.float32)
    X = sk_normalize(X, norm="l2", axis=1).astype(np.float32)
    max_sim = np.zeros(n, dtype=np.float32)
    XT = X.T.tocsr()
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        sim_block = (X[start:end] @ XT).toarray()
        row_idx = np.arange(end - start)
        col_idx = np.arange(start, end)
        sim_block[row_idx, col_idx] = -1.0
        max_sim[start:end] = np.max(sim_block, axis=1)
    return np.clip(max_sim, 0.0, 1.0)


def _clause_polarity(tokens: List[str]) -> int:
    """Return clause opinion score (+1 pos, -1 neg, 0 neutral) handling Indonesian negation."""
    score = 0
    for idx, tok in enumerate(tokens):
        window = set(tokens[max(0, idx - 3) : idx])
        negated = bool(window & NEGATION_WORDS)
        # Check bigram first
        bg = f"{tokens[idx-1]} {tok}" if idx > 0 else ""
        if bg in NEG_OPINION_WORDS:
            val = -1
        elif bg in POS_OPINION_WORDS:
            val = 1
        elif tok in POS_OPINION_WORDS:
            val = 1
        elif tok in NEG_OPINION_WORDS:
            val = -1
        else:
            val = 0
        if val != 0 and negated:
            val = -val
        score += val
    if score > 0:
        return 1
    if score < 0:
        return -1
    return 0


def assign_calibrated_silver_absa(clean_text: str, gold_sentiment: str) -> Dict[str, int]:
    """Assign 4-aspect labels (0=Not_Mentioned, 1=Negative, 2=Positive) with clause negation & gold calibration."""
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(clean_text) if c.strip()]
    has_contrast = any(re.search(rf"\b{re.escape(cw)}\b", clean_text) for cw in CONTRASTIVE_WORDS)
    gold_pol = 1 if str(gold_sentiment).strip().lower() == "positive" else -1

    # Compile phrase & token checks per clause
    aspect_scores: Dict[str, List[int]] = {a: [] for a in ASPECT_NAMES}
    global_clause_pols: List[int] = []

    for cl in clauses:
        tokens = _WORD_RE.findall(cl)
        if not tokens:
            continue
        cl_pol = _clause_polarity(tokens)
        if cl_pol != 0:
            global_clause_pols.append(cl_pol)
        cl_joined = " ".join(tokens)
        tok_set = set(tokens)
        for asp, kws in ASPECT_KEYWORDS.items():
            matched = False
            for kw in kws:
                if " " in kw:
                    if kw in cl_joined:
                        matched = True
                        break
                elif kw in tok_set:
                    matched = True
                    break
            if matched:
                aspect_scores[asp].append(cl_pol)

    out: Dict[str, int] = {}
    for asp in ASPECT_NAMES:
        vals = aspect_scores[asp]
        if not vals:
            out[asp] = 0
            continue
        s = sum(vals)
        if s > 0:
            out[asp] = 2
        elif s < 0:
            out[asp] = 1
        else:
            # Mentioned with neutral/tied clause words: calibrate via gold sentiment when non-contradictory
            if not has_contrast:
                out[asp] = 2 if gold_pol > 0 else 1
            else:
                # Contrastive sentence with neutral aspect clause: inherit nearest polarity or gold sentiment
                out[asp] = 2 if gold_pol > 0 else 1
    return out


def assign_group_aware_splits(df: pd.DataFrame, group_col: str, strat_col: str, seed: int = RANDOM_STATE) -> np.ndarray:
    """Create strict group-aware ~70/15/15 train/val/test split with zero group overlap."""
    splits = np.empty(len(df), dtype=object)
    # First fold: 70% vs 30% approx using 10 folds (7 train, 3 holdout) -> better: 7 folds -> 5/1/1 = 71.4% / 14.3% / 14.3%
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    fold_ids = np.zeros(len(df), dtype=int)
    for fold, (_, val_idx) in enumerate(sgkf.split(df, df[strat_col], groups=df[group_col])):
        fold_ids[val_idx] = fold
    splits[fold_ids <= 4] = "train"
    splits[fold_ids == 5] = "val"
    splits[fold_ids == 6] = "test"
    return splits


def process_prdect_id() -> Tuple[pd.DataFrame, Dict]:
    """Load, normalize, extract features, label 4 aspects, and split PRDECT-ID."""
    raw_path = DATA_RAW_DIR / DATASET_URLS["prdect_id"]["filename"]
    df = pd.read_csv(raw_path)
    raw_texts = df["Customer Review"].fillna("").astype(str)

    norm_res = [normalize_indonesian_text(t) for t in raw_texts]
    clean_texts = [r[0] for r in norm_res]
    slang_hits = np.array([r[1] for r in norm_res], dtype=np.int32)
    elong_hits = np.array([r[2] for r in norm_res], dtype=np.int32)

    df["raw_text"] = raw_texts
    df["clean_text"] = clean_texts
    df["clean_text_oov_masked"] = [mask_oov_aspect_keywords(c) for c in clean_texts]
    df["slang_replacements"] = slang_hits
    df["rating"] = df["Customer Rating"].astype(int)
    df["sentiment_label"] = (df["Sentiment"].str.strip().str.lower() == "positive").astype(int)

    emo_classes = sorted(df["Emotion"].str.strip().unique().tolist())
    emo_map = {e: i for i, e in enumerate(emo_classes)}
    df["emotion_label"] = df["Emotion"].str.strip().map(emo_map).astype(int)

    beh = extract_behavioral_features(raw_texts, pd.Series(clean_texts), slang_hits, elong_hits)
    beh["max_tfidf_sim"] = compute_within_corpus_max_sim(clean_texts)
    for col in beh.columns:
        df[col] = beh[col].values

    # 4-aspect calibrated silver labels
    asp_rows = [assign_calibrated_silver_absa(c, s) for c, s in zip(clean_texts, df["Sentiment"])]
    asp_df = pd.DataFrame(asp_rows)
    for asp in ASPECT_NAMES:
        df[f"aspect_{asp}"] = asp_df[asp].astype(int)

    df["mentioned_aspect_count"] = (asp_df.values > 0).sum(axis=1)
    has_pos_asp = (asp_df.values == 2).any(axis=1)
    has_neg_asp = (asp_df.values == 1).any(axis=1)
    df["has_mixed_aspect_polarity"] = (has_pos_asp & has_neg_asp).astype(int)

    # Group-aware split by normalized text key so duplicates never leak across splits
    df["text_group_id"] = pd.factorize(df["norm_key"])[0]
    df["strat_key"] = df["Emotion"].astype(str) + "__" + df["Sentiment"].astype(str)
    df["split"] = assign_group_aware_splits(df, "text_group_id", "strat_key", seed=RANDOM_STATE)

    # Assert zero leakage
    g_tr = set(df.loc[df["split"] == "train", "text_group_id"])
    g_va = set(df.loc[df["split"] == "val", "text_group_id"])
    g_te = set(df.loc[df["split"] == "test", "text_group_id"])
    assert len(g_tr & g_va) == 0 and len(g_tr & g_te) == 0 and len(g_va & g_te) == 0, "Split leakage detected!"

    out_parquet = DATA_PROC_DIR / "prdect_id_processed.parquet"
    df.to_parquet(out_parquet, index=False)

    audit = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "categories": int(df["Category"].nunique()),
        "products": int(df["Product Name"].nunique()),
        "missing_values": int(df.isna().sum().sum()),
        "exact_dup_rows_involved": int((df["exact_dup_count"] > 1).sum()),
        "unique_text_groups": int(df["text_group_id"].nunique()),
        "slang_normalized_reviews": int((df["slang_replacements"] > 0).sum()),
        "total_slang_replacements": int(df["slang_replacements"].sum()),
        "emotion_mapping": emo_map,
        "split_counts": df["split"].value_counts().to_dict(),
        "zero_group_overlap_verified": True,
        "aspect_stats": {
            asp: {
                "not_mentioned": int((df[f"aspect_{asp}"] == 0).sum()),
                "negative": int((df[f"aspect_{asp}"] == 1).sum()),
                "positive": int((df[f"aspect_{asp}"] == 2).sum()),
            }
            for asp in ASPECT_NAMES
        },
        "any_aspect_rate": float((df["mentioned_aspect_count"] >= 1).mean()),
        "multi_aspect_ge2_rate": float((df["mentioned_aspect_count"] >= 2).mean()),
        "mixed_polarity_rate": float(df["has_mixed_aspect_polarity"].mean()),
    }
    return df, audit


def process_tokopedia_2019() -> Tuple[pd.DataFrame, Dict]:
    """Load, normalize, and extract behavioral + shop/product context features for Tokopedia-2019."""
    raw_path = DATA_RAW_DIR / DATASET_URLS["tokopedia_2019"]["filename"]
    df = pd.read_csv(raw_path)
    df["raw_text"] = df["text"].fillna("").astype(str)
    df["sold"] = pd.to_numeric(df["sold"], errors="coerce").fillna(0.0)

    norm_res = [normalize_indonesian_text(t) for t in df["raw_text"]]
    clean_texts = [r[0] for r in norm_res]
    slang_hits = np.array([r[1] for r in norm_res], dtype=np.int32)
    elong_hits = np.array([r[2] for r in norm_res], dtype=np.int32)

    df["clean_text"] = clean_texts
    df["slang_replacements"] = slang_hits
    df["rating"] = df["rating"].astype(int)

    beh = extract_behavioral_features(df["raw_text"], pd.Series(clean_texts), slang_hits, elong_hits)
    beh["max_tfidf_sim"] = compute_within_corpus_max_sim(clean_texts, block_size=2000)
    for col in beh.columns:
        df[col] = beh[col].values

    # Shop & product contextual behavioral statistics (leakage-safe LOO where applicable)
    df["rating_extremity"] = df["rating"].isin([1, 5]).astype(np.float32)
    df["log_sold"] = np.log1p(np.maximum(df["sold"].values, 0.0)).astype(np.float32)

    shop_stats = df.groupby("shop_id")["rating"].agg(["count", "mean"]).rename(
        columns={"count": "shop_review_count", "mean": "shop_mean_rating"}
    )
    prod_stats = df.groupby("product_id")["rating"].agg(["count", "mean"]).rename(
        columns={"count": "prod_review_count", "mean": "prod_mean_rating"}
    )
    df = df.merge(shop_stats, on="shop_id", how="left").merge(prod_stats, on="product_id", how="left")
    df["rating_minus_shop_mean"] = (df["rating"] - df["shop_mean_rating"]).astype(np.float32)
    df["rating_minus_prod_mean"] = (df["rating"] - df["prod_mean_rating"]).astype(np.float32)

    # Leave-one-out shop duplicate rate
    is_dup = (df["exact_dup_count"] > 1).astype(np.float32)
    shop_dup_sum = df.groupby("shop_id")[[]].apply(lambda g: is_dup.loc[g.index].sum())
    df["shop_dup_sum"] = df["shop_id"].map(shop_dup_sum).astype(np.float32)
    df["shop_dup_rate_loo"] = np.where(
        df["shop_review_count"] > 1,
        (df["shop_dup_sum"] - is_dup) / (df["shop_review_count"] - 1.0),
        0.0,
    ).astype(np.float32)
    df.drop(columns=["shop_dup_sum"], inplace=True)

    df["text_group_id"] = pd.factorize(df["norm_key"])[0]
    out_parquet = DATA_PROC_DIR / "tokopedia_2019_processed.parquet"
    df.to_parquet(out_parquet, index=False)

    audit = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "categories": int(df["category"].nunique()),
        "category_counts": df["category"].value_counts().to_dict(),
        "products": int(df["product_id"].nunique()),
        "shops": int(df["shop_id"].nunique()),
        "shops_ge_30_reviews": int((df["shop_id"].value_counts() >= 30).sum()),
        "products_ge_20_reviews": int((df["product_id"].value_counts() >= 20).sum()),
        "rating_counts": {int(k): int(v) for k, v in df["rating"].value_counts().sort_index().items()},
        "exact_dup_rows_involved": int((df["exact_dup_count"] > 1).sum()),
        "slang_normalized_reviews": int((df["slang_replacements"] > 0).sum()),
        "total_slang_replacements": int(df["slang_replacements"].sum()),
        "median_word_count": float(df["word_count"].median()),
        "mean_word_count": float(df["word_count"].mean()),
    }
    return df, audit


def process_hoasa() -> Tuple[pd.DataFrame, Dict]:
    """Load and normalize official IndoNLU HoASA train/valid/test benchmark splits."""
    frames: List[pd.DataFrame] = []
    label_values_seen = set()
    # Map 'neut'->0, 'neg'->1, 'pos'->2; handle rare 'neg_pos' if present by mapping to 1 or checking
    lbl_map = {"neut": 0, "neg": 1, "pos": 2, "neg_pos": 1}
    for sp_name, key in [("train", "hoasa_train"), ("val", "hoasa_valid"), ("test", "hoasa_test")]:
        df_sp = pd.read_csv(DATA_RAW_DIR / DATASET_URLS[key]["filename"])
        df_sp["split"] = sp_name
        df_sp["raw_text"] = df_sp["review"].fillna("").astype(str)
        norm_res = [normalize_indonesian_text(t) for t in df_sp["raw_text"]]
        df_sp["clean_text"] = [r[0] for r in norm_res]
        for asp in HOASA_ASPECTS:
            vals = df_sp[asp].astype(str).str.strip().str.lower()
            label_values_seen.update(vals.unique().tolist())
            df_sp[f"label_{asp}"] = vals.map(lbl_map).fillna(0).astype(int)
        frames.append(df_sp)

    df_all = pd.concat(frames, ignore_index=True)
    out_parquet = DATA_PROC_DIR / "hoasa_processed.parquet"
    df_all.to_parquet(out_parquet, index=False)

    audit = {
        "rows_total": int(len(df_all)),
        "split_counts": df_all["split"].value_counts().to_dict(),
        "aspects": HOASA_ASPECTS,
        "raw_label_values_seen": sorted(label_values_seen),
        "aspect_positive_negative_counts": {
            asp: {
                "neut": int((df_all[f"label_{asp}"] == 0).sum()),
                "neg": int((df_all[f"label_{asp}"] == 1).sum()),
                "pos": int((df_all[f"label_{asp}"] == 2).sum()),
            }
            for asp in HOASA_ASPECTS
        },
    }
    return df_all, audit


def write_summary_tables(
    dl_meta: Dict,
    df_p: pd.DataFrame,
    audit_p: Dict,
    df_t: pd.DataFrame,
    audit_t: Dict,
    df_h: pd.DataFrame,
    audit_h: Dict,
) -> None:
    """Save dataset_audit.json, Table 1, Table 2, and Silver ABSA qualitative audit sample."""
    full_audit = {
        "random_state": RANDOM_STATE,
        "downloads": dl_meta,
        "prdect_id": audit_p,
        "tokopedia_2019": audit_t,
        "hoasa": audit_h,
    }
    (TABLES_DIR / "dataset_audit.json").write_text(
        json.dumps(full_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Table 1: Corpus Statistics
    t1 = pd.DataFrame(
        [
            {
                "Corpus": "PRDECT-ID (Primary Gold E-Commerce)",
                "Platform_Domain": "Tokopedia (29 Categories)",
                "Total_Reviews": len(df_p),
                "Categories_or_Aspects": f"{audit_p['categories']} categories / 4 aspects",
                "Entities": f"{audit_p['products']} products",
                "Dup_Rows_Involved_Pct": round(100.0 * audit_p["exact_dup_rows_involved"] / len(df_p), 2),
                "Median_Words": round(float(df_p["word_count"].median()), 1),
                "Mean_Words": round(float(df_p["word_count"].mean()), 2),
                "Slang_Normalized_Pct": round(100.0 * audit_p["slang_normalized_reviews"] / len(df_p), 2),
                "Primary_Use": "Gold Sentiment/Emotion + 4-Aspect ABSA + OOV Generalization",
            },
            {
                "Corpus": "Tokopedia-2019 (Large Uncurated Marketplace)",
                "Platform_Domain": "Tokopedia (5 Categories)",
                "Total_Reviews": len(df_t),
                "Categories_or_Aspects": f"{audit_t['categories']} categories",
                "Entities": f"{audit_t['products']} products, {audit_t['shops']} shops",
                "Dup_Rows_Involved_Pct": round(100.0 * audit_t["exact_dup_rows_involved"] / len(df_t), 2),
                "Median_Words": round(float(df_t["word_count"].median()), 1),
                "Mean_Words": round(float(df_t["word_count"].mean()), 2),
                "Slang_Normalized_Pct": round(100.0 * audit_t["slang_normalized_reviews"] / len(df_t), 2),
                "Primary_Use": "Stage C Deceptive Ablation + 40,607 Real Discovery + Stage D Trust Score",
            },
            {
                "Corpus": "IndoNLU HoASA (External Gold ABSA)",
                "Platform_Domain": "AiryRooms Hotel Reviews",
                "Total_Reviews": len(df_h),
                "Categories_or_Aspects": f"{len(HOASA_ASPECTS)} gold human aspects",
                "Entities": "Official Train/Val/Test",
                "Dup_Rows_Involved_Pct": round(
                    100.0 * float(df_h["clean_text"].duplicated(keep=False).sum()) / len(df_h), 2
                ),
                "Median_Words": round(float(df_h["clean_text"].str.split().str.len().median()), 1),
                "Mean_Words": round(float(df_h["clean_text"].str.split().str.len().mean()), 2),
                "Slang_Normalized_Pct": "N/A",
                "Primary_Use": "External Gold Human-Annotated 10-Aspect ABSA Validation",
            },
        ]
    )
    t1.to_csv(TABLES_DIR / "table1_corpus_statistics.csv", index=False)

    # Table 2: PRDECT-ID 4-Aspect Distribution & Gold Crosstabs
    rows_t2 = []
    for asp in ASPECT_NAMES:
        col = f"aspect_{asp}"
        c0 = int((df_p[col] == 0).sum())
        c1 = int((df_p[col] == 1).sum())
        c2 = int((df_p[col] == 2).sum())
        mentioned = c1 + c2
        rows_t2.append(
            {
                "Aspect": asp,
                "Not_Mentioned": c0,
                "Negative": c1,
                "Positive": c2,
                "Mentioned_Total": mentioned,
                "Mention_Rate_Pct": round(100.0 * mentioned / len(df_p), 2),
                "Pos_Share_Among_Mentioned_Pct": round(100.0 * c2 / max(mentioned, 1), 2),
            }
        )
    pd.DataFrame(rows_t2).to_csv(TABLES_DIR / "table2_prdect_aspect_distribution.csv", index=False)

    # Save 60 stratified qualitative samples for Silver ABSA audit transparency
    sample_parts = []
    for emo in sorted(df_p["Emotion"].unique()):
        sub = df_p[df_p["Emotion"] == emo]
        sample_parts.append(sub.sample(n=min(12, len(sub)), random_state=RANDOM_STATE))
    audit_sample = pd.concat(sample_parts, ignore_index=True)[
        [
            "Category",
            "Customer Rating",
            "Sentiment",
            "Emotion",
            "raw_text",
            "clean_text",
            "aspect_Product_Quality",
            "aspect_Price_Value",
            "aspect_Delivery_Logistics",
            "aspect_Packaging_Service",
            "split",
        ]
    ]
    audit_sample.to_csv(TABLES_DIR / "silver_absa_audit_sample.csv", index=False)


def main() -> None:
    t0 = time.perf_counter()
    set_all_seeds(RANDOM_STATE)
    print("[01] Downloading/verifying public HTTP 200 datasets...")
    dl_meta = download_datasets()

    print("[01] Processing PRDECT-ID...")
    df_p, audit_p = process_prdect_id()
    print(f"     PRDECT-ID: {len(df_p)} rows, splits={audit_p['split_counts']}, multi-aspect>=2={audit_p['multi_aspect_ge2_rate']:.3f}")

    print("[01] Processing Tokopedia-2019...")
    df_t, audit_t = process_tokopedia_2019()
    print(f"     Tokopedia-2019: {len(df_t)} rows, shops={audit_t['shops']} (>={30}: {audit_t['shops_ge_30_reviews']}), dups={audit_t['exact_dup_rows_involved']}")

    print("[01] Processing IndoNLU HoASA...")
    df_h, audit_h = process_hoasa()
    print(f"     HoASA: {len(df_h)} rows, labels={audit_h['raw_label_values_seen']}")

    write_summary_tables(dl_meta, df_p, audit_p, df_t, audit_t, df_h, audit_h)
    print(f"[01] Complete in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
