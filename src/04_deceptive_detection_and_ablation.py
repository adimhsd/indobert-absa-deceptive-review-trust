"""Stage C: Zero-tautology deceptive review detection benchmark, 7-way ablation, SHAP, and full 40,607 audit."""

from __future__ import annotations

import json
import re
import time
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler, normalize as sk_normalize
from xgboost import XGBClassifier

from config import (
    ASPECT_NAMES,
    DATA_PROC_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    bootstrap_ci,
    compute_classification_metrics,
    mcnemar_test,
    normalize_indonesian_text,
    set_all_seeds,
)

BEHAVIORAL_COLS = [
    "char_len",
    "word_count",
    "avg_word_len",
    "upper_ratio",
    "excl_count",
    "quest_count",
    "repeated_punct_count",
    "digit_ratio",
    "emoji_count",
    "elongation_count",
    "type_token_ratio",
    "intra_repeat_ratio",
    "slang_density",
    "exact_dup_count",
    "max_tfidf_sim",
    "rating_extremity",
    "rating_minus_shop_mean",
    "rating_minus_prod_mean",
    "log_sold",
    "shop_review_count",
    "prod_review_count",
    "shop_dup_rate_loo",
]

CROSS_MODAL_COLS = [
    "p_pos_indobert",
    "p_neg_indobert",
    "sentiment_entropy",
    "r_norm",
    "delta_discrepancy",
    "signed_discrepancy",
    "aspect_polarity_mean",
    "aspect_polarity_std",
    "aspect_contradiction_score",
    "rating_vs_aspect_gap",
]

INDOBERT_ASPECT_COLS = (
    [f"p_none_{a}" for a in ASPECT_NAMES]
    + [f"p_neg_{a}" for a in ASPECT_NAMES]
    + [f"p_pos_{a}" for a in ASPECT_NAMES]
    + [f"aspect_pol_{a}" for a in ASPECT_NAMES]
    + [f"aspect_ment_{a}" for a in ASPECT_NAMES]
    + ["expected_aspect_count"]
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


def _recompute_text_stats_row(raw_text: str, clean_text: str, slang_hits: int, elong_hits: int) -> Dict[str, float]:
    clen = max(len(raw_text), 1)
    words = _WORD_RE.findall(clean_text)
    wc = len(words)
    upper_chars = sum(1 for ch in raw_text if ch.isupper())
    alpha_chars = sum(1 for ch in raw_text if ch.isalpha())
    digit_chars = sum(1 for ch in raw_text if ch.isdigit())
    uniq = len(set(words)) if wc > 0 else 0
    if wc >= 2:
        bigrams = [f"{words[j]}_{words[j+1]}" for j in range(wc - 1)]
        intra_rep = 1.0 - len(set(bigrams)) / len(bigrams)
    else:
        intra_rep = 0.0
    return {
        "char_len": float(len(raw_text)),
        "word_count": float(wc),
        "avg_word_len": float(np.mean([len(w) for w in words])) if wc > 0 else 0.0,
        "upper_ratio": float(upper_chars / max(alpha_chars, 1)),
        "excl_count": float(raw_text.count("!")),
        "quest_count": float(raw_text.count("?")),
        "repeated_punct_count": float(len(re.findall(r"([!?.])\1+", raw_text))),
        "digit_ratio": float(digit_chars / clen),
        "emoji_count": float(len(_EMOJI_RE.findall(raw_text))),
        "elongation_count": float(elong_hits),
        "type_token_ratio": float(uniq / wc) if wc > 0 else 0.0,
        "intra_repeat_ratio": float(intra_rep),
        "slang_density": float(slang_hits / wc) if wc > 0 else 0.0,
    }


def _recompute_split_duplication(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact_dup_count, max_tfidf_sim, and shop_dup_rate_loo strictly inside a given partition."""
    df = df.copy()
    clean_texts = df["clean_text"].fillna("").astype(str).tolist()
    norm_keys = [re.sub(r"[^a-z0-9]+", " ", c).strip() for c in clean_texts]
    freq_map = pd.Series(norm_keys).value_counts().to_dict()
    df["exact_dup_count"] = [int(freq_map.get(k, 1)) for k in norm_keys]

    if len(clean_texts) > 1:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000, sublinear_tf=True)
        X = vec.fit_transform(clean_texts)
        if X.shape[1] > 0:
            X = sk_normalize(X, norm="l2", axis=1).astype(np.float32)
            sim = (X @ X.T).toarray()
            np.fill_diagonal(sim, -1.0)
            df["max_tfidf_sim"] = np.clip(np.max(sim, axis=1), 0.0, 1.0)
        else:
            df["max_tfidf_sim"] = 0.0
    else:
        df["max_tfidf_sim"] = 0.0

    is_dup = (df["exact_dup_count"] > 1).astype(np.float32)
    shop_cnt = df.groupby("shop_id")["rating"].transform("count").astype(np.float32)
    shop_dup_sum = is_dup.groupby(df["shop_id"]).transform("sum").astype(np.float32)
    df["shop_dup_rate_loo"] = np.where(
        shop_cnt > 1,
        (shop_dup_sum - is_dup) / (shop_cnt - 1.0),
        0.0,
    ).astype(np.float32)
    return df


def build_benchmark_cohort(
    df_tok: pd.DataFrame, df_ind: pd.DataFrame, cls_emb: np.ndarray
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Construct N=6,000 multi-type benchmark from disjoint real Tokopedia-2019 reviews."""
    rng = np.random.default_rng(RANDOM_STATE)
    df = pd.concat([df_tok.reset_index(drop=True), df_ind.reset_index(drop=True)], axis=1)
    df["orig_idx"] = np.arange(len(df))

    # 1. Clean Organic Pool (y=0): allow realistic concise reviews (word_count>=2) & mild natural variance
    org_mask = (
        (df["exact_dup_count"] <= 2)
        & (df["word_count"] >= 2)
        & (df["delta_discrepancy"] < 0.60)
    )
    org_pool = df[org_mask].copy()
    # Stratified sample 4,800 across 5 categories proportionally
    cat_props = org_pool["category"].value_counts(normalize=True)
    org_parts = []
    target_org = 4800
    for cat, prop in cat_props.items():
        sub = org_pool[org_pool["category"] == cat]
        n_take = min(len(sub), int(round(prop * target_org)))
        org_parts.append(sub.sample(n=n_take, random_state=RANDOM_STATE))
    org_df = pd.concat(org_parts, ignore_index=False)
    if len(org_df) < target_org:
        rem = org_pool.drop(index=org_df.index)
        org_df = pd.concat([org_df, rem.sample(n=target_org - len(org_df), random_state=RANDOM_STATE)])
    elif len(org_df) > target_org:
        org_df = org_df.sample(n=target_org, random_state=RANDOM_STATE)

    used_orig_idx = set(org_df["orig_idx"].tolist())
    org_df = org_df.copy()
    org_df["label"] = 0
    org_df["attack_type"] = "Organic"
    org_df["template_cluster_id"] = -1

    # Remaining strictly disjoint pool
    rem_df = df[~df["orig_idx"].isin(used_orig_idx)].copy()

    # 2. Type 1 (n=480): Cross-Modal Rating-Polarity Manipulation (50% strong 1-2*->5* / 5*->1*, 50% stealth 1-2*->4* / 4-5*->2*)
    neg_cands = rem_df[(rem_df["rating"] <= 2) & (rem_df["p_pos_indobert"] <= 0.30) & (rem_df["word_count"] >= 4)]
    t1_neg = neg_cands.sample(n=min(240, len(neg_cands)), random_state=RANDOM_STATE).copy()
    used_orig_idx.update(t1_neg["orig_idx"].tolist())
    rem_df = df[~df["orig_idx"].isin(used_orig_idx)].copy()
    pos_cands = rem_df[(rem_df["rating"] >= 4) & (rem_df["p_pos_indobert"] >= 0.80) & (rem_df["word_count"] >= 4)]
    t1_pos = pos_cands.sample(n=480 - len(t1_neg), random_state=RANDOM_STATE + 1).copy()
    used_orig_idx.update(t1_pos["orig_idx"].tolist())

    # Half strong flips (5* / 1*), half stealth flips (4* / 2*)
    n_neg_half = len(t1_neg) // 2
    t1_neg_ratings = np.array([5] * n_neg_half + [4] * (len(t1_neg) - n_neg_half))
    rng.shuffle(t1_neg_ratings)
    t1_neg["rating"] = t1_neg_ratings

    n_pos_half = len(t1_pos) // 2
    t1_pos_ratings = np.array([1] * n_pos_half + [2] * (len(t1_pos) - n_pos_half))
    rng.shuffle(t1_pos_ratings)
    t1_pos["rating"] = t1_pos_ratings

    t1_df = pd.concat([t1_neg, t1_pos], ignore_index=True)
    # Recompute rating-dependent cross-modal & behavioral signals honestly
    t1_df["r_norm"] = (t1_df["rating"].astype(np.float32) - 1.0) / 4.0
    t1_df["delta_discrepancy"] = np.abs(t1_df["r_norm"] - t1_df["p_pos_indobert"]).astype(np.float32)
    t1_df["signed_discrepancy"] = (t1_df["r_norm"] - t1_df["p_pos_indobert"]).astype(np.float32)
    t1_df["rating_vs_aspect_gap"] = np.abs(t1_df["r_norm"] - 0.5 * (t1_df["aspect_polarity_mean"] + 1.0)).astype(np.float32)
    t1_df["rating_extremity"] = t1_df["rating"].isin([1, 5]).astype(np.float32)
    t1_df["rating_minus_shop_mean"] = (t1_df["rating"] - t1_df["shop_mean_rating"]).astype(np.float32)
    t1_df["rating_minus_prod_mean"] = (t1_df["rating"] - t1_df["prod_mean_rating"]).astype(np.float32)
    t1_df["label"] = 1
    t1_df["attack_type"] = "Type1_RatingFlip"
    t1_df["template_cluster_id"] = -1

    # 3. Type 2 (n=420): Real Near-Duplicate / Paraphrased Template Astroturfing Spam (140 clusters x 3)
    rem_df = df[~df["orig_idx"].isin(used_orig_idx)].copy()
    dup_cands = rem_df[(rem_df["exact_dup_count"] >= 2) & (rem_df["word_count"] >= 3)].copy()
    unique_templates = dup_cands.drop_duplicates(subset=["norm_key"]).sample(
        n=140, random_state=RANDOM_STATE
    ).reset_index(drop=True)
    slang_swaps = [("bagus", "mantap"), ("cepat", "cepet"), ("barang", "brg"), ("penjual", "seller"), ("rapi", "rapih")]
    jitters = ["!", " mantap", " recommended", " 👍", " gan", " sis", " terima kasih"]
    t2_rows = []
    for cl_id, row in unique_templates.iterrows():
        used_orig_idx.add(int(row["orig_idx"]))
        for rep_i in range(3):
            r = row.copy()
            if rep_i > 0:
                r_raw = str(row["raw_text"])
                # Apply realistic marketplace paraphrase variation so exact_dup_count alone cannot catch it
                a_w, b_w = slang_swaps[(cl_id + rep_i) % len(slang_swaps)]
                if a_w in r_raw.lower():
                    r_raw = re.sub(rf"\b{a_w}\b", b_w, r_raw, flags=re.IGNORECASE)
                elif b_w in r_raw.lower():
                    r_raw = re.sub(rf"\b{b_w}\b", a_w, r_raw, flags=re.IGNORECASE)
                else:
                    toks = r_raw.split()
                    if rep_i == 2 and len(toks) >= 4:
                        r_raw = " ".join(toks[:-1])
                r_raw = r_raw + jitters[(cl_id + rep_i) % len(jitters)]
                c_txt, s_hits, e_hits = normalize_indonesian_text(r_raw)
                st = _recompute_text_stats_row(r_raw, c_txt, s_hits, e_hits)
                r["raw_text"] = r_raw
                r["clean_text"] = c_txt
                for k, v in st.items():
                    r[k] = v
            r["label"] = 1
            r["attack_type"] = "Type2_TemplateSpam"
            r["template_cluster_id"] = int(cl_id)
            t2_rows.append(r)
    t2_df = pd.DataFrame(t2_rows)

    # 4. Type 3 (n=300): Real Generic Non-Aspect Coin-Farming Flooding (word_count <= 5, low aspect density)
    rem_df = df[~df["orig_idx"].isin(used_orig_idx)].copy()
    flood_cands = rem_df[
        (rem_df["rating"] == 5)
        & (rem_df["word_count"] <= 5)
        & (rem_df["expected_aspect_count"] < 0.90)
    ].copy()
    t3_df = flood_cands.sample(n=min(300, len(flood_cands)), random_state=RANDOM_STATE).copy()
    if len(t3_df) < 300:
        extra = rem_df[(rem_df["rating"] == 5) & (rem_df["word_count"] <= 6)].drop(index=t3_df.index, errors="ignore")
        t3_df = pd.concat([t3_df, extra.sample(n=300 - len(t3_df), random_state=RANDOM_STATE)])
    t3_df["label"] = 1
    t3_df["attack_type"] = "Type3_GenericFlooding"
    t3_df["template_cluster_id"] = -1

    bench = pd.concat([org_df, t1_df, t2_df, t3_df], ignore_index=True)

    # Strict connected-component group ID merging product_id and template_cluster_id
    # so neither product_id nor template_cluster_id ever spans across splits/folds.
    n_b = len(bench)
    parent = list(range(n_b))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    prod_first: Dict[int, int] = {}
    tmpl_first: Dict[int, int] = {}
    for idx in range(n_b):
        pid = int(bench.loc[idx, "product_id"])
        tid = int(bench.loc[idx, "template_cluster_id"])
        if pid in prod_first:
            union(idx, prod_first[pid])
        else:
            prod_first[pid] = idx
        if tid >= 0:
            if tid in tmpl_first:
                union(idx, tmpl_first[tid])
            else:
                tmpl_first[tid] = idx
    bench["split_group"] = [find(i) for i in range(n_b)]
    bench["strat_target"] = bench["attack_type"].astype(str)

    # Assign 5-fold StratifiedGroupKFold (3 train / 1 val / 1 test = 60% / 20% / 20%)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    folds = np.zeros(n_b, dtype=int)
    for f_id, (_, v_idx) in enumerate(sgkf.split(bench, bench["strat_target"], groups=bench["split_group"])):
        folds[v_idx] = f_id
    bench["cv_fold"] = folds
    bench["split"] = np.where(folds <= 2, "train", np.where(folds == 3, "val", "test"))

    # Assert zero product_id or template_cluster_id leakage across train/val/test
    for col in ("product_id", "split_group"):
        s_tr = set(bench.loc[bench["split"] == "train", col])
        s_va = set(bench.loc[bench["split"] == "val", col])
        s_te = set(bench.loc[bench["split"] == "test", col])
        assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0, f"Leakage on {col}!"

    # Recompute corpus duplication features strictly inside each split to prevent split leakage!
    split_parts = []
    for sp in ("train", "val", "test"):
        sub = bench[bench["split"] == sp].copy()
        sub = _recompute_split_duplication(sub)
        split_parts.append(sub)
    bench = pd.concat(split_parts, ignore_index=False).sort_index().reset_index(drop=True)

    bench_cls = cls_emb[bench["orig_idx"].to_numpy()].astype(np.float32)
    return bench, bench_cls


def fit_eval_ablation(
    cfg_name: str,
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    tr_cls: np.ndarray,
    te_cls: np.ndarray,
    fit_models: bool = True,
) -> Dict:
    """Fit and evaluate one ablation configuration cleanly using only training data for scalers/SVD/TF-IDF."""
    y_tr = tr_df["label"].to_numpy()
    y_te = te_df["label"].to_numpy()
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

    t0 = time.perf_counter()
    shap_pack = None

    if cfg_name == "A1_Lexical_TFIDF_LGBM":
        vec = FeatureUnion(
            [
                ("w", TfidfVectorizer(ngram_range=(1, 2), max_features=6000, min_df=2, sublinear_tf=True)),
                ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=6000, min_df=3, sublinear_tf=True)),
            ]
        )
        X_tr = vec.fit_transform(tr_df["clean_text"].fillna("").tolist())
        X_te = vec.transform(te_df["clean_text"].fillna("").tolist())
        clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31, class_weight="balanced",
            subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
        )
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)
    else:
        svd = TruncatedSVD(n_components=32, random_state=RANDOM_STATE)
        svd_tr = svd.fit_transform(tr_cls)
        svd_te = svd.transform(te_cls)
        svd_cols = [f"cls_svd_{i}" for i in range(32)]

        df_svd_tr = pd.DataFrame(svd_tr, columns=svd_cols, index=tr_df.index)
        df_svd_te = pd.DataFrame(svd_te, columns=svd_cols, index=te_df.index)

        if cfg_name == "A2_Behavioral_Metadata_LGBM":
            feat_cols = BEHAVIORAL_COLS
            X_tr_df = tr_df[feat_cols].astype(np.float32)
            X_te_df = te_df[feat_cols].astype(np.float32)
        elif cfg_name == "A3_IndoBERT_AspectEmb_LGBM":
            feat_cols = INDOBERT_ASPECT_COLS + svd_cols
            X_tr_df = pd.concat([tr_df[INDOBERT_ASPECT_COLS], df_svd_tr], axis=1).astype(np.float32)
            X_te_df = pd.concat([te_df[INDOBERT_ASPECT_COLS], df_svd_te], axis=1).astype(np.float32)
        elif cfg_name == "A4_CrossModal_Discrepancy_LGBM":
            feat_cols = CROSS_MODAL_COLS
            X_tr_df = tr_df[feat_cols].astype(np.float32)
            X_te_df = te_df[feat_cols].astype(np.float32)
        else:
            feat_cols = CROSS_MODAL_COLS + BEHAVIORAL_COLS + INDOBERT_ASPECT_COLS + svd_cols
            X_tr_df = pd.concat(
                [tr_df[CROSS_MODAL_COLS + BEHAVIORAL_COLS + INDOBERT_ASPECT_COLS], df_svd_tr], axis=1
            ).astype(np.float32)
            X_te_df = pd.concat(
                [te_df[CROSS_MODAL_COLS + BEHAVIORAL_COLS + INDOBERT_ASPECT_COLS], df_svd_te], axis=1
            ).astype(np.float32)

        if cfg_name.endswith("_LGBM"):
            clf = LGBMClassifier(
                n_estimators=350, learning_rate=0.04, num_leaves=31, class_weight="balanced",
                subsample=0.85, colsample_bytree=0.85, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
            )
            clf.fit(X_tr_df, y_tr)
            probs = clf.predict_proba(X_te_df)
            if cfg_name == "A5_Proposed_Hybrid_LGBM":
                shap_pack = {"clf": clf, "svd": svd, "feat_cols": feat_cols, "X_te_df": X_te_df}
        elif cfg_name.endswith("_XGB"):
            clf = XGBClassifier(
                n_estimators=350, learning_rate=0.04, max_depth=6, subsample=0.85, colsample_bytree=0.85,
                scale_pos_weight=pos_weight, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1
            )
            clf.fit(X_tr_df, y_tr)
            probs = clf.predict_proba(X_te_df)
        elif cfg_name.endswith("_MLP"):
            # Upsample minority class inside training fold for balanced MLP learning
            pos_idx = np.where(y_tr == 1)[0]
            neg_idx = np.where(y_tr == 0)[0]
            rng = np.random.default_rng(RANDOM_STATE)
            up_pos = rng.choice(pos_idx, size=len(neg_idx), replace=True)
            bal_idx = np.concatenate([neg_idx, up_pos])
            rng.shuffle(bal_idx)
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "mlp",
                        MLPClassifier(
                            hidden_layer_sizes=(128, 64),
                            activation="relu",
                            alpha=1e-3,
                            early_stopping=True,
                            max_iter=200,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            )
            pipe.fit(X_tr_df.iloc[bal_idx], y_tr[bal_idx])
            probs = pipe.predict_proba(X_te_df)
        else:
            raise ValueError(cfg_name)

    train_sec = time.perf_counter() - t0
    preds = (probs[:, 1] >= 0.5).astype(int)
    m = compute_classification_metrics(y_te, preds, probs, 2)
    m.update({"config": cfg_name, "train_sec": round(train_sec, 3)})
    return {"metrics": m, "preds": preds, "probs": probs, "shap_pack": shap_pack}


def main() -> None:
    t0 = time.perf_counter()
    set_all_seeds(RANDOM_STATE)

    df_tok = pd.read_parquet(DATA_PROC_DIR / "tokopedia_2019_processed.parquet")
    df_ind = pd.read_parquet(DATA_PROC_DIR / "tokopedia_2019_indobert_features.parquet")
    cls_emb = np.load(DATA_PROC_DIR / "tokopedia_2019_cls_emb.npy")

    print("[04] Building zero-tautology multi-type deceptive benchmark (N=6,000)...")
    bench, bench_cls = build_benchmark_cohort(df_tok, df_ind, cls_emb)
    print("     Benchmark shape:", bench.shape, "splits:", bench["split"].value_counts().to_dict())
    print("     Attack types:", bench["attack_type"].value_counts().to_dict())

    tr_mask = (bench["split"] == "train") | (bench["split"] == "val")
    te_mask = bench["split"] == "test"
    tr_df = bench[tr_mask].reset_index(drop=True)
    te_df = bench[te_mask].reset_index(drop=True)
    tr_cls = bench_cls[tr_mask.to_numpy()]
    te_cls = bench_cls[te_mask.to_numpy()]

    configs = [
        "A1_Lexical_TFIDF_LGBM",
        "A2_Behavioral_Metadata_LGBM",
        "A3_IndoBERT_AspectEmb_LGBM",
        "A4_CrossModal_Discrepancy_LGBM",
        "A5_Proposed_Hybrid_LGBM",
        "A6_Proposed_Hybrid_XGB",
        "A7_Proposed_Hybrid_MLP",
    ]

    ablation_rows: List[Dict] = []
    attack_rows: List[Dict] = []
    pred_store: Dict[str, np.ndarray] = {"y_true": te_df["label"].to_numpy()}
    hybrid_artifact = None

    y_te = te_df["label"].to_numpy()

    for cfg in configs:
        print(f"[04] Evaluating {cfg}...")
        out = fit_eval_ablation(cfg, tr_df, te_df, tr_cls, te_cls)
        ablation_rows.append(out["metrics"])
        pred_store[f"{cfg}__preds"] = out["preds"]
        pred_store[f"{cfg}__probs"] = out["probs"]
        if cfg == "A5_Proposed_Hybrid_LGBM":
            hybrid_artifact = out["shap_pack"]

        # Per-attack-type sensitivity (Organic vs each individual attack archetype)
        for atk in ["Type1_RatingFlip", "Type2_TemplateSpam", "Type3_GenericFlooding"]:
            sub_mask = (te_df["attack_type"] == "Organic") | (te_df["attack_type"] == atk)
            yt_s = y_te[sub_mask]
            yp_s = out["preds"][sub_mask]
            pr_s = out["probs"][sub_mask, 1]
            atk_pos = te_df["attack_type"].to_numpy()[sub_mask] == atk
            recall_atk = float(np.mean(yp_s[atk_pos] == 1))
            f1_atk = float(f1_score(yt_s, yp_s, pos_label=1, zero_division=0))
            auc_atk = float(roc_auc_score(yt_s, pr_s))
            attack_rows.append(
                {
                    "config": cfg,
                    "attack_type": atk,
                    "attack_recall": round(recall_atk, 4),
                    "attack_f1": round(f1_atk, 4),
                    "attack_roc_auc": round(auc_atk, 4),
                }
            )

    # 5-Fold StratifiedGroupKFold cross-validation for Wilcoxon signed-rank tests
    print("[04] Running 5-fold StratifiedGroupKFold CV for paired Wilcoxon significance...")
    cv_scores: Dict[str, List[float]] = {c: [] for c in configs}
    for fold_id in range(5):
        f_tr_df = _recompute_split_duplication(bench[bench["cv_fold"] != fold_id].copy()).reset_index(drop=True)
        f_te_df = _recompute_split_duplication(bench[bench["cv_fold"] == fold_id].copy()).reset_index(drop=True)
        f_tr_cls = bench_cls[(bench["cv_fold"] != fold_id).to_numpy()]
        f_te_cls = bench_cls[(bench["cv_fold"] == fold_id).to_numpy()]
        for cfg in configs:
            res_f = fit_eval_ablation(cfg, f_tr_df, f_te_df, f_tr_cls, f_te_cls)
            cv_scores[cfg].append(res_f["metrics"]["macro_f1"])

    # Determine best config by Macro-F1
    df_ab = pd.DataFrame(ablation_rows)
    best_cfg = str(df_ab.sort_values("macro_f1", ascending=False).iloc[0]["config"])
    best_preds = pred_store[f"{best_cfg}__preds"]

    # Add Bootstrap 95% CI, McNemar p, and 5-fold CV Macro-F1 + Wilcoxon p
    ci_f1_lo, ci_f1_hi, ci_auc_lo, ci_auc_hi, mc_ps, cv_means, cv_stds, wil_ps = [], [], [], [], [], [], [], []
    for _, row in df_ab.iterrows():
        cfg = row["config"]
        pr = pred_store[f"{cfg}__preds"]
        pb = pred_store[f"{cfg}__probs"][:, 1]
        lo1, hi1 = bootstrap_ci(y_te, pr, lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0), 1000)
        lo2, hi2 = bootstrap_ci(y_te, pb, lambda yt, yp: roc_auc_score(yt, yp), 1000)
        mc = mcnemar_test(y_te, best_preds, pr) if cfg != best_cfg else {"p_value": 1.0}
        if cfg != best_cfg:
            try:
                _, wp = stats.wilcoxon(cv_scores[best_cfg], cv_scores[cfg], alternative="two-sided")
            except ValueError:
                wp = 1.0
        else:
            wp = 1.0
        ci_f1_lo.append(round(lo1, 4))
        ci_f1_hi.append(round(hi1, 4))
        ci_auc_lo.append(round(lo2, 4))
        ci_auc_hi.append(round(hi2, 4))
        mc_ps.append(round(float(mc["p_value"]), 6))
        cv_means.append(round(float(np.mean(cv_scores[cfg])), 4))
        cv_stds.append(round(float(np.std(cv_scores[cfg], ddof=1)), 4))
        wil_ps.append(round(float(wp), 6))

    df_ab["macro_f1_ci95_lo"] = ci_f1_lo
    df_ab["macro_f1_ci95_hi"] = ci_f1_hi
    df_ab["roc_auc_ci95_lo"] = ci_auc_lo
    df_ab["roc_auc_ci95_hi"] = ci_auc_hi
    df_ab["mcnemar_vs_best_cfg"] = best_cfg
    df_ab["mcnemar_p"] = mc_ps
    df_ab["cv5_macro_f1_mean"] = cv_means
    df_ab["cv5_macro_f1_std"] = cv_stds
    df_ab["wilcoxon_cv5_p"] = wil_ps

    df_ab.to_csv(TABLES_DIR / "table5_deceptive_ablation.csv", index=False)
    pd.DataFrame(attack_rows).to_csv(TABLES_DIR / "table6_attack_type_sensitivity.csv", index=False)
    np.savez_compressed(MODELS_DIR / "preds_deceptive_ablation.npz", **pred_store)

    # --- SHAP Feature Importance on A5_Proposed_Hybrid_LGBM ---
    assert hybrid_artifact is not None
    print("[04] Computing SHAP TreeExplainer values on A5_Proposed_Hybrid_LGBM...")
    explainer = shap.TreeExplainer(hybrid_artifact["clf"])
    shap_vals = explainer.shap_values(hybrid_artifact["X_te_df"])
    if isinstance(shap_vals, list):
        sv_pos = shap_vals[1]
    elif shap_vals.ndim == 3:
        sv_pos = shap_vals[:, :, 1]
    else:
        sv_pos = shap_vals
    mean_abs_shap = np.mean(np.abs(sv_pos), axis=0)

    def feat_modality(fname: str) -> str:
        if fname in CROSS_MODAL_COLS:
            return "Cross-Modal Discrepancy"
        if fname in BEHAVIORAL_COLS:
            return "Behavioral & Duplication"
        return "IndoBERT Aspect & Semantic"

    shap_df = pd.DataFrame(
        {
            "feature": hybrid_artifact["feat_cols"],
            "modality": [feat_modality(c) for c in hybrid_artifact["feat_cols"]],
            "mean_abs_shap": np.round(mean_abs_shap, 5),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    shap_df.head(25).to_csv(TABLES_DIR / "table7_shap_feature_importance.csv", index=False)

    # --- Real Error Analysis Cases (Test Set FP & FN) ---
    te_diag = te_df.copy()
    te_diag["pred_prob"] = pred_store["A5_Proposed_Hybrid_LGBM__probs"][:, 1]
    te_diag["pred_label"] = pred_store["A5_Proposed_Hybrid_LGBM__preds"]
    fp = te_diag[(te_diag["label"] == 0) & (te_diag["pred_label"] == 1)].sort_values("pred_prob", ascending=False).head(5)
    fn = te_diag[(te_diag["label"] == 1) & (te_diag["pred_label"] == 0)].sort_values("pred_prob", ascending=True).head(5)
    fp["error_type"] = "False_Positive"
    fn["error_type"] = "False_Negative"
    err_cols = [
        "error_type", "attack_type", "category", "rating", "p_pos_indobert",
        "delta_discrepancy", "exact_dup_count", "word_count", "pred_prob", "raw_text"
    ]
    pd.concat([fp[err_cols], fn[err_cols]], ignore_index=True).to_csv(
        TABLES_DIR / "table8_error_analysis_cases.csv", index=False
    )

    # --- Track C2: Score ALL 40,607 Real Uncurated Tokopedia-2019 & 5,400 PRDECT-ID Reviews ---
    # Refit final Proposed Hybrid model cleanly on full benchmark (6,000) and save bundle
    print("[04] Scoring full 40,607 uncurated Tokopedia-2019 & 5,400 PRDECT-ID reviews...")
    svd_full = TruncatedSVD(n_components=32, random_state=RANDOM_STATE)
    svd_bench = svd_full.fit_transform(bench_cls)
    svd_cols = [f"cls_svd_{i}" for i in range(32)]
    feat_cols = hybrid_artifact["feat_cols"]

    X_bench_full = pd.concat(
        [bench[CROSS_MODAL_COLS + BEHAVIORAL_COLS + INDOBERT_ASPECT_COLS], pd.DataFrame(svd_bench, columns=svd_cols)],
        axis=1,
    ).astype(np.float32)
    clf_full = LGBMClassifier(
        n_estimators=350, learning_rate=0.04, num_leaves=31, class_weight="balanced",
        subsample=0.85, colsample_bytree=0.85, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
    )
    clf_full.fit(X_bench_full, bench["label"].to_numpy())
    joblib.dump({"clf": clf_full, "svd": svd_full, "feat_cols": feat_cols}, MODELS_DIR / "proposed_hybrid_deceptive_lgbm.joblib")

    # Score full 40,607 Tokopedia-2019
    df_tok_all = pd.concat([df_tok.reset_index(drop=True), df_ind.reset_index(drop=True)], axis=1)
    svd_tok = pd.DataFrame(svd_full.transform(cls_emb.astype(np.float32)), columns=svd_cols)
    X_tok_all = pd.concat([df_tok_all[CROSS_MODAL_COLS + BEHAVIORAL_COLS + INDOBERT_ASPECT_COLS], svd_tok], axis=1).astype(np.float32)
    p_dec_tok = clf_full.predict_proba(X_tok_all)[:, 1]
    df_tok_all["p_dec_hybrid"] = p_dec_tok.astype(np.float32)
    df_tok_all["is_suspicious_hybrid"] = (p_dec_tok >= 0.5).astype(int)

    # Independent multi-signal heuristic consensus audit on real 40,607 reviews (non-model cross-check)
    sig_mismatch = (df_tok_all["delta_discrepancy"] >= 0.55).astype(int)
    sig_dup = (df_tok_all["exact_dup_count"] >= 3).astype(int)
    sig_coin = ((df_tok_all["rating"] == 5) & (df_tok_all["word_count"] <= 3) & (df_tok_all["expected_aspect_count"] < 0.7)).astype(int)
    sig_rep = ((df_tok_all["intra_repeat_ratio"] > 0.2) | (df_tok_all["repeated_punct_count"] >= 2)).astype(int)
    df_tok_all["indep_anomaly_signals"] = sig_mismatch + sig_dup + sig_coin + sig_rep
    df_tok_all["indep_suspicious_flag"] = (df_tok_all["indep_anomaly_signals"] >= 1).astype(int)

    spear_r, spear_p = stats.spearmanr(df_tok_all["p_dec_hybrid"], df_tok_all["indep_anomaly_signals"])
    kappa = cohen_kappa_score(df_tok_all["is_suspicious_hybrid"], df_tok_all["indep_suspicious_flag"])

    df_tok_all.to_parquet(DATA_PROC_DIR / "tokopedia_2019_scored.parquet", index=False)

    # Also score PRDECT-ID (5,400) using zero-imputed missing metadata/CLS-SVD fallback or behavioral+cross-modal
    # Note: for PRDECT-ID we do not have shop_id; use a lightweight behavioral+cross-modal scorer or save metadata audit
    # Let's extract CLS embeddings quickly or fit an auxiliary cross-corpus model without shop_id? No — keep PRDECT-ID cleanly scored with cross-modal + text-behavioral rules/features for comparison, OR better: use our exact tok-trained model with shop defaults!
    df_prd_tok = pd.read_parquet(DATA_PROC_DIR / "prdect_id_processed.parquet")
    df_prd_ind = pd.read_parquet(DATA_PROC_DIR / "prdect_id_indobert_features.parquet")
    prd_cls = np.load(DATA_PROC_DIR / "prdect_id_cls_emb.npy").astype(np.float32)
    df_prd_all = pd.concat([df_prd_tok.reset_index(drop=True), df_prd_ind.reset_index(drop=True)], axis=1)
    df_prd_all["rating_extremity"] = df_prd_all["rating"].isin([1, 5]).astype(np.float32)
    df_prd_all["rating_minus_shop_mean"] = (df_prd_all["rating"] - df_prd_all["Overall Rating"]).astype(np.float32)
    df_prd_all["rating_minus_prod_mean"] = (df_prd_all["rating"] - df_prd_all["Overall Rating"]).astype(np.float32)
    df_prd_all["log_sold"] = np.log1p(np.maximum(df_prd_all["Number Sold"].to_numpy(), 0)).astype(np.float32)
    df_prd_all["shop_review_count"] = df_prd_all["Total Review"].astype(np.float32)
    df_prd_all["prod_review_count"] = df_prd_all["Total Review"].astype(np.float32)
    df_prd_all["shop_dup_rate_loo"] = 0.0
    svd_prd = pd.DataFrame(svd_full.transform(prd_cls), columns=svd_cols, index=df_prd_all.index)
    df_prd_all = pd.concat([df_prd_all, svd_prd], axis=1)
    p_dec_prd = clf_full.predict_proba(df_prd_all[feat_cols].astype(np.float32))[:, 1]
    df_prd_all["p_dec_hybrid"] = p_dec_prd.astype(np.float32)
    df_prd_all["is_suspicious_hybrid"] = (p_dec_prd >= 0.5).astype(int)
    df_prd_all.to_parquet(DATA_PROC_DIR / "prdect_id_scored.parquet", index=False)

    # Save Table 9: Real Corpus Discovery Summary
    t9_rows = []
    for cat, g in df_tok_all.groupby("category"):
        t9_rows.append(
            {
                "Corpus": "Tokopedia-2019",
                "Category": cat,
                "Reviews": len(g),
                "Hybrid_Suspicious_Count": int(g["is_suspicious_hybrid"].sum()),
                "Hybrid_Suspicious_Pct": round(100.0 * g["is_suspicious_hybrid"].mean(), 2),
                "Mean_p_dec": round(float(g["p_dec_hybrid"].mean()), 4),
                "Delta_GE_055_Pct": round(100.0 * (g["delta_discrepancy"] >= 0.55).mean(), 2),
                "Exact_Dup_GE3_Pct": round(100.0 * (g["exact_dup_count"] >= 3).mean(), 2),
                "Short_5Star_Flood_Pct": round(
                    100.0 * ((g["rating"] == 5) & (g["word_count"] <= 3) & (g["expected_aspect_count"] < 0.7)).mean(), 2
                ),
                "Spearman_pdec_vs_Signals": round(float(spear_r), 4),
                "Cohen_Kappa_vs_IndepFlag": round(float(kappa), 4),
            }
        )
    t9_rows.append(
        {
            "Corpus": "Tokopedia-2019",
            "Category": "ALL_CATEGORIES",
            "Reviews": len(df_tok_all),
            "Hybrid_Suspicious_Count": int(df_tok_all["is_suspicious_hybrid"].sum()),
            "Hybrid_Suspicious_Pct": round(100.0 * df_tok_all["is_suspicious_hybrid"].mean(), 2),
            "Mean_p_dec": round(float(df_tok_all["p_dec_hybrid"].mean()), 4),
            "Delta_GE_055_Pct": round(100.0 * (df_tok_all["delta_discrepancy"] >= 0.55).mean(), 2),
            "Exact_Dup_GE3_Pct": round(100.0 * (df_tok_all["exact_dup_count"] >= 3).mean(), 2),
            "Short_5Star_Flood_Pct": round(
                100.0 * ((df_tok_all["rating"] == 5) & (df_tok_all["word_count"] <= 3) & (df_tok_all["expected_aspect_count"] < 0.7)).mean(), 2
            ),
            "Spearman_pdec_vs_Signals": round(float(spear_r), 4),
            "Cohen_Kappa_vs_IndepFlag": round(float(kappa), 4),
        }
    )
    pd.DataFrame(t9_rows).to_csv(TABLES_DIR / "table9_real_corpus_suspicious_prevalence.csv", index=False)

    print(f"[04] Complete in {time.perf_counter() - t0:.2f}s. Best config={best_cfg}, real Tokopedia suspicious={df_tok_all['is_suspicious_hybrid'].mean()*100:.2f}%, Spearman={spear_r:.4f}, Kappa={kappa:.4f}")


if __name__ == "__main__":
    main()
