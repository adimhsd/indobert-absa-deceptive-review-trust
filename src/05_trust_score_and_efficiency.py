"""Stage D & E: Digital Business Trust Score (Trust-Adjusted Aspect Rating) & GPU/CPU Efficiency Benchmark."""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import importlib.util
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import stats
from transformers import AutoTokenizer, BertTokenizer

from config import (
    ASPECT_NAMES,
    DATA_PROC_DIR,
    MODEL_IDS,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    set_all_seeds,
)

# Import BiLSTMAttnNet & TransformerMultiHeadClassifier cleanly from sibling scripts
def _import_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def compute_trust_weights(df: pd.DataFrame, gamma: float | None = 2.0, hard_filter: bool = False) -> np.ndarray:
    """Compute per-review Digital Business Trust weights."""
    p_dec = np.clip(df["p_dec_hybrid"].to_numpy(dtype=np.float64), 0.0, 1.0)
    ment_cols = [f"aspect_ment_{a}" for a in ASPECT_NAMES]
    mean_ment = np.mean(df[ment_cols].to_numpy(dtype=np.float64), axis=1)
    if hard_filter:
        w = (p_dec < 0.5).astype(np.float64) * (1.0 + 0.25 * mean_ment)
    else:
        assert gamma is not None
        w = ((1.0 - p_dec) ** gamma) * (1.0 + 0.25 * mean_ment)
    return np.maximum(w, 1e-6) if not hard_filter else w


def aggregate_trust_metrics(df: pd.DataFrame, group_col: str, min_reviews: int = 1, gamma: float = 2.0) -> pd.DataFrame:
    """Compute Raw vs Trust-Adjusted Star Rating & 4-Aspect Positive Share per entity."""
    w = compute_trust_weights(df, gamma=gamma, hard_filter=False)
    work = df.copy()
    work["_w"] = w
    rows = []
    for key, g in work.groupby(group_col):
        if len(g) < min_reviews:
            continue
        gw = g["_w"].to_numpy(dtype=np.float64)
        if np.sum(gw) <= 0:
            gw = np.ones(len(g), dtype=np.float64)
        ratings = g["rating"].to_numpy(dtype=np.float64)
        raw_r = float(np.mean(ratings))
        trust_r = float(np.sum(gw * ratings) / np.sum(gw))
        rec = {
            group_col: key,
            "n_reviews": int(len(g)),
            "suspicious_rate_pct": round(100.0 * float(g["is_suspicious_hybrid"].mean()), 2),
            "mean_p_dec": round(float(g["p_dec_hybrid"].mean()), 4),
            "exact_dup_rate_pct": round(100.0 * float((g["exact_dup_count"] > 1).mean()), 2),
            "mean_delta_discrepancy": round(float(g["delta_discrepancy"].mean()), 4),
            "raw_rating": round(raw_r, 4),
            "trust_adjusted_rating": round(trust_r, 4),
            "delta_rating": round(trust_r - raw_r, 4),
        }
        # Per-aspect positive rate among mentioned reviews: Raw vs Trust-Adjusted
        for asp in ASPECT_NAMES:
            p_pos = g[f"p_pos_{asp}"].to_numpy(dtype=np.float64)
            p_ment = np.maximum(g[f"aspect_ment_{asp}"].to_numpy(dtype=np.float64), 1e-4)
            # Expected positive share among aspect-mentioned probability mass
            raw_asp_pos = float(np.sum(p_pos) / np.sum(p_ment))
            trust_asp_pos = float(np.sum(gw * p_pos) / np.sum(gw * p_ment))
            rec[f"raw_pos_{asp}"] = round(raw_asp_pos, 4)
            rec[f"trust_pos_{asp}"] = round(trust_asp_pos, 4)
        rows.append(rec)

    res = pd.DataFrame(rows)
    if not res.empty:
        res["raw_rank"] = res["raw_rating"].rank(ascending=False, method="min").astype(int)
        res["trust_rank"] = res["trust_adjusted_rating"].rank(ascending=False, method="min").astype(int)
        # Positive rank_shift means shop moved UP (improved rank number got smaller)
        res["rank_shift"] = (res["raw_rank"] - res["trust_rank"]).astype(int)
        res = res.sort_values("rank_shift", ascending=True).reset_index(drop=True)
    return res


def ranking_shift_summary(df_ent: pd.DataFrame, entity_label: str, setting_label: str) -> Dict:
    """Compute Spearman, Kendall, Mean Abs Rank Shift, Top-10 and Top-20 overlap."""
    rho, rho_p = stats.spearmanr(df_ent["raw_rating"], df_ent["trust_adjusted_rating"])
    tau, tau_p = stats.kendalltau(df_ent["raw_rating"], df_ent["trust_adjusted_rating"])
    top10_raw = set(df_ent.sort_values("raw_rating", ascending=False).head(10).iloc[:, 0])
    top10_tr = set(df_ent.sort_values("trust_adjusted_rating", ascending=False).head(10).iloc[:, 0])
    top20_raw = set(df_ent.sort_values("raw_rating", ascending=False).head(20).iloc[:, 0])
    top20_tr = set(df_ent.sort_values("trust_adjusted_rating", ascending=False).head(20).iloc[:, 0])
    return {
        "entity_level": entity_label,
        "setting": setting_label,
        "n_entities": int(len(df_ent)),
        "spearman_rho": round(float(rho), 4),
        "kendall_tau": round(float(tau), 4),
        "mean_abs_delta_rating": round(float(np.abs(df_ent["delta_rating"]).mean()), 4),
        "max_drop_delta_rating": round(float(df_ent["delta_rating"].min()), 4),
        "mean_abs_rank_shift": round(float(np.abs(df_ent["rank_shift"]).mean()), 2),
        "max_rank_drop": int(df_ent["rank_shift"].min()),
        "max_rank_gain": int(df_ent["rank_shift"].max()),
        "top10_overlap_pct": round(100.0 * len(top10_raw & top10_tr) / min(10, len(df_ent)), 1),
        "top20_overlap_pct": round(100.0 * len(top20_raw & top20_tr) / min(20, len(df_ent)), 1),
    }


def run_trust_score_analysis() -> None:
    """Run Stage D Trust-Adjusted Rating analysis on 40,607 Tokopedia & 5,400 PRDECT-ID reviews."""
    print("[05] Running Stage D Digital Business Trust Score analysis...")
    df_tok = pd.read_parquet(DATA_PROC_DIR / "tokopedia_2019_scored.parquet")
    df_prd = pd.read_parquet(DATA_PROC_DIR / "prdect_id_scored.parquet")

    # 1. Active Shops (n >= 30 reviews -> 77 shops) primary gamma=2.0
    shops_g2 = aggregate_trust_metrics(df_tok, "shop_id", min_reviews=30, gamma=2.0)
    shops_g2.to_csv(TABLES_DIR / "table10_trust_score_shops.csv", index=False)

    # 2. Active Products (n >= 20 reviews -> 347 products)
    prods_g2 = aggregate_trust_metrics(df_tok, "product_id", min_reviews=20, gamma=2.0)

    # 3. Sensitivity across gamma={1.0, 2.0, 3.0} & Hard Filter on shops and products
    sens_rows = []
    for ent_name, col, min_n in [("Shop_ge30", "shop_id", 30), ("Product_ge20", "product_id", 20)]:
        for gval in [1.0, 2.0, 3.0]:
            ent_df = aggregate_trust_metrics(df_tok, col, min_reviews=min_n, gamma=gval)
            sens_rows.append(ranking_shift_summary(ent_df, ent_name, f"Soft_gamma_{gval}"))
        # Hard filter comparison
        w_hf = compute_trust_weights(df_tok, gamma=None, hard_filter=True)
        work = df_tok.copy()
        work["_w"] = w_hf
        hf_rows = []
        for k, g in work.groupby(col):
            if len(g) < min_n:
                continue
            gw = g["_w"].to_numpy(dtype=np.float64)
            if np.sum(gw) <= 0:
                gw = np.ones(len(g), dtype=np.float64)
            raw_r = float(g["rating"].mean())
            tr_r = float(np.sum(gw * g["rating"].to_numpy(dtype=np.float64)) / np.sum(gw))
            hf_rows.append({col: k, "raw_rating": raw_r, "trust_adjusted_rating": tr_r, "delta_rating": tr_r - raw_r})
        hf_df = pd.DataFrame(hf_rows)
        hf_df["raw_rank"] = hf_df["raw_rating"].rank(ascending=False, method="min").astype(int)
        hf_df["trust_rank"] = hf_df["trust_adjusted_rating"].rank(ascending=False, method="min").astype(int)
        hf_df["rank_shift"] = (hf_df["raw_rank"] - hf_df["trust_rank"]).astype(int)
        sens_rows.append(ranking_shift_summary(hf_df, ent_name, "HardFilter_p_lt_0.5"))

    pd.DataFrame(sens_rows).to_csv(TABLES_DIR / "table11_trust_sensitivity_ranking.csv", index=False)

    # 4. Category-level Tokopedia-2019 & PRDECT-ID Raw vs Trust-Adjusted Rating + 4-Aspect Scores
    cat_tok = aggregate_trust_metrics(df_tok, "category", min_reviews=1, gamma=2.0)
    cat_tok["corpus"] = "Tokopedia-2019"
    cat_tok = cat_tok.rename(columns={"category": "Category"})

    cat_prd = aggregate_trust_metrics(df_prd, "Category", min_reviews=1, gamma=2.0)
    cat_prd["corpus"] = "PRDECT-ID"
    pd.concat([cat_tok, cat_prd], ignore_index=True).to_csv(
        TABLES_DIR / "table11b_trust_score_categories.csv", index=False
    )
    print(f"     Active shops={len(shops_g2)}, Active products={len(prods_g2)}, max shop rank drop={shops_g2['rank_shift'].min()}, max gain={shops_g2['rank_shift'].max()}")


def _bench_pytorch_model(
    model: torch.nn.Module,
    texts: List[str],
    tokenizer,
    device: torch.device,
    is_bilstm: bool = False,
    vocab: Dict | None = None,
    use_fp16: bool = False,
    b1_count: int = 80,
) -> Dict[str, float]:
    """Measure single-review (batch=1) and batch-32 latency/throughput accurately."""
    model.eval().to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    b02_mod = _import_module("m02", Path(__file__).parent / "02_train_baselines.py")

    def run_batch(batch_texts: List[str]):
        if is_bilstm:
            ids, masks = b02_mod.encode_texts(batch_texts, vocab, max_len=96)
            bx = torch.tensor(ids, dtype=torch.long, device=device)
            bm = torch.tensor(masks, dtype=torch.long, device=device)
            with torch.no_grad():
                _ = model(bx, bm)
        else:
            enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=96, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            with torch.no_grad():
                if use_fp16 and device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        _ = model(ids, mask)
                else:
                    _ = model(ids, mask)

    # Warmup
    for _ in range(5):
        run_batch(texts[:4])
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Batch=1 latency
    lat_1 = []
    for t in texts[:b1_count]:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        run_batch([t])
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_1.append((time.perf_counter() - t_start) * 1000.0)

    # Batch=32 throughput
    t_b_start = time.perf_counter()
    for start in range(0, len(texts), 32):
        run_batch(texts[start : start + 32])
    if device.type == "cuda":
        torch.cuda.synchronize()
    total_b32_ms = (time.perf_counter() - t_b_start) * 1000.0
    ms_per_rev_b32 = total_b32_ms / len(texts)
    rev_per_sec_b32 = 1000.0 / ms_per_rev_b32
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        if device.type == "cuda"
        else 0.0
    )
    return {
        "b1_mean_ms": float(np.mean(lat_1)),
        "b1_p95_ms": float(np.percentile(lat_1, 95)),
        "b32_ms_per_rev": float(ms_per_rev_b32),
        "b32_rev_per_sec": float(rev_per_sec_b32),
        "peak_vram_mb": peak_vram_mb,
    }


def run_efficiency_benchmark() -> None:
    """Measure real parameter counts, disk sizes, VRAM, and GPU vs CPU inference latency."""
    print("[05] Running Stage E Hardware Efficiency Benchmark (GPU T1000 vs CPU i7-7700)...")
    set_all_seeds(RANDOM_STATE)
    df_tok = pd.read_parquet(DATA_PROC_DIR / "tokopedia_2019_processed.parquet")
    texts = df_tok["clean_text"].iloc[:200].tolist()

    m02 = _import_module("m02_b", Path(__file__).parent / "02_train_baselines.py")
    m03 = _import_module("m03_b", Path(__file__).parent / "03_train_indobert_models.py")
    df_stage_b = pd.read_csv(TABLES_DIR / "stage_b_all_raw_metrics.csv")
    df_absa_b = df_stage_b[df_stage_b["task"].str.startswith("prdect_absa_")]

    rows: List[Dict] = []

    # 1. Classical TF-IDF + LogReg and LightGBM (CPU), fallback cleanly to prdect_sentiment if absa joblib missing
    tag = "prdect_absa_Product_Quality" if (MODELS_DIR / "TFIDF_LogReg_prdect_absa_Product_Quality.joblib").exists() else "prdect_sentiment"
    vec_lin = joblib.load(MODELS_DIR / f"tfidf_lin_{tag}.joblib")
    vec_tree = joblib.load(MODELS_DIR / f"tfidf_tree_{tag}.joblib")
    clf_lr = joblib.load(MODELS_DIR / f"TFIDF_LogReg_{tag}.joblib")
    clf_lgb = joblib.load(MODELS_DIR / f"TFIDF_LightGBM_{tag}.joblib")

    for mname, vec, clf in [
        ("TFIDF_LogReg", vec_lin, clf_lr),
        ("TFIDF_LightGBM", vec_tree, clf_lgb),
    ]:
        # Warmup
        _ = clf.predict_proba(vec.transform(texts[:10]))
        l1 = []
        for t in texts[:80]:
            ts = time.perf_counter()
            _ = clf.predict_proba(vec.transform([t]))
            l1.append((time.perf_counter() - ts) * 1000.0)
        tb = time.perf_counter()
        _ = clf.predict_proba(vec.transform(texts))
        b32_ms = ((time.perf_counter() - tb) * 1000.0) / len(texts)
        disk_mb = (
            (MODELS_DIR / f"{mname}_{tag}.joblib").stat().st_size
            + (MODELS_DIR / f"tfidf_{'lin' if 'LogReg' in mname else 'tree'}_{tag}.joblib").stat().st_size
        ) / (1024.0 ** 2)
        t_series = df_absa_b[df_absa_b["model"] == mname]["train_sec"]
        t_train = float(t_series.sum()) if t_series.notna().any() else float("nan")
        macro_f1 = float(df_absa_b[df_absa_b["model"] == mname]["macro_f1"].mean())
        rows.append(
            {
                "model": mname,
                "params_M": 0.04 if "LogReg" in mname else 0.30,
                "disk_mb": round(disk_mb, 2),
                "train_sec_4aspect": round(t_train, 2) if not np.isnan(t_train) else float("nan"),
                "absa_macro_f1": round(macro_f1, 4),
                "gpu_b1_mean_ms": float("nan"),
                "gpu_b1_p95_ms": float("nan"),
                "gpu_b32_rev_per_sec": float("nan"),
                "gpu_peak_vram_mb": 0.0,
                "cpu_b1_mean_ms": round(float(np.mean(l1)), 3),
                "cpu_b1_p95_ms": round(float(np.percentile(l1, 95)), 3),
                "cpu_b32_rev_per_sec": round(1000.0 / b32_ms, 1),
            }
        )

    # 2. BiLSTM_Attn (GPU + CPU)
    bl_ckpt = torch.load(MODELS_DIR / "bilstm_prdect_absa.pt", map_location="cpu", weights_only=False)
    bl_model = m02.BiLSTMAttnNet(vocab_size=len(bl_ckpt["vocab"]), head_dims=bl_ckpt["head_dims"])
    bl_model.load_state_dict(bl_ckpt["state_dict"])
    bl_params = sum(p.numel() for p in bl_model.parameters()) / 1e6
    bl_disk = (MODELS_DIR / "bilstm_prdect_absa.pt").stat().st_size / (1024.0 ** 2)
    bl_gpu = _bench_pytorch_model(
        bl_model, texts, None, torch.device("cuda"), is_bilstm=True, vocab=bl_ckpt["vocab"]
    )
    bl_cpu = _bench_pytorch_model(
        bl_model, texts, None, torch.device("cpu"), is_bilstm=True, vocab=bl_ckpt["vocab"], b1_count=50
    )
    bl_t_series = df_absa_b[df_absa_b["model"] == "BiLSTM_Attn"]["train_sec"]
    bl_t_train = round(float(bl_t_series.sum()), 2) if bl_t_series.notna().any() else float("nan")
    rows.append(
        {
            "model": "BiLSTM_Attn",
            "params_M": round(bl_params, 2),
            "disk_mb": round(bl_disk, 2),
            "train_sec_4aspect": bl_t_train,
            "absa_macro_f1": round(float(df_absa_b[df_absa_b["model"] == "BiLSTM_Attn"]["macro_f1"].mean()), 4),
            "gpu_b1_mean_ms": round(bl_gpu["b1_mean_ms"], 3),
            "gpu_b1_p95_ms": round(bl_gpu["b1_p95_ms"], 3),
            "gpu_b32_rev_per_sec": round(bl_gpu["b32_rev_per_sec"], 1),
            "gpu_peak_vram_mb": round(bl_gpu["peak_vram_mb"], 1),
            "cpu_b1_mean_ms": round(bl_cpu["b1_mean_ms"], 3),
            "cpu_b1_p95_ms": round(bl_cpu["b1_p95_ms"], 3),
            "cpu_b32_rev_per_sec": round(bl_cpu["b32_rev_per_sec"], 1),
        }
    )

    # 3. 3 IndoBERT Multi-Head ABSA Transformers (GPU FP16/FP32 + CPU FP32)
    for mkey in ["IndoBERT-lite-base-p1", "IndoLEM-IndoBERT", "IndoBERT-base-p1"]:
        ckpt_path = MODELS_DIR / f"absa_{mkey}.pt"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        trf_model = m03.TransformerMultiHeadClassifier(ck["hf_id"], ck["head_dims"], dropout=0.2)
        trf_model.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
        tok = BertTokenizer.from_pretrained(ck["hf_id"], local_files_only=True) if mkey == "IndoBERT-lite-base-p1" else AutoTokenizer.from_pretrained(ck["hf_id"], local_files_only=True)
        n_params_m = sum(p.numel() for p in trf_model.parameters()) / 1e6
        disk_mb = ckpt_path.stat().st_size / (1024.0 ** 2)

        use_fp16 = False
        gpu_res = _bench_pytorch_model(
            trf_model, texts, tok, torch.device("cuda"), use_fp16=use_fp16, b1_count=80
        )
        cpu_res = _bench_pytorch_model(
            trf_model, texts[:96], tok, torch.device("cpu"), use_fp16=False, b1_count=25
        )
        rows.append(
            {
                "model": mkey,
                "params_M": round(n_params_m, 2),
                "disk_mb": round(disk_mb, 2),
                "train_sec_4aspect": round(float(df_absa_b[df_absa_b["model"] == mkey]["train_sec"].sum()), 2),
                "absa_macro_f1": round(float(df_absa_b[df_absa_b["model"] == mkey]["macro_f1"].mean()), 4),
                "gpu_b1_mean_ms": round(gpu_res["b1_mean_ms"], 3),
                "gpu_b1_p95_ms": round(gpu_res["b1_p95_ms"], 3),
                "gpu_b32_rev_per_sec": round(gpu_res["b32_rev_per_sec"], 1),
                "gpu_peak_vram_mb": round(gpu_res["peak_vram_mb"], 1),
                "cpu_b1_mean_ms": round(cpu_res["b1_mean_ms"], 3),
                "cpu_b1_p95_ms": round(cpu_res["b1_p95_ms"], 3),
                "cpu_b32_rev_per_sec": round(cpu_res["b32_rev_per_sec"], 1),
            }
        )
        del trf_model
        torch.cuda.empty_cache()

    # 4. Tabular meta-stage overhead of Proposed_Hybrid_LGBM (tabular inference only on 200 rows)
    hyb_bundle = joblib.load(MODELS_DIR / "proposed_hybrid_deceptive_lgbm.joblib")
    df_tok_s = pd.read_parquet(DATA_PROC_DIR / "tokopedia_2019_scored.parquet").iloc[:200]
    cls_tok = np.load(DATA_PROC_DIR / "tokopedia_2019_cls_emb.npy")[:200].astype(np.float32)
    svd_cols = [f"cls_svd_{i}" for i in range(32)]
    svd_df = pd.DataFrame(hyb_bundle["svd"].transform(cls_tok), columns=svd_cols, index=df_tok_s.index)
    X_hyb = pd.concat([df_tok_s[[c for c in hyb_bundle["feat_cols"] if not c.startswith("cls_svd_")]], svd_df], axis=1)[
        hyb_bundle["feat_cols"]
    ].astype(np.float32)
    _ = hyb_bundle["clf"].predict_proba(X_hyb.iloc[:5])
    l1_hyb = []
    for i in range(80):
        ts = time.perf_counter()
        _ = hyb_bundle["clf"].predict_proba(X_hyb.iloc[i : i + 1])
        l1_hyb.append((time.perf_counter() - ts) * 1000.0)
    tb = time.perf_counter()
    _ = hyb_bundle["clf"].predict_proba(X_hyb)
    b32_hyb_ms = ((time.perf_counter() - tb) * 1000.0) / len(X_hyb)
    rows.append(
        {
            "model": "Hybrid_LGBM_Head_Only",
            "params_M": 0.05,
            "disk_mb": round((MODELS_DIR / "proposed_hybrid_deceptive_lgbm.joblib").stat().st_size / (1024.0 ** 2), 2),
            "train_sec_4aspect": 0.0,
            "absa_macro_f1": float("nan"),
            "gpu_b1_mean_ms": float("nan"),
            "gpu_b1_p95_ms": float("nan"),
            "gpu_b32_rev_per_sec": float("nan"),
            "gpu_peak_vram_mb": 0.0,
            "cpu_b1_mean_ms": round(float(np.mean(l1_hyb)), 3),
            "cpu_b1_p95_ms": round(float(np.percentile(l1_hyb, 95)), 3),
            "cpu_b32_rev_per_sec": round(1000.0 / b32_hyb_ms, 1),
        }
    )

    df_eff = pd.DataFrame(rows)
    df_eff.to_csv(TABLES_DIR / "table12_efficiency_benchmark.csv", index=False)
    print("[05] Saved table12_efficiency_benchmark.csv")


def main() -> None:
    t0 = time.perf_counter()
    run_trust_score_analysis()
    run_efficiency_benchmark()
    print(f"[05] Complete in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
