"""Stage B (Part 1): Classical ML (5 models) and BiLSTM+Attention baselines on text-only tasks."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from config import (
    ASPECT_NAMES,
    DATA_PROC_DIR,
    HOASA_ASPECTS,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    compute_classification_metrics,
    set_all_seeds,
)


def build_tfidf_union(max_word: int = 20000, max_char: int = 20000) -> FeatureUnion:
    """Create combined word (1-2) and char_wb (3-5) TF-IDF vectorizer."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_word,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=max_char,
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def make_classical_model(model_name: str, n_classes: int, compact: bool = False):
    """Instantiate one classical ML classifier with balanced/reproducible settings."""
    n_est_rf = 150 if compact else 250
    n_est_boost = 150 if compact else 300
    lr_boost = 0.08 if compact else 0.05
    max_d_xgb = 5 if compact else 6
    if model_name == "TFIDF_LogReg":
        return LogisticRegression(
            C=2.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
    if model_name == "TFIDF_LinearSVC":
        return CalibratedClassifierCV(
            LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE),
            cv=3,
            method="sigmoid",
        )
    if model_name == "TFIDF_RandomForest":
        return RandomForestClassifier(
            n_estimators=n_est_rf,
            max_depth=35 if compact else None,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if model_name == "TFIDF_LightGBM":
        return LGBMClassifier(
            n_estimators=n_est_boost,
            learning_rate=lr_boost,
            num_leaves=31,
            max_depth=5 if compact else -1,
            class_weight="balanced",
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
    if model_name == "TFIDF_XGBoost":
        if n_classes == 2:
            return XGBClassifier(
                n_estimators=n_est_boost,
                learning_rate=lr_boost,
                max_depth=max_d_xgb,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        return XGBClassifier(
            n_estimators=n_est_boost,
            learning_rate=lr_boost,
            max_depth=max_d_xgb,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown classical model: {model_name}")


def _xgb_sample_weights(y: np.ndarray) -> np.ndarray:
    """Compute balanced sample weights for XGBoost multi-class/binary."""
    classes, counts = np.unique(y, return_counts=True)
    total = len(y)
    w_map = {c: total / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
    return np.array([w_map[yi] for yi in y], dtype=np.float32)


class BiLSTMAttnNet(nn.Module):
    """Bidirectional LSTM with additive attention pooling supporting 1 or M parallel heads."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        head_dims: List[int] = [2],
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        feat_dim = hidden_dim * 2
        self.attn_proj = nn.Linear(feat_dim, 1)
        self.rep_drop = nn.Dropout(dropout)
        self.heads = nn.ModuleList([nn.Linear(feat_dim, c) for c in head_dims])

    def forward(self, input_ids: torch.Tensor, mask: torch.Tensor) -> List[torch.Tensor]:
        emb = self.emb_drop(self.embedding(input_ids))
        seq_out, _ = self.lstm(emb)  # (B, L, 2H)
        scores = self.attn_proj(torch.tanh(seq_out)).squeeze(-1)
        scores = scores.masked_fill(mask == 0, -1e4)
        alpha = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = torch.sum(seq_out * alpha, dim=1)
        pooled = self.rep_drop(pooled)
        return [head(pooled) for head in self.heads]


def build_vocab(texts: List[str], min_freq: int = 2, max_vocab: int = 20000) -> Dict[str, int]:
    """Build word vocabulary strictly on training texts."""
    counts: Dict[str, int] = {}
    for t in texts:
        for w in str(t).split():
            counts[w] = counts.get(w, 0) + 1
    vocab = {"<PAD>": 0, "<UNK>": 1}
    sorted_words = sorted(
        [(w, c) for w, c in counts.items() if c >= min_freq],
        key=lambda x: (-x[1], x[0]),
    )[: max_vocab - 2]
    for w, _ in sorted_words:
        vocab[w] = len(vocab)
    return vocab


def encode_texts(texts: List[str], vocab: Dict[str, int], max_len: int = 96) -> Tuple[np.ndarray, np.ndarray]:
    """Encode clean texts into padded integer token IDs and attention masks."""
    n = len(texts)
    ids = np.zeros((n, max_len), dtype=np.int64)
    masks = np.zeros((n, max_len), dtype=np.int64)
    unk = vocab["<UNK>"]
    for i, t in enumerate(texts):
        toks = str(t).split()[:max_len]
        if not toks:
            masks[i, 0] = 1
            continue
        for j, w in enumerate(toks):
            ids[i, j] = vocab.get(w, unk)
            masks[i, j] = 1
    return ids, masks


def train_eval_bilstm(
    task_name: str,
    tr_texts: List[str],
    va_texts: List[str],
    te_texts: List[str],
    tr_y: np.ndarray,
    va_y: np.ndarray,
    te_y: np.ndarray,
    head_dims: List[int],
    oov_te_texts: List[str] | None = None,
    epochs: int = 15,
    batch_size: int = 64,
    save_artifact: bool = False,
) -> Dict:
    """Train multi-head or single-head BiLSTM+Attention and return predictions + timing."""
    set_all_seeds(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = build_vocab(tr_texts)
    tr_ids, tr_m = encode_texts(tr_texts, vocab)
    va_ids, va_m = encode_texts(va_texts, vocab)
    te_ids, te_m = encode_texts(te_texts, vocab)

    if tr_y.ndim == 1:
        tr_y_2d = tr_y[:, None]
        va_y_2d = va_y[:, None]
        te_y_2d = te_y[:, None]
    else:
        tr_y_2d, va_y_2d, te_y_2d = tr_y, va_y, te_y

    tr_ds = TensorDataset(
        torch.tensor(tr_ids, dtype=torch.long),
        torch.tensor(tr_m, dtype=torch.long),
        torch.tensor(tr_y_2d, dtype=torch.long),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    model = BiLSTMAttnNet(vocab_size=len(vocab), head_dims=head_dims).to(device)
    losses = []
    for h_idx, c in enumerate(head_dims):
        y_col = tr_y_2d[:, h_idx]
        cls_cnts = np.bincount(y_col, minlength=c).astype(np.float32)
        cls_cnts = np.where(cls_cnts == 0, 1.0, cls_cnts)
        w = len(y_col) / (c * cls_cnts)
        w = np.clip(w, 0.2, 8.0)
        losses.append(nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device)))

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    best_val_f1 = -1.0
    best_state = None

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        for bx, bm, by in tr_loader:
            bx, bm, by = bx.to(device), bm.to(device), by.to(device)
            opt.zero_grad()
            outs = model(bx, bm)
            loss = sum(losses[h](outs[h], by[:, h]) for h in range(len(head_dims))) / len(head_dims)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Validation Macro-F1 across heads
        va_probs = _predict_bilstm(model, va_ids, va_m, device)
        f1s = []
        for h_idx, c in enumerate(head_dims):
            preds = np.argmax(va_probs[h_idx], axis=1)
            f1s.append(compute_classification_metrics(va_y_2d[:, h_idx], preds, va_probs[h_idx], c)["macro_f1"])
        mean_val_f1 = float(np.mean(f1s))
        if mean_val_f1 > best_val_f1:
            best_val_f1 = mean_val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_sec = time.perf_counter() - t0

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    te_probs = _predict_bilstm(model, te_ids, te_m, device)
    te_preds = [np.argmax(p, axis=1) for p in te_probs]

    oov_probs, oov_preds = None, None
    if oov_te_texts is not None:
        oov_ids, oov_m = encode_texts(oov_te_texts, vocab)
        oov_probs = _predict_bilstm(model, oov_ids, oov_m, device)
        oov_preds = [np.argmax(p, axis=1) for p in oov_probs]

    if save_artifact:
        torch.save(
            {
                "state_dict": best_state,
                "vocab": vocab,
                "head_dims": head_dims,
                "max_len": 96,
            },
            MODELS_DIR / f"bilstm_{task_name}.pt",
        )

    return {
        "probs": te_probs,
        "preds": te_preds,
        "oov_probs": oov_probs,
        "oov_preds": oov_preds,
        "train_sec": train_sec,
        "val_macro_f1": best_val_f1,
    }


@torch.no_grad()
def _predict_bilstm(
    model: BiLSTMAttnNet, ids: np.ndarray, masks: np.ndarray, device: torch.device, batch_size: int = 128
) -> List[np.ndarray]:
    model.eval()
    all_logits: List[List[np.ndarray]] = [[] for _ in model.heads]
    for start in range(0, len(ids), batch_size):
        end = min(start + batch_size, len(ids))
        bx = torch.tensor(ids[start:end], dtype=torch.long, device=device)
        bm = torch.tensor(masks[start:end], dtype=torch.long, device=device)
        outs = model(bx, bm)
        for h_idx, lo in enumerate(outs):
            pr = torch.softmax(lo, dim=-1).cpu().numpy()
            all_logits[h_idx].append(pr)
    return [np.vstack(chunks) for chunks in all_logits]


def run_classical_single_task(
    task_label: str,
    tr_texts: List[str],
    te_texts: List[str],
    tr_y: np.ndarray,
    te_y: np.ndarray,
    n_classes: int,
    oov_te_texts: List[str] | None = None,
    save_models: bool = False,
    compact_trees: bool = False,
) -> Tuple[List[Dict], Dict]:
    """Fit 5 classical TF-IDF baselines on a single classification task."""
    rows: List[Dict] = []
    pred_store: Dict[str, np.ndarray] = {}

    # Vectorizer 1: 40k union for linear models; Vectorizer 2: compact (3k) or standard (10k) for tree models
    t_vec_lin = build_tfidf_union(20000, 20000)
    X_tr_lin = t_vec_lin.fit_transform(tr_texts)
    X_te_lin = t_vec_lin.transform(te_texts)
    X_oov_lin = t_vec_lin.transform(oov_te_texts) if oov_te_texts is not None else None

    tree_feats = 1500 if compact_trees else 5000
    t_vec_tree = build_tfidf_union(tree_feats, tree_feats)
    X_tr_tree = t_vec_tree.fit_transform(tr_texts)
    X_te_tree = t_vec_tree.transform(te_texts)
    X_oov_tree = t_vec_tree.transform(oov_te_texts) if oov_te_texts is not None else None

    if save_models:
        joblib.dump(t_vec_lin, MODELS_DIR / f"tfidf_lin_{task_label}.joblib")
        joblib.dump(t_vec_tree, MODELS_DIR / f"tfidf_tree_{task_label}.joblib")

    models = [
        ("TFIDF_LogReg", True),
        ("TFIDF_LinearSVC", True),
        ("TFIDF_RandomForest", False),
        ("TFIDF_LightGBM", False),
        ("TFIDF_XGBoost", False),
    ]

    for mname, is_lin in models:
        X_tr = X_tr_lin if is_lin else X_tr_tree
        X_te = X_te_lin if is_lin else X_te_tree
        X_oov = X_oov_lin if is_lin else X_oov_tree

        clf = make_classical_model(mname, n_classes, compact=compact_trees)
        t0 = time.perf_counter()
        if mname == "TFIDF_XGBoost":
            sw = _xgb_sample_weights(tr_y)
            clf.fit(X_tr, tr_y, sample_weight=sw)
        else:
            clf.fit(X_tr, tr_y)
        train_sec = time.perf_counter() - t0

        probs = clf.predict_proba(X_te)
        preds = np.argmax(probs, axis=1)
        metrics = compute_classification_metrics(te_y, preds, probs, n_classes)
        metrics.update({"task": task_label, "model": mname, "train_sec": round(train_sec, 3)})

        if X_oov is not None:
            oov_probs = clf.predict_proba(X_oov)
            oov_preds = np.argmax(oov_probs, axis=1)
            oov_m = compute_classification_metrics(te_y, oov_preds, oov_probs, n_classes)
            metrics["oov_macro_f1"] = oov_m["macro_f1"]
            pred_store[f"{mname}__oov_preds"] = oov_preds
            pred_store[f"{mname}__oov_probs"] = oov_probs

        rows.append(metrics)
        pred_store[f"{mname}__preds"] = preds
        pred_store[f"{mname}__probs"] = probs

        if save_models and mname in ("TFIDF_LogReg", "TFIDF_LightGBM"):
            joblib.dump(clf, MODELS_DIR / f"{mname}_{task_label}.joblib")

    return rows, pred_store


def main() -> None:
    t_start = time.perf_counter()
    set_all_seeds(RANDOM_STATE)

    df_p = pd.read_parquet(DATA_PROC_DIR / "prdect_id_processed.parquet")
    df_h = pd.read_parquet(DATA_PROC_DIR / "hoasa_processed.parquet")

    p_tr = df_p[df_p["split"] == "train"].reset_index(drop=True)
    p_va = df_p[df_p["split"] == "val"].reset_index(drop=True)
    p_te = df_p[df_p["split"] == "test"].reset_index(drop=True)

    tr_txt = p_tr["clean_text"].tolist()
    va_txt = p_va["clean_text"].tolist()
    te_txt = p_te["clean_text"].tolist()
    te_oov_txt = p_te["clean_text_oov_masked"].tolist()

    all_rows: List[Dict] = []

    baseline_models = [
        "TFIDF_LogReg",
        "TFIDF_LinearSVC",
        "TFIDF_RandomForest",
        "TFIDF_LightGBM",
        "TFIDF_XGBoost",
        "BiLSTM_Attn",
    ]

    def metrics_from_single_npz(npz_path: Path, task_label: str, n_classes: int) -> List[Dict]:
        npz = np.load(npz_path)
        yt = npz["y_true"]
        out_rows = []
        for mname in baseline_models:
            preds = npz[f"{mname}__preds"]
            probs = npz[f"{mname}__probs"]
            m = compute_classification_metrics(yt, preds, probs, n_classes)
            m.update({"task": task_label, "model": mname, "train_sec": float("nan")})
            out_rows.append(m)
        return out_rows

    def metrics_from_multi_npz(npz_path: Path, prefix: str, aspects: List[str], has_oov: bool = False) -> List[Dict]:
        npz = np.load(npz_path)
        out_rows = []
        for asp in aspects:
            yt = npz[f"{asp}__y_true"]
            for mname in baseline_models:
                preds = npz[f"{asp}__{mname}__preds"]
                probs = npz[f"{asp}__{mname}__probs"]
                m = compute_classification_metrics(yt, preds, probs, 3)
                m.update({"task": f"{prefix}_{asp}", "model": mname, "train_sec": float("nan")})
                if has_oov and f"{asp}__{mname}__oov_preds" in npz:
                    opreds = npz[f"{asp}__{mname}__oov_preds"]
                    oprobs = npz[f"{asp}__{mname}__oov_probs"]
                    m["oov_macro_f1"] = compute_classification_metrics(yt, opreds, oprobs, 3)["macro_f1"]
                out_rows.append(m)
        return out_rows

    # 1. PRDECT-ID Gold Sentiment (2-class)
    sent_npz = MODELS_DIR / "preds_baselines_prdect_sentiment.npz"
    if sent_npz.exists():
        print("[02] Resuming PRDECT-ID Gold Sentiment metrics from saved .npz...")
        all_rows.extend(metrics_from_single_npz(sent_npz, "prdect_sentiment", 2))
    else:
        print("[02] Training baselines on PRDECT-ID Gold Sentiment...")
        y_tr_s = p_tr["sentiment_label"].to_numpy()
        y_va_s = p_va["sentiment_label"].to_numpy()
        y_te_s = p_te["sentiment_label"].to_numpy()
        rows_s, store_s = run_classical_single_task(
            "prdect_sentiment", tr_txt, te_txt, y_tr_s, y_te_s, 2, save_models=True
        )
        bl_s = train_eval_bilstm(
            "prdect_sentiment", tr_txt, va_txt, te_txt, y_tr_s, y_va_s, y_te_s, [2], save_artifact=True
        )
        m_bl_s = compute_classification_metrics(y_te_s, bl_s["preds"][0], bl_s["probs"][0], 2)
        m_bl_s.update({"task": "prdect_sentiment", "model": "BiLSTM_Attn", "train_sec": round(bl_s["train_sec"], 3)})
        rows_s.append(m_bl_s)
        store_s["BiLSTM_Attn__preds"] = bl_s["preds"][0]
        store_s["BiLSTM_Attn__probs"] = bl_s["probs"][0]
        store_s["y_true"] = y_te_s
        np.savez_compressed(sent_npz, **store_s)
        all_rows.extend(rows_s)

    # 2. PRDECT-ID Gold Emotion (5-class)
    emo_npz = MODELS_DIR / "preds_baselines_prdect_emotion.npz"
    if emo_npz.exists():
        print("[02] Resuming PRDECT-ID Gold Emotion metrics from saved .npz...")
        all_rows.extend(metrics_from_single_npz(emo_npz, "prdect_emotion", 5))
    else:
        print("[02] Training baselines on PRDECT-ID Gold Emotion...")
        y_tr_e = p_tr["emotion_label"].to_numpy()
        y_va_e = p_va["emotion_label"].to_numpy()
        y_te_e = p_te["emotion_label"].to_numpy()
        rows_e, store_e = run_classical_single_task(
            "prdect_emotion", tr_txt, te_txt, y_tr_e, y_te_e, 5, save_models=False
        )
        bl_e = train_eval_bilstm(
            "prdect_emotion", tr_txt, va_txt, te_txt, y_tr_e, y_va_e, y_te_e, [5], save_artifact=False
        )
        m_bl_e = compute_classification_metrics(y_te_e, bl_e["preds"][0], bl_e["probs"][0], 5)
        m_bl_e.update({"task": "prdect_emotion", "model": "BiLSTM_Attn", "train_sec": round(bl_e["train_sec"], 3)})
        rows_e.append(m_bl_e)
        store_e["BiLSTM_Attn__preds"] = bl_e["preds"][0]
        store_e["BiLSTM_Attn__probs"] = bl_e["probs"][0]
        store_e["y_true"] = y_te_e
        np.savez_compressed(emo_npz, **store_e)
        all_rows.extend(rows_e)

    # 3. PRDECT-ID 4-Aspect ABSA (4 separate 3-class classifiers + multi-head BiLSTM)
    absa_npz = MODELS_DIR / "preds_baselines_prdect_absa.npz"
    if absa_npz.exists():
        print("[02] Resuming PRDECT-ID 4-Aspect ABSA metrics from saved .npz...")
        all_rows.extend(metrics_from_multi_npz(absa_npz, "prdect_absa", ASPECT_NAMES, has_oov=True))
    else:
        print("[02] Training baselines on PRDECT-ID 4-Aspect ABSA (+ OOV masked)...")
        absa_store: Dict[str, np.ndarray] = {}
        y_tr_a = np.column_stack([p_tr[f"aspect_{a}"].to_numpy() for a in ASPECT_NAMES])
        y_va_a = np.column_stack([p_va[f"aspect_{a}"].to_numpy() for a in ASPECT_NAMES])
        y_te_a = np.column_stack([p_te[f"aspect_{a}"].to_numpy() for a in ASPECT_NAMES])

        for a_idx, asp in enumerate(ASPECT_NAMES):
            rows_a, st_a = run_classical_single_task(
                f"prdect_absa_{asp}",
                tr_txt,
                te_txt,
                y_tr_a[:, a_idx],
                y_te_a[:, a_idx],
                3,
                oov_te_texts=te_oov_txt,
                save_models=(a_idx == 0),
            )
            all_rows.extend(rows_a)
            for k, v in st_a.items():
                absa_store[f"{asp}__{k}"] = v
            absa_store[f"{asp}__y_true"] = y_te_a[:, a_idx]

        bl_a = train_eval_bilstm(
            "prdect_absa",
            tr_txt,
            va_txt,
            te_txt,
            y_tr_a,
            y_va_a,
            y_te_a,
            [3, 3, 3, 3],
            oov_te_texts=te_oov_txt,
            save_artifact=True,
        )
        for a_idx, asp in enumerate(ASPECT_NAMES):
            m_a = compute_classification_metrics(y_te_a[:, a_idx], bl_a["preds"][a_idx], bl_a["probs"][a_idx], 3)
            m_oov = compute_classification_metrics(
                y_te_a[:, a_idx], bl_a["oov_preds"][a_idx], bl_a["oov_probs"][a_idx], 3
            )
            m_a.update(
                {
                    "task": f"prdect_absa_{asp}",
                    "model": "BiLSTM_Attn",
                    "train_sec": round(bl_a["train_sec"] / len(ASPECT_NAMES), 3),
                    "oov_macro_f1": m_oov["macro_f1"],
                }
            )
            all_rows.append(m_a)
            absa_store[f"{asp}__BiLSTM_Attn__preds"] = bl_a["preds"][a_idx]
            absa_store[f"{asp}__BiLSTM_Attn__probs"] = bl_a["probs"][a_idx]
            absa_store[f"{asp}__BiLSTM_Attn__oov_preds"] = bl_a["oov_preds"][a_idx]
            absa_store[f"{asp}__BiLSTM_Attn__oov_probs"] = bl_a["oov_probs"][a_idx]
        np.savez_compressed(absa_npz, **absa_store)

    # 4. External Gold HoASA 10-Aspect ABSA (compact trees + 10-epoch BiLSTM)
    hoasa_npz = MODELS_DIR / "preds_baselines_hoasa.npz"
    if hoasa_npz.exists():
        print("[02] Resuming HoASA 10-Aspect ABSA metrics from saved .npz...")
        all_rows.extend(metrics_from_multi_npz(hoasa_npz, "hoasa", HOASA_ASPECTS, has_oov=False))
    else:
        print("[02] Training baselines on External Gold HoASA (10 aspects, compact mode)...")
        h_tr = df_h[df_h["split"] == "train"].reset_index(drop=True)
        h_va = df_h[df_h["split"] == "val"].reset_index(drop=True)
        h_te = df_h[df_h["split"] == "test"].reset_index(drop=True)
        htr_txt = h_tr["clean_text"].tolist()
        hva_txt = h_va["clean_text"].tolist()
        hte_txt = h_te["clean_text"].tolist()
        y_tr_h = np.column_stack([h_tr[f"label_{a}"].to_numpy() for a in HOASA_ASPECTS])
        y_va_h = np.column_stack([h_va[f"label_{a}"].to_numpy() for a in HOASA_ASPECTS])
        y_te_h = np.column_stack([h_te[f"label_{a}"].to_numpy() for a in HOASA_ASPECTS])

        hoasa_store: Dict[str, np.ndarray] = {}
        for a_idx, asp in enumerate(HOASA_ASPECTS):
            print(f"    [HoASA {a_idx+1}/10] {asp}...")
            rows_h, st_h = run_classical_single_task(
                f"hoasa_{asp}",
                htr_txt,
                hte_txt,
                y_tr_h[:, a_idx],
                y_te_h[:, a_idx],
                3,
                save_models=False,
                compact_trees=True,
            )
            all_rows.extend(rows_h)
            for k, v in st_h.items():
                hoasa_store[f"{asp}__{k}"] = v
            hoasa_store[f"{asp}__y_true"] = y_te_h[:, a_idx]

        bl_h = train_eval_bilstm(
            "hoasa",
            htr_txt,
            hva_txt,
            hte_txt,
            y_tr_h,
            y_va_h,
            y_te_h,
            [3] * len(HOASA_ASPECTS),
            epochs=10,
            save_artifact=False,
        )
        for a_idx, asp in enumerate(HOASA_ASPECTS):
            m_h = compute_classification_metrics(y_te_h[:, a_idx], bl_h["preds"][a_idx], bl_h["probs"][a_idx], 3)
            m_h.update(
                {
                    "task": f"hoasa_{asp}",
                    "model": "BiLSTM_Attn",
                    "train_sec": round(bl_h["train_sec"] / len(HOASA_ASPECTS), 3),
                }
            )
            all_rows.append(m_h)
            hoasa_store[f"{asp}__BiLSTM_Attn__preds"] = bl_h["preds"][a_idx]
            hoasa_store[f"{asp}__BiLSTM_Attn__probs"] = bl_h["probs"][a_idx]
        np.savez_compressed(hoasa_npz, **hoasa_store)

    df_res = pd.DataFrame(all_rows)
    df_res.to_csv(TABLES_DIR / "baselines_stage_b_metrics.csv", index=False)
    print(f"[02] Baselines completed in {time.perf_counter() - t_start:.2f}s. Saved {len(df_res)} rows.")


if __name__ == "__main__":
    main()
