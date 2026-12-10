"""Stage B (Part 2): Fine-tune Indonesian Transformers on GPU T1000 (FP32 eager + lower-10 cache) & extract cross-domain features."""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import copy
import gc
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import (
    AutoModel,
    AutoTokenizer,
    BertTokenizer,
    get_linear_schedule_with_warmup,
)
from transformers.masking_utils import create_bidirectional_mask

from config import (
    ASPECT_NAMES,
    DATA_PROC_DIR,
    HOASA_ASPECTS,
    MODEL_IDS,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    bootstrap_ci,
    compute_classification_metrics,
    mcnemar_test,
    set_all_seeds,
)


def load_tokenizer(model_key: str):
    """Load exact tokenizer strictly offline; use BertTokenizer explicitly for indobert-lite-base-p1."""
    hf_id = MODEL_IDS[model_key]
    if model_key == "IndoBERT-lite-base-p1":
        return BertTokenizer.from_pretrained(hf_id, local_files_only=True)
    return AutoTokenizer.from_pretrained(hf_id, local_files_only=True)


class TokenizedTextDataset(Dataset):
    """Pre-tokenized tensor dataset supporting single-head or multi-head integer labels."""

    def __init__(self, enc: Dict[str, torch.Tensor], labels: Optional[np.ndarray] = None) -> None:
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = torch.tensor(labels, dtype=torch.long) if labels is not None else None

    def __len__(self) -> int:
        return self.input_ids.size(0)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


class TransformerMultiHeadClassifier(nn.Module):
    """Full Transformer encoder with CLS + attention-masked mean pooling and 1..M parallel heads."""

    def __init__(self, hf_id: str, head_dims: List[int], dropout: float = 0.2) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(hf_id, local_files_only=True, attn_implementation="eager")
        hidden = int(self.encoder.config.hidden_size)
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, c) for c in head_dims])

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state
        cls_vec = seq[:, 0, :]
        mask_f = attention_mask.unsqueeze(-1).float()
        mean_vec = torch.sum(seq * mask_f, dim=1) / torch.clamp(mask_f.sum(dim=1), min=1e-6)
        combined = torch.cat([cls_vec, mean_vec], dim=-1)
        return self.proj(combined), cls_vec

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[torch.Tensor]:
        rep, _ = self.encode(input_ids, attention_mask)
        return [head(rep) for head in self.heads]


class Top2AdapterHead(nn.Module):
    """Trainable top-2 transformer layers + CLS/mean projection + multi-head classifiers operating on cached layer-9 hidden states."""

    def __init__(self, base_encoder: nn.Module, is_albert: bool, head_dims: List[int], dropout: float = 0.2) -> None:
        super().__init__()
        self.is_albert = is_albert
        self.config = base_encoder.config
        if is_albert:
            self.top_group = copy.deepcopy(base_encoder.encoder.albert_layer_groups[0])
        else:
            self.top_layers = nn.ModuleList([copy.deepcopy(base_encoder.encoder.layer[10]), copy.deepcopy(base_encoder.encoder.layer[11])])

        hidden = int(base_encoder.config.hidden_size)
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, c) for c in head_dims])

    def forward_top(self, h9: torch.Tensor, raw_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_albert:
            amask = create_bidirectional_mask(config=self.config, inputs_embeds=h9, attention_mask=raw_mask)
            h = self.top_group(h9, amask)
            h = self.top_group(h, amask)
        else:
            amask = create_bidirectional_mask(config=self.config, inputs_embeds=h9, attention_mask=raw_mask)
            h = self.top_layers[0](h9, amask)
            h = self.top_layers[1](h, amask)
        cls_vec = h[:, 0, :]
        mask_f = raw_mask.unsqueeze(-1).float()
        mean_vec = torch.sum(h * mask_f, dim=1) / torch.clamp(mask_f.sum(dim=1), min=1e-6)
        combined = torch.cat([cls_vec, mean_vec], dim=-1)
        return self.proj(combined), cls_vec

    def forward(self, h9: torch.Tensor, raw_mask: torch.Tensor) -> List[torch.Tensor]:
        rep, _ = self.forward_top(h9, raw_mask)
        return [head(rep) for head in self.heads]


@torch.no_grad()
def extract_lower10_cache(
    base_encoder: nn.Module,
    is_albert: bool,
    texts: List[str],
    tokenizer,
    device: torch.device,
    max_len: int = 64,
    batch_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute frozen layer 0..9 hidden representations on GPU once per dataset split and keep in CPU RAM."""
    base_encoder.eval()
    enc = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    ds = TokenizedTextDataset(enc)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    h9_chunks: List[torch.Tensor] = []
    mask_chunks: List[torch.Tensor] = []

    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        raw_mask = batch["attention_mask"].to(device, non_blocking=True)
        emb = base_encoder.embeddings(input_ids=ids)
        if is_albert:
            amask = create_bidirectional_mask(config=base_encoder.config, inputs_embeds=emb, attention_mask=raw_mask)
            h = base_encoder.encoder.embedding_hidden_mapping_in(emb)
            for _ in range(10):
                h = base_encoder.encoder.albert_layer_groups[0](h, amask)
        else:
            amask, _ = base_encoder._create_attention_masks(
                attention_mask=raw_mask,
                encoder_attention_mask=None,
                embedding_output=emb,
                encoder_hidden_states=None,
                cache=None,
                position_ids=None,
            )
            h = emb
            for i in range(10):
                h = base_encoder.encoder.layer[i](h, amask)
        h9_chunks.append(h.cpu())
        mask_chunks.append(raw_mask.cpu())

    return torch.cat(h9_chunks, dim=0), torch.cat(mask_chunks, dim=0)


@torch.no_grad()
def predict_from_h9(
    top_model: Top2AdapterHead,
    h9: torch.Tensor,
    masks: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> List[np.ndarray]:
    """Run batched inference using cached layer-9 tensors."""
    top_model.eval()
    loader = DataLoader(TensorDataset(h9, masks), batch_size=batch_size, shuffle=False)
    head_chunks: List[List[np.ndarray]] = [[] for _ in top_model.heads]
    for bh9, bm in loader:
        bh9 = bh9.to(device, non_blocking=True)
        bm = bm.to(device, non_blocking=True)
        outs = top_model(bh9, bm)
        for h_idx, lo in enumerate(outs):
            head_chunks[h_idx].append(torch.softmax(lo.float(), dim=-1).cpu().numpy())
    return [np.vstack(ch) for ch in head_chunks]


def build_full_state_dict(
    base_encoder: nn.Module, top_model: Top2AdapterHead, is_albert: bool
) -> Dict[str, torch.Tensor]:
    """Assemble full TransformerMultiHeadClassifier state_dict compatible with 05_trust_score_and_efficiency.py."""
    state: Dict[str, torch.Tensor] = {}
    for k, v in base_encoder.state_dict().items():
        state[f"encoder.{k}"] = v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()

    if is_albert:
        for k, v in top_model.top_group.state_dict().items():
            state[f"encoder.encoder.albert_layer_groups.0.{k}"] = v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
    else:
        for i, lyr_idx in enumerate((10, 11)):
            for k, v in top_model.top_layers[i].state_dict().items():
                state[f"encoder.encoder.layer.{lyr_idx}.{k}"] = v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()

    for k, v in top_model.proj.state_dict().items():
        state[f"proj.{k}"] = v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
    for k, v in top_model.heads.state_dict().items():
        state[f"heads.{k}"] = v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
    return state


def train_top2_on_cache(
    model_key: str,
    task_label: str,
    base_encoder: nn.Module,
    is_albert: bool,
    tr_cache: Tuple[torch.Tensor, torch.Tensor],
    va_cache: Tuple[torch.Tensor, torch.Tensor],
    te_cache: Tuple[torch.Tensor, torch.Tensor],
    tr_y: np.ndarray,
    va_y: np.ndarray,
    head_dims: List[int],
    oov_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    epochs: int = 4,
    batch_size: int = 64,
    lr: float = 1e-4,
    save_path: Optional[Path] = None,
) -> Dict:
    """Fine-tune top-2 transformer layers + projection + multi-heads in FP32 on cached H9 tensors."""
    set_all_seeds(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_y2 = tr_y[:, None] if tr_y.ndim == 1 else tr_y
    va_y2 = va_y[:, None] if va_y.ndim == 1 else va_y

    tr_loader = DataLoader(
        TensorDataset(tr_cache[0], tr_cache[1], torch.tensor(tr_y2, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )

    top_model = Top2AdapterHead(base_encoder, is_albert=is_albert, head_dims=head_dims, dropout=0.2).to(device)
    losses = []
    for h_idx, c in enumerate(head_dims):
        y_col = tr_y2[:, h_idx]
        cnts = np.bincount(y_col, minlength=c).astype(np.float32)
        cnts = np.where(cnts == 0, 1.0, cnts)
        w = np.clip(len(y_col) / (c * cnts), 0.25, 6.0)
        losses.append(nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device)))

    opt = torch.optim.AdamW(top_model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(len(tr_loader) * epochs, 1)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps)

    best_val_f1 = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        top_model.train()
        for bh9, bm, by in tr_loader:
            bh9 = bh9.to(device, non_blocking=True)
            bm = bm.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            opt.zero_grad()
            outs = top_model(bh9, bm)
            loss = sum(losses[h](outs[h], by[:, h]) for h in range(len(head_dims))) / len(head_dims)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(top_model.parameters(), 1.0)
            opt.step()
            sched.step()

        va_probs = predict_from_h9(top_model, va_cache[0], va_cache[1], device, batch_size=64)
        f1s = [
            f1_score(va_y2[:, h], np.argmax(va_probs[h], axis=1), average="macro", zero_division=0)
            for h in range(len(head_dims))
        ]
        val_macro_f1 = float(np.mean(f1s))
        print(f"    [{model_key} | {task_label}] ep {ep}/{epochs} val_macro_f1={val_macro_f1:.4f}", flush=True)
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in top_model.state_dict().items()}

    train_sec = time.perf_counter() - t0
    assert best_state is not None
    top_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    te_probs = predict_from_h9(top_model, te_cache[0], te_cache[1], device, batch_size=64)
    te_preds = [np.argmax(p, axis=1) for p in te_probs]

    oov_probs, oov_preds = None, None
    if oov_cache is not None:
        oov_probs = predict_from_h9(top_model, oov_cache[0], oov_cache[1], device, batch_size=64)
        oov_preds = [np.argmax(p, axis=1) for p in oov_probs]

    if save_path is not None:
        full_sd = build_full_state_dict(base_encoder, top_model, is_albert=is_albert)
        torch.save(
            {
                "model_key": model_key,
                "hf_id": MODEL_IDS[model_key],
                "head_dims": head_dims,
                "state_dict": full_sd,
            },
            save_path,
        )

    return {
        "probs": te_probs,
        "preds": te_preds,
        "oov_probs": oov_probs,
        "oov_preds": oov_preds,
        "train_sec": train_sec,
        "val_macro_f1": best_val_f1,
        "best_epoch": best_epoch,
        "top_model": top_model,
    }


@torch.no_grad()
def score_corpus_joint_indobert(
    base_encoder: nn.Module,
    sent_top: Top2AdapterHead,
    absa_top: Top2AdapterHead,
    texts: List[str],
    tokenizer,
    device: torch.device,
    max_len: int = 48,
    batch_size: int = 64,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """Run single-pass joint inference: shared layers 0..9 once, then Sentiment head (+CLS) and 4-Aspect ABSA head."""
    base_encoder.eval()
    sent_top.eval()
    absa_top.eval()

    enc = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    loader = DataLoader(TokenizedTextDataset(enc), batch_size=batch_size, shuffle=False)

    sent_chunks: List[np.ndarray] = []
    cls_chunks: List[np.ndarray] = []
    absa_chunks: List[List[np.ndarray]] = [[] for _ in absa_top.heads]

    total_batches = len(loader)
    t_s = time.perf_counter()
    for b_idx, batch in enumerate(loader):
        ids = batch["input_ids"].to(device, non_blocking=True)
        raw_mask = batch["attention_mask"].to(device, non_blocking=True)
        emb = base_encoder.embeddings(input_ids=ids)
        amask, _ = base_encoder._create_attention_masks(
            attention_mask=raw_mask,
            encoder_attention_mask=None,
            embedding_output=emb,
            encoder_hidden_states=None,
            cache=None,
            position_ids=None,
        )
        h = emb
        for i in range(10):
            h = base_encoder.encoder.layer[i](h, amask)

        s_rep, cls_vec = sent_top.forward_top(h, raw_mask)
        s_logits = sent_top.heads[0](s_rep)
        sent_chunks.append(torch.softmax(s_logits.float(), dim=-1).cpu().numpy())
        cls_chunks.append(cls_vec.half().cpu().numpy())

        a_outs = absa_top(h, raw_mask)
        for h_idx, lo in enumerate(a_outs):
            absa_chunks[h_idx].append(torch.softmax(lo.float(), dim=-1).cpu().numpy())

        if (b_idx + 1) % 150 == 0 or (b_idx + 1) == total_batches:
            print(f"    Joint scoring batch {b_idx + 1}/{total_batches} ({time.perf_counter() - t_s:.1f}s)", flush=True)

    return np.vstack(sent_chunks), [np.vstack(ch) for ch in absa_chunks], np.vstack(cls_chunks)


def build_indobert_feature_df(rating_arr: np.ndarray, sent_probs: np.ndarray, asp_probs_list: List[np.ndarray]) -> pd.DataFrame:
    """Compute cross-modal discrepancy, sentiment entropy, and 4-aspect polarity/contradiction features."""
    p_neg = sent_probs[:, 0].astype(np.float32)
    p_pos = sent_probs[:, 1].astype(np.float32)
    eps = 1e-7
    sent_ent = -(
        np.clip(p_neg, eps, 1.0) * np.log2(np.clip(p_neg, eps, 1.0))
        + np.clip(p_pos, eps, 1.0) * np.log2(np.clip(p_pos, eps, 1.0))
    )
    r_norm = ((rating_arr.astype(np.float32) - 1.0) / 4.0)
    out = {
        "p_neg_indobert": p_neg,
        "p_pos_indobert": p_pos,
        "sentiment_entropy": sent_ent.astype(np.float32),
        "r_norm": r_norm,
        "delta_discrepancy": np.abs(r_norm - p_pos).astype(np.float32),
        "signed_discrepancy": (r_norm - p_pos).astype(np.float32),
    }
    pol_cols = []
    ment_cols = []
    for a_idx, asp in enumerate(ASPECT_NAMES):
        ap = asp_probs_list[a_idx].astype(np.float32)
        out[f"p_none_{asp}"] = ap[:, 0]
        out[f"p_neg_{asp}"] = ap[:, 1]
        out[f"p_pos_{asp}"] = ap[:, 2]
        pol = ap[:, 2] - ap[:, 1]
        ment = 1.0 - ap[:, 0]
        out[f"aspect_pol_{asp}"] = pol
        out[f"aspect_ment_{asp}"] = ment
        pol_cols.append(pol)
        ment_cols.append(ment)

    pol_mat = np.column_stack(pol_cols)
    ment_mat = np.column_stack(ment_cols)
    ment_sum = np.sum(ment_mat, axis=1)
    asp_pol_mean = np.sum(pol_mat * ment_mat, axis=1) / np.maximum(ment_sum, 0.25)
    asp_pol_std = np.std(pol_mat, axis=1)
    max_pos_asp = np.max(np.column_stack([asp_probs_list[i][:, 2] for i in range(4)]), axis=1)
    max_neg_asp = np.max(np.column_stack([asp_probs_list[i][:, 1] for i in range(4)]), axis=1)
    contradiction = np.minimum(max_pos_asp, max_neg_asp)
    out["expected_aspect_count"] = ment_sum.astype(np.float32)
    out["aspect_polarity_mean"] = asp_pol_mean.astype(np.float32)
    out["aspect_polarity_std"] = asp_pol_std.astype(np.float32)
    out["aspect_contradiction_score"] = contradiction.astype(np.float32)
    out["rating_vs_aspect_gap"] = np.abs(r_norm - 0.5 * (asp_pol_mean + 1.0)).astype(np.float32)
    return pd.DataFrame(out)


def build_stage_b_tables(df_base: pd.DataFrame, df_trf: pd.DataFrame) -> None:
    """Assemble Table 3 (Sentiment & Emotion with 95% CI + McNemar) and Table 4 (4-Aspect + OOV + HoASA)."""
    df_all = pd.concat([df_base, df_trf], ignore_index=True)
    df_all.to_csv(TABLES_DIR / "stage_b_all_raw_metrics.csv", index=False)

    b_sent = np.load(MODELS_DIR / "preds_baselines_prdect_sentiment.npz")
    t_sent = np.load(MODELS_DIR / "preds_transformers_prdect_sentiment.npz")
    b_emo = np.load(MODELS_DIR / "preds_baselines_prdect_emotion.npz")
    t_emo = np.load(MODELS_DIR / "preds_transformers_prdect_emotion.npz")
    b_absa = np.load(MODELS_DIR / "preds_baselines_prdect_absa.npz")
    t_absa = np.load(MODELS_DIR / "preds_transformers_prdect_absa.npz")
    b_hoasa = np.load(MODELS_DIR / "preds_baselines_hoasa.npz")
    t_hoasa = np.load(MODELS_DIR / "preds_transformers_hoasa.npz")

    model_order = [
        "TFIDF_LogReg",
        "TFIDF_LinearSVC",
        "TFIDF_RandomForest",
        "TFIDF_LightGBM",
        "TFIDF_XGBoost",
        "BiLSTM_Attn",
        "IndoBERT-lite-base-p1",
        "IndoLEM-IndoBERT",
        "IndoBERT-base-p1",
    ]
    trf_models = {"IndoBERT-lite-base-p1", "IndoLEM-IndoBERT", "IndoBERT-base-p1"}

    rows_t3 = []
    for task_tag, b_npz, t_npz in [
        ("prdect_sentiment", b_sent, t_sent),
        ("prdect_emotion", b_emo, t_emo),
    ]:
        y_true = b_npz["y_true"]
        sub = df_all[df_all["task"] == task_tag]
        best_m = sub.sort_values("macro_f1", ascending=False).iloc[0]["model"]
        best_src = t_npz if best_m in trf_models else b_npz
        best_preds = best_src[f"{best_m}__preds"]

        for m in model_order:
            row_df = sub[sub["model"] == m]
            if row_df.empty:
                continue
            r = row_df.iloc[0].to_dict()
            src = t_npz if m in trf_models else b_npz
            preds = src[f"{m}__preds"]
            ci_lo, ci_hi = bootstrap_ci(
                y_true, preds, lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0), n_resamples=1000
            )
            mc = mcnemar_test(y_true, best_preds, preds) if m != best_m else {"p_value": 1.0, "stat": 0.0}
            r["macro_f1_ci95_lo"] = round(ci_lo, 4)
            r["macro_f1_ci95_hi"] = round(ci_hi, 4)
            r["mcnemar_vs_best_model"] = best_m
            r["mcnemar_p"] = round(mc["p_value"], 6)
            rows_t3.append(r)

    pd.DataFrame(rows_t3).to_csv(TABLES_DIR / "table3_sentiment_emotion_benchmark.csv", index=False)

    rows_t4 = []
    absa_sub = df_all[df_all["task"].str.startswith("prdect_absa_")]
    best_absa_m = str(absa_sub.groupby("model")["macro_f1"].mean().idxmax())

    hoasa_sub = df_all[df_all["task"].str.startswith("hoasa_")]
    best_hoasa_m = str(hoasa_sub.groupby("model")["macro_f1"].mean().idxmax())

    best_absa_src = t_absa if best_absa_m in trf_models else b_absa
    best_absa_flat_p = np.concatenate([best_absa_src[f"{a}__{best_absa_m}__preds"] for a in ASPECT_NAMES])
    y_absa_flat = np.concatenate([b_absa[f"{a}__y_true"] for a in ASPECT_NAMES])

    best_hoasa_src = t_hoasa if best_hoasa_m in trf_models else b_hoasa
    best_hoasa_flat_p = np.concatenate([best_hoasa_src[f"{a}__{best_hoasa_m}__preds"] for a in HOASA_ASPECTS])
    y_hoasa_flat = np.concatenate([b_hoasa[f"{a}__y_true"] for a in HOASA_ASPECTS])

    for m in model_order:
        m_absa = absa_sub[absa_sub["model"] == m]
        if m_absa.empty:
            continue
        src_a = t_absa if m in trf_models else b_absa
        per_asp = {row["task"].replace("prdect_absa_", ""): row["macro_f1"] for _, row in m_absa.iterrows()}
        m_flat_p = np.concatenate([src_a[f"{a}__{m}__preds"] for a in ASPECT_NAMES])
        ci_lo, ci_hi = bootstrap_ci(
            y_absa_flat, m_flat_p, lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0), n_resamples=1000
        )
        mc_a = mcnemar_test(y_absa_flat, best_absa_flat_p, m_flat_p) if m != best_absa_m else {"p_value": 1.0}

        row_out = {
            "model": m,
            "Product_Quality_F1": round(per_asp["Product_Quality"], 4),
            "Price_Value_F1": round(per_asp["Price_Value"], 4),
            "Delivery_Logistics_F1": round(per_asp["Delivery_Logistics"], 4),
            "Packaging_Service_F1": round(per_asp["Packaging_Service"], 4),
            "PRDECT_4Aspect_Mean_MacroF1": round(float(m_absa["macro_f1"].mean()), 4),
            "PRDECT_4Aspect_Acc": round(float(m_absa["accuracy"].mean()), 4),
            "PRDECT_4Aspect_ROC_AUC": round(float(m_absa["roc_auc"].mean()), 4),
            "PRDECT_4Aspect_Brier": round(float(m_absa["brier_score"].mean()), 4),
            "PRDECT_CI95_Lo": round(ci_lo, 4),
            "PRDECT_CI95_Hi": round(ci_hi, 4),
            "PRDECT_OOV_Masked_MacroF1": round(float(m_absa["oov_macro_f1"].mean()), 4),
            "PRDECT_OOV_Drop": round(float(m_absa["macro_f1"].mean() - m_absa["oov_macro_f1"].mean()), 4),
            "PRDECT_McNemar_p_vs_Best": round(mc_a["p_value"], 6),
        }

        m_hoasa = hoasa_sub[hoasa_sub["model"] == m]
        if not m_hoasa.empty:
            src_h = t_hoasa if m in trf_models else b_hoasa
            mh_flat_p = np.concatenate([src_h[f"{a}__{m}__preds"] for a in HOASA_ASPECTS])
            hci_lo, hci_hi = bootstrap_ci(
                y_hoasa_flat, mh_flat_p, lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0), n_resamples=1000
            )
            mc_h = mcnemar_test(y_hoasa_flat, best_hoasa_flat_p, mh_flat_p) if m != best_hoasa_m else {"p_value": 1.0}
            row_out.update(
                {
                    "HoASA_10Aspect_Mean_MacroF1": round(float(m_hoasa["macro_f1"].mean()), 4),
                    "HoASA_10Aspect_Acc": round(float(m_hoasa["accuracy"].mean()), 4),
                    "HoASA_CI95_Lo": round(hci_lo, 4),
                    "HoASA_CI95_Hi": round(hci_hi, 4),
                    "HoASA_McNemar_p_vs_Best": round(mc_h["p_value"], 6),
                }
            )
        rows_t4.append(row_out)

    pd.DataFrame(rows_t4).to_csv(TABLES_DIR / "table4_absa_marketplace_and_hoasa.csv", index=False)


def main() -> None:
    t0 = time.perf_counter()
    set_all_seeds(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[03] Device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)

    df_p = pd.read_parquet(DATA_PROC_DIR / "prdect_id_processed.parquet")
    df_h = pd.read_parquet(DATA_PROC_DIR / "hoasa_processed.parquet")
    df_t = pd.read_parquet(DATA_PROC_DIR / "tokopedia_2019_processed.parquet")

    p_tr = df_p[df_p["split"] == "train"].reset_index(drop=True)
    p_va = df_p[df_p["split"] == "val"].reset_index(drop=True)
    p_te = df_p[df_p["split"] == "test"].reset_index(drop=True)

    tr_txt = p_tr["clean_text"].tolist()
    va_txt = p_va["clean_text"].tolist()
    te_txt = p_te["clean_text"].tolist()
    te_oov_txt = p_te["clean_text_oov_masked"].tolist()

    y_tr_s, y_va_s, y_te_s = p_tr["sentiment_label"].to_numpy(), p_va["sentiment_label"].to_numpy(), p_te["sentiment_label"].to_numpy()
    y_tr_e, y_va_e, y_te_e = p_tr["emotion_label"].to_numpy(), p_va["emotion_label"].to_numpy(), p_te["emotion_label"].to_numpy()
    y_tr_a = np.column_stack([p_tr[f"aspect_{a}"].to_numpy() for a in ASPECT_NAMES])
    y_va_a = np.column_stack([p_va[f"aspect_{a}"].to_numpy() for a in ASPECT_NAMES])
    y_te_a = np.column_stack([p_te[f"aspect_{a}"].to_numpy() for a in ASPECT_NAMES])

    h_tr = df_h[df_h["split"] == "train"].reset_index(drop=True)
    h_va = df_h[df_h["split"] == "val"].reset_index(drop=True)
    h_te = df_h[df_h["split"] == "test"].reset_index(drop=True)
    htr_txt, hva_txt, hte_txt = h_tr["clean_text"].tolist(), h_va["clean_text"].tolist(), h_te["clean_text"].tolist()
    y_tr_h = np.column_stack([h_tr[f"label_{a}"].to_numpy() for a in HOASA_ASPECTS])
    y_va_h = np.column_stack([h_va[f"label_{a}"].to_numpy() for a in HOASA_ASPECTS])
    y_te_h = np.column_stack([h_te[f"label_{a}"].to_numpy() for a in HOASA_ASPECTS])

    sent_store: Dict[str, np.ndarray] = {"y_true": y_te_s}
    emo_store: Dict[str, np.ndarray] = {"y_true": y_te_e}
    absa_store: Dict[str, np.ndarray] = {f"{a}__y_true": y_te_a[:, i] for i, a in enumerate(ASPECT_NAMES)}
    hoasa_store: Dict[str, np.ndarray] = {f"{a}__y_true": y_te_h[:, i] for i, a in enumerate(HOASA_ASPECTS)}
    trf_rows: List[Dict] = []

    tok_sent_p = None
    prd_sent_p = None
    tok_a_probs = None
    prd_a_probs = None

    for mkey in ["IndoBERT-lite-base-p1", "IndoLEM-IndoBERT", "IndoBERT-base-p1"]:
        is_albert = (mkey == "IndoBERT-lite-base-p1")
        print(f"\n[03] === Processing {mkey} (is_albert={is_albert}) ===", flush=True)
        tokenizer = load_tokenizer(mkey)
        base_encoder = AutoModel.from_pretrained(MODEL_IDS[mkey], local_files_only=True, attn_implementation="eager").to(device)

        t_c = time.perf_counter()
        p_tr_c = extract_lower10_cache(base_encoder, is_albert, tr_txt, tokenizer, device, max_len=64, batch_size=64)
        p_va_c = extract_lower10_cache(base_encoder, is_albert, va_txt, tokenizer, device, max_len=64, batch_size=64)
        p_te_c = extract_lower10_cache(base_encoder, is_albert, te_txt, tokenizer, device, max_len=64, batch_size=64)
        p_oov_c = extract_lower10_cache(base_encoder, is_albert, te_oov_txt, tokenizer, device, max_len=64, batch_size=64)

        h_tr_c = extract_lower10_cache(base_encoder, is_albert, htr_txt, tokenizer, device, max_len=64, batch_size=64)
        h_va_c = extract_lower10_cache(base_encoder, is_albert, hva_txt, tokenizer, device, max_len=64, batch_size=64)
        h_te_c = extract_lower10_cache(base_encoder, is_albert, hte_txt, tokenizer, device, max_len=64, batch_size=64)
        cache_sec = time.perf_counter() - t_c
        print(f"    Cached lower-10 hidden states in {cache_sec:.2f}s", flush=True)

        # Task 1: PRDECT Sentiment
        res_s = train_top2_on_cache(
            mkey, "prdect_sentiment", base_encoder, is_albert, p_tr_c, p_va_c, p_te_c, y_tr_s, y_va_s, [2],
            epochs=4, batch_size=64, lr=1e-4, save_path=MODELS_DIR / f"sent_{mkey}.pt"
        )
        ms = compute_classification_metrics(y_te_s, res_s["preds"][0], res_s["probs"][0], 2)
        ms.update({"task": "prdect_sentiment", "model": mkey, "train_sec": round(res_s["train_sec"] + cache_sec * 0.25, 2)})
        trf_rows.append(ms)
        sent_store[f"{mkey}__preds"] = res_s["preds"][0]
        sent_store[f"{mkey}__probs"] = res_s["probs"][0]

        # Task 2: PRDECT Emotion
        res_e = train_top2_on_cache(
            mkey, "prdect_emotion", base_encoder, is_albert, p_tr_c, p_va_c, p_te_c, y_tr_e, y_va_e, [5],
            epochs=4, batch_size=64, lr=1e-4, save_path=None
        )
        me = compute_classification_metrics(y_te_e, res_e["preds"][0], res_e["probs"][0], 5)
        me.update({"task": "prdect_emotion", "model": mkey, "train_sec": round(res_e["train_sec"] + cache_sec * 0.25, 2)})
        trf_rows.append(me)
        emo_store[f"{mkey}__preds"] = res_e["preds"][0]
        emo_store[f"{mkey}__probs"] = res_e["probs"][0]

        # Task 3: PRDECT 4-Aspect ABSA + OOV Masked
        res_a = train_top2_on_cache(
            mkey, "prdect_absa", base_encoder, is_albert, p_tr_c, p_va_c, p_te_c, y_tr_a, y_va_a, [3, 3, 3, 3],
            oov_cache=p_oov_c, epochs=4, batch_size=64, lr=1e-4, save_path=MODELS_DIR / f"absa_{mkey}.pt"
        )
        for a_idx, asp in enumerate(ASPECT_NAMES):
            ma = compute_classification_metrics(y_te_a[:, a_idx], res_a["preds"][a_idx], res_a["probs"][a_idx], 3)
            m_oov = compute_classification_metrics(y_te_a[:, a_idx], res_a["oov_preds"][a_idx], res_a["oov_probs"][a_idx], 3)
            ma.update(
                {
                    "task": f"prdect_absa_{asp}",
                    "model": mkey,
                    "train_sec": round((res_a["train_sec"] + cache_sec * 0.25) / len(ASPECT_NAMES), 2),
                    "oov_macro_f1": m_oov["macro_f1"],
                }
            )
            trf_rows.append(ma)
            absa_store[f"{asp}__{mkey}__preds"] = res_a["preds"][a_idx]
            absa_store[f"{asp}__{mkey}__probs"] = res_a["probs"][a_idx]
            absa_store[f"{asp}__{mkey}__oov_preds"] = res_a["oov_preds"][a_idx]
            absa_store[f"{asp}__{mkey}__oov_probs"] = res_a["oov_probs"][a_idx]

        # Task 4: External Gold HoASA 10-Aspect
        res_h = train_top2_on_cache(
            mkey, "hoasa", base_encoder, is_albert, h_tr_c, h_va_c, h_te_c, y_tr_h, y_va_h, [3] * len(HOASA_ASPECTS),
            epochs=5, batch_size=64, lr=1.2e-4, save_path=None
        )
        for a_idx, asp in enumerate(HOASA_ASPECTS):
            mh = compute_classification_metrics(y_te_h[:, a_idx], res_h["preds"][a_idx], res_h["probs"][a_idx], 3)
            mh.update(
                {
                    "task": f"hoasa_{asp}",
                    "model": mkey,
                    "train_sec": round((res_h["train_sec"] + cache_sec * 0.25) / len(HOASA_ASPECTS), 2),
                }
            )
            trf_rows.append(mh)
            hoasa_store[f"{asp}__{mkey}__preds"] = res_h["preds"][a_idx]
            hoasa_store[f"{asp}__{mkey}__probs"] = res_h["probs"][a_idx]

        # Joint single-pass corpus scoring for primary IndoBERT-base-p1
        if mkey == "IndoBERT-base-p1":
            print("[03] Jointly scoring Tokopedia-2019 (40,607) & PRDECT-ID (5,400) with IndoBERT-base-p1...", flush=True)
            tok_sent_p, tok_a_probs, tok_cls = score_corpus_joint_indobert(
                base_encoder, res_s["top_model"], res_a["top_model"], df_t["clean_text"].tolist(), tokenizer, device, max_len=48, batch_size=64
            )
            prd_sent_p, prd_a_probs, prd_cls = score_corpus_joint_indobert(
                base_encoder, res_s["top_model"], res_a["top_model"], df_p["clean_text"].tolist(), tokenizer, device, max_len=64, batch_size=64
            )
            np.save(DATA_PROC_DIR / "tokopedia_2019_cls_emb.npy", tok_cls)
            np.save(DATA_PROC_DIR / "prdect_id_cls_emb.npy", prd_cls)

        del base_encoder, res_s, res_e, res_a, res_h, p_tr_c, p_va_c, p_te_c, p_oov_c, h_tr_c, h_va_c, h_te_c
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    np.savez_compressed(MODELS_DIR / "preds_transformers_prdect_sentiment.npz", **sent_store)
    np.savez_compressed(MODELS_DIR / "preds_transformers_prdect_emotion.npz", **emo_store)
    np.savez_compressed(MODELS_DIR / "preds_transformers_prdect_absa.npz", **absa_store)
    np.savez_compressed(MODELS_DIR / "preds_transformers_hoasa.npz", **hoasa_store)

    assert tok_sent_p is not None and tok_a_probs is not None and prd_sent_p is not None and prd_a_probs is not None
    tok_feats = build_indobert_feature_df(df_t["rating"].to_numpy(), tok_sent_p, tok_a_probs)
    tok_feats.to_parquet(DATA_PROC_DIR / "tokopedia_2019_indobert_features.parquet", index=False)

    prd_feats = build_indobert_feature_df(df_p["rating"].to_numpy(), prd_sent_p, prd_a_probs)
    prd_feats.to_parquet(DATA_PROC_DIR / "prdect_id_indobert_features.parquet", index=False)

    df_base = pd.read_csv(TABLES_DIR / "baselines_stage_b_metrics.csv")
    df_trf = pd.DataFrame(trf_rows)
    df_trf.to_csv(TABLES_DIR / "transformers_stage_b_metrics.csv", index=False)
    build_stage_b_tables(df_base, df_trf)

    print(f"[03] Complete in {time.perf_counter() - t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
