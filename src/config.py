"""Shared configuration, lexicons, normalization helpers, and evaluation metrics."""

from __future__ import annotations

import hashlib
import html
import os
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

RANDOM_STATE: int = 42

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROC_DIR = ROOT_DIR / "data" / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"

for _d in (DATA_RAW_DIR, DATA_PROC_DIR, MODELS_DIR, TABLES_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATASET_URLS: Dict[str, Dict[str, str]] = {
    "prdect_id": {
        "url": "https://huggingface.co/datasets/ZakyF/PRDECT-ID/resolve/main/PRDECT-ID%20Dataset.csv",
        "filename": "prdect_id_raw.csv",
        "doi": "10.1016/j.dib.2022.108554 / 10.17632/574v66hf2v.1",
        "license": "CC BY 4.0",
        "source": "Mendeley Data / HuggingFace Mirror (Sutoyo et al., 2022, Data in Brief)",
    },
    "tokopedia_2019": {
        "url": "https://huggingface.co/datasets/farhamu/tokopedia-product-reviews-2019/resolve/main/tokopedia-product-reviews-2019.csv",
        "filename": "tokopedia_2019_raw.csv",
        "doi": "N/A (Open Community Repository: farhamu/tokopedia-product-reviews-2019)",
        "license": "Open Public Research Dataset (HuggingFace)",
        "source": "HuggingFace Datasets (farhamu/tokopedia-product-reviews-2019)",
    },
    "hoasa_train": {
        "url": "https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/hoasa_absa-airy/train_preprocess.csv",
        "filename": "hoasa_train.csv",
        "doi": "10.18653/v1/2020.aacl-main.85",
        "license": "MIT / Apache-2.0 (IndoNLU Benchmark, Wilie et al., 2020)",
        "source": "GitHub IndoNLP/indonlu (hoasa_absa-airy)",
    },
    "hoasa_valid": {
        "url": "https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/hoasa_absa-airy/valid_preprocess.csv",
        "filename": "hoasa_valid.csv",
        "doi": "10.18653/v1/2020.aacl-main.85",
        "license": "MIT / Apache-2.0 (IndoNLU Benchmark, Wilie et al., 2020)",
        "source": "GitHub IndoNLP/indonlu (hoasa_absa-airy)",
    },
    "hoasa_test": {
        "url": "https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/hoasa_absa-airy/test_preprocess.csv",
        "filename": "hoasa_test.csv",
        "doi": "10.18653/v1/2020.aacl-main.85",
        "license": "MIT / Apache-2.0 (IndoNLU Benchmark, Wilie et al., 2020)",
        "source": "GitHub IndoNLP/indonlu (hoasa_absa-airy)",
    },
}

MODEL_IDS: Dict[str, str] = {
    "IndoBERT-base-p1": "indobenchmark/indobert-base-p1",
    "IndoBERT-lite-base-p1": "indobenchmark/indobert-lite-base-p1",
    "IndoLEM-IndoBERT": "indolem/indobert-base-uncased",
}

ASPECT_NAMES: List[str] = [
    "Product_Quality",
    "Price_Value",
    "Delivery_Logistics",
    "Packaging_Service",
]

ASPECT_LABELS: List[str] = ["Not_Mentioned", "Negative", "Positive"]

HOASA_ASPECTS: List[str] = [
    "ac",
    "air_panas",
    "bau",
    "general",
    "kebersihan",
    "linen",
    "service",
    "sunrise_meal",
    "tv",
    "wifi",
]

# Curated Indonesian marketplace colloquial/slang normalization lexicon (135 entries).
SLANG_DICT: Dict[str, str] = {
    "yg": "yang",
    "dgn": "dengan",
    "dg": "dengan",
    "utk": "untuk",
    "u": "untuk",
    "dr": "dari",
    "dri": "dari",
    "dlm": "dalam",
    "pd": "pada",
    "krn": "karena",
    "karna": "karena",
    "soalny": "soalnya",
    "tp": "tapi",
    "tpi": "tapi",
    "cuman": "cuma",
    "cm": "cuma",
    "cmn": "cuma",
    "klo": "kalau",
    "kl": "kalau",
    "kalo": "kalau",
    "klu": "kalau",
    "klw": "kalau",
    "jg": "juga",
    "jga": "juga",
    "sdh": "sudah",
    "udh": "sudah",
    "uda": "sudah",
    "udah": "sudah",
    "blm": "belum",
    "blom": "belum",
    "blum": "belum",
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "ngga": "tidak",
    "nggak": "tidak",
    "enggak": "tidak",
    "engga": "tidak",
    "tdk": "tidak",
    "tak": "tidak",
    "kagak": "tidak",
    "kgk": "tidak",
    "g": "tidak",
    "bkn": "bukan",
    "bgt": "banget",
    "bgtt": "banget",
    "bngt": "banget",
    "bget": "banget",
    "bgtu": "begitu",
    "bgtlah": "banget",
    "brg": "barang",
    "brng": "barang",
    "barng": "barang",
    "bgus": "bagus",
    "bgs": "bagus",
    "baguss": "bagus",
    "bguz": "bagus",
    "mantab": "mantap",
    "mantul": "mantap betul",
    "mantep": "mantap",
    "mntap": "mantap",
    "mntp": "mantap",
    "cepet": "cepat",
    "cpt": "cepat",
    "cepett": "cepat",
    "gercep": "gerak cepat",
    "lmbt": "lambat",
    "lmbat": "lambat",
    "lelet": "lambat",
    "ori": "original",
    "orisinil": "original",
    "kw": "palsu",
    "aspal": "palsu",
    "rekomen": "direkomendasikan",
    "rekomend": "direkomendasikan",
    "recommended": "direkomendasikan",
    "rekomended": "direkomendasikan",
    "reccomended": "direkomendasikan",
    "recsell": "penjual direkomendasikan",
    "recsel": "penjual direkomendasikan",
    "seler": "penjual",
    "seller": "penjual",
    "sellernya": "penjualnya",
    "packing": "kemasan",
    "packingan": "kemasan",
    "pack": "kemasan",
    "peking": "kemasan",
    "paking": "kemasan",
    "packaging": "kemasan",
    "rapih": "rapi",
    "rapii": "rapi",
    "sampe": "sampai",
    "smpe": "sampai",
    "nyampe": "sampai",
    "dtg": "datang",
    "dtng": "datang",
    "krm": "kirim",
    "kirimny": "kirimnya",
    "pengirimanya": "pengirimannya",
    "ongkir": "ongkos kirim",
    "hrg": "harga",
    "hrga": "harga",
    "mrh": "murah",
    "mhl": "mahal",
    "buble": "bubble",
    "bublewrap": "bubble wrap",
    "bubblewrap": "bubble wrap",
    "bales": "balas",
    "bls": "balas",
    "respon": "respons",
    "responsif": "responsif",
    "ramahhh": "ramah",
    "sesui": "sesuai",
    "ssuai": "sesuai",
    "sesuaiii": "sesuai",
    "psn": "pesan",
    "psnan": "pesanan",
    "pesen": "pesan",
    "pesenan": "pesanan",
    "ord": "order",
    "orderan": "pesanan",
    "mksh": "terima kasih",
    "makasih": "terima kasih",
    "mksih": "terima kasih",
    "trmksh": "terima kasih",
    "tks": "terima kasih",
    "thx": "terima kasih",
    "tq": "terima kasih",
    "sy": "saya",
    "sya": "saya",
    "aq": "aku",
    "ak": "aku",
    "syang": "sayang",
    "syg": "sayang",
    "jd": "jadi",
    "jdi": "jadi",
    "sm": "sama",
    "sma": "sama",
    "lg": "lagi",
    "lgi": "lagi",
    "trs": "terus",
    "trus": "terus",
    "bs": "bisa",
    "bsa": "bisa",
    "dpt": "dapat",
    "dapet": "dapat",
    "pke": "pakai",
    "pake": "pakai",
    "pk": "pakai",
    "liat": "lihat",
    "lht": "lihat",
    "bnyk": "banyak",
    "byk": "banyak",
    "skl": "sekali",
    "skli": "sekali",
    "bener": "benar",
    "bnr": "benar",
    "bgtu": "begitu",
    "gpp": "tidak apa apa",
    "gapapa": "tidak apa apa",
    "pa2": "apa apa",
    "jgn": "jangan",
    "hrs": "harus",
    "msh": "masih",
    "msih": "masih",
    "sj": "saja",
    "sja": "saja",
    "aj": "saja",
    "aja": "saja",
    "doang": "saja",
    "oke": "bagus",
    "ok": "bagus",
    "okey": "bagus",
    "sip": "bagus",
    "sipp": "bagus",
    "jos": "bagus",
    "joss": "bagus",
    "top": "terbaik",
    "zonk": "buruk",
    "ancur": "hancur",
    "parahhh": "parah",
    "kecewaa": "kecewa",
    "bintang": "bintang",
    "bntg": "bintang",
    "bntng": "bintang",
    "cptan": "cepatan",
    "smoga": "semoga",
    "mg": "semoga",
    "awettt": "awet",
    "brfungsi": "berfungsi",
    "berfungs": "berfungsi",
    "rusakk": "rusak",
    "cacatt": "cacat",
    "komplen": "komplain",
    "retur": "pengembalian",
    "refund": "pengembalian dana",
}

# Precompile regex patterns for fast normalization
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_ELONGATE_RE = re.compile(r"([a-zA-Z])\1{2,}")
_REPEATED_PUNCT_RE = re.compile(r"([!?.])\1+")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U00002600-\U000027BF"
    "\U0001FA00-\U0001FAFF"
    "]",
    flags=re.UNICODE,
)

# 4 Marketplace Aspect Triggers (applied on slang-normalized text)
ASPECT_KEYWORDS: Dict[str, List[str]] = {
    "Product_Quality": [
        "barang", "produk", "kualitas", "bahan", "material", "fungsi", "berfungsi",
        "nyala", "mati", "rusak", "cacat", "palsu", "original", "awet", "pecah",
        "bocor", "sobek", "luntur", "warna", "ukuran", "size", "desain", "model",
        "fitur", "suara", "layar", "baterai", "mesin", "rasa", "aroma", "wangi",
        "exp", "expired", "kadaluarsa", "lengkap", "kurang", "salah kirim",
        "sesuai", "bagus", "jelek", "buruk", "mantap", "keren", "puas", "kecewa",
        "hancur", "patah", "retak", "kotor", "bekas", "copot", "error", "normal",
    ],
    "Price_Value": [
        "harga", "murah", "mahal", "terjangkau", "sebanding", "diskon", "promo",
        "ongkos kirim", "budget", "hemat", "bersaing", "ekonomis", "worth",
        "kantong", "mahalnya", "murahnya", "kemahalan", "kemurahan", "bonus",
        "gratis", "cashback", "potongan",
    ],
    "Delivery_Logistics": [
        "kirim", "pengiriman", "dikirim", "kurir", "sampai", "datang", "tiba",
        "cepat", "lambat", "telat", "terlambat", "lama", "paket", "ekspedisi",
        "jne", "jnt", "j&t", "sicepat", "anteraja", "gosend", "gojek", "grab",
        "ninja", "tiki", "pos", "wahana", "estimasi", "delay", "tepat waktu",
        "nyasar", "hilang", "diantar", "antar",
    ],
    "Packaging_Service": [
        "kemasan", "bungkus", "bubble", "kardus", "dus", "kotak", "box", "rapi",
        "aman", "penyok", "segel", "penjual", "toko", "admin", "respons",
        "responsif", "ramah", "pelayanan", "layanan", "service", "amanah",
        "komplain", "chat", "balas", "komunikasi", "penipu", "tipu", "bohong",
        "pelit", "sopan", "judes", "fast", "slow", "pengembalian",
    ],
}

# Fixed 20% held-out keywords per aspect for the OOV Lexicon-Masked Generalization Benchmark
OOV_MASKED_KEYWORDS: Dict[str, List[str]] = {
    "Product_Quality": [
        "kualitas", "awet", "cacat", "original", "palsu", "berfungsi",
        "bocor", "sobek", "kadaluarsa", "luntur",
    ],
    "Price_Value": ["terjangkau", "hemat", "sebanding", "bersaing", "ekonomis"],
    "Delivery_Logistics": [
        "ekspedisi", "terlambat", "estimasi", "delay", "tepat waktu", "kurir", "diantar",
    ],
    "Packaging_Service": [
        "bubble", "ramah", "amanah", "komunikasi", "responsif", "pelayanan", "penyok",
    ],
}

POS_OPINION_WORDS = {
    "bagus", "mantap", "keren", "puas", "memuaskan", "sesuai", "cepat", "rapi",
    "aman", "ramah", "original", "terbaik", "direkomendasikan", "berfungsi",
    "awet", "normal", "lancar", "murah", "terjangkau", "hemat", "bersaing",
    "amanah", "responsif", "sopan", "lengkap", "nyaman", "enak", "wangi",
    "harum", "bersih", "mulus", "kokoh", "kuat", "jernih", "tajam", "empuk",
    "tebal", "halus", "lucu", "cantik", "cakep", "hebat", "luar biasa", "alhamdulillah",
    "terima kasih", "sukses", "pertahankan", "langganan", "worth", "senang", "suka",
    "cinta", "sayang", "nikmat", "segar", "juara", "paten", "gerak cepat", "mantap betul",
}

NEG_OPINION_WORDS = {
    "jelek", "buruk", "rusak", "cacat", "palsu", "kecewa", "mengecewakan",
    "parah", "bohong", "penipu", "tipu", "pecah", "bocor", "sobek", "hilang",
    "lambat", "telat", "terlambat", "lama", "mahal", "kemahalan", "penyok",
    "kotor", "bekas", "patah", "retak", "luntur", "mati", "error", "hancur",
    "copot", "kurang", "tidak sesuai", "salah", "kadaluarsa", "basi", "bau",
    "tipis", "kasar", "panas", "lemas", "macet", "susah", "ribet", "judes",
    "pelit", "cuek", "menyesal", "rugi", "kapok", "parah", "sampah", "abal",
    "zonk", "bengkok", "berkarat", "jamuran", "bengkak", "berisik", "getar",
}

NEGATION_WORDS = {"tidak", "bukan", "belum", "kurang", "tanpa", "jangan", "anti"}
CONTRASTIVE_WORDS = {
    "tapi", "tetapi", "namun", "cuma", "hanya", "sayang", "sayangnya",
    "padahal", "meski", "meskipun", "walau", "walaupun", "kendati",
}


def set_all_seeds(seed: int = RANDOM_STATE) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_indonesian_text(raw_text: Any) -> Tuple[str, int, int]:
    """Normalize Indonesian marketplace text while counting slang substitutions and elongations.

    Returns:
        (normalized_text, slang_replacements_count, elongation_count)
    """
    if raw_text is None or (isinstance(raw_text, float) and np.isnan(raw_text)):
        return "", 0, 0
    txt = html.unescape(str(raw_text))
    txt = _URL_RE.sub(" ", txt)
    txt = _HTML_TAG_RE.sub(" ", txt)
    txt = txt.lower()

    elong_matches = _ELONGATE_RE.findall(txt)
    elong_count = len(elong_matches)
    txt = _ELONGATE_RE.sub(r"\1", txt)

    # Separate punctuation cleanly so word boundaries match slang reliably
    txt = re.sub(r"([.,!?;:/()\"'\[\]])", r" \1 ", txt)
    tokens = txt.split()
    out_tokens: List[str] = []
    slang_hits = 0
    for tok in tokens:
        if tok in SLANG_DICT:
            rep = SLANG_DICT[tok]
            if rep != tok:
                slang_hits += 1
            out_tokens.append(rep)
        else:
            out_tokens.append(tok)
    clean = " ".join(out_tokens)
    clean = re.sub(r"\s+([.,!?;:])", r"\1", clean)
    clean = _WHITESPACE_RE.sub(" ", clean).strip()
    return clean, slang_hits, elong_count


def mask_oov_aspect_keywords(clean_text: str) -> str:
    """Mask held-out 20% aspect trigger keywords for OOV generalization evaluation."""
    masked = clean_text
    for kw_list in OOV_MASKED_KEYWORDS.values():
        for kw in kw_list:
            masked = re.sub(rf"\b{re.escape(kw)}\b", "[MASK]", masked)
    return masked


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-label / binary Expected Calibration Error (ECE) over n_bins."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if y_prob.ndim == 2 and y_prob.shape[1] > 1:
        conf = np.max(y_prob, axis=1)
        pred = np.argmax(y_prob, axis=1)
        acc = (pred == y_true).astype(float)
    else:
        p1 = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
        conf = np.where(p1 >= 0.5, p1, 1.0 - p1)
        pred = (p1 >= 0.5).astype(int)
        acc = (pred == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def multiclass_brier_score(y_true: np.ndarray, y_prob: np.ndarray, n_classes: int) -> float:
    """Compute multi-class (or binary) Brier score."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if n_classes == 2:
        p1 = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
        return float(brier_score_loss(y_true, np.clip(p1, 0.0, 1.0)))
    one_hot = np.eye(n_classes, dtype=float)[y_true]
    return float(np.mean(np.sum((y_prob - one_hot) ** 2, axis=1)))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    n_classes: Optional[int] = None,
) -> Dict[str, float]:
    """Compute comprehensive SINTA-1/2 classification metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if n_classes is None:
        n_classes = int(max(np.max(y_true), np.max(y_pred)) + 1)

    res: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }

    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        if n_classes == 2:
            p1 = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
            p1 = np.clip(p1, 1e-7, 1.0 - 1e-7)
            try:
                res["roc_auc"] = float(roc_auc_score(y_true, p1))
            except ValueError:
                res["roc_auc"] = float("nan")
            try:
                res["pr_auc"] = float(average_precision_score(y_true, p1))
            except ValueError:
                res["pr_auc"] = float("nan")
            res["brier_score"] = multiclass_brier_score(y_true, p1, 2)
            res["ece"] = expected_calibration_error(y_true, p1)
        else:
            # Renormalize rows safely
            row_sums = y_prob.sum(axis=1, keepdims=True)
            row_sums = np.where(row_sums <= 0, 1.0, row_sums)
            probs = y_prob / row_sums
            present = np.unique(y_true)
            if len(present) == n_classes:
                try:
                    res["roc_auc"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
                except ValueError:
                    res["roc_auc"] = float("nan")
                y_oh = np.eye(n_classes)[y_true]
                try:
                    res["pr_auc"] = float(average_precision_score(y_oh, probs, average="macro"))
                except ValueError:
                    res["pr_auc"] = float("nan")
            else:
                res["roc_auc"] = float("nan")
                res["pr_auc"] = float("nan")
            res["brier_score"] = multiclass_brier_score(y_true, probs, n_classes)
            res["ece"] = expected_calibration_error(y_true, probs)
    else:
        res["roc_auc"] = float("nan")
        res["pr_auc"] = float("nan")
        res["brier_score"] = float("nan")
        res["ece"] = float("nan")
    return res


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred_or_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1000,
    seed: int = RANDOM_STATE,
) -> Tuple[float, float]:
    """Compute stratified-free 95% percentile bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    arr = np.asarray(y_pred_or_prob)
    n = len(y_true)
    vals: List[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        try:
            v = metric_fn(y_true[idx], arr[idx])
            if not np.isnan(v):
                vals.append(float(v))
        except Exception:
            continue
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, float]:
    """Paired McNemar test comparing predictions of model A vs model B on exact same test items."""
    y_true = np.asarray(y_true)
    ca = (np.asarray(pred_a) == y_true)
    cb = (np.asarray(pred_b) == y_true)
    n01 = int(np.sum((~ca) & cb))  # A wrong, B right
    n10 = int(np.sum(ca & (~cb)))  # A right, B wrong
    n_disc = n01 + n10
    if n_disc == 0:
        return {"n01": 0, "n10": 0, "stat": 0.0, "p_value": 1.0}
    if n_disc < 25:
        res = stats.binomtest(min(n01, n10), n=n_disc, p=0.5, alternative="two-sided")
        return {"n01": n01, "n10": n10, "stat": float(n10 - n01), "p_value": float(res.pvalue)}
    chi2 = ((abs(n01 - n10) - 1.0) ** 2) / n_disc
    pval = float(stats.chi2.sf(chi2, df=1))
    return {"n01": n01, "n10": n10, "stat": float(chi2), "p_value": pval}
