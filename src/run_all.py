"""Master pipeline runner executing Stage A through Stage F and writing run_manifest.json."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import torch

from config import (
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    ROOT_DIR,
    TABLES_DIR,
)

SCRIPTS: List[str] = [
    "01_ingest_and_audit.py",
    "02_train_baselines.py",
    "03_train_indobert_models.py",
    "04_deceptive_detection_and_ablation.py",
    "05_trust_score_and_efficiency.py",
    "06_generate_figures.py",
]


def main() -> None:
    t_total = time.perf_counter()
    src_dir = Path(__file__).resolve().parent
    timings: Dict[str, float] = {}

    for s in SCRIPTS:
        script_path = src_dir / s
        print(f"\n==================== RUNNING {s} ====================")
        ts = time.perf_counter()
        proc = subprocess.run([sys.executable, str(script_path)], check=False)
        if proc.returncode != 0:
            raise SystemExit(f"Script {s} failed with exit code {proc.returncode}")
        timings[s] = round(time.perf_counter() - ts, 2)

    audit = json.loads((TABLES_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "step_timings_sec": timings,
        "total_runtime_sec": round(time.perf_counter() - t_total, 2),
        "dataset_sha256": {k: v["sha256"] for k, v in audit["downloads"].items()},
        "tables_generated": sorted([p.name for p in TABLES_DIR.glob("*")]),
        "figures_generated": sorted([p.name for p in FIGURES_DIR.glob("*.png")]),
        "models_generated": sorted([p.name for p in MODELS_DIR.glob("*")]),
    }
    (TABLES_DIR / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[run_all] Full pipeline finished in {manifest['total_runtime_sec']}s.")


if __name__ == "__main__":
    main()
