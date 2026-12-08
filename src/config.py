"""Configuration, path resolution, environment inspection, and I/O helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_SEED = 42
DEFAULT_MODEL_NAME = "facebook/bart-base"
DEFAULT_MAX_INPUT_LENGTH = 512
DEFAULT_MAX_TARGET_LENGTH = 64
ROUGE_METRICS = ("rouge1", "rouge2", "rougeL")
ROUGE_SCALE = "percentage_0_100"
ROUNDING_DECIMALS = 4


def resolve_path(path_value: str | Path, base: Path = PROJECT_ROOT) -> Path:
    """Resolve a path relative to the project root unless already absolute."""
    path = Path(path_value)
    return path if path.is_absolute() else (base / path).resolve()


def resolve_output_dir(output_dir: str | Path | None) -> Path:
    """Resolve the run output directory relative to the project root."""
    if output_dir is None:
        return DEFAULT_OUTPUT_DIR
    return resolve_path(output_dir, PROJECT_ROOT)


def ensure_dir(path: Path) -> Path:
    """Create directory and parents if missing, then return the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_environment_info() -> dict[str, Any]:
    """Capture runtime Python, hardware, and library metadata."""
    info: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["cuda_device_name"] = props.name
        info["cuda_total_vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    else:
        info["cuda_device_name"] = "cpu"
        info["cuda_total_vram_gb"] = 0.0
        info["bf16_supported"] = False

    try:
        import datasets
        import matplotlib
        import rouge_score
        import transformers

        info["library_versions"] = {
            "datasets": datasets.__version__,
            "transformers": transformers.__version__,
            "matplotlib": matplotlib.__version__,
            "rouge_score": getattr(rouge_score, "__version__", "0.1.2"),
        }
    except Exception:
        pass
    return info


def read_json(path: Path) -> Any:
    """Read UTF-8 JSON file."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any, indent: int = 2) -> None:
    """Write UTF-8 JSON file, creating parent directories if needed."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
        f.write("\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL file into a list of dictionaries."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write an iterable of dicts to UTF-8 JSONL and return count written."""
    ensure_dir(path.parent)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def hash_id_list(ids: Iterable[str]) -> str:
    """Compute a stable SHA-256 digest of an ordered sequence of IDs."""
    h = hashlib.sha256()
    for item in ids:
        h.update(str(item).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()
