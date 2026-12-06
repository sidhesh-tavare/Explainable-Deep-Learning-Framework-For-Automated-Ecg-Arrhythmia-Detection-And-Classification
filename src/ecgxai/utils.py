from __future__ import annotations

import csv
import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np


def set_seeds(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and TensorFlow. `deterministic` also forces deterministic TF ops (slower)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    if deterministic:
        tf.config.experimental.enable_op_determinism()


def make_run_id(name: str, seed: int) -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}_{name}_s{seed}"


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj, path: Path) -> None:
    Path(path).write_text(json.dumps(to_jsonable(obj), indent=2), encoding="utf-8")


def append_csv_row(row: dict, path: Path) -> None:
    """Append one row; if new columns appear, the file is rewritten with the union of columns."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, fields = [], list(row)
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            fields = list(reader.fieldnames or []) + [k for k in row if k not in (reader.fieldnames or [])]
    rows.append({k: row.get(k, "") for k in fields})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
