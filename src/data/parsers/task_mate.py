from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .base import normalize_gloss
from .kslc import _load_kslc_wide_labels


def _find_label_csv(raw_root: Path) -> Path | None:
    for name in ("Train.csv", "train.csv", "labels.csv", "Labels.csv"):
        for base in (raw_root, raw_root.parent):
            path = base / name
            if path.is_file():
                return path
    return None


def _load_labels(csv_path: Path) -> dict[str, str]:
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return {}
        fields = list(reader.fieldnames)
        lower = [f.lower() for f in fields]
        if any("church" in f or "friend" in f for f in lower) or len(fields) > 5:
            return _load_kslc_wide_labels(csv_path)
        mapping: dict[str, str] = {}
        id_field = None
        label_field = None
        for field in fields:
            key = field.lower()
            if "image" in key and "id" in key or key in {"img_ids", "filename"}:
                id_field = field
            if key in {"label", "class", "gloss", "sign"}:
                label_field = field
        if not id_field or not label_field:
            return _load_kslc_wide_labels(csv_path)
        for row in reader:
            image_id = (row.get(id_field) or "").strip()
            label = (row.get(label_field) or "").strip()
            if image_id and label:
                mapping[Path(image_id).stem.lower()] = normalize_gloss(label) or label
        return mapping


_TASK_MATE_CACHE: dict[str, dict[str, str]] = {}


def parse_task_mate_sample(sample: dict[str, Any], local_path: Path | None) -> dict[str, Any]:
    raw_root = _resolve_raw_root(local_path)
    cache_key = str(raw_root)
    if cache_key not in _TASK_MATE_CACHE:
        csv_path = _find_label_csv(raw_root)
        _TASK_MATE_CACHE[cache_key] = _load_labels(csv_path) if csv_path else {}

    rel = sample.get("file_path") or sample.get("file_name") or ""
    stem = Path(rel).stem.lower()
    gloss = _TASK_MATE_CACHE[cache_key].get(stem)
    has_csv = bool(_TASK_MATE_CACHE[cache_key])

    if gloss:
        task = "static_sign_recognition"
        label = gloss
    elif has_csv:
        task = "static_sign_recognition"
        label = None
    else:
        task = "self_supervised_pretraining"
        label = "unlabeled"

    return {
        "label": label,
        "label_type": "gloss" if gloss else "none",
        "task": task,
        "metadata": {
            **(sample.get("metadata") or {}),
            "label_from_csv": gloss is not None,
            "label_csv_found": has_csv,
            "note": "Prefer kslc_images (Train.csv on Kaggle). Likely duplicate of KSLC Zindi data.",
        },
    }


def _resolve_raw_root(local_path: Path | None) -> Path:
    if local_path is None:
        return Path("data/raw/kenyan/task_mate_ksl_images")
    for parent in local_path.parents:
        if parent.name == "task_mate_ksl_images":
            return parent
    return local_path.parents[2] if len(local_path.parents) >= 3 else local_path.parent
