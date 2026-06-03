from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .base import normalize_gloss


# KSLC Train.csv (yonaschanie/kslc-dataset) — long format on Kaggle:
#   img_IDS, Label
# e.g. ImageID_33HMDMJ3, Temple
# Some mirrors use wide format (one gloss column per sign); we support both.
_ID_COLUMNS = {"img_ids", "img_id", "imageid", "image_id", "filename", "file"}
_LABEL_COLUMNS = {"label", "class", "gloss", "sign", "target"}
_SKIP_COLUMNS = {"id", "ids", "row_id", "index"}


def _find_train_csv(raw_root: Path) -> Path | None:
    for name in ("Train.csv", "train.csv"):
        for base in (raw_root, raw_root.parent):
            path = base / name
            if path.is_file():
                return path
    return None


def _pick_field(fields: list[str], candidates: set[str]) -> str | None:
    for field in fields:
        key = field.strip().lower().replace(" ", "_")
        if key in candidates or any(c in key for c in candidates):
            return field
    return None


def load_kslc_train_labels(train_csv: Path) -> dict[str, str]:
    """Return image stem (lowercase) -> gloss from KSLC Train.csv."""
    with train_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return {}
        fields = list(reader.fieldnames)
        id_field = _pick_field(fields, _ID_COLUMNS) or fields[0]
        label_field = _pick_field(fields, _LABEL_COLUMNS)

        if label_field is not None:
            return _load_long(reader, id_field, label_field)

        return _load_wide(reader, fields, id_field)


def _load_long(reader: csv.DictReader, id_field: str, label_field: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for row in reader:
        image_id = (row.get(id_field) or "").strip()
        label = (row.get(label_field) or "").strip()
        if image_id and label and label.lower() not in {"nan", "null"}:
            mapping[Path(image_id).stem.lower()] = normalize_gloss(label) or label
    return mapping


def _load_wide(reader: csv.DictReader, fields: list[str], id_field: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    gloss_fields = [f for f in fields if f != id_field and f.strip().lower() not in _SKIP_COLUMNS]
    for row in reader:
        image_id = (row.get(id_field) or "").strip()
        if not image_id:
            continue
        for field in gloss_fields:
            value = (row.get(field) or "").strip()
            if value and value.lower() not in {"nan", "null", ""}:
                mapping[Path(image_id).stem.lower()] = normalize_gloss(field) or field
                break
    return mapping


# Backward-compatible alias used by build_unified_image_manifest
_load_kslc_wide_labels = load_kslc_train_labels


_KSLC_CACHE: dict[str, dict[str, str]] = {}


def parse_kslc_sample(sample: dict[str, Any], local_path: Path | None) -> dict[str, Any]:
    raw_root = _resolve_raw_root(sample, local_path)
    cache_key = str(raw_root) if raw_root else ""
    if cache_key not in _KSLC_CACHE:
        train_csv = _find_train_csv(raw_root) if raw_root else None
        _KSLC_CACHE[cache_key] = load_kslc_train_labels(train_csv) if train_csv else {}

    rel = sample.get("file_path") or sample.get("file_name") or ""
    stem = Path(rel).stem.lower()
    gloss = _KSLC_CACHE[cache_key].get(stem)
    split = _split_from_csv_name(raw_root)

    return {
        "label": gloss,
        "label_type": "gloss",
        "split": split or sample.get("split"),
        "task": "static_sign_recognition" if gloss else "self_supervised_pretraining",
        "metadata": {
            **(sample.get("metadata") or {}),
            "label_from_train_csv": gloss is not None,
            "train_csv_found": bool(_KSLC_CACHE[cache_key]),
        },
    }


def _resolve_raw_root(sample: dict[str, Any], local_path: Path | None) -> Path:
    if local_path is not None:
        for parent in local_path.parents:
            if parent.name == sample.get("source_dataset", "kslc_images"):
                return parent
        return local_path.parents[2] if len(local_path.parents) >= 3 else local_path.parent
    subdir = sample.get("source_dataset", "kslc_images")
    return Path("data/raw/kenyan") / subdir


def _split_from_csv_name(raw_root: Path) -> str | None:
    if (raw_root / "Train.csv").is_file():
        return "train"
    return None
