from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

_SPLIT_MAP: dict[str, dict[str, str]] | None = None


def set_ksl_splits_map(mapping: dict[str, dict[str, str]]) -> None:
    global _SPLIT_MAP
    _SPLIT_MAP = mapping


def load_ksl_splits_from_csv(csv_path: Path) -> dict[str, dict[str, str]]:
    """Map relative_path and filename -> {split, class, relative_path}."""
    mapping: dict[str, dict[str, str]] = {}
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rel = (row.get("relative_path") or "").strip().replace("\\", "/")
            fname = (row.get("filename") or "").strip()
            split = (row.get("split") or "").strip().lower()
            if split == "validation":
                split = "val"
            gloss = (row.get("class") or "").strip()
            entry = {"split": split or None, "class": gloss, "relative_path": rel}
            if rel:
                mapping[rel.lower()] = entry
            if fname:
                mapping[fname.lower()] = entry
    return mapping


def split_info_for_path(file_path: str) -> dict[str, Any]:
    if not _SPLIT_MAP:
        return {}
    key = file_path.replace("\\", "/").lower()
    entry = _SPLIT_MAP.get(key) or _SPLIT_MAP.get(Path(key).name.lower())
    if not entry:
        return {}
    return {
        "split": entry.get("split"),
        "metadata": {
            "split_from_csv": True,
            "csv_relative_path": entry.get("relative_path"),
            "csv_class": entry.get("class"),
        },
    }
