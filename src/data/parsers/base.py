from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable


ParserFn = Callable[[dict[str, Any], Path | None], dict[str, Any]]


def enrich_sample(
    sample: dict[str, Any],
    raw_root: Path | None,
    parsers: dict[str, ParserFn],
) -> dict[str, Any]:
    """Apply a dataset-specific parser to fix label, signer_id, and split fields."""
    dataset_id = sample.get("source_dataset")
    if not dataset_id or dataset_id not in parsers:
        return sample
    rel = sample.get("file_path") or sample.get("file_name")
    local_path = None
    if raw_root and rel:
        candidate = raw_root / rel if not str(rel).startswith("data/") else Path(rel)
        if not candidate.is_file() and sample.get("file_path"):
            candidate = Path(sample["file_path"])
        local_path = candidate if candidate.is_file() else None
    updated = dict(sample)
    updated.update(parsers[dataset_id](sample, local_path))
    label = updated.get("label")
    lang = updated.get("language_code")
    if label and lang and not updated.get("unified_label"):
        blocked = {x.upper() for x in ("CASL", "TEST", "TRAIN")}
        if str(label).upper() not in blocked:
            updated["unified_label"] = f"{lang}::{label}"
    return updated


def infer_split_from_path(path: str) -> str | None:
    parts = [p.lower() for p in Path(path).parts]
    for name in parts:
        if name in {"train", "training"}:
            return "train"
        if name in {"val", "valid", "validation"}:
            return "val"
        if name == "test":
            return "test"
    return None


def normalize_gloss(text: str | None) -> str | None:
    if not text:
        return None
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or None
