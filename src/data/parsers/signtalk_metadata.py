from __future__ import annotations

from pathlib import Path
from typing import Any

_SENTENCE_META: dict[int, dict[str, Any]] = {}


def load_signtalk_metadata_from_xlsx(path: Path) -> dict[int, dict[str, Any]]:
    import pandas as pd

    df = pd.read_excel(path)
    col_map = {c.strip().lower(): c for c in df.columns}
    id_col = col_map.get("sentence id") or "Sentence ID"
    text_col = col_map.get("sentence text") or "Sentence Text"
    cat_col = col_map.get("category") or "Category"

    out: dict[int, dict[str, Any]] = {}
    for _, row in df.iterrows():
        sid = row[id_col]
        if sid is None or (isinstance(sid, float) and sid != sid):
            continue
        sentence_id = int(sid)
        text = str(row[text_col]).strip() if row[text_col] is not None else ""
        category = str(row[cat_col]).strip() if cat_col in row and row[cat_col] is not None else None
        out[sentence_id] = {
            "sentence_text": text,
            "sentence_category": category,
            "n_words": len(text.split()) if text else 0,
        }
    return out


def set_signtalk_metadata_map(meta: dict[int, dict[str, Any]]) -> None:
    global _SENTENCE_META
    _SENTENCE_META = meta


def signtalk_metadata_for_id(sentence_id: int) -> dict[str, Any] | None:
    return _SENTENCE_META.get(sentence_id)
