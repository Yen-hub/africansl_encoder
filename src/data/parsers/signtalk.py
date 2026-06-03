from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .signtalk_metadata import signtalk_metadata_for_id

_STEM_RE = re.compile(r"^(\d+)([A-Za-z])$")


def parse_signtalk_video_stem(stem: str) -> tuple[int, str] | None:
    match = _STEM_RE.match(stem)
    if not match:
        return None
    return int(match.group(1)), match.group(2).upper()


def parse_signtalk_sample(sample: dict[str, Any], local_path: Path | None) -> dict[str, Any]:
    rel = sample.get("file_path") or sample.get("file_name") or ""
    stem = Path(rel).stem
    parsed = parse_signtalk_video_stem(stem)
    meta = sample.get("metadata") or {}

    if not parsed:
        return {
            "label": None,
            "label_type": "none",
            "metadata": {**meta, "parse_error": "unexpected_filename"},
        }

    sentence_id, variant = parsed
    sent_meta = signtalk_metadata_for_id(sentence_id) or {}
    sentence_text = sent_meta.get("sentence_text")
    category = sent_meta.get("sentence_category")

    return {
        "label": sentence_text,
        "label_type": "translation" if sentence_text else "none",
        "unified_label": f"{sample.get('language_code')}::sent_{sentence_id}",
        "metadata": {
            **meta,
            "sentence_id": sentence_id,
            "sentence_variant": variant,
            "sentence_category": category,
            "n_words": sent_meta.get("n_words"),
            "has_word_segmentation": False,
            "word_segmentation_note": "Published Metadata.xlsx has sentence text only, not per-sign timestamps.",
        },
    }
