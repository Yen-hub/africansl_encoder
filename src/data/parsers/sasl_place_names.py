from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .base import normalize_gloss
from .sasl_place_metadata import metadata_for_video_filename


# Fulton 01.mp4 -> gloss Fulton, variant 01
_VARIANT = re.compile(r"^(.+?)\s+(\d+)$")


def parse_sasl_place_sample(sample: dict[str, Any], local_path: Path | None) -> dict[str, Any]:
    rel = sample.get("file_path") or sample.get("file_name") or ""
    stem = Path(rel).stem
    gloss = sample.get("label")
    variant = None

    match = _VARIANT.match(stem)
    if match:
        gloss = normalize_gloss(match.group(1)) or match.group(1)
        variant = match.group(2)
    else:
        gloss = normalize_gloss(stem) or stem

    xlsx_meta = metadata_for_video_filename(Path(rel).name)
    spoken = xlsx_meta.get("spoken_place_name")
    return {
        "label": gloss,
        "label_type": "gloss",
        "domain": "place_names",
        "task": "place_name_recognition",
        "metadata": {
            **(sample.get("metadata") or {}),
            **xlsx_meta,
            "place_variant": variant,
            "spoken_place_name": spoken,
        },
    }
