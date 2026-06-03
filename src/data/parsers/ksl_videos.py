from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .base import infer_split_from_path, normalize_gloss
from .ksl_splits import split_info_for_path


_SIGNER_REP = re.compile(r"signer[_\s]?(\d+)", re.I)


def parse_ksl_video_sample(sample: dict[str, Any], local_path: Path | None) -> dict[str, Any]:
    rel = sample.get("file_path") or sample.get("file_name") or ""
    parts = Path(rel).parts
    gloss = None
    signer_id = None
    repetition = None

    if len(parts) >= 2:
        gloss = normalize_gloss(parts[-2])
    elif len(parts) == 1:
        gloss = normalize_gloss(Path(parts[0]).stem.split("_")[0])

    stem = Path(rel).stem
    match = _SIGNER_REP.search(stem)
    if match:
        signer_id = f"signer_{match.group(1)}"
    rep_match = re.search(r"_(\d+)$", stem)
    if rep_match:
        repetition = int(rep_match.group(1))

    csv_fields = split_info_for_path(rel)
    csv_meta = csv_fields.pop("metadata", {})
    split = csv_fields.get("split") or infer_split_from_path(rel) or sample.get("split")
    label = gloss or csv_meta.get("csv_class") or sample.get("label")

    return {
        "label": label,
        "label_type": "gloss",
        "signer_id": signer_id or sample.get("signer_id"),
        "split": split,
        "metadata": {
            **(sample.get("metadata") or {}),
            **csv_meta,
            "repetition": repetition,
        },
    }
