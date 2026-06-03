from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .base import normalize_gloss


# Example path:
# health1/health1_signer1_rep1_sentences/sentences0000/frame_0042.jpg
_SIGNER_REP = re.compile(
    r"(?P<domain>health\d+|kep\d+|police\d+|supplementary)_signer(?P<signer>\d+)_rep(?P<rep>\d+)_sentences",
    re.I,
)


def parse_gsl_frame_sample(sample: dict[str, Any], local_path: Path | None) -> dict[str, Any]:
    rel = sample.get("file_path") or sample.get("file_name") or ""
    parts = Path(rel).parts
    domain = None
    signer_id = None
    repetition = None
    sentence_folder = None
    frame_index = None

    for part in parts:
        match = _SIGNER_REP.search(part)
        if match:
            domain = match.group("domain").lower()
            signer_id = f"signer_{match.group('signer')}"
            repetition = int(match.group("rep"))
        if part.lower().startswith("sentences") and part[8:].isdigit():
            sentence_folder = part
        if part.lower().startswith("frame_") and part.lower().endswith((".jpg", ".jpeg", ".png")):
            try:
                frame_index = int(part.lower().split("_")[1].split(".")[0])
            except ValueError:
                frame_index = None

    # No per-frame gloss — label is the sentence clip id; frames share one sequence label.
    clip_id = "/".join(p for p in parts if "sentences" in p.lower() or "signer" in p.lower())[:120]
    label = sentence_folder or clip_id or None

    return {
        "label": normalize_gloss(label),
        "label_type": "sequence_id",
        "level": "sentence",
        "task": "sentence_level_understanding",
        "domain": domain or sample.get("domain"),
        "signer_id": signer_id or sample.get("signer_id"),
        "split": sample.get("split"),
        "metadata": {
            **(sample.get("metadata") or {}),
            "frame_index": frame_index,
            "repetition": repetition,
            "sentence_folder": sentence_folder,
            "is_video_frame": True,
        },
    }
