from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .base import normalize_gloss

# Paper: 24 static (letters without J/Z) + 16 dynamic (J, Z + 14 words).
_STATIC_LETTERS = set("abcdefghiklmnopqrstuvwxy")
_DYNAMIC_LETTERS = {"j", "z"}
_WORD_GLOSSES = {
    "bad",
    "deaf",
    "fine",
    "good",
    "goodbye",
    "hello",
    "hungry",
    "me",
    "no",
    "please",
    "sorry",
    "thankyou",
    "yes",
    "you",
}

_SUBJECT_RE = re.compile(r"(?:^|/)(?P<id>\d{3})(?:/|$)")


def parse_asl_dataglove_sample(sample: dict[str, Any], local_path: Path | None) -> dict[str, Any]:
    rel = sample.get("file_path") or sample.get("archive_path") or sample.get("file_name") or ""
    gloss = normalize_gloss(Path(rel).stem) or Path(rel).stem
    signer_id = sample.get("signer_id")
    match = _SUBJECT_RE.search(rel.replace("\\", "/"))
    if match:
        signer_id = f"subject_{match.group('id')}"

    gesture_type = "word"
    is_static = None
    if gloss in _WORD_GLOSSES:
        is_static = False
    elif gloss in _DYNAMIC_LETTERS:
        is_static = False
    elif len(gloss) == 1 and gloss in _STATIC_LETTERS:
        is_static = True
        gesture_type = "letter"

    return {
        "label": gloss,
        "label_type": "gloss",
        "signer_id": signer_id,
        "metadata": {
            **(sample.get("metadata") or {}),
            "gesture_type": gesture_type,
            "is_static_gesture": is_static,
            "sample_rate_hz": 100,
            "window_seconds": 1.5,
            "trials_per_session": 10,
            "feature_count": 21,
        },
    }
