from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .base import normalize_gloss


# CASL SIGNS WORDS.pdf table:  S/NO  CODE  SIGN WORD  ENGLISH  # of Signers
# Example row: 1 G001 Appeler To call 14
_ROW = re.compile(r"^\s*\d+\s+(G\d{3})\s+(.+?)\s+(\d+)\s*$", re.M)
_FILE_CODE = re.compile(r"G(?P<code>\d{3})", re.I)

# English glosses are usually the last 1–4 tokens before the signer count.
_ENGLISH_TAIL_WORDS = {
    "call", "blue", "how", "hard", "family", "sign", "fight", "gift", "chair", "sleep",
    "school", "cold", "war", "wrong", "brown", "beggar", "thanks", "know", "black",
    "forget", "papa", "police", "radio", "seasons", "yourself", "seven", "awkwardly",
    "deaf", "taxi", "tiger", "accident", "good", "white", "comical", "concentrate",
    "pencil", "sorry", "difficult", "water", "hearing", "soccer", "goalkeeper", "juice",
    "lion", "mom", "motorbike", "not", "claus", "whatever", "what", "issue", "region",
    "red", "mock", "practice", "stubborn", "green", "quickly", "car", "flight", "car",
}


def _split_sign_and_english(rest: str) -> tuple[str, str | None]:
    """Best-effort split of French sign phrase and English gloss from PDF row tail."""
    tokens = rest.split()
    if len(tokens) <= 1:
        return rest, None
    # Walk backward to find where English tail likely starts (last 1-4 tokens).
    for n in range(1, min(5, len(tokens))):
        tail = [t.lower().strip("(),") for t in tokens[-n:]]
        if any(t in _ENGLISH_TAIL_WORDS for t in tail):
            french = " ".join(tokens[:-n]).strip()
            english = " ".join(tokens[-n:]).strip()
            return french or rest, english or None
    return rest, None


def load_casl_gloss_map_from_pdf(pdf_path: Path) -> dict[str, dict[str, str]]:
    """Return code_lower (g001) -> {french, english, code}."""
    try:
        import pypdf
    except ImportError as exc:
        raise ImportError("pip install pypdf to parse CASL SIGNS WORDS.pdf") from exc

    reader = pypdf.PdfReader(str(pdf_path))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    mapping: dict[str, dict[str, str]] = {}
    for match in _ROW.finditer(text):
        code = match.group(1).upper()
        rest = match.group(2).strip()
        french, english = _split_sign_and_english(rest)
        mapping[code.lower()] = {
            "code": code,
            "french": normalize_gloss(french) or french,
            "english": normalize_gloss(english) if english else None,
        }
    return mapping


def gloss_for_casl_filename(filename: str, gloss_map: dict[str, dict[str, str]]) -> dict[str, Any]:
    match = _FILE_CODE.search(Path(filename).name)
    if not match:
        return {}
    entry = gloss_map.get(f"g{match.group('code')}")
    if not entry:
        return {}
    label = entry.get("english") or entry.get("french")
    return {
        "label": label,
        "label_type": "gloss",
        "unified_label": f"casl::{label}" if label else None,
        "metadata": {
            "casl_code": entry.get("code"),
            "french_gloss": entry.get("french"),
            "english_gloss": entry.get("english"),
            "label_from_pdf": True,
        },
    }
