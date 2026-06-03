from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .base import infer_split_from_path, normalize_gloss
from .casl_gloss import gloss_for_casl_filename


_CASL_NAME = re.compile(r"G(?P<signer>\d+)S(?P<session>\d+)T(?P<trial>\d+)", re.I)
_CASL_GLOSS_MAP: dict[str, dict[str, str]] | None = None


def set_casl_gloss_map(mapping: dict[str, dict[str, str]]) -> None:
    global _CASL_GLOSS_MAP
    _CASL_GLOSS_MAP = mapping


def parse_casl_sample(sample: dict[str, Any], local_path: Path | None) -> dict[str, Any]:
    rel = sample.get("file_path") or sample.get("file_name") or ""
    name = Path(rel).name
    split = infer_split_from_path(rel)
    signer_id = None
    gloss = sample.get("label")

    match = _CASL_NAME.search(name)
    if match:
        signer_id = f"signer_{match.group('signer')}"

    pdf_fields: dict[str, Any] = {}
    if _CASL_GLOSS_MAP:
        pdf_fields = gloss_for_casl_filename(name, _CASL_GLOSS_MAP)

    if pdf_fields:
        gloss = pdf_fields.get("label")
    elif gloss and str(gloss).upper() in {"CASL", "TEST", "TRAIN"}:
        gloss = None

    meta = {
        **(sample.get("metadata") or {}),
        **(pdf_fields.get("metadata") or {}),
        "casl_session": match.group("session") if match else None,
        "casl_trial": match.group("trial") if match else None,
        "needs_gloss_table": gloss is None and not pdf_fields,
    }
    out: dict[str, Any] = {
        "label": normalize_gloss(gloss) if gloss else None,
        "label_type": "gloss" if gloss else "none",
        "signer_id": signer_id or sample.get("signer_id"),
        "split": split or sample.get("split"),
        "metadata": meta,
    }
    if pdf_fields.get("unified_label"):
        out["unified_label"] = pdf_fields["unified_label"]
    return out
