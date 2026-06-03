from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


class PerLanguageVocab:
    """Gloss/class indices scoped to one sign language — never shared across languages."""

    def __init__(self, language_code: str) -> None:
        self.language_code = language_code
        self.label_to_id: dict[str, int] = {}
        self.id_to_label: dict[int, str] = {}

    def build(self, labels: list[str]) -> None:
        unique = sorted({label for label in labels if label})
        self.label_to_id = {label: idx for idx, label in enumerate(unique)}
        self.id_to_label = {idx: label for label, idx in self.label_to_id.items()}

    def encode(self, label: str | None) -> int | None:
        if not label:
            return None
        return self.label_to_id.get(label)

    def num_classes(self) -> int:
        return len(self.label_to_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "language_code": self.language_code,
            "num_classes": self.num_classes(),
            "label_to_id": self.label_to_id,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PerLanguageVocab:
        vocab = cls(payload["language_code"])
        vocab.label_to_id = dict(payload["label_to_id"])
        vocab.id_to_label = {int(k): v for k, v in payload.get("id_to_label", {}).items()}
        if not vocab.id_to_label:
            vocab.id_to_label = {idx: label for label, idx in vocab.label_to_id.items()}
        return vocab


def build_vocabs_from_manifest(samples: list[dict[str, Any]]) -> dict[str, PerLanguageVocab]:
    by_lang: dict[str, list[str]] = defaultdict(list)
    for sample in samples:
        code = sample.get("language_code")
        label = sample.get("label")
        if code and label:
            by_lang[code].append(label)
    vocabs: dict[str, PerLanguageVocab] = {}
    for code, labels in by_lang.items():
        vocab = PerLanguageVocab(code)
        vocab.build(labels)
        vocabs[code] = vocab
    return vocabs


def save_vocabs(vocabs: dict[str, PerLanguageVocab], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for code, vocab in vocabs.items():
        path = out_dir / f"{code}_gloss_vocab.json"
        path.write_text(json.dumps(vocab.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
