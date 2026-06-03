from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .languages import LanguageRegistry
from .parsers import PARSERS, enrich_sample
from .preprocess import preprocess_image, preprocess_sentence_video, preprocess_word_video
from .vocab import PerLanguageVocab


class ManifestDataset:
    """
    Loads samples from a manifest JSON and returns training-ready dicts.

    Every item includes language_id so the model can condition on KSL vs CASL etc.
    Sign class IDs are per-language (from vocab), not global.
    """

    def __init__(
        self,
        manifest_path: Path,
        raw_root: Path,
        *,
        language_registry: LanguageRegistry | None = None,
        vocab_dir: Path | None = None,
        split: str | None = None,
        task_filter: str | None = None,
        require_local_files: bool = True,
        num_frames_word: int = 32,
        max_frames_sentence: int = 128,
        train: bool = False,
    ) -> None:
        self.manifest_path = manifest_path
        self.raw_root = raw_root
        self.registry = language_registry or LanguageRegistry.default()
        self.split = split
        self.task_filter = task_filter
        self.require_local_files = require_local_files
        self.num_frames_word = num_frames_word
        self.max_frames_sentence = max_frames_sentence
        self.train = train

        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.samples = self._prepare_samples(payload.get("samples", []))
        self.vocabs = self._load_vocabs(vocab_dir)

    def _prepare_samples(self, samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prepared = []
        for sample in samples:
            sample = enrich_sample(sample, self.raw_root, PARSERS)
            if self.split and sample.get("split") != self.split:
                continue
            if self.task_filter and sample.get("task") != self.task_filter:
                continue
            path = self._resolve_path(sample)
            if path is None:
                if self.require_local_files:
                    continue
            else:
                sample = dict(sample)
                sample["file_path"] = str(path)
            prepared.append(sample)
        return prepared

    def _resolve_path(self, sample: dict[str, Any]) -> Path | None:
        rel = sample.get("file_path") or sample.get("file_name")
        if not rel:
            return None
        rel_path = Path(rel)
        candidates = [
            rel_path,
            self.raw_root / rel_path,
            self.raw_root / rel_path.name,
        ]
        if rel_path.parts and rel_path.parts[0] not in {"data", "raw"}:
            candidates.append(self.raw_root / Path(*rel_path.parts[-3:]))
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _load_vocabs(self, vocab_dir: Path | None) -> dict[str, PerLanguageVocab]:
        if vocab_dir is None or not vocab_dir.is_dir():
            return {}
        vocabs = {}
        for path in vocab_dir.glob("*_gloss_vocab.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            vocab = PerLanguageVocab.from_dict(payload)
            vocabs[vocab.language_code] = vocab
        return vocabs

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        path = Path(sample["file_path"])
        language_code = sample["language_code"]
        language_id = self.registry.encode(language_code)

        vocab = self.vocabs.get(language_code)
        sign_class_id = vocab.encode(sample.get("label")) if vocab else None

        task = sample.get("task")
        if sample.get("modality") == "image":
            pixels = preprocess_image(path, train=self.train)
            return self._pack(
                sample,
                language_id=language_id,
                sign_class_id=sign_class_id,
                pixels=pixels,
                level="image",
                task=task or "static_sign_recognition",
            )

        if sample.get("level") == "sentence":
            pixels, length = preprocess_sentence_video(
                path, max_frames=self.max_frames_sentence, train=self.train
            )
            return self._pack(
                sample,
                language_id=language_id,
                sign_class_id=sign_class_id,
                pixels=pixels,
                length=length,
                level="sentence",
                task=task or "sentence_level_understanding",
            )

        pixels = preprocess_word_video(path, num_frames=self.num_frames_word, train=self.train)
        return self._pack(
            sample,
            language_id=language_id,
            sign_class_id=sign_class_id,
            pixels=pixels,
            length=pixels.shape[0],
            level="word",
            task=task or "isolated_word_recognition",
        )

    def _pack(self, sample: dict[str, Any], **fields: Any) -> dict[str, Any]:
        return {
            "sample_id": sample["sample_id"],
            "language_code": sample["language_code"],
            "language_id": fields["language_id"],
            "source_dataset": sample["source_dataset"],
            "domain": sample.get("domain"),
            "signer_id": sample.get("signer_id"),
            "split": sample.get("split"),
            "label": sample.get("label"),
            "label_type": sample.get("label_type"),
            "sign_class_id": fields.get("sign_class_id"),
            "level": fields["level"],
            "task": fields["task"],
            "pixels": fields["pixels"],
            "length": fields.get("length"),
        }
