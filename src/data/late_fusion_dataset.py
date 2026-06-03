from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .languages import LanguageRegistry
from .preprocess.landmarks import sample_landmark_sequence
from .preprocess.video import preprocess_word_video
from .vocab import PerLanguageVocab


class LateFusionClipDataset:
    """
    Load RGB word-video + landmark sequences for late-fusion sign recognition.

    Expects clip index from scripts/build_rgb_landmark_pair_index.py
    (rgb_landmark_pairs.json or rgb_landmark_pairs_{language_code}.json).

    Each __getitem__ returns pixels (T,C,H,W), pose (T,D), language_id, sign_class_id.
    """

    def __init__(
        self,
        pairs_path: Path,
        raw_root: Path,
        *,
        language_code: str | None = None,
        language_registry: LanguageRegistry | None = None,
        vocab_dir: Path | None = None,
        split: str | None = None,
        require_local_files: bool = True,
        num_frames: int = 32,
        train: bool = False,
    ) -> None:
        self.raw_root = raw_root
        self.registry = language_registry or LanguageRegistry.default()
        self.require_local_files = require_local_files
        self.num_frames = num_frames
        self.train = train

        payload = json.loads(pairs_path.read_text(encoding="utf-8"))
        clips = payload.get("clips", [])
        if language_code:
            clips = [c for c in clips if c.get("language_code") == language_code]
        if split:
            clips = [c for c in clips if c.get("split") == split]

        self.clips = clips
        self.vocabs = self._load_vocabs(vocab_dir)

    def _load_vocabs(self, vocab_dir: Path | None) -> dict[str, PerLanguageVocab]:
        if vocab_dir is None or not vocab_dir.is_dir():
            return {}
        vocabs: dict[str, PerLanguageVocab] = {}
        for path in vocab_dir.glob("*_gloss_vocab.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            vocab = PerLanguageVocab.from_dict(payload)
            vocabs[vocab.language_code] = vocab
        return vocabs

    def _resolve(self, rel: str | None) -> Path | None:
        if not rel:
            return None
        rel_path = Path(rel.replace("\\", "/"))
        candidates = [
            rel_path,
            self.raw_root / rel_path,
            self.raw_root / rel_path.name,
        ]
        if len(rel_path.parts) >= 2:
            candidates.append(self.raw_root / Path(*rel_path.parts[-2:]))
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _resolve_rgb(self, clip: dict[str, Any]) -> Path | None:
        rgb = clip.get("rgb") or {}
        return self._resolve(rgb.get("kaggle_path") or rgb.get("file_path"))

    def _resolve_landmark_paths(self, clip: dict[str, Any]) -> list[Path]:
        lm = clip.get("landmark") or {}
        paths: list[Path] = []
        for rel in lm.get("kaggle_paths") or []:
            p = self._resolve(rel)
            if p is not None:
                paths.append(p)
        return paths

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> dict[str, Any]:
        clip = self.clips[index]
        language_code = clip["language_code"]
        language_id = self.registry.encode(language_code)

        vocab = self.vocabs.get(language_code)
        sign_class_id = vocab.encode(clip.get("label")) if vocab else None

        rgb_path = self._resolve_rgb(clip)
        lm_paths = self._resolve_landmark_paths(clip)
        lm_info = clip.get("landmark") or {}
        lm_format = lm_info.get("format") or "openpose"

        if self.require_local_files:
            if rgb_path is None or not lm_paths:
                raise FileNotFoundError(
                    f"Missing local files for clip {clip.get('clip_id')}: "
                    f"rgb={rgb_path}, landmarks={len(lm_paths)}"
                )

        pixels = preprocess_word_video(rgb_path, num_frames=self.num_frames, train=self.train)
        pose, pose_length = sample_landmark_sequence(
            lm_paths, num_frames=self.num_frames, format=lm_format
        )

        return {
            "clip_id": clip["clip_id"],
            "sample_id": clip["rgb"]["sample_id"],
            "language_code": language_code,
            "language_id": language_id,
            "source_dataset_rgb": clip.get("source_dataset_rgb"),
            "source_dataset_landmark": clip.get("source_dataset_landmark"),
            "split": clip.get("split"),
            "label": clip.get("label"),
            "label_type": clip.get("label_type"),
            "unified_label": clip.get("unified_label"),
            "sign_class_id": sign_class_id,
            "level": "word",
            "task": "rgb_landmark_late_fusion",
            "pixels": pixels,
            "pose": pose,
            "length": pixels.shape[0],
            "pose_length": pose_length,
        }
