#!/usr/bin/env python
"""Build task-level manifests from remote inventories without downloading media."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
LANDMARK_EXTS = {".json", ".csv", ".npy", ".npz", ".parquet", ".pose"}


def modality_from_name(name: str | None, expected: list[str]) -> str | None:
    suffix = Path(name or "").suffix.lower()
    if suffix in IMAGE_EXTS:
        return "image"
    if suffix in VIDEO_EXTS:
        return "video"
    if suffix in LANDMARK_EXTS:
        return "landmark"
    return None


def choose_level(item: dict[str, Any], modality: str) -> str:
    expected = item.get("expected_levels") or []
    if len(expected) == 1:
        return expected[0]
    if modality == "image" and "image" in expected:
        return "image"
    if "word" in expected:
        return "word"
    if "sentence" in expected:
        return "sentence"
    return "unknown"


def choose_task(level: str) -> str:
    return {
        "image": "static_sign_recognition",
        "word": "isolated_word_recognition",
        "sentence": "sentence_level_understanding",
    }.get(level, "unknown")


def normalize_label(text: str | None) -> str | None:
    if not text:
        return None
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def infer_label(name: str | None, level: str) -> str | None:
    if not name:
        return None
    parts = Path(name).parts
    ignored = {"train", "test", "val", "valid", "validation", "images", "videos", "data", "dataset", "files"}
    if len(parts) > 1:
        for part in reversed(parts[:-1]):
            if part.lower() not in ignored:
                return normalize_label(part)
    if level == "sentence":
        return normalize_label(Path(name).stem)
    stem = re.sub(r"\d+$", "", Path(name).stem).strip("_-. ")
    return normalize_label(stem)


def stable_id(*parts: str) -> str:
    raw = "__".join(parts)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", raw).strip("_").lower()
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"remote_{slug[:85]}__{digest}"


def manifest_payload(name: str, samples: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "metadata": {
            "name": name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "num_samples": len(samples),
            "total_size_bytes": sum(sample.get("file_size_bytes") or 0 for sample in samples),
            "by_language": dict(sorted(Counter(sample["language"] for sample in samples).items())),
            "by_dataset": dict(sorted(Counter(sample["source_dataset"] for sample in samples).items())),
            "by_modality": dict(sorted(Counter(sample["modality"] for sample in samples).items())),
            "by_domain": dict(sorted(Counter(sample.get("domain") or "unknown" for sample in samples).items())),
            "schema_version": "0.1.0",
            "note": "Remote manifest. Media files are referenced by URL and were not downloaded.",
        },
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_samples = []

    for dataset in inventory["datasets"]:
        for item in dataset.get("files", []):
            modality = modality_from_name(item.get("file_name"), item.get("expected_modalities") or [])
            if modality is None:
                continue
            level = choose_level(item, modality)
            sample = {
                "sample_id": stable_id(item["dataset_id"], level, modality, item.get("file_name") or ""),
                "file_path": None,
                "remote_url": item.get("remote_url"),
                "file_name": item.get("file_name"),
                "file_size_bytes": item.get("file_size_bytes"),
                "language": item["language"],
                "language_code": item["language_code"],
                "country": item["country"],
                "modality": modality,
                "level": level,
                "task": choose_task(level),
                "label": infer_label(item.get("file_name"), level),
                "label_type": "translation" if level == "sentence" else "gloss",
                "source_dataset": item["dataset_id"],
                "source_url": item.get("source_url"),
                "domain": item.get("domain"),
                "signer_id": None,
                "split": None,
                "license": item.get("license"),
                "metadata": {"downloaded": False},
            }
            if modality == "image":
                grouped["remote_images"].append(sample)
            elif modality == "video" and level == "sentence":
                grouped["remote_sentence_videos"].append(sample)
            elif modality == "video":
                grouped["remote_word_videos"].append(sample)
            elif modality == "landmark":
                grouped["remote_landmarks"].append(sample)
            all_samples.append(sample)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("remote_images", "remote_word_videos", "remote_sentence_videos", "remote_landmarks"):
        (args.out_dir / f"{name}.json").write_text(
            json.dumps(manifest_payload(name, grouped[name]), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    (args.out_dir / "remote_all_samples.json").write_text(
        json.dumps(manifest_payload("remote_all_samples", all_samples), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "remote_images": len(grouped["remote_images"]),
        "remote_word_videos": len(grouped["remote_word_videos"]),
        "remote_sentence_videos": len(grouped["remote_sentence_videos"]),
        "remote_landmarks": len(grouped["remote_landmarks"]),
        "remote_all_samples": len(all_samples),
    }, indent=2))


if __name__ == "__main__":
    main()
