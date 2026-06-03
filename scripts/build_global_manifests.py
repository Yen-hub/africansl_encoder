#!/usr/bin/env python
"""Build global JSON manifests for African sign-language datasets.

The script is intentionally conservative. It scans downloaded raw folders,
infers modality and coarse level from the registry, and preserves enough
metadata for dataset-specific cleanup later.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
LANDMARK_EXTS = {".json", ".csv", ".npy", ".npz", ".parquet", ".pose"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--processed-root", type=Path, default=None)
    parser.add_argument("--copy-files", action="store_true")
    parser.add_argument("--limit-per-dataset", type=int, default=None)
    return parser.parse_args()


def load_registry(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    datasets = payload.get("datasets", [])
    if not isinstance(datasets, list):
        raise ValueError("Registry must contain a 'datasets' list.")
    return datasets


def file_modality(path: Path) -> str | None:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    if ext in LANDMARK_EXTS:
        return "landmark"
    return None


def choose_level(dataset: dict[str, Any], modality: str) -> str:
    expected = dataset.get("expected_levels") or []
    if len(expected) == 1:
        return expected[0]
    if modality == "image" and "image" in expected:
        return "image"
    if "word" in expected:
        return "word"
    if "sentence" in expected:
        return "sentence"
    return "unknown"


def choose_task(level: str, modality: str) -> str:
    if level == "image":
        return "static_sign_recognition"
    if level == "word":
        return "isolated_word_recognition"
    if level == "sentence":
        return "sentence_level_understanding"
    if modality == "landmark":
        return "landmark_representation_learning"
    return "unknown"


def normalize_label(text: str | None) -> str | None:
    if not text:
        return None
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def infer_label(path: Path, dataset_root: Path, level: str) -> str | None:
    rel = path.relative_to(dataset_root)
    parts = list(rel.parts)
    if len(parts) >= 2:
        candidates = parts[:-1]
        ignored = {
            "train",
            "test",
            "val",
            "valid",
            "validation",
            "images",
            "image",
            "videos",
            "video",
            "frames",
            "landmarks",
            "pose",
            "poses",
            "data",
            "dataset",
        }
        for candidate in reversed(candidates):
            clean = candidate.strip()
            if clean.lower() not in ignored:
                return normalize_label(clean)
    if level == "sentence":
        return normalize_label(path.stem)
    stem = re.sub(r"\d+$", "", path.stem).strip("_-. ")
    return normalize_label(stem)


def infer_split(path: Path) -> str | None:
    lowered = [part.lower() for part in path.parts]
    for split in ("train", "validation", "valid", "val", "test"):
        if split in lowered:
            return "val" if split in {"validation", "valid"} else split
    return None


def infer_signer_id(path: Path) -> str | None:
    joined = "/".join(path.parts)
    match = re.search(r"(signer|subject|person|user|volunteer)[_\-\s]?(\d+)", joined, re.I)
    if match:
        return f"{match.group(1).lower()}_{match.group(2)}"
    return None


def stable_id(*parts: str) -> str:
    raw = "__".join(parts)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", raw).strip("_").lower()
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"{slug[:90]}__{digest}"


def maybe_copy_file(
    src: Path,
    sample: dict[str, Any],
    processed_root: Path | None,
    copy_files: bool,
) -> None:
    if not copy_files:
        return
    if processed_root is None:
        raise ValueError("--processed-root is required when --copy-files is set.")
    bucket = {
        ("image", "image"): "images",
        ("video", "word"): "word_videos",
        ("video", "sentence"): "sentence_videos",
        ("landmark", "word"): "word_landmarks",
        ("landmark", "sentence"): "sentence_landmarks",
    }.get((sample["modality"], sample["level"]), "misc")
    dst = processed_root / bucket / sample["language_code"] / sample["source_dataset"]
    dst.mkdir(parents=True, exist_ok=True)
    target = dst / f"{sample['sample_id']}{src.suffix.lower()}"
    if not target.exists():
        shutil.copy2(src, target)
    sample["file_path"] = str(target.as_posix())
    sample["metadata"]["original_file_path"] = str(src.as_posix())


def scan_dataset(
    dataset: dict[str, Any],
    raw_root: Path,
    processed_root: Path | None,
    copy_files: bool,
    limit: int | None,
) -> list[dict[str, Any]]:
    dataset_root = raw_root / dataset["raw_subdir"]
    if not dataset_root.exists():
        return []

    samples = []
    for path in sorted(dataset_root.rglob("*")):
        if not path.is_file():
            continue
        modality = file_modality(path)
        if modality is None:
            continue
        expected_modalities = set(dataset.get("expected_modalities") or [])
        if expected_modalities and modality not in expected_modalities:
            continue

        level = choose_level(dataset, modality)
        label = infer_label(path, dataset_root, level)
        rel_path = path.relative_to(raw_root).as_posix()
        sample = {
            "sample_id": stable_id(
                dataset["dataset_id"],
                level,
                modality,
                label or "unlabeled",
                rel_path,
            ),
            "file_path": str(path.as_posix()),
            "language": dataset["language"],
            "language_code": dataset["language_code"],
            "country": dataset["country"],
            "modality": modality,
            "level": level,
            "task": choose_task(level, modality),
            "label": label,
            "label_type": "translation" if level == "sentence" else "gloss",
            "source_dataset": dataset["dataset_id"],
            "source_url": dataset.get("source_url"),
            "domain": dataset.get("domain"),
            "signer_id": infer_signer_id(path),
            "split": infer_split(path),
            "license": dataset.get("license"),
            "metadata": {
                "relative_path": rel_path,
                "file_size_bytes": path.stat().st_size,
                "suffix": path.suffix.lower(),
            },
        }
        maybe_copy_file(path, sample, processed_root, copy_files)
        samples.append(sample)
        if limit is not None and len(samples) >= limit:
            break
    return samples


def manifest_payload(name: str, samples: list[dict[str, Any]]) -> dict[str, Any]:
    by_language = Counter(sample["language"] for sample in samples)
    by_dataset = Counter(sample["source_dataset"] for sample in samples)
    by_modality = Counter(sample["modality"] for sample in samples)
    by_domain = Counter(sample.get("domain") or "unknown" for sample in samples)
    return {
        "metadata": {
            "name": name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "num_samples": len(samples),
            "by_language": dict(sorted(by_language.items())),
            "by_dataset": dict(sorted(by_dataset.items())),
            "by_modality": dict(sorted(by_modality.items())),
            "by_domain": dict(sorted(by_domain.items())),
            "schema_version": "0.1.0",
        },
        "samples": samples,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    datasets = load_registry(args.registry)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.processed_root is not None:
        args.processed_root.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_samples = []
    missing = []

    for dataset in datasets:
        root = args.raw_root / dataset["raw_subdir"]
        if not root.exists():
            missing.append(
                {
                    "dataset_id": dataset["dataset_id"],
                    "expected_path": str(root.as_posix()),
                    "source_url": dataset.get("source_url"),
                }
            )
            continue
        samples = scan_dataset(
            dataset=dataset,
            raw_root=args.raw_root,
            processed_root=args.processed_root,
            copy_files=args.copy_files,
            limit=args.limit_per_dataset,
        )
        for sample in samples:
            if sample["modality"] == "image":
                grouped["images"].append(sample)
            elif sample["modality"] == "video" and sample["level"] == "sentence":
                grouped["sentence_videos"].append(sample)
            elif sample["modality"] == "video":
                grouped["word_videos"].append(sample)
            elif sample["modality"] == "landmark":
                grouped["landmarks"].append(sample)
        all_samples.extend(samples)

    write_json(args.out_dir / "images.json", manifest_payload("images", grouped["images"]))
    write_json(args.out_dir / "word_videos.json", manifest_payload("word_videos", grouped["word_videos"]))
    write_json(args.out_dir / "sentence_videos.json", manifest_payload("sentence_videos", grouped["sentence_videos"]))
    write_json(args.out_dir / "landmarks.json", manifest_payload("landmarks", grouped["landmarks"]))
    write_json(args.out_dir / "all_samples.json", manifest_payload("all_samples", all_samples))
    write_json(
        args.out_dir / "missing_datasets.json",
        {
            "metadata": {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "num_missing": len(missing),
            },
            "datasets": missing,
        },
    )

    print(json.dumps({
        "images": len(grouped["images"]),
        "word_videos": len(grouped["word_videos"]),
        "sentence_videos": len(grouped["sentence_videos"]),
        "landmarks": len(grouped["landmarks"]),
        "all_samples": len(all_samples),
        "missing_datasets": len(missing),
        "out_dir": str(args.out_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
