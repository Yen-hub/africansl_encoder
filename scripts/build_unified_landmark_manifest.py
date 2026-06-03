#!/usr/bin/env python
"""Build unified OpenPose/landmark manifest (remote-first, no download).

Default inventory: data/manifests/inventory_ghsl_kaggle.json (from fetch_ghsl_kaggle_inventory.py)

Output: data/manifests/unified_landmarks.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_unified_word_video_manifest import _sample_from_fields, load_json  # noqa: E402
from src.data.parsers import LANDMARK_PARSERS, enrich_sample  # noqa: E402
from src.data.parsers.base import normalize_gloss  # noqa: E402

KEYPOINT_EXT = {".json"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", type=Path, default=ROOT / "configs" / "dataset_registry.json")
    p.add_argument("--landmark-config", type=Path, default=ROOT / "configs" / "landmark_datasets.json")
    p.add_argument("--ghsl-inventory", type=Path, default=ROOT / "data/manifests/inventory_ghsl_kaggle.json")
    p.add_argument(
        "--ksl-hand-inventory",
        type=Path,
        default=ROOT / "data/manifests/inventory_ksl_hand_landmarks.json",
    )
    p.add_argument("--languages", type=Path, default=ROOT / "configs" / "languages.json")
    p.add_argument("--out", type=Path, default=ROOT / "data/manifests/unified_landmarks.json")
    p.add_argument("--primary-videos-only", action="store_true", help="Unused here; landmarks only.")
    return p.parse_args()


def rows_from_ksl_hand_landmarks(
    inventory: dict[str, Any],
    meta: dict[str, Any],
    lang_id_map: dict[str, int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in inventory.get("landmarks", []):
        name = item.get("file_name") or ""
        if not name.lower().endswith(".npy"):
            continue
        row = _sample_from_fields(item, meta, lang_id_map, None)
        row["modality"] = "landmark"
        row["level"] = "word"
        row["task"] = "isolated_word_recognition"
        rows.append(enrich_sample(row, None, LANDMARK_PARSERS))
    return rows


def rows_from_ghsl_keypoints(
    inventory: dict[str, Any],
    dataset_id: str,
    meta: dict[str, Any],
    lang_id_map: dict[str, int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in inventory.get("keypoints", []):
        name = item.get("file_name") or ""
        if not name.lower().endswith("_keypoints.json"):
            continue
        row = _sample_from_fields(item, meta, lang_id_map, None)
        row["modality"] = "landmark"
        row["level"] = "word"
        row["task"] = "isolated_word_recognition"
        rows.append(enrich_sample(row, None, LANDMARK_PARSERS))
    return rows


def main() -> None:
    args = parse_args()
    registry = {d["dataset_id"]: d for d in load_json(args.registry).get("datasets", [])}
    lm_cfg = load_json(args.landmark_config)
    lang_id_map = {r["language_code"]: r["language_id"] for r in load_json(args.languages).get("languages", [])}
    enabled = {d["dataset_id"]: d for d in lm_cfg.get("datasets", []) if d.get("enabled", True)}

    samples: list[dict[str, Any]] = []
    source_notes: list[str] = []

    if args.ghsl_inventory.is_file() and "ghsl_openpose_keypoints" in enabled:
        inv = load_json(args.ghsl_inventory)
        cfg = enabled["ghsl_openpose_keypoints"]
        reg = registry.get("ghsl_openpose_keypoints") or registry.get("ghsl_word_videos", {})
        meta = {**reg, **cfg, "dataset_id": "ghsl_openpose_keypoints"}
        samples.extend(rows_from_ghsl_keypoints(inv, "ghsl_openpose_keypoints", meta, lang_id_map))
        source_notes.append(args.ghsl_inventory.name)

    if args.ksl_hand_inventory.is_file() and "ksl_hand_landmarks" in enabled:
        inv = load_json(args.ksl_hand_inventory)
        cfg = enabled["ksl_hand_landmarks"]
        reg = registry.get("ksl_hand_landmarks", {})
        meta = {**reg, **cfg, "dataset_id": "ksl_hand_landmarks"}
        samples.extend(rows_from_ksl_hand_landmarks(inv, meta, lang_id_map))
        source_notes.append(args.ksl_hand_inventory.name)

    by_language = Counter(s["language_code"] for s in samples)
    by_dataset = Counter(s["source_dataset"] for s in samples)
    labeled = sum(1 for s in samples if s.get("label") and s.get("label_type") == "gloss")

    payload = {
        "metadata": {
            "name": "unified_landmarks",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "schema_version": "1.0.0",
            "num_samples": len(samples),
            "num_labeled_gloss": labeled,
            "by_language": dict(sorted(by_language.items())),
            "by_dataset": dict(sorted(by_dataset.items())),
            "storage_note": "Landmark JSON not downloaded. Use kaggle_path at train time.",
            "mixing_note": "Landmarks only. ksl (MediaPipe npy) and gse (OpenPose json) share language_code with video manifests but use separate files — filter by source_dataset at train time.",
            "source_note": ", ".join(source_notes) or "no inventory",
        },
        "samples": samples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["metadata"], indent=2))


if __name__ == "__main__":
    main()
