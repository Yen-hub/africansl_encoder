#!/usr/bin/env python
"""Build clip-level RGB + landmark pair index for late-fusion training.

Joins:
  - data/manifests/unified_word_videos.json  (RGB mp4/mov)
  - data/manifests/unified_landmarks.json    (OpenPose json / MediaPipe npy)

Outputs:
  - data/manifests/rgb_landmark_pairs_gse.json  (GhSL: video path ↔ OpenPose frames)
  - data/manifests/rgb_landmark_pairs_ksl.json  (KSL: gloss ↔ video + npy lists)
  - data/manifests/rgb_landmark_pairs.json    (combined metadata + clip list)

No media download — only index JSON for loaders.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def stable_clip_id(*parts: str) -> str:
    raw = "__".join(parts)
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", raw).strip("_").lower()[:80]
    return f"clip_{slug}__{digest}"


def index_ghsl_pairs(
    videos: list[dict[str, Any]],
    landmarks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Match ghsl_word_videos to ghsl_openpose_keypoints via kaggle_path."""
    vids_by_path: dict[str, dict[str, Any]] = {}
    for v in videos:
        if v.get("source_dataset") != "ghsl_word_videos":
            continue
        path = (v.get("kaggle_path") or v.get("file_name") or "").replace("\\", "/")
        if path:
            vids_by_path[path] = v

    frames_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for lm in landmarks:
        if lm.get("source_dataset") != "ghsl_openpose_keypoints":
            continue
        paired = (lm.get("metadata") or {}).get("paired_video_kaggle_path")
        if not paired:
            continue
        frames_by_video[paired.replace("\\", "/")].append(lm)

    clips: list[dict[str, Any]] = []
    for video_path, video in sorted(vids_by_path.items()):
        frame_rows = frames_by_video.get(video_path, [])
        if not frame_rows:
            continue
        frame_rows.sort(key=lambda r: (r.get("metadata") or {}).get("frame_id", ""))
        clips.append(
            {
                "clip_id": stable_clip_id("gse", video_path),
                "language_code": "gse",
                "language_id": video.get("language_id"),
                "unified_label": video.get("unified_label"),
                "label": video.get("label"),
                "label_type": video.get("label_type"),
                "source_dataset_rgb": "ghsl_word_videos",
                "source_dataset_landmark": "ghsl_openpose_keypoints",
                "split": video.get("split"),
                "rgb": {
                    "sample_id": video.get("sample_id"),
                    "kaggle_dataset": video.get("kaggle_dataset"),
                    "kaggle_path": video_path,
                    "storage_backend": video.get("storage_backend"),
                },
                "landmark": {
                    "format": "openpose",
                    "num_frames": len(frame_rows),
                    "frame_sample_ids": [r.get("sample_id") for r in frame_rows],
                    "kaggle_paths": [r.get("kaggle_path") for r in frame_rows],
                },
                "fusion_note": "Late fusion: one mp4 + T OpenPose JSON files per gloss folder.",
            }
        )
    return clips


def index_ksl_pairs(
    videos: list[dict[str, Any]],
    landmarks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Match ksl_videos to ksl_hand_landmarks by normalized gloss label."""
    vids_by_gloss: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in videos:
        if v.get("source_dataset") != "ksl_videos":
            continue
        key = v.get("unified_label") or f"ksl::{v.get('label')}"
        if v.get("label"):
            vids_by_gloss[key].append(v)

    lm_by_gloss: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for lm in landmarks:
        if lm.get("source_dataset") != "ksl_hand_landmarks":
            continue
        key = lm.get("unified_label") or f"ksl::{lm.get('label')}"
        if lm.get("label"):
            lm_by_gloss[key].append(lm)

    clips: list[dict[str, Any]] = []
    for gloss_key in sorted(set(vids_by_gloss) & set(lm_by_gloss)):
        for i, video in enumerate(vids_by_gloss[gloss_key]):
            lm_rows = lm_by_gloss[gloss_key]
            clips.append(
                {
                    "clip_id": stable_clip_id("ksl", gloss_key, str(i), video.get("kaggle_path", "")),
                    "language_code": "ksl",
                    "language_id": video.get("language_id"),
                    "unified_label": gloss_key,
                    "label": video.get("label"),
                    "label_type": "gloss",
                    "source_dataset_rgb": "ksl_videos",
                    "source_dataset_landmark": "ksl_hand_landmarks",
                    "split": video.get("split") or (lm_rows[0].get("split") if lm_rows else None),
                    "rgb": {
                        "sample_id": video.get("sample_id"),
                        "kaggle_dataset": video.get("kaggle_dataset"),
                        "kaggle_path": video.get("kaggle_path"),
                        "storage_backend": video.get("storage_backend"),
                    },
                    "landmark": {
                        "format": "mediapipe_hands_numpy",
                        "num_frames": len(lm_rows),
                        "frame_sample_ids": [r.get("sample_id") for r in lm_rows],
                        "kaggle_paths": [r.get("kaggle_path") for r in lm_rows],
                    },
                    "fusion_note": "Late fusion: gloss-level join across separate Kaggle datasets.",
                }
            )
    return clips


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--word-videos", type=Path, default=ROOT / "data/manifests/unified_word_videos.json")
    p.add_argument("--landmarks", type=Path, default=ROOT / "data/manifests/unified_landmarks.json")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data/manifests")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    videos = load_json(args.word_videos).get("samples", [])
    landmarks = load_json(args.landmarks).get("samples", [])

    gse_clips = index_ghsl_pairs(videos, landmarks)
    ksl_clips = index_ksl_pairs(videos, landmarks)
    all_clips = gse_clips + ksl_clips

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for code, clips in (("gse", gse_clips), ("ksl", ksl_clips)):
        path = args.out_dir / f"rgb_landmark_pairs_{code}.json"
        path.write_text(
            json.dumps(
                {
                    "metadata": {
                        "name": f"rgb_landmark_pairs_{code}",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "language_code": code,
                        "num_clips": len(clips),
                        "schema_version": "1.0.0",
                    },
                    "clips": clips,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    combined_path = args.out_dir / "rgb_landmark_pairs.json"
    combined_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "name": "rgb_landmark_pairs",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "num_clips": len(all_clips),
                    "by_language": {"gse": len(gse_clips), "ksl": len(ksl_clips)},
                    "schema_version": "1.0.0",
                    "source_word_videos": str(args.word_videos.name),
                    "source_landmarks": str(args.landmarks.name),
                },
                "clips": all_clips,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "gse_clips": len(gse_clips),
                "ksl_clips": len(ksl_clips),
                "combined": str(combined_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
