from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .base import normalize_gloss

_PREFIX = "GSL_openpose_data/"
_GLOSS_FOLDER = re.compile(r"^GSL_openpose_data/([^/]+)/", re.I)
_KEYPOINT_FRAME = re.compile(r"_(\d+)_keypoints\.json$", re.I)


def gloss_from_ghsl_path(rel: str) -> str | None:
    match = _GLOSS_FOLDER.match(rel.replace("\\", "/"))
    if not match:
        return None
    raw = match.group(1)
    return normalize_gloss(raw.replace("_", " ")) or raw


def parse_ghsl_video_sample(sample: dict[str, Any], local_path: Path | None) -> dict[str, Any]:
    rel = sample.get("file_path") or sample.get("kaggle_path") or sample.get("file_name") or ""
    rel = rel.replace("\\", "/")
    gloss = gloss_from_ghsl_path(rel)
    folder = _GLOSS_FOLDER.match(rel)
    gloss_folder = folder.group(1) if folder else None
    stem = Path(rel).stem
    is_primary = gloss_folder and stem.upper() == gloss_folder.upper()
    return {
        "label": gloss,
        "label_type": "gloss" if gloss else "none",
        "metadata": {
            **(sample.get("metadata") or {}),
            "gloss_folder": gloss_folder,
            "primary_sign_video": is_primary,
        },
    }


def parse_ghsl_keypoint_sample(sample: dict[str, Any], local_path: Path | None) -> dict[str, Any]:
    rel = sample.get("file_path") or sample.get("kaggle_path") or sample.get("file_name") or ""
    rel = rel.replace("\\", "/")
    gloss = gloss_from_ghsl_path(rel)
    frame_match = _KEYPOINT_FRAME.search(Path(rel).name)
    frame_id = frame_match.group(1) if frame_match else None
    paired_video = None
    if gloss and frame_id is not None:
        folder = _GLOSS_FOLDER.match(rel)
        if folder:
            paired_video = f"GSL_openpose_data/{folder.group(1)}/{folder.group(1)}.mp4"
    return {
        "label": gloss,
        "label_type": "gloss" if gloss else "none",
        "modality": "landmark",
        "metadata": {
            **(sample.get("metadata") or {}),
            "openpose_format": "body_hands_face_2d",
            "frame_id": frame_id,
            "paired_video_kaggle_path": paired_video,
        },
    }
