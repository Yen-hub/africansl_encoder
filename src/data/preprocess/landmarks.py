from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# OpenPose: flatten body (18*3) + hands (21*3 each) + face (70*3) when present.
_OPENPOSE_KEYS = (
    "pose_keypoints_2d",
    "face_keypoints_2d",
    "hand_left_keypoints_2d",
    "hand_right_keypoints_2d",
)


def openpose_json_to_vector(path: Path) -> np.ndarray:
    """Read one OpenPose JSON file → 1D float32 keypoint vector (x,y,score triples)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    people = payload.get("people") or []
    if not people:
        return np.zeros(0, dtype=np.float32)
    person = people[0]
    parts: list[float] = []
    for key in _OPENPOSE_KEYS:
        raw = person.get(key)
        if raw:
            parts.extend(float(x) for x in raw)
    return np.asarray(parts, dtype=np.float32)


def load_mediapipe_npy(path: Path) -> np.ndarray:
    """Load KSL hand landmark .npy. Returns float32 array (feature_dim,) or (T, D)."""
    arr = np.load(path)
    if arr.ndim == 1:
        return arr.astype(np.float32)
    if arr.ndim == 2:
        return arr.astype(np.float32)
    return arr.reshape(arr.shape[0], -1).astype(np.float32)


def sample_landmark_sequence(
    paths: list[Path],
    *,
    num_frames: int = 32,
    format: str = "openpose",
) -> tuple[np.ndarray, int]:
    """
    Load and uniformly sample a landmark sequence.

    Returns (T, D) float32 and true length before padding.
    """
    if not paths:
        raise ValueError("No landmark paths")

    if len(paths) >= num_frames:
        indices = np.linspace(0, len(paths) - 1, num=num_frames, dtype=int)
        chosen = [paths[i] for i in indices]
    else:
        chosen = paths
        while len(chosen) < num_frames:
            chosen.append(paths[-1])

    vectors: list[np.ndarray] = []
    for path in chosen[:num_frames]:
        if format == "openpose":
            vec = openpose_json_to_vector(path)
        elif format in {"mediapipe", "mediapipe_hands_numpy", "npy"}:
            arr = load_mediapipe_npy(path)
            vec = arr if arr.ndim == 1 else arr.mean(axis=0)
        else:
            raise ValueError(f"Unknown landmark format: {format}")
        vectors.append(vec)

    max_dim = max(v.shape[0] for v in vectors) if vectors else 0
    if max_dim == 0:
        out = np.zeros((num_frames, 1), dtype=np.float32)
        return out, len(paths)

    padded = []
    for vec in vectors:
        if vec.shape[0] < max_dim:
            pad = np.zeros(max_dim - vec.shape[0], dtype=np.float32)
            vec = np.concatenate([vec, pad])
        elif vec.shape[0] > max_dim:
            vec = vec[:max_dim]
        padded.append(vec)

    stacked = np.stack(padded, axis=0).astype(np.float32)
    true_length = min(len(paths), num_frames)
    return stacked, true_length
