from __future__ import annotations

from typing import Any

import numpy as np


def collate_training_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Batch dict passed to the model.

    Language is explicit via language_id (e.g. ksl -> 0). The model must NOT infer
    language from pixels alone; use an embedding on language_id or language-specific heads.
    """
    if not items:
        raise ValueError("Empty batch")

    levels = {item["level"] for item in items}
    if len(levels) != 1:
        raise ValueError(f"Mixed levels in one batch: {levels}. Use a task-aware sampler.")

    level = items[0]["level"]
    language_ids = np.array([item["language_id"] for item in items], dtype=np.int64)
    source_datasets = [item["source_dataset"] for item in items]
    tasks = [item["task"] for item in items]

    sign_class_ids = np.array(
        [item["sign_class_id"] if item["sign_class_id"] is not None else -1 for item in items],
        dtype=np.int64,
    )

    if level == "image":
        pixels = np.stack([item["pixels"] for item in items], axis=0)
        return {
            "level": level,
            "task": tasks[0],
            "pixels": pixels,
            "language_id": language_ids,
            "sign_class_id": sign_class_ids,
            "source_dataset": source_datasets,
            "sample_id": [item["sample_id"] for item in items],
        }

    lengths = np.array([item["length"] for item in items], dtype=np.int64)
    max_len = int(lengths.max())
    c, h, w = items[0]["pixels"].shape[1:]
    batch = np.zeros((len(items), max_len, c, h, w), dtype=np.float32)
    for i, item in enumerate(items):
        t = item["pixels"].shape[0]
        batch[i, :t] = item["pixels"]

    return {
        "level": level,
        "task": tasks[0],
        "pixels": batch,
        "length": lengths,
        "language_id": language_ids,
        "sign_class_id": sign_class_ids,
        "source_dataset": source_datasets,
        "sample_id": [item["sample_id"] for item in items],
    }


def collate_late_fusion_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Batch for RGB + landmark late fusion (word-level clips)."""
    if not items:
        raise ValueError("Empty batch")

    language_ids = np.array([item["language_id"] for item in items], dtype=np.int64)
    sign_class_ids = np.array(
        [item["sign_class_id"] if item["sign_class_id"] is not None else -1 for item in items],
        dtype=np.int64,
    )
    lengths = np.array([item["length"] for item in items], dtype=np.int64)
    pose_lengths = np.array([item["pose_length"] for item in items], dtype=np.int64)

    max_len = int(lengths.max())
    c, h, w = items[0]["pixels"].shape[1:]
    pixels = np.zeros((len(items), max_len, c, h, w), dtype=np.float32)
    for i, item in enumerate(items):
        t = item["pixels"].shape[0]
        pixels[i, :t] = item["pixels"]

    max_pose_len = int(lengths.max())
    pose_dim = items[0]["pose"].shape[1]
    pose = np.zeros((len(items), max_pose_len, pose_dim), dtype=np.float32)
    for i, item in enumerate(items):
        t = min(item["pose"].shape[0], max_pose_len)
        pose[i, :t] = item["pose"][:t]

    return {
        "level": "word",
        "task": "rgb_landmark_late_fusion",
        "pixels": pixels,
        "pose": pose,
        "length": lengths,
        "pose_length": pose_lengths,
        "language_id": language_ids,
        "sign_class_id": sign_class_ids,
        "source_dataset_rgb": [item.get("source_dataset_rgb") for item in items],
        "source_dataset_landmark": [item.get("source_dataset_landmark") for item in items],
        "clip_id": [item["clip_id"] for item in items],
        "sample_id": [item["sample_id"] for item in items],
    }
