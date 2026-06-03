from __future__ import annotations

from pathlib import Path
from typing import Any


def parse_nigerian_sample(sample: dict[str, Any], local_path: Path | None) -> dict[str, Any]:
    """Labels are usually set during unified manifest build from HF XML/YOLO."""
    rel = sample.get("file_path") or sample.get("file_name") or ""
    split = None
    if rel.startswith("train/"):
        split = "train"
    elif rel.startswith("test/"):
        split = "test"
    return {
        "split": split or sample.get("split"),
        "label_type": sample.get("label_type") or ("gloss" if sample.get("label") else "none"),
        "task": sample.get("task") or ("static_sign_recognition" if sample.get("label") else "self_supervised_pretraining"),
    }
