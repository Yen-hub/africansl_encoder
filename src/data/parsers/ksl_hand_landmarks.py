from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .base import normalize_gloss

# data_split/data_split/{split}/{gloss}/{file}.npy
_SPLIT_PATH = re.compile(
    r"^data_split/data_split/(?P<split>train|test|val)/(?P<gloss>[^/]+)/(?P<file>[^/]+\.npy)$",
    re.I,
)
# dataset3/dataset2/{gloss_dir}/{file}.npy  (e.g. isr/isr_10.npy)
_DATASET3_PATH = re.compile(
    r"^dataset3/dataset2/(?P<gloss_dir>[^/]+)/(?P<file>[^/]+\.npy)$",
    re.I,
)
_GLOSS_DIR_MAP = {
    "isr": "is",
    "myr": "my",
    "fatherr": "father",
    "hellor": "hello",
}
_SEQ_ID = re.compile(r"_(\d+)\.npy$", re.I)


def _gloss_from_dir(name: str) -> str:
    low = name.lower()
    if low in _GLOSS_DIR_MAP:
        return _GLOSS_DIR_MAP[low]
    return normalize_gloss(name) or name


def parse_ksl_hand_landmark_sample(sample: dict[str, Any], local_path: Path | None) -> dict[str, Any]:
    rel = (sample.get("file_path") or sample.get("kaggle_path") or sample.get("file_name") or "").replace(
        "\\", "/"
    )
    gloss = None
    split = sample.get("split")
    layout = None
    seq_id = None

    m = _SPLIT_PATH.match(rel)
    if m:
        layout = "data_split"
        split = m.group("split").lower()
        gloss = normalize_gloss(m.group("gloss")) or m.group("gloss")
        fname = m.group("file")
    else:
        m3 = _DATASET3_PATH.match(rel)
        if m3:
            layout = "dataset3"
            gloss = _gloss_from_dir(m3.group("gloss_dir"))
            fname = m3.group("file")
        else:
            fname = Path(rel).name

    if m or m3:
        id_match = _SEQ_ID.search(fname)
        if id_match:
            seq_id = id_match.group(1)

    return {
        "label": gloss or sample.get("label"),
        "label_type": "gloss" if gloss else "none",
        "split": split,
        "metadata": {
            **(sample.get("metadata") or {}),
            "landmark_format": "mediapipe_hands_numpy",
            "layout": layout,
            "sequence_id": seq_id,
        },
    }
