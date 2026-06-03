from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    raise ImportError("Pillow is required for image preprocessing: pip install pillow") from exc


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(
    path: Path,
    size: int = 224,
    train: bool = False,
) -> np.ndarray:
    """Return float32 CHW tensor normalized with ImageNet stats."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        img = img.resize((size, size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1))
    if train:
        # Keep augmentations minimal; no horizontal flip by default for SL.
        pass
    return chw.astype(np.float32)
