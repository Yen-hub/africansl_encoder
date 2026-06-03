from __future__ import annotations

from pathlib import Path

import numpy as np

from .image import IMAGENET_MEAN, IMAGENET_STD


def _read_frames_opencv(path: Path, num_frames: int) -> list[np.ndarray]:
    import cv2  # type: ignore

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Could not open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    indices = np.linspace(0, max(total - 1, 0), num=num_frames, dtype=int)
    frames: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(rgb)
    cap.release()
    if not frames:
        raise OSError(f"No frames decoded from {path}")
    while len(frames) < num_frames:
        frames.append(frames[-1])
    return frames[:num_frames]


def _frames_to_tensor(frames: list[np.ndarray], size: int = 224) -> np.ndarray:
    """Return TCHW float32."""
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Pillow is required: pip install pillow") from exc

    tensors = []
    for frame in frames:
        img = Image.fromarray(frame).resize((size, size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        tensors.append(np.transpose(arr, (2, 0, 1)))
    return np.stack(tensors, axis=0).astype(np.float32)


def preprocess_word_video(
    path: Path,
    num_frames: int = 32,
    size: int = 224,
    train: bool = False,
) -> np.ndarray:
    """Fixed-length clip for isolated word recognition: shape (T, C, H, W)."""
    del train  # augmentations added later
    frames = _read_frames_opencv(path, num_frames=num_frames)
    return _frames_to_tensor(frames, size=size)


def preprocess_sentence_video(
    path: Path,
    max_frames: int = 128,
    size: int = 224,
    train: bool = False,
) -> tuple[np.ndarray, int]:
    """Variable-length sentence clip capped at max_frames. Returns (T,C,H,W), true_length."""
    del train
    frames = _read_frames_opencv(path, num_frames=max_frames)
    tensor = _frames_to_tensor(frames, size=size)
    true_length = len(frames)
    return tensor, true_length
