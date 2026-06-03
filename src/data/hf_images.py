from __future__ import annotations

import re
import urllib.parse
from pathlib import Path
from typing import Any, Iterator


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HF_RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def list_hf_image_files(repo_id: str) -> list[dict[str, Any]]:
    try:
        from huggingface_hub import list_repo_tree
    except ImportError as exc:
        raise ImportError("pip install huggingface_hub") from exc

    files: list[dict[str, Any]] = []
    for entry in list_repo_tree(repo_id, repo_type="dataset", recursive=True):
        path = str(getattr(entry, "path", ""))
        if Path(path).suffix.lower() not in IMAGE_EXTS:
            continue
        size = getattr(entry, "size", None)
        files.append(
            {
                "file_name": path,
                "file_size_bytes": size,
                "remote_url": HF_RESOLVE.format(
                    repo=repo_id,
                    path=urllib.parse.quote(path, safe="/"),
                ),
            }
        )
    return files


def parse_label_map_pbtxt(text: str) -> dict[int, str]:
    """Parse TensorFlow label_map.pbtxt id -> display_name."""
    mapping: dict[int, str] = {}
    block_ids: list[int] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("id:"):
            block_ids.append(int(line.split(":", 1)[1].strip()))
        if line.startswith("display_name:"):
            name = line.split(":", 1)[1].strip().strip('"').strip("'")
            if block_ids:
                mapping[block_ids[-1]] = name
    return mapping


def parse_pascal_voc_xml(xml_text: str) -> str | None:
    """Return the first object <name> as gloss label."""
    names = re.findall(r"<name>([^<]+)</name>", xml_text, flags=re.I)
    for name in names:
        clean = name.strip()
        if clean and clean.lower() not in {"hand", "person", "signer"}:
            return clean
    return names[0].strip() if names else None


def yolo_primary_class(yolo_text: str) -> int | None:
    for line in yolo_text.strip().splitlines():
        parts = line.split()
        if parts:
            try:
                return int(parts[0])
            except ValueError:
                continue
    return None


def fetch_hf_file_text(repo_id: str, path: str) -> str | None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None
    try:
        local = hf_hub_download(repo_id, path, repo_type="dataset")
        return Path(local).read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None


def build_nigerian_label_map(repo_id: str, image_paths: list[str]) -> dict[str, str]:
    """Map image stem -> gloss using paired XML, YOLO txt, or label_map.pbtxt."""
    stem_to_label: dict[str, str] = {}
    class_names: dict[int, str] = {}

    pbtxt = fetch_hf_file_text(repo_id, "label_map.pbtxt")
    if pbtxt:
        class_names = parse_label_map_pbtxt(pbtxt)

    for path in image_paths:
        stem = Path(path).stem.lower()
        if stem in stem_to_label:
            continue
        xml_path = str(Path(path).with_suffix(".xml"))
        xml_text = fetch_hf_file_text(repo_id, xml_path)
        if xml_text:
            gloss = parse_pascal_voc_xml(xml_text)
            if gloss:
                stem_to_label[stem] = gloss
                continue
        # dataset_YOLO mirror
        rel = path.replace("\\", "/")
        stem_name = Path(rel).name
        yolo_name = stem_name.rsplit(".", 1)[0] + ".txt"
        if rel.startswith("train/"):
            yolo_path = f"dataset_YOLO/train/{yolo_name}"
        elif rel.startswith("test/"):
            yolo_path = f"dataset_YOLO/test/{yolo_name}"
        else:
            yolo_path = f"dataset_YOLO/test/{yolo_name}"
        yolo_text = fetch_hf_file_text(repo_id, yolo_path)
        if yolo_text and class_names:
            cls = yolo_primary_class(yolo_text)
            if cls is not None and cls in class_names:
                stem_to_label[stem] = class_names[cls]
    return stem_to_label


def select_nigerian_images(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use train/ and test/ image splits only (paired .xml labels live alongside)."""
    return [f for f in files if (f.get("file_name") or "").startswith(("train/", "test/"))]
