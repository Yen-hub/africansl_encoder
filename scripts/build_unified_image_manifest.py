#!/usr/bin/env python
"""Build one unified image manifest across sign languages (remote-first, no image download).

Reads merged remote inventory + dataset registry + configs/image_datasets.json.
Output: data/manifests/unified_images.json

Kaggle rows use storage_backend=kaggle (stream via Kaggle API / kagglehub at train time).
Hugging Face rows use storage_backend=huggingface with remote_url when available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.hf_images import (  # noqa: E402
    build_nigerian_label_map,
    list_hf_image_files,
    select_nigerian_images,
)
from src.data.parsers.base import normalize_gloss  # noqa: E402
from src.data.parsers.kslc import load_kslc_train_labels  # noqa: E402


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
KAGGLE_RE = re.compile(r"kaggle\.com/datasets/([^/]+/[^/?#]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=ROOT / "configs" / "dataset_registry.json")
    parser.add_argument("--image-config", type=Path, default=ROOT / "configs" / "image_datasets.json")
    parser.add_argument("--inventory", type=Path, default=ROOT / "data" / "manifests" / "remote_inventory_merged.json")
    parser.add_argument("--languages", type=Path, default=ROOT / "configs" / "languages.json")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "manifests" / "unified_images.json")
    parser.add_argument("--fetch-kaggle-label-csv", action="store_true", help="Download only label CSVs via Kaggle API (not images).")
    parser.add_argument(
        "--fetch-hf-labels",
        action="store_true",
        help="Download small HF sidecars (XML, label_map.pbtxt) for Nigerian SL — requires huggingface-cli login.",
    )
    parser.add_argument("--refresh-hf", action="store_true", help="List images from Hugging Face API (not stale inventory).")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def kaggle_slug(source_url: str | None, override: str | None) -> str | None:
    if override:
        return override
    if not source_url:
        return None
    match = KAGGLE_RE.search(source_url)
    return match.group(1) if match else None


def stable_id(*parts: str) -> str:
    raw = "__".join(parts)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", raw).strip("_").lower()
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"img_{slug[:85]}__{digest}"


def unified_label_key(language_code: str, gloss: str | None) -> str | None:
    if not gloss:
        return None
    g = normalize_gloss(gloss) or gloss
    return f"{language_code}::{g}"


def fetch_kaggle_label_maps(slug: str, label_files: list[str]) -> dict[str, str]:
    """Download label CSV only; return image_stem -> gloss."""
    mapping: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for filename in label_files:
            try:
                subprocess.run(
                    ["kaggle", "datasets", "download", "-d", slug, "-f", filename, "-p", str(tmp_path), "--quiet"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except (subprocess.CalledProcessError, FileNotFoundError):
                continue
            csv_path = tmp_path / filename
            if not csv_path.is_file():
                zip_path = tmp_path / f"{filename}.zip"
                if zip_path.is_file():
                    import zipfile

                    with zipfile.ZipFile(zip_path) as zf:
                        zf.extractall(tmp_path)
            if csv_path.is_file():
                mapping.update(load_kslc_train_labels(csv_path))
    return mapping


def image_rows_from_inventory(
    dataset_meta: dict[str, Any],
    inventory_files: list[dict[str, Any]],
    label_map: dict[str, str],
    lang_id_map: dict[str, int],
) -> list[dict[str, Any]]:
    rows = []
    dataset_id = dataset_meta["dataset_id"]
    language_code = dataset_meta["language_code"]
    language_id = lang_id_map.get(language_code, -1)
    kaggle_slug_val = kaggle_slug(dataset_meta.get("source_url"), dataset_meta.get("kaggle_slug"))
    hf_repo = dataset_meta.get("hf_repo_id")

    for item in inventory_files:
        name = item.get("file_name") or ""
        if Path(name).suffix.lower() not in IMAGE_EXTS:
            continue
        stem = Path(name).stem.lower()
        gloss = label_map.get(stem)
        # Only guess from folder names for Kaggle-style sets; never use UUID filenames as glosses.
        if gloss is None and kaggle_slug_val and not hf_repo:
            gloss = normalize_gloss(_infer_label_from_path(name))

        if kaggle_slug_val:
            storage = "kaggle"
            remote_url = None
            kaggle_path = name
        elif item.get("remote_url"):
            storage = "huggingface" if hf_repo else "http"
            remote_url = item.get("remote_url")
            kaggle_path = None
        else:
            storage = "unknown"
            remote_url = item.get("remote_url")
            kaggle_path = name if kaggle_slug_val else None

        sample = {
            "sample_id": stable_id(dataset_id, language_code, name),
            "storage_backend": storage,
            "kaggle_dataset": kaggle_slug_val,
            "kaggle_path": kaggle_path,
            "remote_url": remote_url,
            "file_name": name,
            "file_size_bytes": item.get("file_size_bytes"),
            "language": dataset_meta["language"],
            "language_code": language_code,
            "language_id": language_id,
            "country": dataset_meta.get("country"),
            "modality": "image",
            "level": "image",
            "task": "static_sign_recognition" if gloss else "self_supervised_pretraining",
            "label": gloss,
            "label_type": "gloss" if gloss else "none",
            "unified_label": unified_label_key(language_code, gloss),
            "source_dataset": dataset_id,
            "source_url": dataset_meta.get("source_url"),
            "domain": dataset_meta.get("domain"),
            "license": dataset_meta.get("license"),
            "signer_id": None,
            "split": _split_from_path(name),
            "hf_repo_id": hf_repo,
            "metadata": {
                "downloaded": False,
                "label_from_sidecar": stem in label_map,
            },
        }
        rows.append(sample)
    return rows


def _split_from_path(name: str) -> str | None:
    parts = Path(name).parts
    if not parts:
        return None
    head = parts[0].lower()
    if head in {"train", "test", "val"}:
        return "val" if head == "val" else head
    return None


def _infer_label_from_path(name: str) -> str | None:
    parts = Path(name).parts
    ignored = {"images", "image", "train", "test", "val", "data", "dataset", "files"}
    if len(parts) >= 2:
        for part in reversed(parts[:-1]):
            if part.lower() not in ignored and not part.lower().startswith("imageid"):
                return part
    stem = Path(name).stem
    if stem.lower().startswith("imageid"):
        return None
    return stem


def dedupe_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop duplicate ImageIDs across datasets (keep first source)."""
    seen_stems: set[tuple[str, str]] = set()
    out = []
    for sample in samples:
        stem = Path(sample["file_name"]).stem.lower()
        key = (sample["language_code"], stem)
        if key in seen_stems:
            continue
        seen_stems.add(key)
        out.append(sample)
    return out


def _inventory_files_for_dataset(inventory: dict[str, Any], dataset_id: str) -> list[dict[str, Any]]:
    for inv_dataset in inventory.get("datasets", []):
        if inv_dataset["dataset_id"] == dataset_id:
            return inv_dataset.get("files", [])
    return []


def main() -> None:
    args = parse_args()
    registry = {d["dataset_id"]: d for d in load_json(args.registry).get("datasets", [])}
    image_cfg = load_json(args.image_config)
    lang_id_map = {r["language_code"]: r["language_id"] for r in load_json(args.languages).get("languages", [])}
    exclude = set(image_cfg.get("exclude_from_unified", []))

    cfg_by_id = {d["dataset_id"]: d for d in image_cfg.get("datasets", [])}
    inventory = load_json(args.inventory)

    all_samples: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}

    image_dataset_ids = [
        d["dataset_id"]
        for d in registry.values()
        if "image" in (d.get("expected_modalities") or [])
    ]

    for dataset_id in image_dataset_ids:
        reg = registry[dataset_id]
        cfg = cfg_by_id.get(dataset_id, {})
        if cfg.get("enabled") is False or dataset_id in exclude:
            stats[dataset_id] = {"skipped": True, "reason": "disabled or excluded"}
            continue

        meta = {**reg, **{k: v for k, v in cfg.items() if k != "enabled"}}
        if "language_code" not in meta:
            meta["language_code"] = reg["language_code"]
        if "language" not in meta:
            meta["language"] = reg["language"]

        label_map: dict[str, str] = {}
        slug = kaggle_slug(reg.get("source_url"), cfg.get("kaggle_slug"))
        hf_repo = cfg.get("hf_repo_id") or meta.get("hf_repo_id")

        files = _inventory_files_for_dataset(inventory, dataset_id)
        if args.refresh_hf and hf_repo:
            files = select_nigerian_images(list_hf_image_files(hf_repo))
            stats[dataset_id] = {"hf_listing": len(files)}

        if args.fetch_kaggle_label_csv and slug and cfg.get("label_files"):
            label_map = fetch_kaggle_label_maps(slug, cfg["label_files"])
            stats[dataset_id] = {**stats.get(dataset_id, {}), "label_csv_entries": len(label_map)}

        if args.fetch_hf_labels and hf_repo and dataset_id == "nigerian_sign_to_speech":
            paths = [f["file_name"] for f in files if (f.get("file_name") or "").endswith((".jpg", ".jpeg", ".png"))]
            label_map = build_nigerian_label_map(hf_repo, paths)
            stats[dataset_id] = {**stats.get(dataset_id, {}), "hf_label_entries": len(label_map)}

        rows = image_rows_from_inventory(meta, files, label_map, lang_id_map)
        all_samples.extend(rows)
        stats[dataset_id] = {**stats.get(dataset_id, {}), "num_images": len(rows)}

    all_samples = dedupe_samples(all_samples)
    by_language = Counter(s["language_code"] for s in all_samples)
    by_dataset = Counter(s["source_dataset"] for s in all_samples)
    labeled = sum(1 for s in all_samples if s.get("label") and s["label_type"] == "gloss")

    payload = {
        "metadata": {
            "name": "unified_images",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "schema_version": "1.0.0",
            "num_samples": len(all_samples),
            "num_labeled_gloss": labeled,
            "by_language": dict(sorted(by_language.items())),
            "by_dataset": dict(sorted(by_dataset.items())),
            "storage_note": "Images are not downloaded. Use kaggle_path + kaggle_dataset or remote_url at training time.",
            "per_dataset_stats": stats,
        },
        "samples": all_samples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["metadata"], indent=2))


if __name__ == "__main__":
    main()
