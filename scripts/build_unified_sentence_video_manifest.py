#!/usr/bin/env python
"""Build unified sentence-level video manifest (remote-first, no video download).

Sources:
  - data/manifests/remote_sentence_videos.json (default), or
  - data/manifests/remote_inventory_merged.json

Output: data/manifests/unified_sentence_videos.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.parsers import PARSERS, enrich_sample  # noqa: E402
from src.data.parsers.signtalk_metadata import (  # noqa: E402
    load_signtalk_metadata_from_xlsx,
    set_signtalk_metadata_map,
)

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
KAGGLE_RE = re.compile(r"kaggle\.com/datasets/([^/]+/[^/?#]+)")
SIGNTALK_META_CACHE = ROOT / "data" / "cache" / "signtalk_ghana" / "Metadata.xlsx"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=ROOT / "configs" / "dataset_registry.json")
    parser.add_argument(
        "--sentence-config",
        type=Path,
        default=ROOT / "configs" / "sentence_video_datasets.json",
    )
    parser.add_argument(
        "--from-remote-manifest",
        type=Path,
        default=ROOT / "data/manifests/remote_sentence_videos.json",
    )
    parser.add_argument(
        "--inventory",
        type=Path,
        default=ROOT / "data/manifests/remote_inventory_merged.json",
    )
    parser.add_argument("--languages", type=Path, default=ROOT / "configs" / "languages.json")
    parser.add_argument("--out", type=Path, default=ROOT / "data/manifests/unified_sentence_videos.json")
    parser.add_argument(
        "--fetch-signtalk-metadata",
        action="store_true",
        help="Download SignTalk-GH/Metadata.xlsx from Kaggle (no videos).",
    )
    parser.add_argument(
        "--use-inventory",
        action="store_true",
        help="Build from remote_inventory_merged.json instead of remote_sentence_videos.json.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def kaggle_slug(source_url: str | None, override: str | None) -> str | None:
    if override:
        return override
    if not source_url:
        return None
    m = KAGGLE_RE.search(source_url)
    return m.group(1) if m else None


def stable_id(*parts: str) -> str:
    raw = "__".join(parts)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", raw).strip("_").lower()
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"sent_{slug[:85]}__{digest}"


def _is_sentence_video(name: str, dataset_id: str) -> bool:
    if dataset_id != "signtalk_ghana":
        return False
    if Path(name).suffix.lower() not in VIDEO_EXTS:
        return False
    return "/Videos/" in name.replace("\\", "/")


def _storage_backend(meta: dict[str, Any], item: dict[str, Any]) -> tuple[str, str | None, str | None]:
    slug = kaggle_slug(meta.get("source_url"), meta.get("kaggle_slug"))
    name = item.get("file_name") or ""
    if slug:
        return "kaggle", None, name
    remote = item.get("remote_url")
    if remote:
        return "http", remote, None
    return "unknown", remote, name


def _sample_from_fields(
    item: dict[str, Any],
    meta: dict[str, Any],
    lang_id_map: dict[str, int],
    prior: dict[str, Any] | None,
) -> dict[str, Any]:
    dataset_id = meta["dataset_id"]
    language_code = meta["language_code"]
    name = item.get("file_name") or (prior or {}).get("file_name") or ""
    storage, remote_url, kaggle_path = _storage_backend(meta, item)

    return {
        "sample_id": stable_id(dataset_id, language_code, name),
        "storage_backend": storage,
        "kaggle_dataset": kaggle_slug(meta.get("source_url"), meta.get("kaggle_slug")),
        "kaggle_path": kaggle_path,
        "remote_url": remote_url or (prior or {}).get("remote_url"),
        "file_name": name,
        "file_size_bytes": item.get("file_size_bytes") or (prior or {}).get("file_size_bytes"),
        "language": meta.get("language"),
        "language_code": language_code,
        "language_id": lang_id_map.get(language_code, -1),
        "country": meta.get("country"),
        "modality": "video",
        "level": "sentence",
        "task": "sentence_level_understanding",
        "label": (prior or {}).get("label"),
        "label_type": (prior or {}).get("label_type") or "none",
        "unified_label": (prior or {}).get("unified_label"),
        "source_dataset": dataset_id,
        "source_url": meta.get("source_url"),
        "domain": meta.get("domain"),
        "license": meta.get("license"),
        "signer_id": (prior or {}).get("signer_id"),
        "split": (prior or {}).get("split"),
        "metadata": {"downloaded": False},
    }


def fetch_signtalk_metadata(slug: str, kaggle_path: str) -> Path | None:
    if SIGNTALK_META_CACHE.is_file():
        return SIGNTALK_META_CACHE
    SIGNTALK_META_CACHE.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                slug,
                "-f",
                kaggle_path,
                "-p",
                str(SIGNTALK_META_CACHE.parent),
                "--quiet",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    if SIGNTALK_META_CACHE.is_file():
        return SIGNTALK_META_CACHE
    for path in SIGNTALK_META_CACHE.parent.rglob("Metadata.xlsx"):
        if path != SIGNTALK_META_CACHE:
            shutil.copy2(path, SIGNTALK_META_CACHE)
        return SIGNTALK_META_CACHE
    return None


def rows_from_remote_manifest(
    remote_path: Path,
    enabled_ids: set[str],
    lang_id_map: dict[str, int],
    registry: dict[str, dict[str, Any]],
    cfg_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    payload = load_json(remote_path)
    rows: list[dict[str, Any]] = []
    for sample in payload.get("samples", []):
        ds = sample.get("source_dataset")
        if ds not in enabled_ids:
            continue
        reg = registry[ds]
        cfg = cfg_by_id.get(ds, {})
        meta = {**reg, **cfg, "dataset_id": ds}
        row = enrich_sample(_sample_from_fields(sample, meta, lang_id_map, sample), None, PARSERS)
        rows.append(row)
    return rows


def rows_from_inventory(
    inventory: dict[str, Any],
    enabled_ids: set[str],
    lang_id_map: dict[str, int],
    registry: dict[str, dict[str, Any]],
    cfg_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for inv_ds in inventory.get("datasets", []):
        dataset_id = inv_ds["dataset_id"]
        if dataset_id not in enabled_ids:
            continue
        reg = registry.get(dataset_id)
        if not reg:
            continue
        cfg = cfg_by_id.get(dataset_id, {})
        meta = {**reg, **cfg, "dataset_id": dataset_id}
        for item in inv_ds.get("files", []):
            name = item.get("file_name") or ""
            if not _is_sentence_video(name, dataset_id):
                continue
            row = enrich_sample(_sample_from_fields(item, meta, lang_id_map, None), None, PARSERS)
            rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    registry = {d["dataset_id"]: d for d in load_json(args.registry).get("datasets", [])}
    sentence_cfg = load_json(args.sentence_config)
    lang_id_map = {r["language_code"]: r["language_id"] for r in load_json(args.languages).get("languages", [])}
    cfg_by_id = {d["dataset_id"]: d for d in sentence_cfg.get("datasets", []) if d.get("enabled", True)}
    enabled_ids = set(cfg_by_id.keys())

    load_meta = args.fetch_signtalk_metadata or SIGNTALK_META_CACHE.is_file()
    if load_meta:
        cfg = cfg_by_id.get("signtalk_ghana", {})
        slug = cfg.get("kaggle_slug") or "responsibleailab/signtalk-ghana"
        label_file = (cfg.get("label_files") or ["SignTalk-GH/Metadata.xlsx"])[0]
        xlsx = SIGNTALK_META_CACHE if SIGNTALK_META_CACHE.is_file() else fetch_signtalk_metadata(slug, label_file)
        if xlsx:
            meta_map = load_signtalk_metadata_from_xlsx(xlsx)
            set_signtalk_metadata_map(meta_map)
            print(json.dumps({"signtalk_metadata_sentences": len(meta_map)}, indent=2))

    if args.use_inventory:
        samples = rows_from_inventory(load_json(args.inventory), enabled_ids, lang_id_map, registry, cfg_by_id)
        source_note = f"Built from {args.inventory.name}"
    else:
        samples = rows_from_remote_manifest(
            args.from_remote_manifest, enabled_ids, lang_id_map, registry, cfg_by_id
        )
        source_note = f"Built from {args.from_remote_manifest.name}"

    by_language = Counter(s["language_code"] for s in samples)
    by_dataset = Counter(s["source_dataset"] for s in samples)
    labeled = sum(1 for s in samples if s.get("label") and s.get("label_type") == "translation")
    with_kaggle = sum(1 for s in samples if s.get("kaggle_path"))
    unique_sentences = len({s.get("metadata", {}).get("sentence_id") for s in samples if s.get("metadata", {}).get("sentence_id")})
    variants = Counter(s.get("metadata", {}).get("sentence_variant") for s in samples if s.get("metadata", {}).get("sentence_variant"))

    per_dataset_stats: dict[str, Any] = {}
    for dataset_id in enabled_ids:
        ds_samples = [s for s in samples if s.get("source_dataset") == dataset_id]
        per_dataset_stats[dataset_id] = {
            "num_videos": len(ds_samples),
            "num_labeled_translation": sum(
                1 for s in ds_samples if s.get("label") and s.get("label_type") == "translation"
            ),
            "num_unique_sentence_ids": len(
                {s.get("metadata", {}).get("sentence_id") for s in ds_samples if s.get("metadata", {}).get("sentence_id")}
            ),
            "by_variant": dict(sorted(variants.items())),
            "storage_backend": dict(Counter(s.get("storage_backend") for s in ds_samples)),
        }

    payload = {
        "metadata": {
            "name": "unified_sentence_videos",
            "description": "Canonical remote-first manifest for continuous sentence-level sign videos.",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "schema_version": "1.0.0",
            "num_samples": len(samples),
            "num_labeled_translation": labeled,
            "num_unique_sentence_ids": unique_sentences,
            "num_with_kaggle_path": with_kaggle,
            "by_language": dict(sorted(by_language.items())),
            "by_dataset": dict(sorted(by_dataset.items())),
            "storage_note": "Videos not downloaded. Use kaggle_path + kaggle_dataset at train time.",
            "segmentation_note": "No per-sign frame boundaries in published Metadata.xlsx; train with CTC/seq2seq or add annotations separately.",
            "mixing_note": "Do not mix language_code in batches unless using explicit multilingual sentence training.",
            "source_note": source_note,
            "config_source": "configs/sentence_video_datasets.json",
            "parsers_applied": sorted(k for k in PARSERS if k in enabled_ids),
            "per_dataset_stats": per_dataset_stats,
        },
        "samples": samples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["metadata"], indent=2))


if __name__ == "__main__":
    main()
