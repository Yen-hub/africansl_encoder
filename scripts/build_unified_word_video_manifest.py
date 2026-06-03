#!/usr/bin/env python
"""Build unified word-level video manifest (remote-first, no video download).

Sources:
  - data/manifests/remote_inventory_merged.json (default), or
  - data/manifests/remote_word_videos.json (--from-remote-manifest)

Output: data/manifests/unified_word_videos.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from urllib.parse import unquote
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.parsers import PARSERS, enrich_sample  # noqa: E402
from src.data.parsers.base import normalize_gloss  # noqa: E402
from src.data.parsers import casl as casl_parser  # noqa: E402
from src.data.parsers.casl_gloss import load_casl_gloss_map_from_pdf  # noqa: E402
from src.data.parsers.ksl_splits import load_ksl_splits_from_csv, set_ksl_splits_map  # noqa: E402
from src.data.parsers.sasl_place_metadata import (  # noqa: E402
    load_sasl_place_metadata_from_xlsx,
    set_sasl_place_metadata_map,
)

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
KAGGLE_RE = re.compile(r"kaggle\.com/datasets/([^/]+/[^/?#]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=ROOT / "configs" / "dataset_registry.json")
    parser.add_argument("--video-config", type=Path, default=ROOT / "configs" / "word_video_datasets.json")
    parser.add_argument("--inventory", type=Path, default=ROOT / "data" / "manifests" / "remote_inventory_merged.json")
    parser.add_argument(
        "--from-remote-manifest",
        type=Path,
        default=ROOT / "data/manifests/remote_word_videos.json",
        help="Remote word-video listing (default: remote_word_videos.json).",
    )
    parser.add_argument("--languages", type=Path, default=ROOT / "configs" / "languages.json")
    parser.add_argument("--out", type=Path, default=ROOT / "data/manifests/unified_word_videos.json")
    parser.add_argument(
        "--refresh-kaggle-inventory",
        action="store_true",
        help="Re-list Kaggle datasets that failed in merged inventory (e.g. ghsl_word_videos).",
    )
    parser.add_argument(
        "--fetch-casl-gloss-pdf",
        action="store_true",
        help="Download CASL SIGNS WORDS.pdf only (not videos) and map G001->gloss for casl_w60.",
    )
    parser.add_argument(
        "--fetch-sasl-place-xlsx",
        action="store_true",
        help="Download SASL place-name xlsx from Figshare and attach geographic/source metadata.",
    )
    parser.add_argument(
        "--ghsl-inventory",
        type=Path,
        default=ROOT / "data/manifests/inventory_ghsl_kaggle.json",
        help="Cached Kaggle listing from fetch_ghsl_kaggle_inventory.py",
    )
    parser.add_argument(
        "--fetch-ksl-splits-csv",
        action="store_true",
        help="Download splits_info.csv for ekitabu KSL videos (train/val/test).",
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
    return f"vid_{slug[:85]}__{digest}"


def unified_label_key(language_code: str, gloss: str | None) -> str | None:
    if not gloss:
        return None
    g = normalize_gloss(gloss) or gloss
    if g.upper() in {"CASL", "TEST", "TRAIN"}:
        return None
    return f"{language_code}::{g}"


def _split_from_path(name: str) -> str | None:
    for part in Path(name).parts:
        low = part.lower()
        if low in {"train", "test"}:
            return low
        if low in {"val", "valid", "validation"}:
            return "val"
    return None


def _storage_backend(meta: dict[str, Any], item: dict[str, Any]) -> tuple[str, str | None, str | None]:
    slug = kaggle_slug(meta.get("source_url"), meta.get("kaggle_slug"))
    remote = item.get("remote_url")
    name = item.get("file_name") or ""
    if slug:
        return "kaggle", None, name
    if remote and "figshare" in remote or "ndownloader" in (remote or ""):
        return "figshare", remote, None
    if remote and "huggingface.co" in remote:
        return "huggingface", remote, None
    if remote:
        return "http", remote, None
    return "unknown", remote, name


def _is_ghsl_primary_video(name: str) -> bool:
    parts = name.replace("\\", "/").split("/")
    if len(parts) < 3 or parts[0].lower() != "gsl_openpose_data":
        return False
    if Path(name).suffix.lower() not in VIDEO_EXTS:
        return False
    return parts[-1].rsplit(".", 1)[0].upper() == parts[-2].upper()


def _is_word_video(name: str, dataset_id: str) -> bool:
    if Path(name).suffix.lower() not in VIDEO_EXTS:
        return False
    if dataset_id == "signtalk_ghana":
        return False
    if dataset_id == "ghsl_word_videos":
        return _is_ghsl_primary_video(name)
    return True


def fetch_kaggle_file_list(slug: str) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    try:
        page_token = None
        for _ in range(200):
            cmd = ["kaggle", "datasets", "files", slug, "--csv", "--page-size", "200"]
            if page_token:
                cmd.extend(["--page-token", page_token])
            result = subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8")
            lines = [ln.strip() for ln in result.stdout.splitlines() if ln.strip()]
            next_token = None
            csv_lines: list[str] = []
            seen_header = False
            for line in lines:
                if line.startswith("Next Page Token ="):
                    next_token = line.split("=", 1)[1].strip()
                    continue
                if line.startswith("name,") or seen_header:
                    seen_header = True
                    csv_lines.append(line)
            if csv_lines:
                import csv
                from io import StringIO

                reader = csv.DictReader(StringIO("\n".join(csv_lines)))
                for row in reader:
                    name = row.get("name") or row.get("fileName")
                    size = row.get("totalBytes") or row.get("size")
                    try:
                        size_int = int(size) if size else None
                    except ValueError:
                        size_int = None
                    if name and Path(name).suffix.lower() in VIDEO_EXTS:
                        files.append({"file_name": name, "file_size_bytes": size_int, "remote_url": None})
            if not next_token:
                break
            page_token = next_token
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return [{"error": str(exc)}]
    return files


def _dedupe_key(row: dict[str, Any]) -> tuple[str, str] | None:
    name = row.get("file_name")
    ds = row.get("source_dataset")
    if not name or not ds:
        return None
    return ds, name.lower()


def _dedupe_prefer(existing: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """When Figshare lists the same filename twice, keep the lower file id URL."""
    old_url = existing.get("remote_url") or ""
    new_url = new.get("remote_url") or ""
    old_id = int(old_url.rsplit("/", 1)[-1]) if old_url.rsplit("/", 1)[-1].isdigit() else 10**12
    new_id = int(new_url.rsplit("/", 1)[-1]) if new_url.rsplit("/", 1)[-1].isdigit() else 10**12
    return new if new_id < old_id else existing


def rows_from_remote_manifest(
    remote_path: Path,
    enabled_ids: set[str],
    lang_id_map: dict[str, int],
    registry: dict[str, dict[str, Any]],
    cfg_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    payload = load_json(remote_path)
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []
    for sample in payload.get("samples", []):
        ds = sample.get("source_dataset")
        if ds not in enabled_ids:
            continue
        reg = registry[ds]
        cfg = cfg_by_id.get(ds, {})
        meta = {**reg, **cfg}
        row = enrich_sample(_sample_from_fields(sample, meta, lang_id_map, sample), None, PARSERS)
        key = _dedupe_key(row)
        if not key:
            continue
        if key not in by_key:
            order.append(key)
            by_key[key] = row
        else:
            by_key[key] = _dedupe_prefer(by_key[key], row)
    return [by_key[k] for k in order]


def rows_from_ghsl_inventory(
    ghsl_path: Path,
    enabled_ids: set[str],
    lang_id_map: dict[str, int],
    registry: dict[str, dict[str, Any]],
    cfg_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    if "ghsl_word_videos" not in enabled_ids or not ghsl_path.is_file():
        return []
    payload = load_json(ghsl_path)
    dataset_id = "ghsl_word_videos"
    reg = registry.get(dataset_id, {})
    cfg = cfg_by_id.get(dataset_id, {})
    meta = {**reg, **cfg, "dataset_id": dataset_id}
    rows: list[dict[str, Any]] = []
    for item in payload.get("videos", []):
        name = item.get("file_name") or ""
        if not _is_ghsl_primary_video(name):
            continue
        row = enrich_sample(_sample_from_fields(item, meta, lang_id_map, None), None, PARSERS)
        rows.append(row)
    return rows


def rows_from_inventory(
    inventory: dict[str, Any],
    enabled_ids: set[str],
    lang_id_map: dict[str, int],
    registry: dict[str, dict[str, Any]],
    cfg_by_id: dict[str, dict[str, Any]],
    refresh_kaggle: bool,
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
        meta = {**reg, **{k: v for k, v in cfg.items() if k != "enabled"}}

        files = inv_ds.get("files", [])
        if refresh_kaggle and cfg.get("kaggle_slug") and len(files) == 0:
            files = fetch_kaggle_file_list(cfg["kaggle_slug"])
            if files and "error" in files[0]:
                files = []

        for item in files:
            name = item.get("file_name") or ""
            if not _is_word_video(name, dataset_id):
                continue
            row = _sample_from_fields(item, meta, lang_id_map, None)
            rows.append(enrich_sample(row, None, PARSERS))
    return rows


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

    gloss = (prior or {}).get("label") or item.get("label")
    if gloss and str(gloss).upper() in {"CASL", "TEST", "TRAIN"}:
        gloss = None
    gloss = normalize_gloss(gloss) if gloss else None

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
        "level": "word",
        "task": "isolated_word_recognition",
        "label": gloss,
        "label_type": "gloss" if gloss else "none",
        "unified_label": unified_label_key(language_code, gloss),
        "source_dataset": dataset_id,
        "source_url": meta.get("source_url"),
        "domain": meta.get("domain"),
        "license": meta.get("license"),
        "signer_id": (prior or {}).get("signer_id"),
        "split": _split_from_path(name) or (prior or {}).get("split"),
        "metadata": {"downloaded": False},
    }


CASL_GLOSS_PDF_CACHE = ROOT / "data" / "cache" / "casl_w60" / "CASL_SIGNS_WORDS.pdf"
SASL_PLACE_XLSX_URL = "https://ndownloader.figshare.com/files/55582844"
SASL_PLACE_XLSX_CACHE = ROOT / "data" / "cache" / "sasl_place_names" / "SASL_Place-Name_Signs.xlsx"
KSL_SPLITS_CSV_CACHE = ROOT / "data" / "cache" / "ksl_videos" / "splits_info.csv"


def fetch_ksl_splits_csv(slug: str) -> Path | None:
    if KSL_SPLITS_CSV_CACHE.is_file():
        return KSL_SPLITS_CSV_CACHE
    KSL_SPLITS_CSV_CACHE.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", slug, "-f", "splits_info.csv", "-p", str(KSL_SPLITS_CSV_CACHE.parent), "--quiet"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return KSL_SPLITS_CSV_CACHE if KSL_SPLITS_CSV_CACHE.is_file() else None


def fetch_sasl_place_xlsx() -> Path | None:
    if SASL_PLACE_XLSX_CACHE.is_file():
        return SASL_PLACE_XLSX_CACHE
    try:
        SASL_PLACE_XLSX_CACHE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SASL_PLACE_XLSX_URL, SASL_PLACE_XLSX_CACHE)
        return SASL_PLACE_XLSX_CACHE
    except OSError:
        return None


def fetch_casl_gloss_pdf(slug: str, filename: str) -> Path | None:
    if CASL_GLOSS_PDF_CACHE.is_file():
        return CASL_GLOSS_PDF_CACHE
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        try:
            subprocess.run(
                ["kaggle", "datasets", "download", "-d", slug, "-f", filename, "-p", str(tmp_path), "--quiet"],
                check=True,
                capture_output=True,
                text=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
        for path in tmp_path.rglob("*.pdf"):
            name = unquote(path.name)
            if "SIGNS" in name.upper() and "WORDS" in name.upper():
                CASL_GLOSS_PDF_CACHE.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, CASL_GLOSS_PDF_CACHE)
                return CASL_GLOSS_PDF_CACHE
    return None


def main() -> None:
    args = parse_args()
    registry = {d["dataset_id"]: d for d in load_json(args.registry).get("datasets", [])}
    video_cfg = load_json(args.video_config)
    lang_id_map = {r["language_code"]: r["language_id"] for r in load_json(args.languages).get("languages", [])}
    cfg_by_id = {d["dataset_id"]: d for d in video_cfg.get("datasets", []) if d.get("enabled", True)}
    enabled_ids = set(cfg_by_id.keys())

    load_casl = args.fetch_casl_gloss_pdf or CASL_GLOSS_PDF_CACHE.is_file()
    if load_casl:
        slug = cfg_by_id.get("casl_w60", {}).get("kaggle_slug") or "mwakalucky/casl-w60"
        pdf = (
            CASL_GLOSS_PDF_CACHE
            if CASL_GLOSS_PDF_CACHE.is_file()
            else fetch_casl_gloss_pdf(slug, "CASL SIGNS WORDS.pdf")
        )
        if pdf:
            gloss_map = load_casl_gloss_map_from_pdf(pdf)
            casl_parser.set_casl_gloss_map(gloss_map)
            print(json.dumps({"casl_gloss_codes": len(gloss_map)}, indent=2))

    load_sasl = args.fetch_sasl_place_xlsx or SASL_PLACE_XLSX_CACHE.is_file()
    if load_sasl:
        xlsx = SASL_PLACE_XLSX_CACHE if SASL_PLACE_XLSX_CACHE.is_file() else fetch_sasl_place_xlsx()
        if xlsx:
            meta_map = load_sasl_place_metadata_from_xlsx(xlsx)
            set_sasl_place_metadata_map(meta_map)
            print(json.dumps({"sasl_place_xlsx_rows": len(meta_map)}, indent=2))

    load_ksl = args.fetch_ksl_splits_csv or KSL_SPLITS_CSV_CACHE.is_file()
    if load_ksl:
        slug = cfg_by_id.get("ksl_videos", {}).get("kaggle_slug") or "ekitabu/kenyan-sign-language-videos"
        csv_path = KSL_SPLITS_CSV_CACHE if KSL_SPLITS_CSV_CACHE.is_file() else fetch_ksl_splits_csv(slug)
        if csv_path:
            split_map = load_ksl_splits_from_csv(csv_path)
            set_ksl_splits_map(split_map)
            rel_keys = {k for k in split_map if "/" in k}
            print(json.dumps({"ksl_splits_paths": len(rel_keys)}, indent=2))

    if args.from_remote_manifest.is_file():
        samples = rows_from_remote_manifest(
            args.from_remote_manifest, enabled_ids, lang_id_map, registry, cfg_by_id
        )
        source_note = f"Built from {args.from_remote_manifest.name}"
    else:
        inventory = load_json(args.inventory)
        samples = rows_from_inventory(
            inventory, enabled_ids, lang_id_map, registry, cfg_by_id, args.refresh_kaggle_inventory
        )
        source_note = f"Built from {args.inventory.name}"

    ghsl_rows = rows_from_ghsl_inventory(
        args.ghsl_inventory, enabled_ids, lang_id_map, registry, cfg_by_id
    )
    if ghsl_rows:
        samples.extend(ghsl_rows)
        source_note += f"; ghsl from {args.ghsl_inventory.name}"

    by_language = Counter(s["language_code"] for s in samples)
    by_dataset = Counter(s["source_dataset"] for s in samples)
    labeled = sum(1 for s in samples if s.get("label") and s.get("label_type") == "gloss")
    with_url = sum(1 for s in samples if s.get("remote_url"))
    with_kaggle = sum(1 for s in samples if s.get("kaggle_path"))

    per_dataset_stats: dict[str, Any] = {}
    for dataset_id, cfg in cfg_by_id.items():
        ds_samples = [s for s in samples if s.get("source_dataset") == dataset_id]
        entry: dict[str, Any] = {
            "num_videos": len(ds_samples),
            "num_labeled_gloss": sum(
                1 for s in ds_samples if s.get("label") and s.get("label_type") == "gloss"
            ),
            "storage_backend": dict(Counter(s.get("storage_backend") for s in ds_samples)),
        }
        splits = Counter(s.get("split") for s in ds_samples if s.get("split"))
        if splits:
            entry["by_split"] = dict(sorted(splits.items()))
        if cfg.get("num_glosses") or cfg.get("num_classes"):
            entry["config_num_glosses"] = cfg.get("num_glosses") or cfg.get("num_classes")
        per_dataset_stats[dataset_id] = entry

    for reg in registry.values():
        ds_id = reg["dataset_id"]
        if reg.get("expected_modalities") == ["video"] and ds_id not in per_dataset_stats:
            if "word" in (reg.get("expected_levels") or []):
                per_dataset_stats[ds_id] = {"skipped": True, "reason": "not in word_video_datasets.json"}

    payload = {
        "metadata": {
            "name": "unified_word_videos",
            "description": "Canonical remote-first manifest for isolated word-level sign videos (parallel to unified_images.json).",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "schema_version": "1.0.0",
            "num_samples": len(samples),
            "num_labeled_gloss": labeled,
            "num_with_kaggle_path": with_kaggle,
            "num_with_direct_url": with_url,
            "by_language": dict(sorted(by_language.items())),
            "by_dataset": dict(sorted(by_dataset.items())),
            "storage_note": "Videos not downloaded. Use kaggle_path + kaggle_dataset or remote_url at train time.",
            "mixing_note": "Do not mix language_code or source_dataset in training batches unless using explicit multilingual mode. Each unified_label is scoped (e.g. ksl::Agreement, casl::call).",
            "source_note": source_note,
            "config_source": "configs/word_video_datasets.json",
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
