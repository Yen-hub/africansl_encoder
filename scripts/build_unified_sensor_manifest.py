#!/usr/bin/env python
"""Build unified sensor/dataglove manifest (remote-first; zip not extracted).

Lists CSV paths inside Figshare zip ASL-Sensor-Dataglove-Dataset.zip via cached
download or --zip-path. Does not merge with image or video manifests.

Output: data/manifests/unified_sensor_timeseries.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.parsers.asl_dataglove import parse_asl_dataglove_sample  # noqa: E402
from src.data.parsers.base import normalize_gloss  # noqa: E402

FIGSHARE_DOWNLOAD = "https://ndownloader.figshare.com/files/35776586"


def unified_label_key(language_code: str, gloss: str | None) -> str | None:
    if not gloss:
        return None
    return f"{language_code}::{gloss}"
DEFAULT_ZIP_CACHE = Path(__file__).resolve().parents[1] / "data" / "cache" / "asl_dataglove" / "ASL-Sensor-Dataglove-Dataset.zip"
CSV_IN_ZIP = re.compile(r"^ASL-Sensor-Dataglove-Dataset/(\d{3})/([^/]+)\.csv$", re.I)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=ROOT / "configs" / "dataset_registry.json")
    parser.add_argument("--sensor-config", type=Path, default=ROOT / "configs" / "sensor_datasets.json")
    parser.add_argument("--languages", type=Path, default=ROOT / "configs" / "languages.json")
    parser.add_argument("--out", type=Path, default=ROOT / "data/manifests/unified_sensor_timeseries.json")
    parser.add_argument("--zip-path", type=Path, default=None, help="Local zip; default uses cache or downloads once.")
    parser.add_argument("--no-download", action="store_true", help="Fail if zip cache missing.")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_zip(path: Path, *, allow_download: bool) -> Path:
    if path.is_file():
        return path
    if not allow_download:
        raise FileNotFoundError(f"Zip not found: {path} (use download or --zip-path)")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {FIGSHARE_DOWNLOAD} -> {path}", flush=True)
    urllib.request.urlretrieve(FIGSHARE_DOWNLOAD, path)
    return path


def list_csv_paths(zip_path: Path) -> list[tuple[str, str, str]]:
    """Return (archive_path, subject_id, gloss) for each CSV."""
    rows: list[tuple[str, str, str]] = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            match = CSV_IN_ZIP.match(name.replace("\\", "/"))
            if match:
                subject, gloss = match.group(1), match.group(2)
                rows.append((name.replace("\\", "/"), subject, gloss))
    return sorted(rows)


def sample_id(dataset_id: str, archive_path: str) -> str:
    digest = hashlib.sha256(archive_path.encode("utf-8")).hexdigest()[:10]
    safe = re.sub(r"[^a-zA-Z0-9_]+", "_", archive_path)[-80:]
    return f"sen_{dataset_id}_{safe}__{digest}"


def build_sample(
    *,
    dataset_id: str,
    registry_row: dict[str, Any],
    cfg: dict[str, Any],
    lang_id: int,
    archive_path: str,
    subject: str,
    gloss: str,
    remote_url: str,
) -> dict[str, Any]:
    language_code = cfg["language_code"]
    label = normalize_gloss(gloss) or gloss
    base = {
        "sample_id": sample_id(dataset_id, archive_path),
        "storage_backend": "figshare",
        "remote_url": remote_url,
        "archive_path": archive_path,
        "file_name": Path(archive_path).name,
        "language_code": language_code,
        "language_id": lang_id,
        "country": registry_row.get("country"),
        "modality": "sensor",
        "level": "word",
        "task": "isolated_gesture_recognition",
        "label": label,
        "label_type": "gloss",
        "unified_label": unified_label_key(language_code, label),
        "source_dataset": dataset_id,
        "source_url": cfg.get("source_url") or registry_row.get("source_url"),
        "domain": registry_row.get("domain"),
        "license": registry_row.get("license"),
        "signer_id": f"subject_{subject}",
        "split": None,
        "metadata": {"downloaded": False, "figshare_file_id": cfg.get("figshare_file_id")},
    }
    parsed = parse_asl_dataglove_sample(base, None)
    base["label"] = parsed.get("label") or base["label"]
    base["label_type"] = parsed.get("label_type", "gloss")
    base["signer_id"] = parsed.get("signer_id") or base["signer_id"]
    base["metadata"] = {**base["metadata"], **(parsed.get("metadata") or {})}
    return base


def main() -> None:
    args = parse_args()
    registry = {d["dataset_id"]: d for d in load_json(args.registry).get("datasets", [])}
    sensor_cfg = load_json(args.sensor_config)
    lang_id_map = {r["language_code"]: r["language_id"] for r in load_json(args.languages).get("languages", [])}

    samples: list[dict[str, Any]] = []
    for cfg in sensor_cfg.get("datasets", []):
        if not cfg.get("enabled", True):
            continue
        dataset_id = cfg["dataset_id"]
        reg = registry.get(dataset_id, {})
        zip_path = args.zip_path or DEFAULT_ZIP_CACHE
        zip_path = ensure_zip(zip_path, allow_download=not args.no_download)
        remote_url = FIGSHARE_DOWNLOAD
        lang_id = lang_id_map[cfg["language_code"]]
        for archive_path, subject, gloss in list_csv_paths(zip_path):
            samples.append(
                build_sample(
                    dataset_id=dataset_id,
                    registry_row=reg,
                    cfg=cfg,
                    lang_id=lang_id,
                    archive_path=archive_path,
                    subject=subject,
                    gloss=gloss,
                    remote_url=remote_url,
                )
            )

    by_language = Counter(s["language_code"] for s in samples)
    by_dataset = Counter(s["source_dataset"] for s in samples)
    payload = {
        "metadata": {
            "name": "unified_sensor_timeseries",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "schema_version": "1.0.0",
            "num_samples": len(samples),
            "by_language": dict(sorted(by_language.items())),
            "by_dataset": dict(sorted(by_dataset.items())),
            "storage_note": "Zip not extracted. Load CSV by archive_path inside Figshare zip at train time.",
            "mixing_note": "ASL sensor data only. Do not batch with African SL video/image manifests.",
        },
        "samples": samples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["metadata"], indent=2))


if __name__ == "__main__":
    main()
