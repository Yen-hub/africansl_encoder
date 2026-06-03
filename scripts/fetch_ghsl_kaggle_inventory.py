#!/usr/bin/env python
"""List jameszokah/ghsl-dataset via Kaggle API (videos + OpenPose JSON only).

Caches: data/manifests/inventory_ghsl_kaggle.json
Does not download media.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SLUG = "jameszokah/ghsl-dataset"
VIDEO_RE = re.compile(r"^GSL_openpose_data/([^/]+)/.+\.mp4$", re.I)
KEYPOINT_RE = re.compile(r"^GSL_openpose_data/([^/]+)/.+_keypoints\.json$", re.I)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slug", default=DEFAULT_SLUG)
    p.add_argument("--out", type=Path, default=ROOT / "data/manifests/inventory_ghsl_kaggle.json")
    p.add_argument("--max-pages", type=int, default=0, help="0 = all pages")
    p.add_argument("--sleep", type=float, default=0.35, help="Seconds between pages (rate limit)")
    return p.parse_args()


def parse_kaggle_csv_page(stdout: str) -> tuple[list[dict[str, Any]], str | None]:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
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
    rows: list[dict[str, Any]] = []
    if csv_lines:
        reader = csv.DictReader(StringIO("\n".join(csv_lines)))
        for row in reader:
            name = row.get("name") or row.get("fileName")
            if not name:
                continue
            size = row.get("totalBytes") or row.get("size")
            try:
                size_int = int(size) if size else None
            except ValueError:
                size_int = None
            rows.append({"file_name": name.replace("\\", "/"), "file_size_bytes": size_int})
    return rows, next_token


def main() -> None:
    args = parse_args()
    videos: list[dict[str, Any]] = []
    keypoints: list[dict[str, Any]] = []
    page_token: str | None = None
    pages = 0
    errors: list[str] = []

    while True:
        pages += 1
        if args.max_pages and pages > args.max_pages:
            break
        cmd = ["kaggle", "datasets", "files", args.slug, "--csv", "--page-size", "200"]
        if page_token:
            cmd.extend(["--page-token", page_token])
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8")
        except subprocess.CalledProcessError as exc:
            errors.append(str(exc.stderr or exc))
            break
        batch, page_token = parse_kaggle_csv_page(result.stdout)
        for item in batch:
            name = item["file_name"]
            if VIDEO_RE.match(name):
                videos.append(item)
            elif KEYPOINT_RE.match(name):
                keypoints.append(item)
        if pages % 25 == 0:
            print(
                json.dumps(
                    {
                        "pages": pages,
                        "videos": len(videos),
                        "keypoints": len(keypoints),
                        "has_more": bool(page_token),
                    }
                ),
                flush=True,
            )
        if not page_token:
            break
        time.sleep(args.sleep)

    gloss_folders = sorted({VIDEO_RE.match(v["file_name"]).group(1) for v in videos if VIDEO_RE.match(v["file_name"])})
    def is_primary(name: str) -> bool:
        parts = name.split("/")
        if len(parts) < 3:
            return False
        return parts[-1].rsplit(".", 1)[0].upper() == parts[-2].upper()

    primary = [v for v in videos if is_primary(v["file_name"])]

    payload = {
        "metadata": {
            "slug": args.slug,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pages_fetched": pages,
            "num_videos": len(videos),
            "num_primary_videos": len(primary),
            "num_keypoint_json": len(keypoints),
            "num_gloss_folders": len(gloss_folders),
            "errors": errors,
        },
        "videos": videos,
        "keypoints": keypoints,
        "gloss_folders": gloss_folders,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["metadata"], indent=2))


if __name__ == "__main__":
    main()
