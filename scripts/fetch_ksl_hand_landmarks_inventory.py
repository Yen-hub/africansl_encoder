#!/usr/bin/env python
"""List joanwachuka/ksl-hand-landmarks .npy files via Kaggle API.

Output: data/manifests/inventory_ksl_hand_landmarks.json
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SLUG = "joanwachuka/ksl-hand-landmarks"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slug", default=DEFAULT_SLUG)
    p.add_argument("--out", type=Path, default=ROOT / "data/manifests/inventory_ksl_hand_landmarks.json")
    p.add_argument("--sleep", type=float, default=0.2)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    files: list[dict] = []
    token = None
    pages = 0
    while True:
        pages += 1
        cmd = ["kaggle", "datasets", "files", args.slug, "--csv", "--page-size", "200"]
        if token:
            cmd.extend(["--page-token", token])
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8")
        token = None
        csv_lines: list[str] = []
        seen = False
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("Next Page Token ="):
                token = line.split("=", 1)[1].strip()
                continue
            if line.startswith("name,") or seen:
                seen = True
                csv_lines.append(line)
        if csv_lines:
            for row in csv.DictReader(StringIO("\n".join(csv_lines))):
                name = (row.get("name") or "").replace("\\", "/")
                if name.endswith(".npy"):
                    size = row.get("totalBytes") or row.get("size")
                    try:
                        size_int = int(size) if size else None
                    except ValueError:
                        size_int = None
                    files.append({"file_name": name, "file_size_bytes": size_int})
        if not token:
            break
        time.sleep(args.sleep)

    prefixes = Counter("/".join(f["file_name"].split("/")[:3]) for f in files)
    payload = {
        "metadata": {
            "slug": args.slug,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pages_fetched": pages,
            "num_npy": len(files),
            "path_prefixes": dict(prefixes.most_common(20)),
        },
        "landmarks": files,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["metadata"], indent=2))


if __name__ == "__main__":
    main()
