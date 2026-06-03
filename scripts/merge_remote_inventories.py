#!/usr/bin/env python
"""Merge per-dataset remote inventory JSON files."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()

    datasets = []
    seen = set()
    for path in args.inputs:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for dataset in payload.get("datasets", []):
            key = dataset["dataset_id"]
            if key in seen:
                continue
            seen.add(key)
            datasets.append(dataset)

    merged = {
        "metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "num_datasets": len(datasets),
            "num_files": sum(item.get("num_files", 0) for item in datasets),
            "total_size_bytes": sum(item.get("total_size_bytes", 0) for item in datasets),
            "note": "Merged metadata-only inventory. Media files were not downloaded.",
        },
        "datasets": datasets,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(merged["metadata"], indent=2))


if __name__ == "__main__":
    main()
