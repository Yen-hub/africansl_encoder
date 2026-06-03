#!/usr/bin/env python
"""Print compact manifest summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", required=True, type=Path)
    args = parser.parse_args()

    for path in sorted(args.manifest_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        meta = payload.get("metadata", {})
        if "samples" not in payload:
            continue
        print(f"\n{path.name}")
        print(f"  samples: {meta.get('num_samples', 0)}")
        for key in ("by_language", "by_dataset", "by_modality", "by_domain"):
            values = meta.get(key, {})
            if values:
                print(f"  {key}:")
                for name, count in values.items():
                    print(f"    {name}: {count}")


if __name__ == "__main__":
    main()
