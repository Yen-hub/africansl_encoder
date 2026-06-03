#!/usr/bin/env python
"""Apply dataset parsers and write enriched manifests ready for vocab/split building."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.parsers import PARSERS, enrich_sample  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    enriched = []
    for sample in payload.get("samples", []):
        enriched.append(enrich_sample(sample, args.raw_root, PARSERS))

    out_payload = {
        "metadata": {
            **payload.get("metadata", {}),
            "enriched_at": datetime.now(timezone.utc).isoformat(),
            "schema_version": "0.2.0",
            "parsers_applied": sorted(PARSERS.keys()),
        },
        "samples": enriched,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "num_samples": len(enriched)}, indent=2))


if __name__ == "__main__":
    main()
