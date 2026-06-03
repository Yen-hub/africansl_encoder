#!/usr/bin/env python
"""Build per-language gloss vocabularies (KSL class 3 != CASL class 3)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.vocab import build_vocabs_from_manifest, save_vocabs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    samples = [s for s in payload.get("samples", []) if s.get("label")]
    vocabs = build_vocabs_from_manifest(samples)
    save_vocabs(vocabs, args.out_dir)
    summary = {code: vocab.num_classes() for code, vocab in vocabs.items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
