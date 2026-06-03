#!/usr/bin/env python
"""Create the raw dataset folders declared in the registry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    args = parser.parse_args()

    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    for dataset in registry["datasets"]:
        path = args.raw_root / dataset["raw_subdir"]
        path.mkdir(parents=True, exist_ok=True)
        readme = path / "_SOURCE.txt"
        if not readme.exists():
            readme.write_text(
                "\n".join(
                    [
                        f"dataset_id: {dataset['dataset_id']}",
                        f"language: {dataset['language']}",
                        f"source_url: {dataset.get('source_url')}",
                        "",
                        "Put the downloaded and extracted dataset files in this folder.",
                    ]
                ),
                encoding="utf-8",
            )
        print(path)


if __name__ == "__main__":
    main()
