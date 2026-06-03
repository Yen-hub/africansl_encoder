#!/usr/bin/env python
"""Collect remote dataset inventories without downloading heavy media files.

This script prefers dataset APIs and metadata endpoints. It writes one JSON
inventory that can be used to decide what to download later.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ZENODO_RECORD_RE = re.compile(r"zenodo\.org/(?:records|record)/(\d+)")
FIGSHARE_ARTICLE_RE = re.compile(r"figshare\.com/articles/(?:dataset/)?[^/]+/(\d+)|figshare\.com/articles/[^/]+/(\d+)")
HF_DATASET_RE = re.compile(r"huggingface\.co/datasets/([^/]+/[^/?#]+)")
KAGGLE_DATASET_RE = re.compile(r"kaggle\.com/datasets/([^/]+/[^/?#]+)")
GITHUB_TREE_RE = re.compile(r"github\.com/([^/]+/[^/]+)/tree/([^/]+)/(.*)")
GITHUB_REPO_RE = re.compile(r"github\.com/([^/]+/[^/]+)(?:$|[/?#])")


def read_json_url(url: str, headers: dict[str, str] | None = None) -> Any:
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def load_registry(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["datasets"]


def zenodo_inventory(dataset: dict[str, Any]) -> dict[str, Any]:
    match = ZENODO_RECORD_RE.search(dataset["source_url"])
    if not match:
        return status(dataset, "unsupported_url", [])
    record_id = match.group(1)
    payload = read_json_url(f"https://zenodo.org/api/records/{record_id}")
    files = []
    for item in payload.get("files", []):
        links = item.get("links", {})
        files.append(file_record(dataset, item.get("key"), item.get("size"), links.get("self") or links.get("download")))
    return status(dataset, "ok", files, extra={"api_url": f"https://zenodo.org/api/records/{record_id}"})


def figshare_inventory(dataset: dict[str, Any]) -> dict[str, Any]:
    match = FIGSHARE_ARTICLE_RE.search(dataset["source_url"])
    article_id = next((g for g in match.groups() if g), None) if match else None
    if not article_id:
        return status(dataset, "unsupported_url", [])
    payload = read_json_url(f"https://api.figshare.com/v2/articles/{article_id}")
    files = []
    for item in payload.get("files", []):
        files.append(file_record(dataset, item.get("name"), item.get("size"), item.get("download_url")))
    return status(dataset, "ok", files, extra={"api_url": f"https://api.figshare.com/v2/articles/{article_id}"})


def hf_inventory(dataset: dict[str, Any]) -> dict[str, Any]:
    match = HF_DATASET_RE.search(dataset["source_url"])
    if not match:
        return status(dataset, "unsupported_url", [])
    repo_id = match.group(1)
    quoted = urllib.parse.quote(repo_id, safe="/")
    headers = {}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        payload = read_json_url(f"https://huggingface.co/api/datasets/{quoted}/tree/main?recursive=true", headers=headers)
    except Exception as exc:
        return status(dataset, "auth_or_api_error", [], extra={"error": str(exc), "repo_id": repo_id})
    files = []
    for item in payload:
        if item.get("type") != "file":
            continue
        path = item.get("path")
        url_path = urllib.parse.quote(path, safe="/")
        files.append(
            file_record(
                dataset,
                path,
                item.get("size"),
                f"https://huggingface.co/datasets/{repo_id}/resolve/main/{url_path}",
            )
        )
    return status(dataset, "ok", files, extra={"api_url": f"https://huggingface.co/api/datasets/{quoted}/tree/main?recursive=true"})


def github_inventory(dataset: dict[str, Any]) -> dict[str, Any]:
    url = dataset["source_url"]
    tree_match = GITHUB_TREE_RE.search(url)
    repo_match = GITHUB_REPO_RE.search(url)
    if not repo_match:
        return status(dataset, "unsupported_url", [])
    repo = repo_match.group(1)
    branch = tree_match.group(2) if tree_match else "main"
    subdir = tree_match.group(3).strip("/") if tree_match else ""
    api_url = f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1"
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        payload = read_json_url(api_url, headers=headers)
    except Exception as exc:
        return status(dataset, "auth_or_api_error", [], extra={"error": str(exc), "api_url": api_url})
    files = []
    for item in payload.get("tree", []):
        path = item.get("path", "")
        if item.get("type") != "blob":
            continue
        if subdir and not path.startswith(subdir + "/"):
            continue
        raw = f"https://raw.githubusercontent.com/{repo}/{branch}/{urllib.parse.quote(path, safe='/')}"
        files.append(file_record(dataset, path, item.get("size"), raw))
    return status(dataset, "ok", files, extra={"api_url": api_url})


def kaggle_inventory(dataset: dict[str, Any]) -> dict[str, Any]:
    match = KAGGLE_DATASET_RE.search(dataset["source_url"])
    slug = match.group(1) if match else None
    if slug:
        try:
            files = []
            page_token = None
            seen_tokens = set()
            page_count = 0
            while True:
                page_count += 1
                if page_count > 200:
                    raise RuntimeError(f"Stopped Kaggle pagination for {slug} after 200 pages.")
                command = ["kaggle", "datasets", "files", slug, "--csv", "--page-size", "200"]
                if page_token:
                    command.extend(["--page-token", page_token])
                result = subprocess.run(
                    command,
                    check=True,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                )
                lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
                next_token = None
                csv_lines = []
                seen_header = False
                for line in lines:
                    if line.startswith("Next Page Token ="):
                        next_token = line.split("=", 1)[1].strip()
                        continue
                    if line.startswith("name,") or seen_header:
                        seen_header = True
                        csv_lines.append(line)
                if csv_lines:
                    rows = csv.DictReader(csv_lines)
                    for row in rows:
                        name = row.get("name") or row.get("fileName") or row.get("FileName")
                        size = row.get("totalBytes") or row.get("size") or row.get("Size")
                        try:
                            size_int = int(size) if size else None
                        except ValueError:
                            size_int = None
                        files.append(file_record(dataset, name, size_int, None))
                if not next_token:
                    break
                if next_token in seen_tokens:
                    break
                seen_tokens.add(next_token)
                page_token = next_token
            return status(
                dataset,
                "ok_metadata_only",
                files,
                extra={
                    "dataset_slug": slug,
                    "note": "Kaggle API listed files only. Direct file URLs are not exposed here; use Kaggle API for selective download later.",
                },
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or str(exc)).strip()
            return status(
                dataset,
                "auth_required",
                [],
                extra={
                    "dataset_slug": slug,
                    "note": "Kaggle file inventories require working Kaggle credentials and accepted dataset terms.",
                    "error": detail,
                },
            )
        except Exception as exc:
            return status(
                dataset,
                "auth_required",
                [],
                extra={
                    "dataset_slug": slug,
                    "note": "Kaggle file inventories require Kaggle API credentials. Use kaggle.json or run this on authenticated Colab/PSC.",
                    "error": str(exc),
                },
            )
    return status(
        dataset,
        "auth_required",
        [],
        extra={
            "dataset_slug": slug,
            "note": "Kaggle file inventories require Kaggle API credentials. Use kaggle.json or run this on authenticated Colab/PSC.",
        },
    )


def file_record(dataset: dict[str, Any], name: str | None, size: int | None, remote_url: str | None) -> dict[str, Any]:
    return {
        "file_name": name,
        "file_size_bytes": size,
        "remote_url": remote_url,
        "dataset_id": dataset["dataset_id"],
        "language": dataset["language"],
        "language_code": dataset["language_code"],
        "country": dataset["country"],
        "expected_levels": dataset.get("expected_levels", []),
        "expected_modalities": dataset.get("expected_modalities", []),
        "domain": dataset.get("domain"),
        "license": dataset.get("license"),
        "source_url": dataset.get("source_url"),
    }


def status(dataset: dict[str, Any], access_status: str, files: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    total_size = sum(item.get("file_size_bytes") or 0 for item in files)
    payload = {
        "dataset_id": dataset["dataset_id"],
        "language": dataset["language"],
        "source_url": dataset.get("source_url"),
        "access_status": access_status,
        "num_files": len(files),
        "total_size_bytes": total_size,
        "files": files,
    }
    if extra:
        payload.update(extra)
    return payload


def collect(dataset: dict[str, Any]) -> dict[str, Any]:
    url = dataset.get("source_url") or ""
    if "zenodo.org" in url:
        return zenodo_inventory(dataset)
    if "figshare.com" in url or "figshare." in url:
        return figshare_inventory(dataset)
    if "huggingface.co/datasets" in url:
        return hf_inventory(dataset)
    if "github.com" in url:
        return github_inventory(dataset)
    if "kaggle.com/datasets" in url:
        return kaggle_inventory(dataset)
    return status(dataset, "unsupported_source", [])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dataset-id", action="append", default=None, help="Optional dataset_id filter. Can be repeated.")
    args = parser.parse_args()

    datasets = load_registry(args.registry)
    if args.dataset_id:
        keep = set(args.dataset_id)
        datasets = [dataset for dataset in datasets if dataset["dataset_id"] in keep]

    inventories = []
    for dataset in datasets:
        try:
            inventories.append(collect(dataset))
        except Exception as exc:
            inventories.append(status(dataset, "api_error", [], extra={"error": str(exc)}))

    payload = {
        "metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "num_datasets": len(inventories),
            "num_files": sum(item["num_files"] for item in inventories),
            "total_size_bytes": sum(item["total_size_bytes"] for item in inventories),
            "note": "Metadata-only inventory. Media files were not downloaded.",
        },
        "datasets": inventories,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["metadata"], indent=2))


if __name__ == "__main__":
    main()
