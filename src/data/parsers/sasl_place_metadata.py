from __future__ import annotations

from pathlib import Path
from typing import Any


_METADATA_MAP: dict[str, dict[str, Any]] | None = None


def set_sasl_place_metadata_map(mapping: dict[str, dict[str, Any]]) -> None:
    global _METADATA_MAP
    _METADATA_MAP = mapping


def load_sasl_place_metadata_from_xlsx(xlsx_path: Path) -> dict[str, dict[str, Any]]:
    """Map Video File name (e.g. 'Fulton 01.mp4') -> spreadsheet row metadata."""
    try:
        import openpyxl
    except ImportError as exc:
        raise ImportError("pip install openpyxl to parse SASL place-name xlsx") from exc

    wb = openpyxl.load_workbook(str(xlsx_path), read_only=True, data_only=True)
    if "List" not in wb.sheetnames:
        raise ValueError(f"Expected sheet 'List' in {xlsx_path}")
    ws = wb["List"]
    rows = list(ws.iter_rows(min_row=2, values_only=True))
    mapping: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not row or not row[-1]:
            continue
        video_file = str(row[-1]).strip()
        key = video_file.lower()
        sites: list[dict[str, Any]] = []
        for i in range(1, 6):
            site_idx = 4 + (i - 1) * 2
            date_idx = site_idx + 1
            site = row[site_idx] if site_idx < len(row) else None
            date_val = row[date_idx] if date_idx < len(row) else None
            if site:
                sites.append({"site": site, "date_collected": date_val})
        mapping[key] = {
            "sasl_variant": row[0],
            "geographic_place": row[1],
            "place_type": row[2],
            "spoken_place_name": row[3],
            "research_sites": sites,
            "data_source": row[14] if len(row) > 14 else None,
            "verification": row[15] if len(row) > 15 else None,
            "video_file": video_file,
            "label_from_xlsx": True,
        }
    return mapping


def metadata_for_video_filename(filename: str) -> dict[str, Any]:
    if not _METADATA_MAP:
        return {}
    key = Path(filename).name.lower()
    entry = _METADATA_MAP.get(key)
    if not entry:
        return {}
    return dict(entry)
