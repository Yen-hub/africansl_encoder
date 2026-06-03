from __future__ import annotations

import json
from pathlib import Path


class LanguageRegistry:
    """Maps language_code strings to fixed integer IDs for model conditioning."""

    def __init__(self, config_path: Path) -> None:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        self._code_to_id: dict[str, int] = {}
        self._id_to_code: dict[int, str] = {}
        for row in payload["languages"]:
            code = row["language_code"]
            lang_id = int(row["language_id"])
            self._code_to_id[code] = lang_id
            self._id_to_code[lang_id] = code
        self.num_languages = len(self._code_to_id)

    @classmethod
    def default(cls, root: Path | None = None) -> LanguageRegistry:
        root = root or Path(__file__).resolve().parents[2]
        return cls(root / "configs" / "languages.json")

    def encode(self, language_code: str) -> int:
        if language_code not in self._code_to_id:
            raise KeyError(f"Unknown language_code: {language_code!r}")
        return self._code_to_id[language_code]

    def decode(self, language_id: int) -> str:
        if language_id not in self._id_to_code:
            raise KeyError(f"Unknown language_id: {language_id}")
        return self._id_to_code[language_id]
