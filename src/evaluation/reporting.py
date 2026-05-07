"""Reporting helpers for standardized output formatting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json_report(payload: dict[str, Any], output_path: Path) -> None:
    """Write JSON with consistent formatting for reports."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            default=str,
        )
        handle.write("\n")
