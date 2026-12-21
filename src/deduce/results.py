"""Utilities for plain machine-readable run records."""

from __future__ import annotations

from pathlib import Path
import json


def write_run_record(output: Path, metadata: dict) -> Path:
    files = sorted(
        path.relative_to(output).as_posix()
        for path in output.rglob("*")
        if path.is_file() and path.name not in {"run.json", "manifest.json"}
    )
    target = output / "run.json"
    target.write_text(json.dumps({"metadata": metadata, "files": files}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target
