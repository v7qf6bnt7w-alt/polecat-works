"""Repository root discovery helpers for the 4-pillar workspace layout."""

from __future__ import annotations

from pathlib import Path


def find_repo_root(start: str | Path | None = None) -> Path:
    """Walk upward from ``start`` (or this module) to find the repository root."""
    anchor = Path(start).resolve() if start is not None else Path(__file__).resolve()
    for candidate in (anchor, *anchor.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "Cargo.toml").is_file():
            return candidate
    # Fallback assuming <repo>/polecat_rt/python/polecat_rt/_paths.py
    return Path(__file__).resolve().parents[3]
