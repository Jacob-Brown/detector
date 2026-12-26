"""Presentation helpers shared by the CLIs and the reports.

The detector's job is to describe *code*, never the corpus it was trained on.
Anything that reaches a human (terminal, JSON payload, report, log line) goes
through :func:`scrub_paths` so a dataset layout such as
``datasets/raw/terrorlua/luraph/v15,2/0dc6c0f6.lua`` can never be mistaken for a
label, and repo/owner names never leak into an obfuscator name.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

__all__ = ["scrub_paths", "short_name", "format_table"]

_PROVENANCE_TOKENS = {
    "terrorlua",
    "obfuscator-samples",
    "disrobe",
    "core_scripts",
    "core-scripts",
    "corpus",
    "datasets",
    "raw",
    "processed",
}

_SEPARATORS = re.compile(r"[\\/]")


def scrub_paths(text: str) -> str:
    """Reduce anything that looks like a filesystem path to its base name.

    Non-path text is returned unchanged, so canonical labels such as
    ``Luraph v15.2 detected`` survive untouched.
    """
    if not isinstance(text, str) or not text:
        return text
    if not _SEPARATORS.search(text):
        return text
    parts = [part for part in _SEPARATORS.split(text) if part not in ("", ".", "..")]
    if not parts:
        return ""
    # Drop obvious dataset scaffolding, keeping the leaf (usually the file).
    leaf = parts[-1]
    lowered = {part.lower() for part in parts}
    if lowered & _PROVENANCE_TOKENS and leaf.lower() in _PROVENANCE_TOKENS:
        return ""
    return leaf


def short_name(path: Path | str, limit: int = 48) -> str:
    """Base name of *path*, middle-truncated if it is unreasonably long."""
    name = scrub_paths(str(path))
    if len(name) <= limit:
        return name
    keep = max(4, (limit - 3) // 2)
    return f"{name[:keep]}...{name[-keep:]}"


def format_table(
    rows: Iterable[Iterable[object]],
    *,
    headers: Optional[Iterable[str]] = None,
    indent: str = "  ",
) -> str:
    """Plain-text column alignment (no external dependencies, ASCII only)."""
    table = [[str(cell) for cell in row] for row in rows]
    if headers:
        table.insert(0, [str(cell) for cell in headers])
    if not table:
        return ""
    widths = [max(len(row[index]) for row in table) for index in range(len(table[0]))]
    lines = []
    for position, row in enumerate(table):
        cells = [
            cell.ljust(widths[index]) if index < len(widths) - 1 else cell
            for index, cell in enumerate(row)
        ]
        lines.append(indent + "  ".join(cells).rstrip())
        if headers and position == 0:
            lines.append(indent + "  ".join("-" * width for width in widths).rstrip())
    return "\n".join(lines)
