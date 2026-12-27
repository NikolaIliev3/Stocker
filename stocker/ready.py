"""Remembers for which list of libraries the ``env`` folder was made.

Used before any library is installed, so it needs nothing but Python.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


def _wanted(root: Path) -> str:
    text = (root / "requirements.txt").read_text(encoding="utf-8")
    return hashlib.sha256("\n".join(text.split()).encode()).hexdigest()


def is_ready(root: Path) -> bool:
    try:
        return (root / "env" / "ready.txt").read_text(encoding="utf-8").strip() == _wanted(root)
    except OSError:
        return False


def mark(root: Path) -> None:
    if (root / "env").is_dir():
        (root / "env" / "ready.txt").write_text(_wanted(root), encoding="utf-8")
