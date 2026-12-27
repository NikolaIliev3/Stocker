"""Where Stocker keeps its files.

Everything lives in the same folder the old app used, so a home folder with
Cyrillic letters in its name must work: always build paths with pathlib.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
WEB = PACKAGE / "web"
BUNDLED = PACKAGE / "bundled"


def data_dir() -> Path:
    root = os.environ.get("STOCKER_HOME")
    path = Path(root) if root else Path.home() / ".stocker"
    path.mkdir(parents=True, exist_ok=True)
    return path


def database() -> Path:
    return data_dir() / "stocker.db"


def cache_dir() -> Path:
    path = data_dir() / "cache"
    path.mkdir(exist_ok=True)
    return path


def backup_dir() -> Path:
    path = data_dir() / "backups"
    path.mkdir(exist_ok=True)
    return path


def log_file() -> Path:
    return data_dir() / "stocker.log"
