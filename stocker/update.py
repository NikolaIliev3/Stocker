"""Updates from this project's GitHub releases.

A new version is downloaded over a checked connection, compared with the
fingerprint GitHub publishes for it, unpacked beside the current one and
started once as a test. Only then does it take over. The version before it is
kept, and the start script goes back to it if the new one cannot start.
"""
from __future__ import annotations

import hashlib
import io
import logging
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath

from . import __version__, paths, ready
from .errors import SourceError, StockerError
from .net import Source

log = logging.getLogger(__name__)
RELEASES = "https://api.github.com/repos/NikolaIliev3/Stocker/releases/latest"
FILE = re.compile(r"^stocker-(\d+\.\d+\.\d+)\.zip$")
BESIDE = ("requirements.txt", "requirements-window.txt", "Stocker.pyw", "Stocker.bat", "first_start.py", "README.md")
LARGEST = 80 * 1024 * 1024
_source: Source | None = None


def source() -> Source:
    global _source
    if _source is None:
        _source = Source("GitHub", "Stocker desktop app", per_second=2)
    return _source


def number(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def root() -> Path:
    """The folder that holds the ``stocker`` package."""
    return paths.PACKAGE.parent


def from_git() -> bool:
    return (root() / ".git").exists()


def look() -> dict:
    """The newest release, if it is newer than this one."""
    answer = {"current": __version__, "newest": None, "managed_by_git": from_git()}
    try:
        release = source().get(RELEASES, max_age=3600).data
    except StockerError as error:
        if error.code == "source_no_record":
            return answer  # Nothing has been released yet.
        raise
    for asset in release.get("assets", []):
        match = FILE.match(asset.get("name", ""))
        if match and number(match.group(1)) > number(__version__):
            digest = str(asset.get("digest") or "")
            if not digest.startswith("sha256:"):
                log.warning("Release %s has no fingerprint and is ignored", asset["name"])
                continue
            answer.update(newest=match.group(1), notes=str(release.get("body") or "")[:4000],
                          link=asset["browser_download_url"], digest=digest.removeprefix("sha256:"))
    return answer


def _unpack(raw: bytes, target: Path) -> None:
    try:
        opened = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as error:
        raise SourceError("update_damaged", str(error), source="GitHub") from error
    with opened as archive:
        for item in archive.infolist():
            path = PurePosixPath(item.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in item.filename or ":" in item.filename:
                raise SourceError("update_damaged", item.filename, source="GitHub")
        if sum(i.file_size for i in archive.infolist()) > 5 * LARGEST:
            raise SourceError("update_damaged", "too large", source="GitHub")
        archive.extractall(target)
    if not (target / "stocker" / "__init__.py").exists() or not (target / "requirements.txt").exists():
        raise SourceError("update_damaged", "files missing", source="GitHub")


def _run(command: list[str], folder: Path, seconds: int) -> None:
    done = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=seconds, check=False)
    if done.returncode != 0:
        raise SourceError("update_failed", (done.stderr or done.stdout)[-800:], source="GitHub")


def install() -> dict:
    """Prepare the newest version. It is used from the next start."""
    found = look()
    if not found["newest"]:
        return {"installed": None}
    if from_git():
        raise StockerError("update_by_git")
    raw = source().fetch(found["link"])
    if len(raw) > LARGEST or hashlib.sha256(raw).hexdigest() != found["digest"]:
        raise SourceError("update_damaged", "fingerprint differs", source="GitHub")
    home = root()
    staged, previous = home / "stocker.new", home / "stocker.previous"
    shutil.rmtree(staged, ignore_errors=True)
    try:
        _unpack(raw, staged)
        # Installing first and testing second leaves the running version usable:
        # its own libraries are only ever moved to newer releases.
        _run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements.txt"],
             staged, 600)
        _run([sys.executable, "-m", "stocker", "--self-check"], staged, 120)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    shutil.rmtree(previous, ignore_errors=True)
    shutil.copytree(home / "stocker", previous)
    # The start script puts the previous version back while this mark exists.
    (home / "stocker.untested").write_text(found["newest"], encoding="utf-8")
    shutil.copytree(staged / "stocker", home / "stocker", dirs_exist_ok=True)
    for name in BESIDE:
        if (staged / name).exists():
            shutil.copy2(staged / name, home / name)
    ready.mark(home)
    shutil.rmtree(staged, ignore_errors=True)
    return {"installed": found["newest"]}
