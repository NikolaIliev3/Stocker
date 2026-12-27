"""The start script and the return to the previous version."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from stocker import ready

ROOT = Path(__file__).resolve().parent.parent
WORKS = "from pathlib import Path\ndef run():\n    (Path(__file__).parent.parent / 'ran.txt').write_text(__name__)\n    return CODE\n"


@pytest.fixture
def home(tmp_path):
    made = tmp_path / "Моята папка"
    made.mkdir()
    shutil.copy(ROOT / "Stocker.pyw", made)
    return made


def package(home, name, window):
    (home / name).mkdir()
    (home / name / "__init__.py").write_text("")
    (home / name / "window.py").write_text(window)
    shutil.copy(ROOT / "stocker" / "ready.py", home / name)


def start(home):
    return subprocess.run([sys.executable, str(home / "Stocker.pyw")], capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "STOCKER_QUIET": "1", "PYTHONIOENCODING": "utf-8"}, timeout=60, check=False)


def test_starts(home):
    package(home, "stocker", WORKS.replace("CODE", "0"))
    assert start(home).returncode == 0 and (home / "ran.txt").exists()


@pytest.mark.parametrize("broken", ["import nothing_like_this", "syntax error here", "def run():\n    raise RuntimeError('x')\n"])
def test_update_that_cannot_start_is_taken_back(home, broken):
    package(home, "stocker", broken)
    package(home, "stocker.previous", WORKS.replace("CODE", "0"))
    (home / "stocker.untested").write_text("9.9.9")
    done = start(home)
    assert done.returncode == 0 and (home / "ran.txt").exists() and "previous one was put back" in done.stderr
    assert not (home / "stocker.untested").exists()


def test_version_that_once_started_is_not_taken_back(home):
    package(home, "stocker", "raise RuntimeError('disk')")
    package(home, "stocker.previous", WORKS.replace("CODE", "0"))
    done = start(home)
    assert done.returncode == 1 and "could not start" in done.stderr and not (home / "ran.txt").exists()


def test_library_list_changes_are_noticed(tmp_path):
    (tmp_path / "env").mkdir()
    (tmp_path / "requirements.txt").write_text("a\n")
    assert not ready.is_ready(tmp_path)
    ready.mark(tmp_path)
    (tmp_path / "requirements.txt").write_bytes(b"a\r\n")
    assert ready.is_ready(tmp_path)
    (tmp_path / "requirements.txt").write_text("a\nb\n")
    assert not ready.is_ready(tmp_path)
