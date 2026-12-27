"""Starts the local server and shows it in a desktop window."""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from werkzeug.serving import make_server

from . import __version__, migrate, net, paths, server
from .errors import StockerError
from .store import Store

log = logging.getLogger("stocker")
CHECK_EVERY = 6 * 3600


def _log_to_file() -> None:
    handler = logging.handlers.RotatingFileHandler(paths.log_file(), maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)


class OneCopy:
    """A lock the system releases by itself, even after a crash."""

    def __init__(self):
        self.path = paths.data_dir() / "running.lock"
        self.note = paths.data_dir() / "running.json"
        self._file = None

    def take(self) -> bool:
        self._file = open(self.path, "a+b")  # noqa: SIM115 - held until the program ends
        try:
            if os.name == "nt":
                import msvcrt
                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._file.close()
            return False
        return True

    def release(self) -> None:
        self.note.unlink(missing_ok=True)
        self._file.close()

    def tell(self, address: str) -> None:
        self.note.write_text(json.dumps({"address": address}), encoding="utf-8")
        if os.name != "nt":
            self.note.chmod(0o600)

    def other(self) -> str | None:
        try:
            address = json.loads(self.note.read_text(encoding="utf-8"))["address"]
            # The page answers only with the cookie from its first answer. No proxy may stand between.
            visit = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor())
            visit.open(address, timeout=3).close()
            return address
        except (OSError, ValueError, KeyError):
            return None


def _edge() -> str | None:
    for base in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
        path = Path(os.environ.get(base, "")) / "Microsoft/Edge/Application/msedge.exe"
        if os.environ.get(base) and path.exists():
            return str(path)
    return shutil.which("microsoft-edge") or shutil.which("msedge")


def show(address: str, way: str | None = None) -> None:
    """Open the window and return when it is closed."""
    if way in (None, "window"):
        try:
            import webview
            webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
            webview.settings["ALLOW_DOWNLOADS"] = True
            webview.create_window("Stocker", address, width=1360, height=880, min_size=(980, 640),
                                  background_color="#E3EAE7", text_select=True)
            webview.start(private_mode=False, storage_path=str(paths.data_dir() / "window"))
            return
        except Exception as error:  # noqa: BLE001 - any failure means trying the next way
            log.warning("No window of its own (%s), trying Edge", error)
    edge = _edge() if way in (None, "window", "edge") else None
    if edge:
        folder = paths.data_dir() / "window-edge"
        # A folder of its own makes this a separate process that ends with the window.
        done = subprocess.run([edge, f"--app={address}", f"--user-data-dir={folder}", "--no-first-run",
                               "--window-size=1360,880"], check=False)
        log.info("Edge closed with %s", done.returncode)
        return
    webbrowser.open(address)
    print(f"Stocker is open in your browser. Close this window to stop it.\n{address}")
    while True:
        time.sleep(3600)


def _keep_checking(service) -> None:
    time.sleep(45)
    while True:
        try:
            log.info("Alerts added: %s", service.check_alerts())
        except StockerError as error:
            log.warning("Alerts not checked: %s", error)
        except Exception:
            log.exception("Alerts not checked")
        time.sleep(CHECK_EVERY)


def self_check() -> int:
    """Start everything except the window, in an empty folder. Used before an
    update takes over."""
    with tempfile.TemporaryDirectory() as folder:
        os.environ["STOCKER_HOME"] = folder
        store = Store()
        app = server.create(store, key="check")
        page = app.test_client()
        steps = [page.get("/?key=check").status_code == 302, page.get("/").status_code == 200,
                 page.get("/api/settings").get_json()["version"] == __version__,
                 page.get("/files/app.js").status_code == 200,
                 len(app.extensions["stocker"]["service"].rows) > 1000]
        store.close()
    print(f"Stocker {__version__}: {'ready' if all(steps) else f'problem {steps}'}")
    return 0 if all(steps) else 1


def run(way: str | None = None) -> int:
    _log_to_file()
    copy = OneCopy()
    if not copy.take():
        for _ in range(8):  # The first copy may still be starting.
            address = copy.other()
            if address:
                show(address, way)
                return 0
            time.sleep(1)
        log.error("Another copy holds the lock but does not answer")
        return 1
    log.info("Stocker %s on Python %s", __version__, sys.version.split()[0])
    store = Store()
    try:
        moved = migrate.run(store)
        if moved:
            log.info("Old data moved: %s", moved)
        store.set("move_problem", None)
    except Exception as error:  # The page says so, and the next start tries again.
        log.exception("Old data not moved")
        store.set("move_problem", f"{type(error).__name__}: {error}")
    net.tidy()
    app = server.create(store)
    parts = app.extensions["stocker"]
    web = make_server("127.0.0.1", 0, app, threaded=True)
    address = f"http://127.0.0.1:{web.server_port}/?key={parts['key']}"
    copy.tell(address)
    (paths.PACKAGE.parent / "stocker.untested").unlink(missing_ok=True)  # This version starts, so it may stay.
    threading.Thread(target=web.serve_forever, daemon=True).start()
    threading.Thread(target=_keep_checking, args=(parts["service"],), daemon=True).start()
    try:
        show(address, way)
    except KeyboardInterrupt:
        pass
    finally:
        web.shutdown()
        copy.release()
        store.close()
    return 0
