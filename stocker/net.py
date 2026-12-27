"""One door to the internet, with security checks always on.

Certificates are checked against the operating system's own list through
``truststore``. The old app switched checking off, most likely because its
download library cannot open a certificate file stored under a home folder
with Cyrillic letters. The system list has no such problem.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import ssl
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import requests
import truststore
from requests.adapters import HTTPAdapter

from . import paths
from .errors import NotFound, SourceError

log = logging.getLogger(__name__)

TIMEOUT = (10, 60)
REST = 20  # Seconds without new requests to a source that does not answer.


class _SystemTrust(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        kwargs["ssl_context"] = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        return super().init_poolmanager(*args, **kwargs)

    def proxy_manager_for(self, *args, **kwargs):
        kwargs["ssl_context"] = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        return super().proxy_manager_for(*args, **kwargs)


def tidy(days: int = 120) -> int:
    """Remove saved copies nobody has renewed for months."""
    gone = 0
    for path in paths.cache_dir().iterdir():
        try:
            if time.time() - path.stat().st_mtime > days * 86400:
                path.unlink()
                gone += 1
        except OSError as error:
            log.info("Saved copy not removed: %s", error)
    return gone


def new_session(user_agent: str) -> requests.Session:
    session = requests.Session()
    session.mount("https://", _SystemTrust(pool_maxsize=16))
    session.headers["User-Agent"] = user_agent
    return session


@dataclass(frozen=True)
class Reply:
    """Downloaded content plus when it was fetched and whether it is overdue."""

    data: object
    fetched: datetime
    stale: bool = False


class Source:
    """A web source with its own pace, retries and saved copies."""

    def __init__(self, name: str, user_agent: str, per_second: float, session=None):
        self.name = name
        self.session = session or new_session(user_agent)
        self._gap = 1.0 / per_second
        self._next = 0.0
        self._lock = threading.Lock()
        self._down_until = 0.0

    def _wait_turn(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self._gap
        if start > now:
            time.sleep(start - now)

    def fetch(self, url: str, params: dict | None = None, tries: int = 3) -> bytes:
        """Download, or raise SourceError / NotFound. Never returns a guess."""
        problem, away = "", False
        for attempt in range(tries):
            if time.monotonic() < self._down_until:
                # Another request has just found that nobody answers. A page needs up to
                # 60 of them, and waiting for each in turn would take minutes.
                raise SourceError("source_unreachable", problem or "no answer a moment ago", source=self.name)
            self._wait_turn()
            try:
                response = self.session.get(url, params=params, timeout=TIMEOUT)
            except requests.exceptions.SSLError as error:
                raise SourceError("source_insecure", str(error), source=self.name) from error
            except requests.RequestException as error:
                problem, away = f"{type(error).__name__}: {error}", True
            else:
                if response.status_code == 200:
                    return response.content
                if response.status_code == 404:
                    raise NotFound("source_no_record", url, source=self.name)
                problem, away = f"HTTP {response.status_code} from {url}", response.status_code == 429
                if response.status_code == 403 or (
                    400 <= response.status_code < 500 and response.status_code != 429
                ):
                    break
            if attempt + 1 < tries:
                time.sleep(1.5 * 2**attempt)
        if away:
            self._down_until = time.monotonic() + REST
        log.warning("%s failed: %s", self.name, problem)
        raise SourceError("source_unreachable", problem, source=self.name)

    def get(self, url: str, params: dict | None = None, max_age: float = 86400,
            parse=json.loads, fresh: bool = False, passing: tuple[str, ...] = ()) -> Reply:
        """Download with a saved copy.

        A copy younger than ``max_age`` seconds is reused. If the source is
        down, an older copy is returned marked ``stale`` so the page can say so.
        ``passing`` names parameters that change from day to day, such as an end
        date. They do not count when looking for the saved copy.
        """
        lasting = {k: v for k, v in (params or {}).items() if k not in passing}
        key = hashlib.sha256(
            (url + json.dumps(lasting, sort_keys=True)).encode()
        ).hexdigest()[:32]
        path = paths.cache_dir() / f"{key}.gz"
        saved = None
        if path.exists():
            saved = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
            age = (datetime.now(timezone.utc) - saved).total_seconds()
            if age < max_age and not fresh:
                try:
                    return Reply(parse(gzip.decompress(path.read_bytes())), saved)
                except (OSError, EOFError, ValueError) as error:
                    log.warning("Saved copy of %s is damaged (%s), downloading again", url, error)
                    saved = None
        try:
            raw = self.fetch(url, params)
            data = parse(raw)
        except NotFound:
            raise
        except (SourceError, ValueError) as error:
            if saved is not None:
                try:
                    old = parse(gzip.decompress(path.read_bytes()))
                    return Reply(old, saved, stale=True)
                except (OSError, EOFError, ValueError):
                    pass
            if isinstance(error, SourceError):
                raise
            raise SourceError("source_unreadable", str(error), source=self.name) from error
        partial = path.with_suffix(f".{threading.get_ident()}.part")
        partial.write_bytes(gzip.compress(raw, 5))
        partial.replace(path)
        return Reply(data, datetime.now(timezone.utc))
