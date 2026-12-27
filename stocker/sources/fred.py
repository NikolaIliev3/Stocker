"""Economic data from FRED, the St. Louis Fed's public database. No key needed."""
from __future__ import annotations

import csv
import io
from datetime import date

import requests

from ..errors import SourceError
from ..net import Source

# FRED drops unknown agents, so name the library truthfully first.
AGENT = f"python-requests/{requests.__version__} Stocker"
_source: Source | None = None


def source() -> Source:
    global _source
    if _source is None:
        _source = Source("FRED", AGENT, per_second=2)
    return _source


def _parse(raw: bytes) -> list[tuple[date, float]]:
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
    if len(rows) < 2 or len(rows[0]) != 2 or "date" not in rows[0][0].lower():
        raise ValueError("unexpected FRED answer")
    series = [(date.fromisoformat(day), float(value)) for day, value in rows[1:] if value not in ("", ".")]
    if not series:
        raise ValueError("empty FRED series")
    return series


def series(code: str, start: str = "2005-01-01") -> tuple[list[tuple[date, float]], bool]:
    """All observations, oldest first, and whether the saved copy is overdue."""
    reply = source().get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                         {"id": code, "cosd": start}, max_age=12 * 3600, parse=_parse)
    if not reply.data:
        raise SourceError("source_unreadable", code, source="FRED")
    return reply.data, reply.stale
