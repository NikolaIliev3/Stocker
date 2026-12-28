"""Everything the user enters or Stocker records, in one SQLite file."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path

from . import paths

FIRST = """
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE transactions (
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL CHECK (kind IN ('buy','sell','dividend','deposit','withdrawal')),
    day TEXT NOT NULL, symbol TEXT, shares REAL, price REAL, amount REAL NOT NULL, currency TEXT NOT NULL,
    rate REAL NOT NULL, note TEXT NOT NULL DEFAULT '', source TEXT NOT NULL DEFAULT 'user', parent INTEGER);
CREATE TABLE watched (symbol TEXT PRIMARY KEY, name TEXT NOT NULL DEFAULT '', added TEXT NOT NULL);
CREATE TABLE ratings (
    id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, day TEXT NOT NULL, verdict TEXT NOT NULL, price REAL NOT NULL,
    currency TEXT NOT NULL, low REAL, buy_below REAL, middle REAL, high REAL, scores TEXT NOT NULL,
    severe TEXT NOT NULL, period_end TEXT NOT NULL);
CREATE INDEX ratings_symbol ON ratings (symbol, day);
CREATE TABLE readings (
    id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, kind TEXT NOT NULL, language TEXT NOT NULL,
    period_end TEXT NOT NULL, made TEXT NOT NULL, question TEXT NOT NULL DEFAULT '', body TEXT NOT NULL);
CREATE INDEX readings_symbol ON readings (symbol, kind);
CREATE TABLE spending (id INTEGER PRIMARY KEY, made TEXT NOT NULL, symbol TEXT NOT NULL, purpose TEXT NOT NULL,
    model TEXT NOT NULL, dollars REAL NOT NULL, usage TEXT NOT NULL);
CREATE TABLE alerts (key TEXT PRIMARY KEY, symbol TEXT NOT NULL, kind TEXT NOT NULL, made TEXT NOT NULL,
    params TEXT NOT NULL, seen INTEGER NOT NULL DEFAULT 0);
CREATE TABLE archive (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, symbol TEXT NOT NULL, day TEXT NOT NULL,
    body TEXT NOT NULL);
"""
FORWARD_TEST = """
CREATE TABLE rounds (id INTEGER PRIMARY KEY, day TEXT NOT NULL, symbols TEXT NOT NULL);
CREATE TABLE views (id INTEGER PRIMARY KEY, round INTEGER NOT NULL REFERENCES rounds (id), symbol TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('stocker','claude')), day TEXT NOT NULL, made TEXT NOT NULL, price REAL NOT NULL,
    verdict TEXT NOT NULL, chance INTEGER, body TEXT NOT NULL, UNIQUE (round, symbol, side));
""" + "".join(
    f"CREATE TRIGGER {table}_no_{what} BEFORE {what} ON {table} BEGIN SELECT RAISE(ABORT, 'kept as it was'); END;\n"
    for table in ("rounds", "views") for what in ("update", "delete"))
STEPS = (FIRST, FORWARD_TEST)  # Each one takes the file from one format to the next.
VERSION = len(STEPS)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path | None = None):
        self.path = path or paths.database()
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        found = self._db.execute("PRAGMA user_version").fetchone()[0]
        if found > VERSION:
            raise RuntimeError(f"{self.path} was written by a newer Stocker (format {found})")
        if found < VERSION:
            with self.changes() as db:
                for step in STEPS[found:]:
                    for statement in step.split(";\n"):
                        if statement.strip():
                            db.execute(statement)
                db.execute(f"PRAGMA user_version = {VERSION}")

    @contextmanager
    def changes(self):
        """All statements inside succeed together or not at all."""
        with self._lock:
            if self._db.in_transaction:
                yield self._db
                return
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def rows(self, query: str, *values) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(query, values).fetchall()]

    def run(self, query: str, *values) -> int:
        with self.changes() as db:
            return db.execute(query, values).lastrowid

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def backup(self, target: Path) -> None:
        with self._lock:
            copy = sqlite3.connect(str(target))
            try:
                self._db.backup(copy)
            finally:
                copy.close()

    # Settings -------------------------------------------------------------

    def setting(self, key: str, default=None):
        rows = self.rows("SELECT value FROM settings WHERE key = ?", key)
        return json.loads(rows[0]["value"]) if rows else default

    def set(self, key: str, value) -> None:
        self.run("INSERT INTO settings VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                 key, json.dumps(value, ensure_ascii=False))

    # Transactions ---------------------------------------------------------

    def add_transaction(self, kind: str, day: date, amount: float, currency: str, rate: float,
                        symbol: str | None = None, shares: float | None = None, price: float | None = None,
                        note: str = "", source: str = "user", parent: int | None = None) -> int:
        return self.run(
            "INSERT INTO transactions (kind, day, symbol, shares, price, amount, currency, rate, note, source, parent)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            kind, day.isoformat(), symbol, shares, price, amount, currency, rate, note, source, parent)

    def transactions(self) -> list[dict]:
        rows = self.rows("SELECT * FROM transactions ORDER BY day, id")
        for row in rows:
            row["day"] = date.fromisoformat(row["day"])
        return rows
