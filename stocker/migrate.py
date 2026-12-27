"""Bring the old app's saved data across, after a full copy has been made.

The old files are read and never changed. If anything fails, the new database
is left without any of it and the next start tries again.
"""
from __future__ import annotations

import json
import logging
import math
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from . import paths
from .store import Store, now

log = logging.getLogger(__name__)
DONE = "old_data_moved"
# Trained model files are large, belong to a removed feature and can be rebuilt
# by the old version, so the copy holds only what a person entered or saw.
KEEP = {".json", ".csv", ".txt", ".db"}


@dataclass
class Summary:
    backup: str = ""
    holdings: int = 0
    holdings_cost: float = 0.0
    watched: int = 0
    predictions: int = 0
    trades: int = 0
    alerts: int = 0
    skipped: list[str] = field(default_factory=list)  # lines that could not be read, in plain sight


def _read(path: Path):
    if not path.exists():
        return None
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1251"):  # The old app wrote in the Windows code page.
        try:
            return json.loads(raw.decode(encoding))
        except UnicodeDecodeError:
            continue
    raise ValueError(f"{path.name} is not readable text")


def old_files(folder: Path) -> list[Path]:
    own = {paths.database().name, "cache", "backups"}
    return [p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix.lower() in KEEP
            and p.relative_to(folder).parts[0] not in own]


def back_up(folder: Path) -> Path | None:
    files = old_files(folder)
    if not files:
        return None
    target = paths.backup_dir() / f"old-stocker-{datetime.now():%Y-%m-%d-%H%M%S}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(folder).as_posix())
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(files):
            raise OSError(f"The copy {target} is damaged")
    return target


def _day(text, fallback: date) -> date:
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).date()
    except ValueError:
        return fallback


def _items(data, key: str, name: str, summary: Summary) -> list:
    """The entries of one old file. A file of another shape is named, not guessed at."""
    if isinstance(data, dict) and key:
        data = data.get(key)
    if data is None:
        return []
    if not isinstance(data, (dict, list)):
        summary.skipped.append(name)
        return []
    return list(data.values()) if isinstance(data, dict) else data


def run(store: Store, folder: Path | None = None) -> Summary | None:
    """Move everything once. None when it was done before or there is nothing."""
    folder = folder or paths.data_dir()
    if store.setting(DONE) is not None:
        return None
    names = ("holdings.json", "portfolio.json", "predictions.json", "preferences.json", "monitored_stocks.json",
             "alerts.json")
    if not any((folder / n).exists() for n in names):
        return None
    summary = Summary(backup=str(back_up(folder) or ""))
    content = {}
    for name in names:
        try:
            content[name] = _read(folder / name)
        except (ValueError, OSError) as error:
            log.error("Could not read %s: %s", name, error)
            summary.skipped.append(name)
            content[name] = None
    today = date.today()
    with store.changes():
        for item in _items(content["holdings.json"], "holdings", "holdings.json", summary):
            try:
                symbol = str(item["symbol"]).strip().upper()
                shares, price = float(item["quantity"]), float(item["buy_price"])
                if not symbol or not (0 < shares < math.inf and 0 < price < math.inf):
                    raise ValueError("empty or not positive")
            except (KeyError, TypeError, ValueError) as error:
                summary.skipped.append(f"holdings.json: {json.dumps(item, ensure_ascii=False)[:120]} ({error})")
                continue
            day = min(today, _day(item.get("buy_date"), today))
            cost = shares * price
            # The old app kept every price in dollars.
            buy = store.add_transaction("buy", day, cost, "USD", 1.0, symbol, shares, price,
                                        str(item.get("notes") or ""), "old_app")
            store.add_transaction("deposit", day, cost, "USD", 1.0, source="old_app", parent=buy)
            summary.holdings += 1
            summary.holdings_cost += cost
        for item in _items(content["monitored_stocks.json"], "", "monitored_stocks.json", summary):
            symbol = str(item.get("symbol") or "" if isinstance(item, dict) else item or "").strip().upper()
            if symbol:
                store.run("INSERT OR IGNORE INTO watched (symbol, added) VALUES (?, ?)", symbol, now())
                summary.watched += 1
        for name, key, kind in (("predictions.json", "predictions", "prediction"),
                                ("portfolio.json", "trades", "paper_trade"), ("alerts.json", "alerts", "alert")):
            for item in _items(content[name], key, name, summary):
                if not isinstance(item, dict):
                    summary.skipped.append(f"{name}: {str(item)[:120]}")
                    continue
                store.run("INSERT INTO archive (kind, symbol, day, body) VALUES (?,?,?,?)", kind,
                          str(item.get("symbol") or "").upper(),
                          _day(item.get("timestamp") or item.get("date"), today).isoformat(),
                          json.dumps(item, ensure_ascii=False))
                field_name = {"prediction": "predictions", "paper_trade": "trades", "alert": "alerts"}[kind]
                setattr(summary, field_name, getattr(summary, field_name) + 1)
        choices = content["preferences.json"]
        if not isinstance(choices, dict):
            choices = {}
        if choices.get("language") in ("en", "bg"):
            store.set("language", choices["language"])
        if choices.get("theme") in ("light", "dark"):
            store.set("theme", choices["theme"])
        # The lev was replaced by the euro in Bulgaria in 2026.
        store.set("currency", "USD" if choices.get("currency", "USD") == "USD" else "EUR")
        store.set(DONE, {**summary.__dict__, "made": now()})
    return summary
