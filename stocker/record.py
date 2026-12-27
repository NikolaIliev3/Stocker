"""The track record: every rating is saved, then checked against the S&P 500."""
from __future__ import annotations

import json
from datetime import date, timedelta
from statistics import mean, median

from .analysis.company import Analysis
from .sources.yahoo import History
from .store import Store

SPANS = {3: 91, 6: 182, 12: 365}


def save(store: Store, result: Analysis, currency: str) -> bool:
    """Keep the first rating of each month and every change of rating."""
    symbol, day, verdict = result.data.symbol, result.day, result.rating.verdict
    with store.changes():
        last = store.rows("SELECT day, verdict FROM ratings WHERE symbol = ? ORDER BY day DESC, id DESC LIMIT 1", symbol)
        if last and last[0]["verdict"] == verdict and last[0]["day"][:7] == day.isoformat()[:7]:
            return False
        value = result.value
        store.run(
            "INSERT INTO ratings (symbol, day, verdict, price, currency, low, buy_below, middle, high, scores, severe,"
            " period_end) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            symbol, day.isoformat(), verdict, result.price, currency,
            *([result.per_share(x) for x in (value.low, value.buy_below, value.middle, value.high)]
              if value else [None] * 4),
            json.dumps({q: a.score for q, a in result.answers.items()}),
            json.dumps([w.code for w in result.warnings if w.severe]), result.data.latest.end.isoformat())
    return True


def saved(store: Store, symbol: str | None = None) -> list[dict]:
    rows = store.rows("SELECT * FROM ratings" + (" WHERE symbol = ?" if symbol else "") + " ORDER BY day, id",
                      *([symbol] if symbol else []))
    for row in rows:
        row["day"] = date.fromisoformat(row["day"])
        row["scores"], row["severe"] = json.loads(row["scores"]), json.loads(row["severe"])
    return rows


def at_purchase(store: Store, symbol: str, day: date) -> dict | None:
    """The rating closest to a purchase, if one was saved within 45 days of it."""
    rows = [r for r in saved(store, symbol) if abs((r["day"] - day).days) <= 45]
    return min(rows, key=lambda r: abs((r["day"] - day).days), default=None)


def outcome(rating: dict, history: History, market: History, today: date) -> dict[int, dict]:
    """Return with dividends since the rating, beside the S&P 500 fund."""
    found = {}
    for months, days in SPANS.items():
        end = rating["day"] + timedelta(days=days)
        if end > today:
            continue
        parts = [h.total_on(d) for h in (history, market) for d in (rating["day"], end)]
        if all(parts):
            company, fund = parts[1] / parts[0] - 1, parts[3] / parts[2] - 1
            found[months] = {"company": company, "market": fund, "ahead": company - fund}
    return found


def summarise(rows: list[tuple[str, dict[int, dict]]]) -> dict[str, dict[int, dict]]:
    """Results by rating: how many, typical lead, and how often ahead of the fund."""
    table: dict[str, dict[int, dict]] = {}
    for verdict in ("attractive", "fair", "expensive", "avoid"):
        for months in SPANS:
            leads = [o[months]["ahead"] for v, o in rows if v == verdict and months in o]
            if leads:
                table.setdefault(verdict, {})[months] = {
                    "count": len(leads), "average": mean(leads), "typical": median(leads),
                    "ahead": sum(x > 0 for x in leads) / len(leads)}
    return table
