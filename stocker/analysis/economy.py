"""The state of the US economy from official series.

It sets the return owners should ask for and names the industries most exposed.
It never changes a company's rating.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, timedelta

from ..errors import SourceError
from ..sources import fred
from .valuation import Rates

# Name -> FRED series. Each is shown with its own date.
SERIES = {
    "ten_year": "DGS10", "three_month": "DGS3MO", "curve": "T10Y3M", "policy_rate": "FEDFUNDS",
    "prices": "CPIAUCSL", "core_prices": "PCEPILFE", "unemployment": "UNRATE", "credit_spread": "BAA10Y",
    "production": "INDPRO", "claims": "ICSA",
}
EXPOSED = {
    "high_rates": ["property", "utilities", "technology"],
    "slowdown": ["consumer", "industrial", "materials", "financial", "energy"],
    "high_inflation": ["consumer", "staples", "utilities"],
    "tight_credit": ["property", "financial", "industrial"],
}


@dataclass
class Gauge:
    name: str
    value: float
    day: date
    year_ago: float | None
    state: str  # calm, watch or strained
    history: list[tuple[date, float]] = field(default_factory=list)


@dataclass
class Economy:
    gauges: dict[str, Gauge]
    pressures: list[str]
    missing: list[str]
    stale: bool

    def exposed(self, sector: str) -> list[str]:
        return [p for p in self.pressures if sector in EXPOSED[p]]


def at(rows: list[tuple[date, float]], day: date, reach: int = 45) -> float | None:
    """The newest value on or before ``day``, unless it is older than ``reach`` days."""
    best = None
    for when, value in rows:
        if when > day:
            break
        best = (when, value)
    return best[1] if best and (day - best[0]).days <= reach else None


def yearly_change(rows: list[tuple[date, float]]) -> list[tuple[date, float]]:
    """Change against the same month a year earlier, skipping months never published."""
    by_day = dict(rows)
    found = []
    for day, value in rows:
        then = by_day.get(day.replace(year=day.year - 1)) if (day.month, day.day) != (2, 29) else None
        if then:
            found.append((day, value / then - 1))
    return found


def jobless_rise(rows: list[tuple[date, float]]) -> list[tuple[date, float]]:
    """Three-month average unemployment above its lowest point of the past year.
    Half a point has marked the start of past US recessions (the Sahm rule)."""
    averages = [(rows[i][0], sum(v for _, v in rows[i - 2:i + 1]) / 3) for i in range(2, len(rows))]
    return [(averages[i][0], averages[i][1] - min(v for _, v in averages[i - 12:i])) for i in range(12, len(averages))]


def _thin(rows: list[tuple[date, float]], years: int = 10) -> list[tuple[date, float]]:
    """One point a month for drawing."""
    since = rows[-1][0] - timedelta(days=365 * years)
    months = {(d.year, d.month): (d, v) for d, v in rows if d >= since}
    return list(months.values())


def read(raw: dict[str, list[tuple[date, float]]], missing: list[str] = (), stale: bool = False) -> Economy:
    gauges: dict[str, Gauge] = {}

    def add(name: str, rows: list[tuple[date, float]], watch: float, strained: float) -> None:
        if not rows:
            return
        day, value = rows[-1]
        state = "strained" if (value >= strained if strained > watch else value <= strained) else \
            "watch" if (value >= watch if strained > watch else value <= watch) else "calm"
        gauges[name] = Gauge(name, value, day, at(rows, day - timedelta(days=365)), state, _thin(rows))

    def share(name: str) -> list[tuple[date, float]]:
        return [(d, v / 100) for d, v in raw.get(name, [])]

    add("ten_year", share("ten_year"), 0.045, 0.06)
    add("policy_rate", share("policy_rate"), 0.045, 0.06)
    add("curve", share("curve"), 0.0025, 0.0)
    add("inflation", yearly_change(raw.get("prices", [])), 0.03, 0.045)
    add("core_inflation", yearly_change(raw.get("core_prices", [])), 0.028, 0.04)
    add("unemployment", share("unemployment"), 0.05, 0.065)
    if len(raw.get("unemployment", [])) > 15:
        add("jobless_rise", [(d, v / 100) for d, v in jobless_rise(raw["unemployment"])], 0.003, 0.005)
    add("credit_spread", share("credit_spread"), 0.0225, 0.03)
    add("production", yearly_change(raw.get("production", [])), 0.0, -0.02)
    if raw.get("claims"):
        rows = raw["claims"]
        add("claims", [(rows[i][0], sum(v for _, v in rows[i - 3:i + 1]) / 4) for i in range(3, len(rows))],
            275_000, 350_000)

    def state(name: str) -> str:
        return gauges[name].state if name in gauges else "calm"

    pressures = []
    if state("ten_year") != "calm":
        pressures.append("high_rates")
    if state("inflation") != "calm" or state("core_inflation") == "strained":
        pressures.append("high_inflation")
    # One weak sign is common in good years, so a slowdown needs two or the jobs signal.
    weak = sum(state(n) != "calm" for n in ("curve", "production", "claims", "jobless_rise"))
    if state("jobless_rise") == "strained" or weak >= 2:
        pressures.append("slowdown")
    if state("credit_spread") != "calm":
        pressures.append("tight_credit")
    return Economy(gauges, pressures, list(missing), stale)


def load() -> tuple[Economy, Rates]:
    def one(code: str):
        try:
            return fred.series(code)
        except SourceError:
            return None

    with ThreadPoolExecutor(5) as pool:  # One after another they take 20 seconds.
        found = dict(zip(SERIES, pool.map(one, SERIES.values()), strict=True))
    raw = {name: got[0] for name, got in found.items() if got}
    missing = [name for name, got in found.items() if not got]
    stale = any(got[1] for got in found.values() if got)
    if "ten_year" not in raw or "credit_spread" not in raw:
        # Without them no return can be asked for, so no value range either.
        raise SourceError("rates_missing", "DGS10 or BAA10Y", source="FRED")
    return read(raw, missing, stale), Rates(raw["ten_year"][-1][1] / 100, raw["credit_spread"][-1][1] / 100)
