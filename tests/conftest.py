"""Shared pieces. No test reaches the internet: every download is replaced."""
from __future__ import annotations

import socket
from datetime import date, timedelta

import pytest

from stocker.financials import Financials, Period
from stocker.sources.yahoo import History


@pytest.fixture(autouse=True)
def own_folder(tmp_path, monkeypatch):
    # The user's Windows folder has a Cyrillic name, so every test runs in one.
    home = tmp_path / "Никола" / ".stocker"
    home.mkdir(parents=True)
    monkeypatch.setenv("STOCKER_HOME", str(home))
    return home


@pytest.fixture(autouse=True)
def no_internet(monkeypatch):
    allowed = socket.socket.connect

    def connect(self, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "localhost", "::1"):
            raise AssertionError(f"A test tried to reach {address}")
        return allowed(self, address)
    monkeypatch.setattr(socket.socket, "connect", connect)


@pytest.fixture
def store():
    from stocker.store import Store
    made = Store()
    yield made
    made.close()


def period(end: date, **lines) -> Period:
    return Period(end, end + timedelta(days=60), dict(lines))


def firm(years: list[Period], sic: int = 2000, latest: Period | None = None, ago: Period | None = None, **more) -> Financials:
    latest = latest or years[-1]
    ago = ago or (years[-2] if len(years) > 1 else None)
    return Financials("TEST", "Test", "USD", "sec", sic=sic, cik=1, years=years, latest=latest, year_ago=ago, **more)


def steady_firm(sic: int = 2000, sales: float = 1000.0, growth: float = 0.05, margin: float = 0.2, count: int = 8,
                last: date = date(2025, 12, 31), **changes) -> Financials:
    """A plain company that grows evenly. ``changes`` replace lines of every year."""
    years = []
    for i in range(count):
        now = sales * (1 + growth) ** i
        profit = now * margin
        lines = dict(revenue=now, cost_of_revenue=now * 0.5, gross_profit=now * 0.5, operating_income=profit,
                     pretax_income=profit * 0.95, income_tax=profit * 0.95 * 0.21, net_income=profit * 0.95 * 0.79,
                     interest_expense=profit * 0.05, operating_cash_flow=profit * 1.1, capex=now * 0.04,
                     depreciation=now * 0.04, stock_pay=0.0, dividends=profit * 0.2, diluted_shares=100.0,
                     assets=now * 1.2, current_assets=now * 0.5, liabilities=now * 0.6, current_liabilities=now * 0.25,
                     equity=now * 0.6, cash=now * 0.1, long_debt=now * 0.2, short_debt=0.0, receivables=now * 0.1,
                     inventory=now * 0.08, goodwill=0.0)
        lines.update({k: v(now) if callable(v) else v for k, v in changes.items()})
        years.append(period(date(last.year - count + 1 + i, last.month, last.day), **lines))
    return firm(years, sic, shares=100.0, shares_date=last, shares_filed=last + timedelta(days=60))


def prices(symbol: str = "TEST", start: date = date(2015, 1, 1), end: date = date(2026, 6, 30), first: float = 100.0,
           yearly: float = 0.07, wave: float = 0.0, dividends=(), splits=(), currency: str = "USD") -> History:
    """Daily prices on working days that grow evenly, with an optional wave."""
    import math
    days, close = [], []
    day = start
    while day <= end:
        if day.weekday() < 5:
            passed = (day - start).days
            days.append(day)
            close.append(first * (1 + yearly) ** (passed / 365.25) * (1 + wave * math.sin(passed / 9)))
        day += timedelta(days=1)
    return History(symbol, currency, days, close, list(close), list(dividends), list(splits), close[-1], None, symbol,
                   "Test", "EQUITY")
