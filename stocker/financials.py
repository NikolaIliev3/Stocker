"""The company figures every calculation uses, whatever source they came from."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

# Amounts earned or spent over a period.
FLOWS = (
    "revenue", "cost_of_revenue", "gross_profit", "operating_income", "pretax_income",
    "income_tax", "net_income", "interest_expense", "operating_cash_flow", "capex",
    "depreciation", "stock_pay", "dividends", "buybacks", "property_sale_gains",
    "net_interest_income", "loan_loss_provision", "diluted_shares",
)
# Amounts on the balance sheet at one date.
BALANCES = (
    "assets", "current_assets", "liabilities", "current_liabilities", "equity", "cash",
    "short_investments", "long_investments", "long_debt", "short_debt", "receivables", "inventory", "goodwill",
    "intangibles", "deposits",
)


@dataclass(frozen=True)
class Origin:
    """Where one figure came from, so the page can link to it."""

    tag: str
    form: str = ""
    accession: str = ""
    filed: date | None = None


@dataclass
class Period:
    """One year of results with the balance sheet at its end."""

    end: date
    filed: date
    lines: dict[str, float] = field(default_factory=dict)
    origins: dict[str, Origin] = field(default_factory=dict)

    def get(self, name: str) -> float | None:
        return self.lines.get(name)


@dataclass
class Financials:
    symbol: str
    name: str
    currency: str
    source: str  # "sec" or "yahoo"
    sic: int | None = None
    cik: int | None = None
    years: list[Period] = field(default_factory=list)  # oldest first
    latest: Period | None = None  # last twelve months, newest balance sheet
    year_ago: Period | None = None  # balance sheet one year before ``latest``
    shares: float | None = None
    shares_date: date | None = None
    shares_filed: date | None = None
    notes: list[str] = field(default_factory=list)  # codes for the language files

    def line(self, name: str) -> float | None:
        return self.latest.get(name) if self.latest else None

    def average(self, name: str) -> float | None:
        """Average of the balance now and a year ago, as ratios should use.

        If only one of the two is known the ratio would mix methods, so the
        answer is None rather than the single figure.
        """
        now = self.line(name)
        then = self.year_ago.get(name) if self.year_ago else None
        if now is None or then is None:
            return None
        return (now + then) / 2

    def series(self, name: str) -> list[tuple[date, float]]:
        return [(p.end, p.lines[name]) for p in self.years if name in p.lines]


def total_debt(period: Period | None) -> float | None:
    """Borrowings, or None when the company reports interest but no debt figure."""
    if period is None:
        return None
    parts = [period.get("long_debt"), period.get("short_debt")]
    if all(p is None for p in parts):
        if (period.get("interest_expense") or 0) > 0:
            return None
        return 0.0 if period.get("liabilities") is not None or period.get("assets") else None
    return sum(p or 0.0 for p in parts)


def liquid_funds(period: Period | None) -> float | None:
    if period is None or period.get("cash") is None:
        return None
    return period.get("cash") + (period.get("short_investments") or 0.0)
