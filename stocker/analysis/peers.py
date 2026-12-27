"""Similar companies to compare with: same industry, closest in size.

A table of price-free ratios for thousands of US companies ships with Stocker.
Rows refresh from the SEC as companies are looked at.
"""
from __future__ import annotations

import gzip
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date

from .. import paths
from ..financials import Financials
from .kinds import BANK, INSURER, PROPERTY, cik_group, kind
from .measures import all_measures, funds_from_operations, tax_rate

WANTED, ENOUGH = 17, 8


@dataclass
class Row:
    cik: int
    symbol: str
    name: str
    sic: int | None
    kind: str
    end: str  # last date the figures cover
    size: float  # sales, or assets for banks, insurers and property
    earnings: float | None  # what the price multiple is applied to
    shares: float | None
    shares_filed: str | None
    measures: dict[str, float] = field(default_factory=dict)


def core_earnings(data: Financials) -> float | None:
    """Repeatable yearly profit for owners: operating profit after interest and
    tax, so gains on investments or one-off tax items do not distort it."""
    group, latest = kind(data), data.latest
    if group in (BANK, INSURER):
        return latest.get("net_income")
    if group == PROPERTY:
        return funds_from_operations(latest)
    income = latest.get("operating_income")
    if income is None:
        return None
    before_tax = income - max(0.0, latest.get("interest_expense") or 0.0)
    return before_tax * (1 - tax_rate(latest)) if before_tax > 0 else before_tax


def make_row(data: Financials, splits=None) -> Row | None:
    group, latest = kind(data), data.latest
    size = latest.get("assets") if group in (BANK, INSURER, PROPERTY) else latest.get("revenue")
    if not size or size <= 0:
        return None
    return Row(data.cik or 0, data.symbol, data.name, data.sic, group, latest.end.isoformat(), size,
               core_earnings(data), data.shares, data.shares_filed.isoformat() if data.shares_filed else None,
               {k: round(v, 5) for k, v in all_measures(data, splits).items()})


def choose(rows: list[Row], cik: int, sic: int | None, group: str, size: float) -> list[Row]:
    """The closest companies in size, widening the industry until enough are found."""
    if not sic:
        return []
    pool = [r for r in rows if r.kind == group and r.cik != cik and r.sic]
    found: list[Row] = []
    for digits in (4, 3, 2):
        code = cik_group(sic, digits)
        found = [r for r in pool if cik_group(r.sic, digits) == code]
        if len(found) >= ENOUGH:
            break
    found.sort(key=lambda r: abs(math.log(r.size / size)))
    return found[:WANTED]


def bundled() -> tuple[list[Row], date | None]:
    path = paths.BUNDLED / "companies.json.gz"
    if not path.exists():
        return [], None
    table = json.loads(gzip.decompress(path.read_bytes()))
    return [Row(**r) for r in table["rows"]], date.fromisoformat(table["made"])


def save_bundle(rows: list[Row], made: date) -> None:
    paths.BUNDLED.mkdir(exist_ok=True)
    body = json.dumps({"made": made.isoformat(), "rows": [asdict(r) for r in rows]}, separators=(",", ":"))
    (paths.BUNDLED / "companies.json.gz").write_bytes(gzip.compress(body.encode(), 9, mtime=0))
