"""One company, start to finish. The same code serves live pages and past tests."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from statistics import median

from ..financials import Financials
from ..sources.yahoo import History
from . import rating as rules
from .kinds import kind, sector
from .measures import all_measures, dupont
from .peers import Row, make_row
from .scores import PRICE, Answer, judge, peer_scores
from .valuation import Rates, Value, estimate


@dataclass
class Trend:
    """Return over the last year without the latest month, against the market.
    Helps with when to buy, never with whether to."""

    company: float
    market: float


@dataclass
class Analysis:
    data: Financials
    kind: str
    sector: str
    day: date
    price: float
    market_value: float
    row: Row | None
    measures: dict[str, float]
    dupont: dict[str, float] | None
    answers: dict[str, Answer]
    peers: list[Row]
    peer_scores: dict[str, list[float]]
    value: Value | None
    warnings: list[rules.Warning_]
    rating: rules.Rating
    trend: Trend | None
    notes: list[str] = field(default_factory=list)

    def per_share(self, amount: float) -> float:
        """An amount for the whole company as a price for one share."""
        return amount * self.price / self.market_value


def trend(prices: History, market: History, day: date) -> Trend | None:
    start, end = day - timedelta(days=365), day - timedelta(days=30)
    parts = [h.total_on(d) for h in (prices, market) for d in (start, end)]
    if not all(parts):
        return None
    return Trend(parts[1] / parts[0] - 1, parts[3] / parts[2] - 1)


def analyse(data: Financials, prices: History, market: History, rates: Rates, market_value: float,
            price: float, peers: list[Row], peer_values: dict[int, float], day: date) -> Analysis:
    """``market_value`` is in the currency of the statements, ``price`` in the
    share's own. ``peer_values`` holds each similar company's market value."""
    group = kind(data)
    measures = all_measures(data, prices.split_factor)
    answers = judge(group, measures, peers)
    multiples = [peer_values[p.cik] / p.earnings for p in peers
                 if p.earnings and p.earnings > 0 and peer_values.get(p.cik)]
    multiples = [m for m in multiples if 2 < m < 100]
    growths = [p.measures["sales_growth"] for p in peers if "sales_growth" in p.measures]
    value = estimate(data, market_value, price, prices, market, rates, multiples,
                     median(growths) if len(growths) >= 5 else None)
    found = rules.warnings(data, group, measures, value, market_value)
    verdict = rules.rate(data, group, answers, value, market_value, found, day)
    answers[PRICE] = Answer(PRICE, rules.price_score(value, market_value), [])
    return Analysis(data, group, sector(data.sic), day, price, market_value,
                    make_row(data, prices.split_factor), measures, dupont(data), answers, peers,
                    peer_scores(group, peers), value, found, verdict, trend(prices, market, day),
                    list(data.notes))
