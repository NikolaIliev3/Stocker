"""What a company is worth: a range from three separate views.

1. Cash flows: future profits less what growth costs, valued today.
2. History: what buyers usually paid for this company's profits.
3. Industry: what buyers pay now for similar companies' profits.

The range is wide on purpose. A single target price would claim knowledge that
nobody has.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from statistics import mean, median, pstdev

from ..financials import Financials, liquid_funds, total_debt
from ..sources.yahoo import History
from .kinds import BANK, INSURER, PROPERTY, UNPROFITABLE, has_lending_arm, kind
from .measures import (
    funds_from_operations,
    growth,
    interest_cover,
    invested_capital,
    net_debt,
    owners_interest,
    ratio,
    share_growth,
    split_shares,
    tax_rate,
)
from .peers import ENOUGH, core_earnings

EQUITY_PREMIUM = 0.045  # Extra yearly return owners ask for over government bonds.
LONG_RUN_GROWTH = 0.03  # Below the long-run growth of the whole economy in dollars.
YEARS = 10
WEIGHTS = {"cash_flows": 0.5, "history": 0.25, "industry": 0.25}


@dataclass(frozen=True)
class Rates:
    """Interest rates on the day, as fractions."""

    ten_year: float
    credit_spread: float  # Extra yield on medium-grade company bonds.


@dataclass
class View:
    """One method's answer: value of all shares, in the statements' currency."""

    name: str
    low: float
    middle: float
    high: float
    facts: dict[str, float] = field(default_factory=dict)


@dataclass
class Value:
    low: float
    middle: float
    high: float
    views: list[View]
    discount_rate: float
    expected_growth: float | None = None  # yearly sales growth the price assumes
    our_growth: float | None = None

    @property
    def spread(self) -> float:
        return (self.high - self.low) / (2 * self.middle)

    @property
    def margin(self) -> float:
        """How far under the middle estimate a price must be: at least 15%,
        and more when the range is wide."""
        return min(0.40, max(0.15, self.spread / 2))

    @property
    def buy_below(self) -> float:
        return self.middle * (1 - self.margin)


def quartiles(values: list[float]) -> tuple[float, float, float]:
    rows = sorted(values)

    def at(share: float) -> float:
        place = share * (len(rows) - 1)
        i = int(place)
        j = min(i + 1, len(rows) - 1)
        return rows[i] + (rows[j] - rows[i]) * (place - i)

    return at(0.25), at(0.5), at(0.75)


def beta(prices: History, market: History, weeks: int = 260) -> float:
    """How strongly the share moves with the market, pulled towards 1 because
    past figures are noisy. 1.0 when there is too little history."""
    mine, theirs = {}, {}
    for source, target in ((prices, mine), (market, theirs)):
        for day, value in zip(source.days, source.total):
            target[day - timedelta(days=day.weekday())] = value
    shared = sorted(mine.keys() & theirs.keys())[-weeks - 1:]
    if len(shared) < 60:
        return 1.0
    a = [mine[y] / mine[x] - 1 for x, y in zip(shared, shared[1:])]
    b = [theirs[y] / theirs[x] - 1 for x, y in zip(shared, shared[1:])]
    ma, mb = mean(a), mean(b)
    spread = sum((y - mb) ** 2 for y in b)
    if spread == 0:
        return 1.0
    raw = sum((x - ma) * (y - mb) for x, y in zip(a, b)) / spread
    return min(1.5, max(0.7, raw * 2 / 3 + 1 / 3))


def owner_return(rates: Rates, risk: float) -> float:
    """Yearly return owners should ask for."""
    strain = 0.005 if rates.credit_spread > 0.03 else 0.0
    return rates.ten_year + risk * EQUITY_PREMIUM + strain


def blended_rate(data: Financials, market_value: float, rates: Rates, risk: float) -> float:
    """Return asked by owners and lenders together, weighted by what each put in."""
    own = owner_return(rates, risk)
    debt = total_debt(data.latest) or 0.0
    lent = (rates.ten_year + rates.credit_spread) * (1 - tax_rate(data.latest))
    weight = min(0.5, debt / (debt + market_value)) if debt > 0 else 0.0
    return own * (1 - weight) + lent * weight


def project(revenue: float, margin: float, tax: float, start_growth: float, rate: float,
            capital_return: float, end_growth: float) -> float:
    """Value today of ten years of profits plus everything after.

    Growth is not free: each year keeps back ``growth / capital_return`` of its
    profit to pay for it. Growth holds for three years, then slides to the long
    run rate, and extra returns on new money slide towards the asked-for rate.
    """
    value, sales = 0.0, revenue
    for year in range(1, YEARS + 1):
        slide = max(0.0, (year - 3) / (YEARS - 3))
        speed = start_growth + (end_growth - start_growth) * slide
        earned = capital_return + (rate + 0.02 - capital_return) * slide
        sales *= 1 + speed
        profit = sales * margin * (1 - tax)
        kept = max(0.0, speed) / max(earned, 0.04)
        value += profit * (1 - min(0.9, kept)) / (1 + rate) ** year
    final = sales * (1 + end_growth) * margin * (1 - tax) * (1 - end_growth / (rate + 0.02))
    return value + final / (rate - end_growth) / (1 + rate) ** YEARS


def _owed(data: Financials) -> float | None:
    """Debt less cash. A company that names no debt and pays next to no interest owes nothing worth counting."""
    debt = net_debt(data.latest)
    if debt is None and total_debt(data.latest) is None and (interest_cover(data) or 0) >= 50:
        funds = liquid_funds(data.latest)
        return None if funds is None else -funds
    return debt


def _margins(data: Financials) -> tuple[float, float, float] | None:
    past = [ratio(p.get("operating_income"), p.get("revenue")) for p in data.years[-5:]]
    past = [m for m in past if m is not None]
    now = ratio(data.line("operating_income"), data.line("revenue"))
    if now is None or not past:
        return None
    # A single extraordinary year must not pass for a new normal: a margin counts
    # only as far as two different years have come close to it.
    proven = sorted(past)[-2] if len(past) >= 3 else max(past)
    limit = proven + 0.1 * abs(proven)
    now, past = min(now, limit), [min(m, limit) for m in past]
    low, usual, high = quartiles(past)
    middle = (now + usual) / 2
    return min(middle * 0.95, (low + middle) / 2), middle, max(middle * 1.05, (high + middle) / 2)


def expected_growth(data: Financials, industry: float | None, splits=None) -> float | None:
    """Sales growth to start from: the company's own record pulled towards its
    industry, because unusual growth rarely lasts."""
    own = growth(data, "revenue")
    if own is None:
        return None
    # Sales bought by handing out new shares do not make each share richer. Up to
    # 3% a year is ordinary pay in shares, which profits already count as a cost.
    bought = max(0.0, (share_growth(data, splits) or 0.0) - 0.03)
    last = None
    if data.latest and len(data.years) > 1:
        before = data.years[-1] if data.latest is not data.years[-1] else data.years[-2]
        gap = (data.latest.end - before.end).days / 365.25
        change = ratio(data.latest.get("revenue"), before.get("revenue"))
        if change and gap >= 0.7:
            last = change ** (1 / gap) - 1
    record = (own if last is None else (2 * own + last) / 3) - bought
    pull = industry if industry is not None else 0.04
    # Sales that swing from year to year, as with oil or chips, say less about
    # the years ahead, so their record counts for less.
    sales = [v for _, v in data.series("revenue")[-7:] if v > 0]
    steps = [b / a - 1 for a, b in zip(sales, sales[1:])]
    swings = pstdev(steps) if len(steps) >= 3 else 0.15
    trust = min(0.70, max(0.30, 0.75 - 2 * max(0.0, swings - 0.03)))
    return max(-0.05, min(0.22, trust * record + (1 - trust) * pull))


def cash_flow_view(data: Financials, rate: float, rates: Rates, start: float | None) -> View | None:
    margins, debt = _margins(data), _owed(data)
    revenue = data.line("revenue")
    if margins is None or debt is None or start is None or not revenue or margins[1] <= 0 or has_lending_arm(data):
        return None
    debt -= data.line("long_investments") or 0.0
    capital = invested_capital(data.latest)
    tax = tax_rate(data.latest)
    earned = ratio(revenue * margins[1] * (1 - tax), capital)
    earned = min(0.40, max(rate, earned if earned is not None else rate + 0.03))
    end = min(LONG_RUN_GROWTH, max(0.0, rates.ten_year - 0.01))
    swing = max(0.02, 0.35 * abs(start))
    answers = [project(revenue, max(0.0, margin), tax, speed, rate, earned, end) - debt
               for margin, speed in zip(margins, (start - swing, start, start + swing))]
    if answers[1] <= 0:
        return None
    return View("cash_flows", max(0.0, answers[0]), answers[1], answers[2],
                {"growth": start, "margin": margins[1], "rate": rate, "long_run": end})


def growth_in_price(data: Financials, market_value: float, rate: float, rates: Rates) -> float | None:
    """The sales growth that would make today's price exactly fair."""
    margins, debt = _margins(data), _owed(data)
    revenue = data.line("revenue")
    if margins is None or debt is None or not revenue or margins[1] <= 0 or has_lending_arm(data):
        return None
    debt -= data.line("long_investments") or 0.0
    tax = tax_rate(data.latest)
    earned = ratio(revenue * margins[1] * (1 - tax), invested_capital(data.latest)) or rate + 0.03
    earned = min(0.40, max(rate, earned))
    end = min(LONG_RUN_GROWTH, max(0.0, rates.ten_year - 0.01))

    def worth(speed: float) -> float:
        return project(revenue, margins[1], tax, speed, rate, earned, end) - debt

    low, high = -0.15, 0.60
    if worth(low) > market_value or worth(high) < market_value:
        return None
    for _ in range(60):
        middle = (low + high) / 2
        if worth(middle) < market_value:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def _normal_earnings(data: Financials) -> float | None:
    group = kind(data)
    if group in (BANK, INSURER):
        now, equity = data.line("net_income"), data.line("common_equity")
        returns = [ratio(p.get("net_income"), p.get("common_equity")) for p in data.years[-5:]]
        returns = [r for r in returns if r is not None]
        if now is None or not equity or equity <= 0 or not returns:
            return None
        return (now + mean(returns) * equity) / 2
    if group == PROPERTY:
        return funds_from_operations(data.latest)
    margins, revenue = _margins(data), data.line("revenue")
    if margins is None or not revenue:
        return None
    return (revenue * margins[1] - owners_interest(data)) * (1 - tax_rate(data.latest))


def past_multiples(data: Financials, prices: History, market_value: float, price: float) -> list[float]:
    """Price paid per unit of repeatable profit, shortly after each year's report.

    Past market values are scaled from today's by price and share count. That
    stays right for companies with several share classes or foreign listings.
    """
    now = split_shares(data.latest, prices.split_factor)
    found = []
    for period in data.years[-10:]:
        year = Financials(data.symbol, data.name, data.currency, data.source, data.sic, data.cik,
                          years=data.years, latest=period)
        earned = core_earnings(year)
        # Reports restated later carry a late filing date, so use the usual delay.
        then = prices.close_on(period.end + timedelta(days=75))
        shares = split_shares(period, prices.split_factor)
        if earned and earned > 0 and then and shares and now and price:
            multiple = market_value * (then / price) * (shares / now) / earned
            if 2 < multiple < 100:
                found.append(multiple)
    return found


def _multiple_view(name: str, earnings: float | None, multiples: list[float], least: int) -> View | None:
    if not earnings or earnings <= 0 or len(multiples) < least:
        return None
    low, middle, high = (min(40.0, m) for m in quartiles(multiples))
    return View(name, low * earnings, middle * earnings, high * earnings, {"multiple": middle, "earnings": earnings})


def book_view(data: Financials, own: float) -> View | None:
    """Banks and insurers: a price above book value is earned only by a return
    above what owners ask for."""
    equity = data.line("common_equity")
    earnings = _normal_earnings(data)
    if not equity or equity <= 0 or not earnings or earnings <= 0:
        return None
    earned, speed = min(0.25, earnings / equity), 0.035

    def worth(rate: float) -> float:
        return max(0.3, min(3.5, (rate - speed) / (own - speed))) * equity

    return View("cash_flows", worth(earned * 0.85), worth(earned), worth(earned * 1.12),
                {"return": earned, "rate": own})


def property_view(data: Financials, own: float) -> View | None:
    """Property trusts: cash to owners after upkeep, growing slowly."""
    cash, debt = funds_from_operations(data.latest), total_debt(data.latest)
    assets = data.line("assets")
    if not cash or cash <= 0 or debt is None or not assets:
        return None
    free = cash * 0.88  # Roughly an eighth goes back into keeping buildings up.
    asked = 0.5 * own + 0.5 * (own - 0.01)
    return View("cash_flows", free / (asked - 0.015), free / (asked - 0.028), free / (asked - 0.038),
                {"rate": asked, "growth": 0.028})


def estimate(data: Financials, market_value: float, price: float, prices: History, market: History, rates: Rates,
             peer_multiples: list[float], industry_growth: float | None) -> Value | None:
    """A value range for all shares, or None when no honest one can be given."""
    group = kind(data)
    if group == UNPROFITABLE or market_value <= 0:
        return None
    risk = beta(prices, market)
    own = owner_return(rates, risk)
    start = None
    if group in (BANK, INSURER):
        rate, first = own, book_view(data, own)
    elif group == PROPERTY:
        rate, first = own, property_view(data, own)
    else:
        rate = blended_rate(data, market_value, rates, risk)
        start = expected_growth(data, industry_growth, prices.split_factor)
        first = cash_flow_view(data, rate, rates, start)
    earnings = _normal_earnings(data)
    views = [v for v in (first, _multiple_view("history", earnings, past_multiples(data, prices, market_value, price),
                                         3 if len(data.years) < 6 else 4),
                         _multiple_view("industry", earnings, peer_multiples, ENOUGH)) if v]
    # One view alone is an opinion, not an estimate.
    if len(views) < 2:
        return None
    total = sum(WEIGHTS[v.name] for v in views)
    low, middle, high = (sum(WEIGHTS[v.name] * getattr(v, side) for v in views) / total
                         for side in ("low", "middle", "high"))
    # When the views disagree, the honest range is wider than their average.
    middles = [v.middle for v in views]
    low = min(low, (middle + min(middles)) / 2, middle * 0.88)
    high = max(high, (middle + max(middles)) / 2, middle * 1.12)
    implied = None
    if group not in (BANK, INSURER, PROPERTY):
        implied = growth_in_price(data, market_value, rate, rates)
    return Value(low, middle, high, views, rate, implied, start)


def usual(values: list[float]) -> float | None:
    return median(values) if values else None
