"""From answers to a rating, by rules that are the same for every company."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from ..financials import Financials, liquid_funds
from .kinds import BANK, INSURER, PROPERTY, UNPROFITABLE, has_lending_arm
from .measures import free_cash_flow, runway_years
from .peers import core_earnings
from .scores import BUSINESS, CASH, DEBTS, Answer
from .valuation import Value

ATTRACTIVE, FAIR, EXPENSIVE, AVOID, UNKNOWN = "attractive", "fair", "expensive", "avoid", "unknown"
STALE_AFTER = 200  # days since the end of the newest reported period


@dataclass
class Warning_:
    code: str
    severe: bool  # Severe ones rule a company out. The rest are shown.
    params: dict[str, float] = field(default_factory=dict)


@dataclass
class Rating:
    verdict: str
    reasons: list[str]  # codes for the language files, most important first


def is_stale(data: Financials, today: date) -> bool:
    # Companies outside the US often report only twice a year or once.
    limit = STALE_AFTER if data.source == "sec" else 460
    return (today - data.latest.end).days > limit


def warnings(data: Financials, group: str, measures: dict[str, float], value: Value | None,
             market_value: float | None = None) -> list[Warning_]:
    found: list[Warning_] = []

    def add(code: str, severe: bool, **params: float) -> None:
        found.append(Warning_(code, severe, params))

    latest = data.latest
    income, equity = latest.get("net_income"), latest.get("equity")
    lender = group in (BANK, INSURER)
    if equity is not None and equity <= 0:
        add("negative_equity", (income or 0) <= 0, equity=equity)
    if income is not None and income < 0 and group != UNPROFITABLE:
        add("loss", False, income=income)
    if has_lending_arm(data):
        add("lending_arm", False)
    if not lender:
        cover = measures.get("interest_cover")
        if cover is not None and group != UNPROFITABLE:
            # Property trusts report profit after a large paper cost, so 1.0 is their line.
            if cover < (1.0 if group == PROPERTY else 1.5):
                add("thin_interest_cover", True, cover=cover)
        cash, funds, due = latest.get("operating_cash_flow"), liquid_funds(latest), latest.get("short_debt")
        if due and funds is not None and cash is not None and group != PROPERTY and due > funds + max(0.0, cash) \
                and not has_lending_arm(data):
            # A company that covers its interest well can borrow again to repay.
            add("debt_due", cover is None or cover < 2.5, due=due, funds=funds)
        rows = [(p.get("net_income"), p.get("operating_cash_flow")) for p in data.years[-2:]]
        if len(rows) == 2 and all(a is not None and b is not None and a > 0 > b for a, b in rows):
            add("profit_without_cash", True)
        backed, slower = measures.get("cash_per_profit"), measures.get("receivable_days_change")
        if backed is not None and slower is not None and backed < 0.6 and slower > 0.15:
            add("slow_collection", True, share=backed, change=slower)
        elif backed is not None and backed < 0.6:
            add("weak_cash", False, share=backed)
        if measures.get("goodwill_share", 0) > 0.5:
            add("goodwill", False, share=measures["goodwill_share"])
        if group == UNPROFITABLE:
            runway = runway_years(data)
            if runway is not None:
                add("runway_short" if runway < 1 else "runway", runway < 1, years=runway)
    if measures.get("share_growth", 0) > 0.05:
        add("dilution", False, rate=measures["share_growth"])
    if measures.get("payout", 0) > 1:
        add("payout", False, share=measures["payout"])
    if group not in (BANK, INSURER, PROPERTY, UNPROFITABLE):
        core = core_earnings(data)
        if core and core > 0 and income and income > 1.4 * core:
            add("one_off_profit", False, income=income, core=core)
        margins = [p.get("operating_income") / p.get("revenue") for p in data.years[-5:]
                   if p.get("operating_income") is not None and (p.get("revenue") or 0) > 0]
        now = measures.get("operating_margin")
        if now is not None and len(margins) >= 4:
            usual = sum(margins) / len(margins)
            if usual > 0.02 and now < 0.7 * usual:
                add("margin_falling", False, now=now, usual=usual)
            elif now > 1.5 * max(margins) and now > max(margins) + 0.05:
                add("margin_jump", False, now=now, usual=usual)
        free = free_cash_flow(latest)
        if free is not None and free < 0 and (income or 0) > 0:
            add("no_free_cash", False, amount=free)
    if len(data.years) < 5:
        add("short_record", False, years=len(data.years))
    if value and len(value.views) > 1:
        middles = [v.middle for v in value.views]
        if min(middles) > 0 and max(middles) / min(middles) > 2.5:
            add("views_disagree", False, low=min(middles), high=max(middles))
    if value and market_value and market_value < 0.5 * value.middle:
        # So large a gap is more often something the figures miss than a gift.
        add("far_below", False, share=market_value / value.middle)
    return sorted(found, key=lambda w: not w.severe)


def rate(data: Financials, group: str, answers: dict[str, Answer], value: Value | None,
         market_value: float | None, found: list[Warning_], today: date) -> Rating:
    severe = [w.code for w in found if w.severe]
    if is_stale(data, today):
        return Rating(UNKNOWN, ["stale"])
    if severe:
        return Rating(AVOID, severe)
    if group == UNPROFITABLE:
        return Rating(UNKNOWN, ["unprofitable"])
    business, debts, cash = answers[BUSINESS], answers[DEBTS], answers[CASH]
    missing = [a.question for a in (business, debts, cash) if a.applies and a.score is None
               and not (a is debts and has_lending_arm(data))]
    if business.plain is not None and business.plain < 30:
        return Rating(AVOID, ["weak_business"])
    # Banks live on borrowed money. Their mark reaches 15 at 5% of own money, near what large banks must keep.
    # What an insurer owes is mostly savings and claims it holds for others, so a thin
    # cushion lowers its score but is never called too much debt.
    if debts.plain is not None and debts.plain < {BANK: 15, INSURER: 0}.get(group, 25):
        return Rating(AVOID, ["weak_debts"])
    if missing:
        return Rating(UNKNOWN, [f"missing_{q}" for q in missing])
    if value is None or not market_value:
        return Rating(UNKNOWN, ["no_range" if market_value else "no_price"])
    if market_value > value.high:
        return Rating(EXPENSIVE, ["above_range"])
    if market_value <= value.buy_below:
        weak = [a.question for a, least in ((business, 45), (debts, 40), (cash, 40))
                if a.score is not None and a.score < least]
        if weak:
            return Rating(FAIR, [f"cheap_but_{weak[0]}"])
        return Rating(ATTRACTIVE, ["below_buy_price"])
    return Rating(FAIR, ["under_middle" if market_value <= value.middle else "over_middle"])


def price_score(value: Value | None, market_value: float | None) -> float | None:
    """0 to 100: where the price sits on the value range."""
    if value is None or not market_value:
        return None
    marks = sorted([(value.low * 0.8, 100.0), (value.buy_below, 75.0), (value.middle, 50.0),
                    (value.high, 20.0), (value.high * 1.5, 0.0)])
    scores = sorted((m[1] for m in marks), reverse=True)
    points = [m[0] for m in marks]
    if market_value <= points[0]:
        return 100.0
    for (x0, y0), (x1, y1) in zip(zip(points, scores), zip(points[1:], scores[1:])):
        if market_value <= x1:
            return y0 + (y1 - y0) * (market_value - x0) / max(x1 - x0, 1e-9)
    return 0.0
