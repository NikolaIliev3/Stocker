"""Holdings, cash and results worked out from one list of transactions.

Nothing is stored twice: what you own, what it cost and what it earned always
follow from the transactions. All totals are in US dollars; each transaction
keeps the exchange rate of its own day.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

from .errors import BadInput
from .sources.yahoo import History

TOO_LARGE, ROOM = 0.20, 0.10
TINY = 1e-6


@dataclass
class Position:
    symbol: str
    shares: float = 0.0  # in today's share count
    cost: float = 0.0  # dollars paid for the shares still held
    realised: float = 0.0
    dividends: float = 0.0
    first: date | None = None


@dataclass
class Book:
    positions: dict[str, Position] = field(default_factory=dict)
    cash: float = 0.0
    flows: list[tuple[date, float]] = field(default_factory=list)  # money put in (+) or taken out (-)
    dividends: list[dict] = field(default_factory=list)
    lowest_cash: float = 0.0

    def held(self) -> list[Position]:
        return [p for p in self.positions.values() if p.shares > TINY]


def _estimated_dividends(rows: list[dict], histories: dict[str, History], rates, today: date) -> list[dict]:
    """Dividends paid while shares were held, unless the user recorded them."""
    found = []
    for symbol, history in histories.items():
        trades = [r for r in rows if r["symbol"] == symbol and r["kind"] in ("buy", "sell")]
        entered = [r["day"] for r in rows if r["symbol"] == symbol and r["kind"] == "dividend"]
        if not trades:
            continue
        for day, each in history.dividends:
            if day <= trades[0]["day"] or day > today:
                continue
            if any(0 <= (d - day).days <= 60 for d in entered):
                continue
            held = sum((1 if r["kind"] == "buy" else -1) * r["shares"] * history.split_factor(r["day"])
                       for r in trades if r["day"] < day)
            if held > TINY:
                found.append({"kind": "dividend", "day": day, "symbol": symbol, "amount": held * each,
                              "currency": history.currency, "rate": rates(history.currency, day),
                              "estimated": True, "id": 0})
    return found


def replay(rows: list[dict], histories: dict[str, History] | None = None, rates=lambda currency, day: 1.0,
           today: date | None = None) -> Book:
    """Work through the transactions in order. ``rates`` gives dollars per unit."""
    histories, today = histories or {}, today or date.today()
    book = Book()
    order = {"deposit": 0, "buy": 1, "dividend": 2, "sell": 3, "withdrawal": 4}
    everything = rows + _estimated_dividends(rows, histories, rates, today)
    for row in sorted(everything, key=lambda r: (r["day"], order[r["kind"]], r["id"])):
        kind, dollars = row["kind"], row["amount"] * row["rate"]
        if kind in ("deposit", "withdrawal"):
            signed = dollars if kind == "deposit" else -dollars
            book.cash += signed
            book.flows.append((row["day"], signed))
        else:
            position = book.positions.setdefault(row["symbol"], Position(row["symbol"]))
            if kind == "dividend":
                position.dividends += dollars
                book.cash += dollars
                book.dividends.append(row)
            else:
                history = histories.get(row["symbol"])
                shares = row["shares"] * (history.split_factor(row["day"]) if history else 1.0)
                if kind == "buy":
                    if position.shares <= TINY:
                        position.first = row["day"]
                    position.shares += shares
                    position.cost += dollars
                    book.cash -= dollars
                else:
                    if shares > position.shares * (1 + 1e-9) + TINY:
                        raise BadInput("sell_too_many", row["symbol"], symbol=row["symbol"],
                                       held=position.shares, wanted=shares)
                    part = shares / position.shares
                    position.realised += dollars - position.cost * part
                    position.cost *= 1 - part
                    position.shares -= shares
                    book.cash += dollars
                    if position.shares <= TINY:
                        position.shares = position.cost = 0.0
        book.lowest_cash = min(book.lowest_cash, book.cash)
    return book


def missing_cash(rows: list[dict], cost: float, day: date) -> float:
    """How much must be paid in on ``day`` so that a purchase never leaves cash
    below zero then or later."""
    cash = 0.0
    at_day, lowest = None, None
    for row in sorted(rows, key=lambda r: (r["day"], r["id"])):
        if row["day"] > day and at_day is None:
            at_day = lowest = cash
        change = row["amount"] * row["rate"]
        cash += change if row["kind"] in ("deposit", "sell", "dividend") else -change
        if at_day is not None:
            lowest = min(lowest, cash)
    if at_day is None:
        lowest = cash
    return max(0.0, cost - max(0.0, lowest))


def yearly_return(flows: list[tuple[date, float]], value: float, today: date) -> float | None:
    """Money-weighted yearly return: the rate that turns the payments into the value.

    Not given for less than 60 days, because stretching a few weeks to a year
    produces numbers that mean nothing.
    """
    paid = [(d, -a) for d, a in flows] + [(today, value)]
    if not flows or (today - min(d for d, _ in flows)).days < 60:
        return None
    start = min(d for d, _ in paid)

    def balance(rate: float) -> float:
        return sum(a / (1 + rate) ** ((d - start).days / 365.25) for d, a in paid)

    low, high = -0.9999, 10.0
    if balance(low) * balance(high) > 0:
        return None
    for _ in range(200):
        middle = (low + high) / 2
        if balance(low) * balance(middle) <= 0:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def same_money_in(fund: History, flows: list[tuple[date, float]], today: date) -> float | None:
    """What the same payments would be worth in the fund, dividends reinvested."""
    units = 0.0
    now = fund.total_on(today)
    for day, amount in flows:
        then = fund.total_on(day) or fund.total_on(day + timedelta(days=5))
        if then is None:
            return None
        units += amount / then
    return units * now if now else None


@dataclass
class Advice:
    action: str  # keep, add, review, reduce
    reasons: list[str]


def advise(verdict: str, reasons: list[str], price: float, high: float | None, weight: float,
           bought: dict | None, scores: dict[str, float | None], holdings: int = 10) -> Advice:
    """What to do with shares already owned. ``bought`` is the rating saved at purchase."""
    if verdict == "avoid":
        if not bought:
            return Advice("review", reasons)  # Nothing was saved then, so nothing can be said to have changed.
        if bought["verdict"] == "avoid":
            return Advice("review", ["avoid_from_start"])
        return Advice("reduce", ["case_broken"] + reasons)
    # With only a few holdings every one is large. The page says so once for the
    # whole portfolio instead of asking to sell each of them.
    large = ["too_large"] if weight > TOO_LARGE and holdings > 5 else []
    if high is not None and price > high:
        return Advice("reduce", ["above_range"] + large)
    if large:
        return Advice("reduce", large)
    if verdict == "unknown":
        return Advice("review", reasons)
    if bought:
        weaker = [q for q in ("business", "debts", "cash", "growth")
                  if scores.get(q) is not None and bought["scores"].get(q) is not None
                  and scores[q] < bought["scores"][q] - 15]
        if weaker:
            return Advice("review", [f"weaker_{q}" for q in weaker])
    if verdict == "attractive" and weight < ROOM:
        return Advice("add", ["below_buy_price"])
    return Advice("keep", ["case_holds"])
