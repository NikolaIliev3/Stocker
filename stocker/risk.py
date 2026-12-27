"""How the holdings move together. Counting names is not enough: ten companies
that rise and fall as one are one bet."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

from .sources.yahoo import History


@dataclass
class Risk:
    swing: float  # usual yearly movement, as a fraction
    independent: float  # how many unrelated equal bets this is worth
    worst: float  # largest fall of this mix over the period
    worst_from: date
    worst_to: date
    since: date
    closest: tuple[str, str, float] | None  # the two holdings that move most alike
    market_swing: float
    left_out: list[str]  # too little price history


def _weeks(history: History, since: date) -> dict[date, float]:
    return {d - timedelta(days=d.weekday()): v for d, v in zip(history.days, history.total) if d >= since}


def measure(values: dict[str, float], histories: dict[str, History], market: History, today: date) -> Risk | None:
    since = today - timedelta(days=3 * 365)
    weekly = {s: _weeks(histories[s], since) for s in values if s in histories}
    usable = {s: w for s, w in weekly.items() if len(w) >= 60}
    if not usable:
        return None
    base = _weeks(market, since)
    weeks = sorted(set(base).intersection(*usable.values()))
    if len(weeks) < 52:
        return None
    total = sum(values[s] for s in usable)
    weights = {s: values[s] / total for s in usable}
    moves = {s: [w[b] / w[a] - 1 for a, b in zip(weeks, weeks[1:])] for s, w in usable.items()}
    count = len(weeks) - 1

    def spread(xs: list[float], ys: list[float]) -> float:
        mx, my = sum(xs) / count, sum(ys) / count
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (count - 1)

    each = {s: math.sqrt(spread(m, m)) for s, m in moves.items()}
    variance = sum(weights[a] * weights[b] * spread(moves[a], moves[b]) for a in usable for b in usable)
    alone = sum(weights[s] * each[s] for s in usable)
    pairs = [(a, b, spread(moves[a], moves[b]) / (each[a] * each[b]))
             for a in usable for b in usable if a < b and each[a] and each[b]]
    level, top, top_day, worst, span = 1.0, 1.0, weeks[0], 0.0, (weeks[0], weeks[0])
    for i, week in enumerate(weeks[1:]):
        level *= 1 + sum(weights[s] * moves[s][i] for s in usable)
        if level > top:
            top, top_day = level, week
        elif level / top - 1 < worst:
            worst, span = level / top - 1, (top_day, week)
    index = [base[b] / base[a] - 1 for a, b in zip(weeks, weeks[1:])]
    return Risk(math.sqrt(max(variance, 0) * 52), (alone**2 / variance) if variance > 0 else 1.0, worst, *span,
                weeks[0], max(pairs, key=lambda p: p[2]) if pairs else None,
                math.sqrt(spread(index, index) * 52), sorted(set(values) - set(usable)))
