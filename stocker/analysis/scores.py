"""Scores from 0 to 100 for the questions a price has no part in.

Each ratio is judged twice: against fixed marks (the kind found in accounting
textbooks) and against similar companies. A question's score is the average of
its ratios. If fewer than half are known, the question has no score.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass

from .kinds import BANK, INSURER, PROPERTY
from .peers import ENOUGH, Row

BUSINESS, DEBTS, CASH, GROWTH, PRICE = "business", "debts", "cash", "growth", "price"
QUESTIONS = (BUSINESS, DEBTS, CASH, GROWTH, PRICE)

# Ratio -> marks as (value, score), lowest value first. Between marks the score
# moves in a straight line. Interest cover follows the course's bands: under 1.5
# weak, 1.5 to 2.5 moderate, above 2.5 strong.
MARKS: dict[str, list[tuple[float, float]]] = {
    "return_on_capital": [(0, 0), (.05, 25), (.10, 50), (.15, 70), (.25, 92), (.5, 100)],
    "return_on_equity": [(0, 0), (.05, 20), (.10, 45), (.15, 65), (.25, 88), (.5, 100)],
    "gross_profitability": [(0, 0), (.1, 20), (.3, 55), (.6, 90), (1, 100)],
    "operating_margin": [(0, 5), (.05, 30), (.10, 50), (.20, 75), (.35, 95)],
    "margin_steadiness": [(0, 100), (.02, 82), (.06, 50), (.15, 12), (.3, 0)],
    "interest_cover": [(0, 0), (1, 10), (1.5, 25), (2.5, 55), (5, 75), (10, 90), (25, 100)],
    "debt_to_equity": [(0, 100), (.5, 72), (1, 50), (2, 22), (4, 0)],
    "current_ratio": [(.3, 0), (.7, 25), (1, 48), (1.5, 72), (2, 85), (3, 90)],
    "quick_ratio": [(.1, 0), (.4, 25), (.7, 48), (1, 70), (1.5, 88)],
    "cash_per_profit": [(0, 0), (.6, 22), (.9, 55), (1.1, 72), (1.5, 92)],
    "accruals": [(-.12, 100), (-.05, 78), (0, 55), (.05, 28), (.12, 0)],
    "receivable_days_change": [(-.3, 90), (0, 65), (.15, 42), (.5, 5)],
    "inventory_days_change": [(-.3, 90), (0, 65), (.15, 42), (.5, 5)],
    "share_growth": [(-.04, 95), (0, 65), (.02, 40), (.06, 5)],
    "goodwill_share": [(0, 80), (.3, 52), (.6, 20), (.8, 5)],
    "sales_growth": [(-.08, 0), (0, 28), (.04, 50), (.10, 74), (.20, 95)],
    "profit_growth": [(-.12, 0), (0, 32), (.06, 54), (.12, 74), (.25, 95)],
    "cash_flow_growth": [(-.12, 0), (0, 32), (.06, 54), (.12, 74), (.25, 95)],
    "return_on_assets": [(0, 0), (.004, 22), (.008, 45), (.012, 68), (.018, 92)],
    "profit_steadiness": [(0, 100), (.2, 72), (.4, 45), (.8, 10)],
    "equity_to_assets": [(.03, 0), (.06, 25), (.09, 52), (.12, 75), (.2, 95)],
    "book_growth": [(-.05, 0), (0, 25), (.05, 52), (.10, 78), (.16, 95)],
    "ffo_to_assets": [(0, 0), (.03, 28), (.05, 52), (.08, 82), (.12, 98)],
    "debt_to_assets": [(0, 100), (.3, 74), (.45, 48), (.6, 18), (.8, 0)],
    "ffo_margin": [(0, 0), (.2, 22), (.35, 50), (.5, 74), (.7, 96)],
    "deposit_share": [(.2, 10), (.5, 42), (.75, 70), (.92, 92)],
    "cash_per_ffo": [(.4, 0), (.7, 35), (.9, 65), (1, 80), (1.2, 100)],
    "payout": [(.3, 90), (.6, 78), (.8, 55), (1, 18), (1.3, 0)],
}
LOWER_IS_BETTER = {name for name, marks in MARKS.items() if marks[0][1] > marks[-1][1]}


def parts(group: str) -> dict[str, list[str]]:
    if group in (BANK, INSURER):
        return {BUSINESS: ["return_on_equity", "return_on_assets", "profit_steadiness"],
                DEBTS: ["equity_to_assets", "deposit_share"] if group == BANK else ["equity_to_assets"], CASH: [],
                GROWTH: ["book_growth", "profit_growth", "share_growth"]}
    if group == PROPERTY:
        return {BUSINESS: ["ffo_to_assets", "ffo_margin"],
                DEBTS: ["debt_to_assets", "interest_cover"], CASH: ["cash_per_ffo", "payout"],
                GROWTH: ["sales_growth", "share_growth"]}
    return {BUSINESS: ["return_on_capital", "return_on_equity", "gross_profitability", "operating_margin",
                       "margin_steadiness"],
            DEBTS: ["interest_cover", "debt_to_equity", "current_ratio", "quick_ratio"],
            CASH: ["cash_per_profit", "accruals", "receivable_days_change", "inventory_days_change",
                   "share_growth", "goodwill_share"],
            GROWTH: ["sales_growth", "profit_growth", "cash_flow_growth"]}


def mark(name: str, value: float) -> float:
    marks = MARKS[name]
    if value <= marks[0][0]:
        return marks[0][1]
    if value >= marks[-1][0]:
        return marks[-1][1]
    i = bisect.bisect_right([m[0] for m in marks], value)
    (x0, y0), (x1, y1) = marks[i - 1], marks[i]
    return y0 + (y1 - y0) * (value - x0) / (x1 - x0)


def standing(name: str, value: float, others: list[float]) -> float:
    """Share of similar companies this one beats, ties counting half."""
    better = sum(o < value for o in others) + sum(o == value for o in others) / 2
    share = 100 * better / len(others)
    return 100 - share if name in LOWER_IS_BETTER else share


@dataclass
class Part:
    name: str
    value: float
    score: float
    mark: float  # against the fixed marks alone
    typical: float | None  # middle value among similar companies


@dataclass
class Answer:
    question: str
    score: float | None
    parts: list[Part]
    applies: bool = True

    @property
    def plain(self) -> float | None:
        """The score without comparing. A company is called unsafe for what it
        is, never for standing beside even stronger ones."""
        marks = [p.mark for p in self.parts if p.name != "deposit_share"]
        return sum(marks) / len(marks) if marks and self.score is not None else None


def answer(question: str, names: list[str], measures: dict[str, float], peers: list[dict[str, float]]) -> Answer:
    if not names:
        return Answer(question, None, [], applies=False)
    found = []
    for name in names:
        value = measures.get(name)
        if value is None:
            continue
        others = sorted(p[name] for p in peers if name in p)
        plain = mark(name, value)
        score, typical = plain, None
        if len(others) >= ENOUGH:
            score = (score + standing(name, value, others)) / 2
            typical = others[len(others) // 2]
        found.append(Part(name, value, score, plain, typical))
    # Not every business has stock or bills to collect, so those two are extras.
    needed = [n for n in names if n not in ("inventory_days_change", "receivable_days_change")]
    known = [p for p in found if p.name in needed]
    score = sum(p.score for p in found) / len(found) if found and len(known) * 2 >= len(needed) else None
    return Answer(question, score, found)


def judge(group: str, measures: dict[str, float], peers: list[Row]) -> dict[str, Answer]:
    others = [p.measures for p in peers]
    return {q: answer(q, names, measures, others) for q, names in parts(group).items()}


def peer_scores(group: str, peers: list[Row]) -> dict[str, list[float]]:
    """The same scores for each similar company, for the marks on the page."""
    found: dict[str, list[float]] = {q: [] for q in parts(group)}
    for peer in peers:
        rest = [p for p in peers if p is not peer]
        for question, result in judge(group, peer.measures, rest).items():
            if result.score is not None:
                found[question].append(round(result.score, 1))
    return found
