"""Ratings follow fixed rules, and a gap in the data is never called fair."""
from datetime import date, timedelta

import pytest
from conftest import prices, steady_firm

from stocker.analysis import company, rating
from stocker.analysis.kinds import BANK
from stocker.analysis.peers import Row
from stocker.analysis.scores import MARKS, mark
from stocker.analysis.valuation import Rates, Value

DAY = date(2026, 3, 31)
RATES = Rates(0.04, 0.02)


def peers(count=12, **measures):
    base = {"sales_growth": 0.05, "return_on_capital": 0.1, "interest_cover": 8.0}
    return [Row(10 + i, f"P{i}", f"Peer {i}", 2000, "regular", "2025-12-31", 1000 + i, 100.0, 100.0, None,
                {**base, **measures}) for i in range(count)]


def run(data, price=20.0, day=DAY, group=None):
    near = group if group is not None else peers()
    worth = {p.cik: 1500.0 for p in near}
    return company.analyse(data, prices(first=10, yearly=0.06, end=day, wave=0.02), prices("SPY", end=day, wave=0.02), RATES,
                           price * 100, price, near, worth, day)


def test_price_moves_the_rating_and_nothing_else():
    first = run(steady_firm(), 20)
    fair = first.per_share((first.value.middle + first.value.buy_below) / 2)
    cheap, middle, dear = run(steady_firm(), 8), run(steady_firm(), fair), run(steady_firm(), 80)
    assert [r.rating.verdict for r in (cheap, middle, dear)] == ["attractive", "fair", "expensive"]
    for name in ("business", "debts", "cash", "growth"):
        assert cheap.answers[name].score == dear.answers[name].score
    assert cheap.answers["price"].score > middle.answers["price"].score > dear.answers["price"].score


def test_attractive_needs_fifteen_percent():
    result = run(steady_firm(), 19)
    middle = result.per_share(result.value.middle)
    limit = result.per_share(result.value.buy_below)
    assert limit <= middle * 0.85 + 1e-9


def test_rising_and_falling_company_differ():
    """The old app gave both of these HOLD and 50."""
    good = run(steady_firm(growth=0.10), 10)
    bad_data = steady_firm(growth=-0.08, margin=0.02, interest_expense=lambda now: now * 0.03)
    bad = run(bad_data, 10)
    assert good.rating.verdict == "attractive"
    assert bad.rating.verdict == "avoid"
    assert good.answers["growth"].score > bad.answers["growth"].score + 30


def test_stale_results_are_unknown():
    result = run(steady_firm(), 8, DAY + timedelta(days=200))
    assert (result.rating.verdict, result.rating.reasons) == ("unknown", ["stale"])


def test_missing_statements_are_unknown_never_fifty():
    data = steady_firm()
    for p in data.years:
        for line in ("operating_cash_flow", "inventory", "receivables", "goodwill", "diluted_shares"):
            p.lines.pop(line, None)
    result = run(data, 19)
    if result.answers["cash"].score is None:
        assert result.rating.verdict == "unknown"
        assert result.rating.reasons == ["missing_cash"]
    data = steady_firm()
    for p in data.years:
        for line in ("interest_expense", "long_debt", "short_debt", "current_assets", "current_liabilities", "equity"):
            p.lines.pop(line, None)
        p.lines["interest_expense"] = 5.0
        p.lines.pop("operating_income"), p.lines.pop("pretax_income")
    result = run(data, 19)
    assert result.rating.verdict in ("unknown", "avoid") and result.answers["debts"].score is None


@pytest.mark.parametrize("changes, code", [
    (dict(interest_expense=lambda now: now * 0.18), "thin_interest_cover"),
    (dict(operating_cash_flow=-5.0), "profit_without_cash"),
    (dict(equity=-5.0, net_income=-1.0), "negative_equity"),
])
def test_serious_warnings_rule_a_company_out(changes, code):
    result = run(steady_firm(**changes), 8)
    assert result.rating.verdict == "avoid"
    assert code in result.rating.reasons


def test_trend_never_changes_the_verdict():
    data = steady_firm()
    near, worth = peers(), {p.cik: 1500.0 for p in peers()}
    up = company.analyse(data, prices(first=10, yearly=0.06, end=DAY), prices("SPY", end=DAY), RATES, 800, 8, near, worth, DAY)
    falling = prices(first=10, yearly=0.06, end=DAY)
    falling.total = [t * (1 if d < date(2025, 9, 1) else 0.6) for d, t in zip(falling.days, falling.total)]
    down = company.analyse(data, falling, prices("SPY", end=DAY), RATES, 800, 8, near, worth, DAY)
    assert down.trend.company < 0 < up.trend.company
    assert up.rating.verdict == down.rating.verdict


def test_trend_leaves_out_the_last_month():
    history = prices(first=10, yearly=0.0, end=DAY)
    history.total = [t * (3 if d > DAY - timedelta(days=20) else 1) for d, t in zip(history.days, history.total)]
    assert company.trend(history, prices("SPY", yearly=0.0, end=DAY), DAY).company == pytest.approx(0)


def test_far_below_is_flagged():
    codes = [w.code for w in run(steady_firm(), 5).warnings]
    assert "far_below" in codes


def test_one_time_margin_is_flagged():
    data = steady_firm()
    data.years[-1].lines["operating_income"] *= 3
    import copy
    latest = copy.deepcopy(data.years[-1])
    data.years[-1].lines["operating_income"] /= 3
    latest.end = date(2026, 1, 31)
    data.latest = latest
    assert "margin_jump" in [w.code for w in run(data).warnings]


def test_price_score_runs_one_way():
    value = Value(80, 100, 130, [], 0.08)
    scores = [rating.price_score(value, x) for x in range(10, 300, 5)]
    assert scores == sorted(scores, reverse=True) and scores[0] == 100 and scores[-1] == 0


def test_marks_run_one_way_and_stay_within_bounds():
    for name, marks in MARKS.items():
        values = [m[0] for m in marks]
        points = [m[1] for m in marks]
        assert values == sorted(values), name
        assert points in (sorted(points), sorted(points, reverse=True)), name
        assert mark(name, -1e9) == points[0] and mark(name, 1e9) == points[-1], name


def test_bank_uses_its_own_questions():
    data = steady_firm(sic=6021, deposits=lambda now: now * 5, assets=lambda now: now * 8, equity=lambda now: now * 0.8)
    result = run(data, group=[])
    assert result.kind == BANK
    assert not result.answers["cash"].applies
    assert "interest_cover" not in result.measures
