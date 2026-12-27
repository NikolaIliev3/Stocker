"""Holdings, cash and results, against sums worked by hand."""
from datetime import date

import pytest
from conftest import prices

from stocker import portfolio as p
from stocker import record, risk
from stocker.errors import BadInput

TODAY = date(2026, 6, 30)


def row(kind, day, amount, symbol=None, shares=None, number=1, rate=1.0, parent=None):
    return {"id": number, "kind": kind, "day": date.fromisoformat(day), "amount": amount, "symbol": symbol,
            "shares": shares, "rate": rate, "currency": "USD", "parent": parent}


def test_buy_and_sell_by_hand():
    book = p.replay([row("deposit", "2025-01-02", 2000), row("buy", "2025-01-02", 1000, "A", 10, 2),
                     row("buy", "2025-02-03", 600, "A", 5, 3), row("sell", "2025-03-03", 900, "A", 6, 4)], today=TODAY)
    a = book.positions["A"]
    # 15 shares cost 1600. Six of them cost 640, so the sale earned 260 and 960 is left in nine.
    assert (a.shares, a.cost, a.realised) == (9, pytest.approx(960), pytest.approx(260))
    assert book.cash == 2000 - 1600 + 900


def test_split_changes_the_count_not_the_cost():
    history = {"A": prices("A", splits=[(date(2025, 6, 2), 4.0)])}
    book = p.replay([row("deposit", "2025-01-02", 1000), row("buy", "2025-01-02", 1000, "A", 10, 2)], history, today=TODAY)
    assert (book.positions["A"].shares, book.positions["A"].cost) == (40, 1000)


def test_dividends_use_the_shares_held_on_the_day():
    history = {"A": prices("A", dividends=[(date(2025, 1, 2), 1.0), (date(2025, 3, 3), 1.0), (date(2025, 9, 1), 1.0)])}
    rows = [row("deposit", "2025-01-02", 1000), row("buy", "2025-01-02", 1000, "A", 10, 2),
            row("sell", "2025-06-02", 500, "A", 4, 3)]
    book = p.replay(rows, history, today=TODAY)
    assert book.positions["A"].dividends == 10 + 6  # Bought on the first day, too late for that dividend.


def test_entered_dividend_replaces_the_estimate():
    history = {"A": prices("A", dividends=[(date(2025, 3, 3), 1.0)])}
    rows = [row("deposit", "2025-01-02", 1000), row("buy", "2025-01-02", 1000, "A", 10, 2),
            row("dividend", "2025-03-20", 8.5, "A", number=3)]
    assert p.replay(rows, history, today=TODAY).positions["A"].dividends == 8.5


def test_selling_more_than_owned_is_refused():
    with pytest.raises(BadInput) as caught:
        p.replay([row("buy", "2025-01-02", 100, "A", 1), row("sell", "2025-02-03", 300, "A", 2, 2)], today=TODAY)
    assert caught.value.code == "sell_too_many"


def test_foreign_purchase_uses_the_rate_of_its_day():
    book = p.replay([row("buy", "2025-01-02", 100, "A", 1, rate=1.10)], today=TODAY)
    assert book.positions["A"].cost == pytest.approx(110)


def test_missing_cash():
    rows = [row("deposit", "2025-01-02", 500), row("buy", "2025-03-03", 400, "A", 1, 2)]
    assert p.missing_cash(rows, 300, date(2025, 2, 3)) == pytest.approx(200)  # Else March would lack 200.
    assert p.missing_cash(rows, 100, date(2025, 4, 1)) == 0
    assert p.missing_cash(rows, 50, date(2024, 1, 1)) == 50


def test_yearly_return():
    assert p.yearly_return([(date(2025, 6, 30), 1000)], 1100, TODAY) == pytest.approx(0.10, abs=1e-4)
    # 1000 for two years and 1000 for one, both growing 10%: 1210 + 1100.
    flows = [(date(2024, 6, 30), 1000), (date(2025, 6, 30), 1000)]
    assert p.yearly_return(flows, 2310, TODAY) == pytest.approx(0.10, abs=1e-3)
    assert p.yearly_return([(date(2026, 6, 1), 1000)], 1100, TODAY) is None  # Too short to mean anything.
    assert p.yearly_return([], 0, TODAY) is None


def test_same_money_in_the_fund():
    fund = prices("SPY", yearly=0.10)
    worth = p.same_money_in(fund, [(date(2025, 6, 30), 1000), (date(2025, 12, 31), -200)], TODAY)
    assert worth == pytest.approx(1000 * 1.1 - 200 * 1.1 ** (181 / 365.25), rel=0.002)
    assert p.same_money_in(fund, [(date(1990, 1, 1), 1000)], TODAY) is None


@pytest.mark.parametrize("verdict, price, high, weight, holdings, wanted", [
    ("fair", 100, 130, 0.05, 10, "keep"), ("attractive", 60, 130, 0.05, 10, "add"),
    ("attractive", 60, 130, 0.12, 10, "keep"), ("fair", 100, 130, 0.25, 10, "reduce"),
    ("fair", 100, 130, 0.25, 4, "keep"), ("expensive", 140, 130, 0.05, 10, "reduce"),
    ("unknown", 100, None, 0.05, 10, "review"),
])
def test_advice(verdict, price, high, weight, holdings, wanted):
    bought = {"verdict": "attractive", "scores": {"business": 70}}
    assert p.advise(verdict, ["x"], price, high, weight, bought, {"business": 70}, holdings).action == wanted


def test_reduce_for_a_broken_case_needs_a_case_that_held():
    good, bad = {"verdict": "attractive", "scores": {}}, {"verdict": "avoid", "scores": {}}
    assert p.advise("avoid", ["weak_debts"], 1, None, .05, good, {}).action == "reduce"
    assert p.advise("avoid", ["weak_debts"], 1, None, .05, bad, {}).action == "review"
    assert p.advise("avoid", ["weak_debts"], 1, None, .05, None, {}).action == "review"


def test_weaker_answers_ask_for_a_review():
    bought = {"verdict": "attractive", "scores": {"business": 80, "debts": None}}
    found = p.advise("fair", [], 1, 2, .05, bought, {"business": 60, "debts": 10})
    assert (found.action, found.reasons) == ("review", ["weaker_business"])


# Risk ---------------------------------------------------------------------------------

def test_two_copies_of_one_share_are_one_bet():
    one, market = prices("A", wave=0.05), prices("SPY", wave=0.03)
    found = risk.measure({"A": 500, "B": 500}, {"A": one, "B": prices("B", wave=0.05)}, market, TODAY)
    assert found.independent == pytest.approx(1.0, abs=0.01)
    assert found.closest[2] == pytest.approx(1.0, abs=0.01)


def test_worst_fall():
    history = prices("A", yearly=0.0)
    history.total = [100 if d < date(2025, 1, 6) else 70 if d < date(2025, 6, 2) else 120 for d in history.days]
    found = risk.measure({"A": 1000}, {"A": history}, prices("SPY", wave=0.02), TODAY)
    assert found.worst == pytest.approx(-0.30)
    assert found.worst_to.year == 2025


def test_new_share_is_left_out_and_named():
    found = risk.measure({"A": 500, "NEW": 500}, {"A": prices("A", wave=0.05), "NEW": prices("NEW", start=date(2026, 5, 1))},
                         prices("SPY", wave=0.03), TODAY)
    assert found.left_out == ["NEW"]
    assert risk.measure({"NEW": 500}, {"NEW": prices("NEW", start=date(2026, 5, 1))}, prices("SPY"), TODAY) is None


# Track record ----------------------------------------------------------------------------

def test_outcome_beside_the_fund():
    found = record.outcome({"day": date(2025, 1, 2)}, prices("A", yearly=0.20), prices("SPY", yearly=0.10), TODAY)
    assert set(found) == {3, 6, 12}
    assert found[12]["ahead"] == pytest.approx(0.10, abs=0.003)
    assert set(record.outcome({"day": date(2026, 1, 15)}, prices("A"), prices("SPY"), TODAY)) == {3}


def test_summary():
    rows = [("attractive", {12: {"ahead": x}}) for x in (0.1, -0.05, 0.2)] + [("fair", {})]
    found = record.summarise(rows)
    assert list(found) == ["attractive"]
    assert found["attractive"][12] == {"count": 3, "average": pytest.approx(0.25 / 3), "typical": 0.1,
                                       "ahead": pytest.approx(2 / 3)}
