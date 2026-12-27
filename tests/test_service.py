"""Pages built from stand-in sources, with each source switched off in turn."""
from datetime import date

import pytest
from conftest import TODAY, prices

from stocker.errors import BadInput, SourceError
from stocker.service import clean_symbol


def buy(world, symbol="GOOD", day="2025-01-02", shares=10, **more):
    price = world.shares[symbol].close_on(date.fromisoformat(day))
    return world.service.add_transaction({"kind": "buy", "symbol": symbol, "day": day, "shares": shares, "price": price, **more})


def test_company_page_agrees_with_itself(world):
    page = world.service.company("good")
    assert page["symbol"] == "GOOD" and page["verdict"] in ("attractive", "fair", "expensive")
    limits = page["range"]
    assert limits["low"] <= limits["middle"] <= limits["high"] and limits["buy_below"] < limits["middle"]
    assert page["market_value"] == pytest.approx(page["price"] * 100)
    assert [a["question"] for a in page["answers"]] == ["business", "debts", "cash", "growth", "price"]


@pytest.mark.parametrize("source", ["prices", "statements", "economy", "DGS10", "BAA10Y"])
def test_company_without_a_needed_source_is_an_error(world, source):
    world.down = {source}
    with pytest.raises(SourceError):
        world.service.company("GOOD")


@pytest.mark.parametrize("source, note", [("quotes", "no_peer_prices")])
def test_company_without_a_helpful_source_says_so(world, source, note):
    world.down = {source}
    page = world.service.company("GOOD")
    assert page["verdict"] != "" and (note in page["notes"] or "no_peers" in page["notes"])


def test_a_missing_economic_series_is_named(world):
    world.down = {"UNRATE"}
    assert "unemployment" in world.service.economy_page()["missing"]


def test_foreign_company_without_a_market_value_is_an_error(world):
    world.figures["GOOD"].source, world.down = "yahoo", {"quotes"}
    with pytest.raises(SourceError) as caught:
        world.service.company("GOOD")
    assert caught.value.code == "no_market_value"


def test_fund_is_not_a_company(world):
    world.shares["SPY"].kind = "ETF"
    with pytest.raises(BadInput):
        world.service.company("SPY")


def test_one_broken_company_does_not_hide_the_rest(world, monkeypatch):
    real = world.service._analyse
    monkeypatch.setattr(world.service, "_analyse", lambda s, f: 1 / 0 if s == "BIG" else real(s, f))
    world.service.watch("GOOD", True)
    world.service.watch("BIG", True)
    found = {c["symbol"]: c for c in world.service.companies()}
    assert found["BIG"]["error"]["code"] == "failed" and found["GOOD"]["verdict"]


# Portfolio ------------------------------------------------------------------------------

def test_purchase_brings_its_own_cash_and_leaves_with_it(world):
    number = buy(world)
    page = world.service.portfolio()
    price = world.shares["GOOD"].close_on(date(2025, 1, 2))
    assert page["cash"] == pytest.approx(0) and page["paid_in"] == pytest.approx(10 * price)
    assert page["total"] == pytest.approx(10 * world.shares["GOOD"].price)
    assert page["yearly"] == pytest.approx(0.07, abs=0.002) and page["fund_yearly"] == pytest.approx(0.07, abs=0.003)
    assert page["holdings"][0]["advice"]["action"] in ("keep", "add")
    world.service.delete_transaction(number)
    assert world.store.transactions() == []


def test_total_is_not_shown_when_a_price_is_missing(world):
    buy(world)
    buy(world, "BIG")
    del world.shares["BIG"]
    page = world.service.portfolio()
    assert page["unpriced"] == ["BIG"] and page["total"] is None and page["yearly"] is None and page["fund"] is None


@pytest.mark.parametrize("entry, field", [
    ({"kind": "gift"}, "kind"), ({"kind": "buy", "day": "2027-01-01"}, "day"), ({"kind": "buy", "day": "yesterday"}, "day"),
    ({"kind": "buy", "shares": "0"}, "shares"), ({"kind": "buy", "shares": "-1"}, "shares"),
    ({"kind": "buy", "shares": "nan"}, "shares"), ({"kind": "buy", "shares": "inf"}, "shares"),
    ({"kind": "buy", "price": ""}, "price"), ({"kind": "buy", "fee": "x"}, "fee"),
    ({"kind": "deposit", "amount": "-5"}, "amount"), ({"kind": "deposit", "amount": "5", "currency": "BGN"}, "currency"),
])
def test_bad_entries_name_the_field(world, entry, field):
    with pytest.raises(BadInput) as caught:
        world.service.add_transaction({"symbol": "GOOD", "day": "2025-01-02", "shares": "1", "price": "13", **entry})
    assert caught.value.params["field"] == field and world.store.transactions() == []


def test_comma_as_decimal_mark(world):
    world.service.add_transaction({"kind": "deposit", "day": "2025-01-02", "amount": "12,50", "currency": "EUR"})
    assert world.service.portfolio()["cash"] == pytest.approx(12.5 * 1.1)


def test_typing_slip_in_the_price_is_questioned_once(world):
    entry = {"kind": "buy", "symbol": "GOOD", "day": "2025-01-02", "shares": "1", "price": "1300"}
    with pytest.raises(BadInput) as caught:
        world.service.add_transaction(entry)
    assert caught.value.code == "price_unlikely"
    assert world.service.add_transaction({**entry, "confirmed": True})


def test_price_before_a_split_is_not_questioned(world):
    world.shares["GOOD"] = prices("GOOD", first=7, splits=[(date(2026, 1, 5), 10.0)])
    world.service.add_transaction({"kind": "buy", "symbol": "GOOD", "day": "2025-01-02", "shares": "1", "price": "138"})
    assert world.service._book()[0].positions["GOOD"].shares == 10


def test_sale_and_withdrawal_have_limits(world):
    buy(world)
    with pytest.raises(BadInput) as caught:
        world.service.add_transaction({"kind": "sell", "symbol": "GOOD", "day": "2025-06-02", "shares": "11", "price": "14"})
    assert caught.value.code == "sell_too_many"
    with pytest.raises(BadInput) as caught:
        world.service.add_transaction({"kind": "withdrawal", "day": "2025-06-02", "amount": "5"})
    assert caught.value.code == "not_enough_cash"


def test_purchase_whose_shares_were_sold_cannot_be_deleted(world):
    number = buy(world)
    world.service.add_transaction({"kind": "sell", "symbol": "GOOD", "day": "2025-06-02", "shares": "5", "price": "14"})
    with pytest.raises(BadInput):
        world.service.delete_transaction(number)
    assert len(world.store.transactions()) == 3


# Alerts and record ---------------------------------------------------------------------------

def test_alerts_come_once_and_again_with_new_results(world):
    from datetime import timedelta
    world.service.watch("GOOD", True)
    first = world.service.check_alerts()
    assert world.service.check_alerts() == 0
    data = world.figures["GOOD"]
    data.latest = type(data.latest)(data.latest.end + timedelta(days=91), TODAY, dict(data.latest.lines))
    world.service._made.clear()
    world.service.check_alerts()
    kinds = [r["kind"] for r in world.store.rows("SELECT kind FROM alerts")]
    assert kinds.count("results") == 1 and len(kinds) == 2 * first + 1


def test_broken_case_is_told_to_the_owner(world):
    buy(world)
    for data in [world.figures["GOOD"]]:
        for p in [*data.years, data.latest]:
            p.lines.update(equity=-500.0, net_income=-100.0, operating_income=-80.0, pretax_income=-100.0)
    world.service.check_alerts()
    rows = world.store.rows("SELECT kind, params FROM alerts")
    assert "case_broken" in [r["kind"] for r in rows]


def test_rating_is_kept_once_a_month(world):
    world.service.company("GOOD")
    world.service.company("GOOD", fresh=True)
    assert len(world.store.rows("SELECT 1 FROM ratings")) == 1
    page = world.service.track_record()
    assert page["ratings"][0]["symbol"] == "GOOD" and page["ratings"][0]["outcomes"] == {}


@pytest.mark.parametrize("text", ["", "   ", "A" * 16, "A/B", "../x", "<b>", None])
def test_bad_symbols(text):
    with pytest.raises(BadInput):
        clean_symbol(text)


def test_share_classes():
    assert (clean_symbol("brk.b"), clean_symbol("bnp.pa"), clean_symbol("HSBA.L")) == ("BRK-B", "BNP.PA", "HSBA.L")
