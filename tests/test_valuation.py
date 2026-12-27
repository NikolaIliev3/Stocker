"""The value range, against sums that can be checked by hand."""
from datetime import date

import pytest
from conftest import firm, period, prices, steady_firm

from stocker.analysis import valuation as v
from stocker.analysis.kinds import BANK, INSURER, PROPERTY, REGULAR, UNPROFITABLE, kind

RATES = v.Rates(0.04, 0.02)
DAY = date(2026, 6, 30)


def test_no_growth_company_is_worth_profit_over_rate():
    # With no growth nothing is held back: 100 of sales, 20% margin, 25% tax is 15 a year for ever.
    # At 10% that is 150, whatever the ten-year split.
    assert v.project(100, 0.20, 0.25, 0.0, 0.10, 0.10, 0.0) == pytest.approx(150)


def test_project_by_hand_for_one_growing_year(monkeypatch):
    monkeypatch.setattr(v, "YEARS", 4)
    # Growth 6% for three years, then 3%. Return on new money 12%, then rate + 2%.
    rate, tax, margin, sales, total = 0.09, 0.21, 0.25, 1000.0, 0.0
    for year, (speed, earned) in enumerate([(.06, .12), (.06, .12), (.06, .12), (.03, .11)], 1):
        sales *= 1 + speed
        total += sales * margin * (1 - tax) * (1 - speed / earned) / (1 + rate) ** year
    total += sales * 1.03 * margin * (1 - tax) * (1 - .03 / .11) / (rate - .03) / (1 + rate) ** 4
    assert v.project(1000, 0.25, 0.21, 0.06, 0.09, 0.12, 0.03) == pytest.approx(total)


def test_growth_without_return_adds_nothing():
    """Growth paid for with money that earns only the asked-for rate makes no one richer."""
    slow = v.project(100, 0.2, 0.25, 0.01, 0.10, 0.10, 0.0)
    fast = v.project(100, 0.2, 0.25, 0.08, 0.10, 0.10, 0.0)
    assert fast == pytest.approx(slow, rel=0.06)


def test_owner_return():
    assert v.owner_return(RATES, 1.2) == pytest.approx(0.04 + 1.2 * 0.045)
    assert v.owner_return(v.Rates(0.04, 0.035), 1.0) == pytest.approx(0.04 + 0.045 + 0.005)


def test_blended_rate():
    data = steady_firm(long_debt=200.0, short_debt=50.0, income_tax=20.0, pretax_income=100.0)
    # Debt 250 beside 750 of market value: 0.75 x 8.5% + 0.25 x 6% x (1 - 20%).
    assert v.blended_rate(data, 750, RATES, 1.0) == pytest.approx(0.75 * 0.085 + 0.25 * 0.06 * 0.8)


def test_beta_of_the_market_is_one_and_short_records_say_one():
    market = prices(wave=0.05)
    assert v.beta(market, market) == pytest.approx(1.0)
    assert v.beta(prices(start=date(2026, 1, 1)), market) == 1.0


def test_quartiles():
    assert v.quartiles([1, 2, 3, 4, 5]) == (2, 3, 4)


def test_book_view_pays_book_value_for_a_fair_return():
    data = steady_firm(sic=6021, deposits=500.0, equity=1000.0, net_income=lambda now: 90.0)
    assert kind(data) == BANK
    assert v.book_view(data, 0.09).middle == pytest.approx(1000)


def test_estimate_and_margin():
    data = steady_firm()
    market = prices("SPY", wave=0.02)
    found = v.estimate(data, 2000.0, 20.0, prices(first=10, wave=0.02), market, RATES, [15.0] * 9, 0.05)
    assert [x.name for x in found.views] == ["cash_flows", "history", "industry"]
    assert found.low < found.buy_below < found.middle < found.high
    assert 0.15 <= found.margin <= 0.40
    industry = found.views[2]
    margins, sales = 0.2, data.latest.get("revenue")
    assert industry.middle == pytest.approx(15 * (sales * margins * 0.95) * 0.79)


def test_growth_in_price_turns_back_into_the_price():
    data = steady_firm()
    rate = 0.085
    worth = v.cash_flow_view(data, rate, RATES, 0.07).middle
    assert v.growth_in_price(data, worth, rate, RATES) == pytest.approx(0.07, abs=1e-6)


def test_one_view_alone_is_no_estimate():
    data = steady_firm(count=2)
    assert v.estimate(data, 2000.0, 20.0, prices(first=10), prices(), RATES, [], None) is None


def test_one_time_gain_does_not_become_the_margin():
    data = steady_firm()
    last = data.years[-1]
    last.lines["operating_income"] = last.lines["revenue"] * 0.8
    low, middle, high = v._margins(data)
    assert middle < 0.22


def test_growth_bought_with_new_shares_does_not_count():
    plain, bought = steady_firm(growth=0.15), steady_firm(growth=0.15)
    for i, p in enumerate(bought.years):
        p.lines["diluted_shares"] = 100 * 1.13 ** i
    assert v.expected_growth(bought, 0.05) < v.expected_growth(plain, 0.05) - 0.05


def test_past_multiples_follow_splits():
    data = steady_firm(growth=0.0)
    flat = prices(first=20, yearly=0.0)
    split = prices(first=20, yearly=0.0, splits=[(date(2022, 6, 1), 2.0)])
    for p in data.years:  # Reported in shares of that time, half as many before the split.
        p.lines["diluted_shares"] = 50.0 if p.filed < date(2022, 6, 1) else 100.0
    before = v.past_multiples(steady_firm(growth=0.0), flat, 2000, 20)
    assert v.past_multiples(data, split, 2000, 20) == pytest.approx(before)
    assert before[0] == pytest.approx(2000 / ((200 - 10) * 0.79))


def test_kinds():
    assert kind(steady_firm()) == REGULAR
    assert kind(steady_firm(sic=6331)) == INSURER
    assert kind(steady_firm(sic=6324)) == REGULAR  # Health insurers are run like service companies.
    assert kind(steady_firm(sic=6798, income_tax=0.0, depreciation=60.0)) == PROPERTY
    assert kind(steady_firm(sic=6798, income_tax=0.0, depreciation=0.0)) == BANK  # A mortgage trust.
    assert kind(steady_firm(net_income=-10.0, operating_income=-10.0)) == UNPROFITABLE


def test_unprofitable_company_gets_no_range():
    data = steady_firm(net_income=-10.0, operating_income=-10.0)
    assert v.estimate(data, 2000.0, 20.0, prices(), prices(), RATES, [15.0] * 9, 0.05) is None


def test_net_cash_adds_to_value():
    poor, rich = steady_firm(), steady_firm(cash=lambda now: now * 0.6)
    a = v.cash_flow_view(poor, 0.08, RATES, 0.05).middle
    b = v.cash_flow_view(rich, 0.08, RATES, 0.05).middle
    assert b > a


def test_view_by_hand_subtracts_debt():
    data = firm([period(date(2024, 12, 31), revenue=100, operating_income=20, equity=100, long_debt=50, cash=2, assets=200,
                        pretax_income=20, income_tax=4.2, liabilities=100),
                 period(date(2025, 12, 31), revenue=100, operating_income=20, equity=100, long_debt=50, cash=2, assets=200,
                        pretax_income=20, income_tax=4.2, liabilities=100)])
    found = v.cash_flow_view(data, 0.10, RATES, 0.0)
    whole = v.project(100, 0.2, 0.21, 0.0, 0.10, 15.8 / 150, 0.03)
    assert found.middle == pytest.approx(whole - 48)
