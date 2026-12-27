"""Ratios against examples worked by hand.

Costco's year to 31 August 2025 is the case used in the accounting course.
Amounts are millions of dollars from its annual report.
"""
from datetime import date

import pytest
from conftest import firm, period, steady_firm

from stocker.analysis import measures as m
from stocker.analysis.kinds import PROPERTY, REGULAR, kind

COSTCO = firm([
    period(date(2024, 9, 1), revenue=254453, cost_of_revenue=222358, net_income=7367, operating_income=9285,
           interest_expense=169, assets=69831, current_assets=34246, current_liabilities=35464, equity=23622,
           inventory=18647, long_debt=5794, short_debt=103, cash=9906, short_investments=1238, receivables=2721,
           income_tax=2373, pretax_income=9740, liabilities=46209),
    period(date(2025, 8, 31), revenue=275235, cost_of_revenue=239886, net_income=8099, operating_income=10383,
           interest_expense=154, assets=77099, current_assets=38380, current_liabilities=37108, equity=29164,
           inventory=18116, long_debt=5713, short_debt=75, cash=14161, short_investments=1123, receivables=3203,
           income_tax=2719, pretax_income=10818, liabilities=47935),
], sic=5331)


def test_costco_year_2025():
    found = m.all_measures(COSTCO)
    assert found["return_on_equity"] == pytest.approx(8099 / ((23622 + 29164) / 2))  # 30.7%, on average equity
    assert found["return_on_equity"] == pytest.approx(0.3069, abs=1e-4)
    assert found["debt_to_equity"] == pytest.approx(5788 / 29164)
    assert found["current_ratio"] == pytest.approx(1.0343, abs=1e-4)
    assert found["quick_ratio"] == pytest.approx((14161 + 1123 + 3203) / 37108)
    assert found["inventory_days"] == pytest.approx(27.97, abs=0.01)
    assert found["operating_margin"] == pytest.approx(0.03772, abs=1e-5)
    assert found["interest_cover"] == 50  # 67.4 times, shown as "50 or more"


def test_costco_dupont_multiplies_back():
    split = m.dupont(COSTCO)
    assert split["margin"] == pytest.approx(0.02943, abs=1e-5)
    assert split["turnover"] == pytest.approx(3.7465, abs=1e-4)
    assert split["borrowing"] == pytest.approx(2.7835, abs=1e-4)
    assert split["margin"] * split["turnover"] * split["borrowing"] == pytest.approx(split["return"])


def test_exam_example_receivable_days():
    """Course exam, autumn 2025: (245,000 + 220,000) / 2 over 1,155,000 / 365 is 73 days."""
    data = firm([period(date(2023, 12, 31), receivables=220000), period(date(2024, 12, 31), receivables=245000,
                                                                       revenue=1155000)])
    assert m.receivable_days(data) == pytest.approx(73.47, abs=0.01)


def test_return_on_capital_by_hand():
    a = period(date(2024, 12, 31), operating_income=100, pretax_income=100, income_tax=25, equity=300, long_debt=200,
               cash=50, revenue=1000, assets=800)
    b = period(date(2025, 12, 31), operating_income=120, pretax_income=100, income_tax=25, equity=360, long_debt=200,
               cash=50, revenue=1000, assets=800)
    # Tax 25%. Spare cash is what exceeds 2% of sales: 30. Capital 470 and 530, average 500. 120 x 0.75 / 500.
    assert m.return_on_capital(firm([a, b])) == pytest.approx(0.18)


def test_growth_uses_averaged_ends():
    data = steady_firm(growth=0.08)
    assert m.growth(data, "revenue") == pytest.approx(0.08, abs=0.002)


def test_growth_from_almost_nothing_is_unknown():
    years = [period(date(2018 + i, 12, 31), net_income=v, diluted_shares=10) for i, v in enumerate(
        [0.1, 0.1, 0.1, 50, 60, 70, 80])]
    assert m.growth(firm(years), "net_income", per_share=True) is None


def test_missing_parts_give_nothing_never_a_neutral_number():
    bare = firm([period(date(2024, 12, 31), revenue=10), period(date(2025, 12, 31), revenue=12)])
    found = m.all_measures(bare)
    for name in ("return_on_equity", "interest_cover", "debt_to_equity", "current_ratio", "cash_per_profit",
                 "return_on_capital", "accruals"):
        assert name not in found


def test_interest_without_a_debt_figure_is_unknown_not_zero():
    data = steady_firm()
    for p in data.years:
        p.lines.pop("long_debt"), p.lines.pop("short_debt")
    assert "debt_to_equity" not in m.all_measures(data)


def test_negative_equity_gives_no_return_on_equity():
    data = steady_firm(equity=-100.0)
    assert "return_on_equity" not in m.all_measures(data)
    assert "debt_to_equity" not in m.all_measures(data)


def test_cash_per_profit_covers_three_years():
    years = [period(date(2023 + i, 12, 31), net_income=n, operating_cash_flow=c)
             for i, (n, c) in enumerate([(100, 50), (100, 150), (100, 160)])]
    assert m.cash_per_profit(firm(years)) == pytest.approx(1.2)


def test_free_cash_flow_counts_staff_shares():
    assert m.free_cash_flow(period(date(2025, 12, 31), operating_cash_flow=100, capex=30, stock_pay=10)) == 60


def test_share_growth_uses_dates_when_a_year_is_missing():
    years = [period(date(y, 12, 31), diluted_shares=s) for y, s in ((2021, 100), (2023, 110), (2025, 121))]
    assert m.share_growth(firm(years)) == pytest.approx(1.21 ** 0.25 - 1, abs=1e-4)


def trust(**latest):
    base = dict(net_income=40.0, depreciation=60.0, operating_cash_flow=100.0, revenue=200.0, assets=1000.0,
                dividends=70.0, long_debt=300.0, interest_expense=10.0, operating_income=50.0, income_tax=0.0,
                equity=600.0)
    return firm([period(date(2023 + i, 12, 31), **{**base, **(latest if i == 2 else {})}) for i in range(3)], sic=6798)


def test_property_trust_cash_earnings():
    data = trust(property_sale_gains=15.0, property_impairment=5.0)
    assert kind(data) == PROPERTY
    assert m.funds_from_operations(data.latest) == pytest.approx(40 + 60 + 5 - 15)
    found = m.all_measures(data)
    assert found["payout"] == pytest.approx(70 / 90)
    assert found["cash_per_ffo"] == pytest.approx(100 / 90)


def test_property_trust_gain_without_cash_does_not_count():
    data = trust(net_income=500.0)
    assert m.funds_from_operations(data.latest) == pytest.approx(110)  # 1.1 times the cash that came in


def test_company_that_pays_full_tax_is_no_trust():
    data = trust()
    for p in data.years:
        p.lines["income_tax"] = 15.0
    assert kind(data) == REGULAR
