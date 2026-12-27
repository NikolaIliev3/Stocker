"""Every ratio Stocker uses, as small functions of the company figures.

Ratios that set a year's result against the balance sheet use the average of
the opening and closing balance, as taught in financial accounting. A ratio
whose parts are missing is None. It is never replaced with a neutral number.
"""
from __future__ import annotations

from statistics import mean, pstdev

from ..financials import Financials, Period, liquid_funds, total_debt
from .kinds import BANK, INSURER, PROPERTY, has_lending_arm, kind

TAX_RATE = 0.21  # US federal rate, used when a company's own rate makes no sense.


def ratio(top: float | None, bottom: float | None) -> float | None:
    if top is None or bottom is None or bottom <= 0:
        return None
    return top / bottom


def tax_rate(period: Period) -> float:
    paid, profit = period.get("income_tax"), period.get("pretax_income")
    if paid is None or not profit or profit <= 0:
        return TAX_RATE
    return min(0.35, max(0.10, paid / profit))


def invested_capital(period: Period | None) -> float | None:
    """What owners and lenders put in, less cash the business does not need."""
    debt, funds = total_debt(period), liquid_funds(period)
    if period is None or debt is None or period.get("equity") is None:
        return None
    revenue = period.get("revenue") or 0.0
    spare = max(0.0, (funds or 0.0) - 0.02 * revenue)
    capital = period.get("equity") + debt - spare
    # Buybacks can push book equity near zero, which would make any return look
    # endless. A tenth of total assets is the least any business runs on.
    floor = 0.1 * (period.get("assets") or 0.0)
    return max(capital, floor) if floor else (capital if capital > 0 else None)


def after_tax_profit(period: Period) -> float | None:
    income = period.get("operating_income")
    return None if income is None else income * (1 - tax_rate(period))


def return_on_capital(data: Financials) -> float | None:
    if not data.latest or not data.year_ago:
        return None
    now, before = invested_capital(data.latest), invested_capital(data.year_ago)
    profit = after_tax_profit(data.latest)
    if None in (now, before, profit):
        return None
    return ratio(profit, (now + before) / 2)


def return_on_equity(data: Financials) -> float | None:
    return ratio(data.line("net_income"), data.average("common_equity"))


def dupont(data: Financials) -> dict[str, float] | None:
    """Return on equity split into margin, asset turnover and borrowing."""
    income, revenue = data.line("net_income"), data.line("revenue")
    assets, equity = data.average("assets"), data.average("common_equity")
    if None in (income, revenue, assets, equity) or min(revenue, assets, equity) <= 0:
        return None
    return {"margin": income / revenue, "turnover": revenue / assets, "borrowing": assets / equity,
            "return": income / equity}


def owners_interest(data: Financials) -> float:
    """Interest still to be taken from operating profit."""
    interest = max(0.0, data.line("interest_expense") or 0.0)
    income, before_tax = data.line("operating_income"), data.line("pretax_income")
    if has_lending_arm(data) and income is not None and before_tax is not None:
        return min(interest, max(0.0, income - before_tax))
    return interest


def interest_cover(data: Financials) -> float | None:
    interest, income = data.line("interest_expense"), data.line("operating_income")
    if income is None or has_lending_arm(data):
        return None
    if interest is None or interest <= 0:
        # No interest line. Only call that safe when there is no debt either.
        return 50.0 if total_debt(data.latest) == 0 else None
    return max(-5.0, min(50.0, income / interest))


def net_debt(period: Period | None) -> float | None:
    debt, funds = total_debt(period), liquid_funds(period)
    if debt is None or funds is None:
        return None
    return debt - funds


def free_cash_flow(period: Period) -> float | None:
    """Cash left after running and maintaining the business, counting staff
    shares as the cost they are to owners."""
    cash, spent = period.get("operating_cash_flow"), period.get("capex")
    if cash is None or spent is None:
        return None
    return cash - spent - (period.get("stock_pay") or 0.0)


def cash_per_profit(data: Financials, years: int = 3) -> float | None:
    """Operating cash for each unit of profit, over three years so one odd
    year does not decide."""
    rows = [(p.get("operating_cash_flow"), p.get("net_income")) for p in data.years[-years:]]
    if data.latest is not None and (not data.years or data.latest is not data.years[-1]):
        rows = rows[1:] + [(data.line("operating_cash_flow"), data.line("net_income"))]
    if len(rows) < 2 or any(a is None or b is None for a, b in rows):
        return None
    return ratio(sum(a for a, _ in rows), sum(b for _, b in rows))


def accruals(data: Financials) -> float | None:
    """Profit not backed by cash, against average assets. High is a warning."""
    income, cash, assets = data.line("net_income"), data.line("operating_cash_flow"), data.average("assets")
    if None in (income, cash) or not assets:
        return None
    return (income - cash) / assets


def _days(balance: str, flow: str, data: Financials, back: int) -> float | None:
    """Days of ``flow`` tied up in ``balance`` for the year ``back`` years ago."""
    if len(data.years) < back + 2:
        return None
    year, before = data.years[-1 - back], data.years[-2 - back]
    a, b, total = year.get(balance), before.get(balance), year.get(flow)
    if a is None or b is None:
        return None
    share = ratio((a + b) / 2, total)
    return None if share is None else share * 365


def receivable_days(data: Financials, back: int = 0) -> float | None:
    return _days("receivables", "revenue", data, back)


def inventory_days(data: Financials, back: int = 0) -> float | None:
    return _days("inventory", "cost_of_revenue", data, back)


def _change(now: float | None, then: float | None) -> float | None:
    return None if now is None or not then else now / then - 1


# Profit that starts next to nothing makes any later profit look like enormous growth.
SMALL_BASE = 20


def growth(data: Financials, line: str, years: int = 5, per_share: bool = False,
           splits=None) -> float | None:
    """Yearly growth between averaged end points, so one unusual year at
    either end cannot create or hide growth. Per share when every share count
    is known, otherwise for the whole company."""
    per_share = per_share and all(split_shares(p, splits) for p in data.years[-(years + 1):])
    rows = []
    for period in data.years[-(years + 1):]:
        value = free_cash_flow(period) if line == "free_cash_flow" else period.get(line)
        if value is None:
            return None
        if per_share:
            value /= split_shares(period, splits)
        rows.append((period.end, value))
    if len(rows) < 4:
        return None
    width = 2 if len(rows) >= 5 else 1
    first, last = mean(v for _, v in rows[:width]), mean(v for _, v in rows[-width:])
    span = (rows[-1][0] - rows[0][0]).days / 365.25 - (width - 1)
    if first <= 0 or last <= 0 or span <= 0:
        return None
    if line != "revenue" and last > SMALL_BASE * first:
        return None
    return (last / first) ** (1 / span) - 1


def split_shares(period: Period, splits=None) -> float | None:
    """Average shares of a year in today's count."""
    shares = period.get("diluted_shares")
    if not shares:
        return None
    origin = period.origins.get("diluted_shares")
    basis = (origin.filed if origin and origin.filed else period.filed)
    return shares * (splits(basis) if splits else 1.0)


def share_growth(data: Financials, splits=None, years: int = 3) -> float | None:
    """Yearly change in the number of shares. Positive means owners are diluted."""
    periods = data.years[-(years + 1):]
    rows = [split_shares(p, splits) for p in periods]
    if len(rows) < 3 or not all(rows):
        return None
    passed = (periods[-1].end - periods[0].end).days / 365.25  # A year can be missing in between.
    return (rows[-1] / rows[0]) ** (1 / passed) - 1


def margin_steadiness(data: Financials) -> float | None:
    """Spread of the operating margin over up to eight years. Low is steady."""
    margins = [ratio(p.get("operating_income"), p.get("revenue")) for p in data.years[-8:]]
    margins = [m for m in margins if m is not None]
    return pstdev(margins) if len(margins) >= 4 else None


def _reported_funds(period: Period) -> float | None:
    income, wear = period.get("net_income"), period.get("depreciation")
    if income is None or wear is None:
        return None
    return income + wear + (period.get("property_impairment") or 0.0) - (period.get("property_sale_gains") or 0.0)


def funds_from_operations(period: Period) -> float | None:
    """Property trusts: profit before the paper cost of buildings ageing or being
    written down, and without gains from selling them. Other gains hide in
    there too, so the cash that came in sets the upper limit."""
    funds, cash = _reported_funds(period), period.get("operating_cash_flow")
    return funds if funds is None or cash is None else min(funds, max(0.0, 1.1 * cash))


def runway_years(data: Financials) -> float | None:
    """How long the cash lasts at the present rate of spending."""
    funds = liquid_funds(data.latest)
    cash, spent = data.line("operating_cash_flow"), data.line("capex") or 0.0
    if funds is None or cash is None:
        return None
    burn = -(cash - spent)
    return None if burn <= 0 else funds / burn


def all_measures(data: Financials, splits=None) -> dict[str, float]:
    """The price-free ratios of one company. Missing ones are left out."""
    group = kind(data)
    latest = data.latest
    found: dict[str, float | None] = {
        "return_on_equity": return_on_equity(data),
        "sales_growth": growth(data, "revenue"),
        "share_growth": share_growth(data, splits),
        "profit_growth": growth(data, "net_income", per_share=True, splits=splits),
    }
    if group in (BANK, INSURER):
        found["return_on_assets"] = ratio(data.line("net_income"), data.average("assets"))
        found["equity_to_assets"] = ratio(latest.get("equity"), latest.get("assets"))
        if group == BANK:
            found["deposit_share"] = ratio(latest.get("deposits"), latest.get("liabilities"))
        found["book_growth"] = _book_growth(data, splits)
        incomes = [v for _, v in data.series("net_income")[-8:]]
        if len(incomes) >= 5 and mean(incomes) > 0:
            found["profit_steadiness"] = pstdev(incomes) / mean(incomes)
    else:
        found.update({
            "interest_cover": interest_cover(data),
            "debt_to_equity": None if has_lending_arm(data) else ratio(total_debt(latest), latest.get("equity")),
            "debt_to_assets": ratio(total_debt(latest), latest.get("assets")),
            "cash_per_profit": cash_per_profit(data),
            "accruals": accruals(data),
            "goodwill_share": ratio((latest.get("goodwill") or 0) + (latest.get("intangibles") or 0),
                                    latest.get("assets")),
        })
        if group == PROPERTY:
            ffo = funds_from_operations(latest)
            found["ffo_to_assets"] = ratio(ffo, data.average("assets"))
            found["ffo_margin"] = ratio(ffo, latest.get("revenue"))
            found["payout"] = ratio(latest.get("dividends"), ffo)
            found["cash_per_ffo"] = ratio(latest.get("operating_cash_flow"), _reported_funds(latest))
            found.pop("cash_per_profit"), found.pop("accruals")
        else:
            gross = latest.get("gross_profit")
            now, before = receivable_days(data), receivable_days(data, 2)
            stock_now, stock_before = inventory_days(data), inventory_days(data, 2)
            found.update({
                "return_on_capital": return_on_capital(data),
                "gross_profitability": ratio(gross, data.average("assets")),
                "operating_margin": ratio(latest.get("operating_income"), latest.get("revenue")),
                "margin_steadiness": margin_steadiness(data),
                "current_ratio": ratio(latest.get("current_assets"), latest.get("current_liabilities")),
                "quick_ratio": ratio(_quick(latest), latest.get("current_liabilities")),
                "cash_flow_growth": growth(data, "free_cash_flow", per_share=True, splits=splits),
                "receivable_days": now, "receivable_days_change": _change(now, before),
                "inventory_days": stock_now, "inventory_days_change": _change(stock_now, stock_before),
                "runway": runway_years(data),
            })
    return {name: value for name, value in found.items() if value is not None}


def _quick(period: Period) -> float | None:
    funds, owed = liquid_funds(period), period.get("receivables")
    return None if funds is None else funds + (owed or 0.0)


def _book_growth(data: Financials, splits=None) -> float | None:
    rows = []
    counted = all(split_shares(p, splits) for p in data.years[-6:])
    for period in data.years[-6:]:
        shares, equity = split_shares(period, splits) if counted else 1.0, period.get("common_equity")
        if not equity or equity <= 0:
            return None
        rows.append(equity / shares)
    return (rows[-1] / rows[0]) ** (1 / (len(rows) - 1)) - 1 if len(rows) >= 4 else None
