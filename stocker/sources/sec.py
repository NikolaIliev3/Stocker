"""Company filings from the SEC (EDGAR), the official record for US companies.

``build`` turns the raw facts into Financials *as they were known on a date*:
only facts filed on or before that date count, and a figure restated later uses
the newest version available then. The same code serves today's page and tests
on the past.
"""
from __future__ import annotations

import html
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, timedelta

from ..errors import NotFound, SourceError
from ..financials import Financials, Origin, Period, tidy_name
from ..net import Reply, Source

log = logging.getLogger(__name__)

# Company figures (data.sec.gov) need no personal details. Report documents and
# the company list (www.sec.gov) are refused unless the request carries a contact
# email, so those use the address the user chose to enter in Settings, if any.
AGENT = "Stocker desktop app"
_source: Source | None = None
_documents: Source | None = None

DAY = 86400


def source() -> Source:
    global _source
    if _source is None:
        _source = Source("SEC", AGENT, per_second=6)
    return _source


def set_contact(email: str | None) -> None:
    global _documents
    _documents = Source("SEC", f"Stocker {email.strip()}", per_second=4) if email and email.strip() else None


def documents() -> Source:
    if _documents is None:
        raise SourceError("sec_contact_needed", "no contact email in Settings", source="SEC")
    return _documents


# For each line: groups of tags, best group first. Inside a group the largest
# value wins, because the smaller ones are parts of the same total.
TAGS: dict[str, list[list[str]]] = {
    "revenue": [
        ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
         "RevenuesNetOfInterestExpense"],
        ["RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet",
         "SalesRevenueServicesNet", "RealEstateRevenueNet", "OperatingLeasesIncomeStatementLeaseRevenue",
         "HealthCareOrganizationRevenue", "RegulatedAndUnregulatedOperatingRevenue"],
    ],
    "cost_of_revenue": [["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"]],
    "gross_profit": [["GrossProfit"]],
    "operating_income": [["OperatingIncomeLoss"]],
    "all_costs": [["CostsAndExpenses"]],
    "pretax_income": [
        ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"],
        ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
        ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic"],
    ],
    "income_tax": [["IncomeTaxExpenseBenefit"]],
    "net_income": [["NetIncomeLoss"], ["NetIncomeLossAvailableToCommonStockholdersBasic"], ["ProfitLoss"]],
    # Profit after the dividend of preferred shares. It replaces net_income and is not kept.
    "common_income": [["NetIncomeLossAvailableToCommonStockholdersBasic"]],
    "interest_expense": [
        ["InterestExpense"], ["InterestExpenseNonoperating"], ["InterestAndDebtExpense"],
        ["InterestExpenseDebt"], ["InterestExpenseOperating"], ["InterestPaidNet"], ["InterestPaid"],
    ],
    "operating_cash_flow": [
        ["NetCashProvidedByUsedInOperatingActivities"],
        ["NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    ],
    "capex": [
        ["PaymentsToAcquirePropertyPlantAndEquipment"], ["PaymentsToAcquireProductiveAssets"],
        ["PaymentsToAcquireOtherPropertyPlantAndEquipment"],
        ["PaymentsForCapitalImprovements"],
    ],
    "software": [["PaymentsToDevelopSoftware", "PaymentsForSoftware", "PaymentsToAcquireSoftware"]],
    "depreciation": [
        ["DepreciationDepletionAndAmortization"], ["DepreciationAmortizationAndAccretionNet"],
        ["DepreciationAndAmortization"], ["Depreciation"],
    ],
    "stock_pay": [["ShareBasedCompensation"], ["AllocatedShareBasedCompensationExpense"]],
    "dividends": [["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"], ["PaymentsOfOrdinaryDividends"],
                  ["DividendsCash"], ["DividendsCommonStockCash"], ["DividendsCommonStock"],
                  ["PaymentsOfCapitalDistribution"]],
    "buybacks": [["PaymentsForRepurchaseOfCommonStock"]],
    "property_sale_gains": [
        ["GainLossOnSaleOfProperties"], ["GainsLossesOnSalesOfInvestmentRealEstate"],
        ["GainLossOnSaleOfPropertyPlantEquipment"],
    ],
    "property_impairment": [["ImpairmentOfRealEstate"], ["AssetImpairmentCharges"],
                            ["ImpairmentOfLongLivedAssetsHeldForUse"]],
    "net_interest_income": [["InterestIncomeExpenseNet"]],
    "other_bank_income": [["NoninterestIncome"]],
    "loan_loss_provision": [["ProvisionForLoanLeaseAndOtherLosses"], ["ProvisionForLoanAndLeaseLosses"],
                            ["FinancingReceivableCreditLossExpenseReversal"]],
    "diluted_shares": [["WeightedAverageNumberOfDilutedSharesOutstanding"],
                       ["WeightedAverageNumberOfShareOutstandingBasicAndDiluted"],
                       ["WeightedAverageNumberOfSharesOutstandingBasic"]],
    "assets": [["Assets"]],
    "current_assets": [["AssetsCurrent"]],
    "liabilities": [["Liabilities"]],
    "current_liabilities": [["LiabilitiesCurrent"]],
    "equity": [["StockholdersEquity"],
               ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]],
    "cash": [["CashAndCashEquivalentsAtCarryingValue"], ["CashAndDueFromBanks"], ["Cash"],
             ["CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"]],
    "short_investments": [["ShortTermInvestments", "MarketableSecuritiesCurrent",
                           "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
                           "AvailableForSaleSecuritiesCurrent"]],
    "long_investments": [["MarketableSecuritiesNoncurrent",
                          "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent"]],
    "long_debt": [["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"],
                  ["LongTermDebt"], ["SeniorNotes", "UnsecuredDebt", "SecuredDebt", "NotesPayable",
                                     "LongTermNotesPayable", "SeniorLongTermNotes", "LongTermLineOfCredit"]],
    "short_debt": [["DebtCurrent"], ["LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"],
                   ["ShortTermBorrowings"], ["CommercialPaper"]],
    "receivables": [["AccountsReceivableNetCurrent"], ["ReceivablesNetCurrent"],
                    ["AccountsAndOtherReceivablesNetCurrent"]],
    "inventory": [["InventoryNet"], ["InventoryFinishedGoodsNetOfReserves", "InventoryFinishedGoods"],
                  ["RetailRelatedInventoryMerchandise"]],
    "goodwill": [["Goodwill"]],
    "intangibles": [["IntangibleAssetsNetExcludingGoodwill"], ["FiniteLivedIntangibleAssetsNet"]],
    "deposits": [["Deposits"]],
    "preferred_stock": [["PreferredStockValue", "PreferredStockValueOutstanding",
                         "PreferredStockIncludingAdditionalPaidInCapitalNetOfDiscount",
                         "PreferredStockIncludingAdditionalPaidInCapital"]],
}
BALANCE_LINES = {
    "assets", "current_assets", "liabilities", "current_liabilities", "equity", "cash",
    "short_investments", "long_investments", "long_debt", "short_debt", "receivables", "inventory", "goodwill",
    "intangibles", "deposits", "preferred_stock",
}
# Helpers for the lines above, taken out again once they are used.
HELPERS = ("common_income", "software", "other_bank_income", "all_costs")
# Money paid out and shares counted. Some reports give them with a minus by mistake.
NEVER_NEGATIVE = {"interest_expense", "dividends", "capex", "buybacks", "diluted_shares", "software"}
# These two are separate borrowings, so they are added, not replaced.
SHORT_DEBT_PARTS = ("ShortTermBorrowings", "CommercialPaper")
REPORT_FORMS = ("10-K", "10-Q", "20-F", "40-F", "8-K", "6-K")
ANNUAL_FORMS = ("10-K", "10-KT", "20-F", "40-F")


@dataclass(frozen=True)
class Fact:
    start: date | None
    end: date
    value: float
    filed: date
    form: str
    accession: str
    tag: str

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1 if self.start else 0


def _facts_for(raw: dict, tag: str, unit: str, as_of: date) -> list[Fact]:
    concept = raw.get("facts", {}).get("us-gaap", {}).get(tag)
    if not concept:
        return []
    rows = concept.get("units", {}).get(unit, [])
    newest: dict[tuple, Fact] = {}
    for row in rows:
        filed = date.fromisoformat(row["filed"])
        # Proxy statements repeat profits too, sometimes in thousands by mistake.
        if filed > as_of or row.get("val") is None or not row.get("form", "").startswith(REPORT_FORMS):
            continue
        start = date.fromisoformat(row["start"]) if row.get("start") else None
        end = date.fromisoformat(row["end"])
        fact = Fact(start, end, float(row["val"]), filed, row.get("form", ""), row.get("accn", ""), tag)
        held = newest.get((start, end))
        # A full year in an annual report is not replaced by a quarterly report. Those are often mislabelled.
        if held and fact.days >= 340 and held.form.startswith(ANNUAL_FORMS) and not fact.form.startswith(ANNUAL_FORMS):
            continue
        if held is None or fact.filed >= held.filed:
            newest[(start, end)] = fact
    return list(newest.values())


class Ledger:
    """All facts of one company known on a date, looked up by line and period."""

    def __init__(self, raw: dict, as_of: date):
        self.flows: dict[str, list[list[Fact]]] = {}
        self.balances: dict[str, list[list[Fact]]] = {}
        self.parts: list[Fact] = []
        for line, groups in TAGS.items():
            unit = "shares" if line == "diluted_shares" else "USD"
            found = []
            for group in groups:
                facts = [f for tag in group for f in _facts_for(raw, tag, unit, as_of)]
                if line in BALANCE_LINES:
                    facts = [f for f in facts if f.start is None]
                else:
                    facts = [f for f in facts if f.start is not None]
                if line in NEVER_NEGATIVE:
                    facts = [replace(f, value=abs(f.value)) for f in facts]
                found.append(facts)
            (self.balances if line in BALANCE_LINES else self.flows)[line] = found
        self.per_share = [f for tag in ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted")
                          for f in _facts_for(raw, tag, "USD/shares", as_of) if f.start is not None]
        self.debts = {tag: [f for f in _facts_for(raw, tag, "USD", as_of) if f.start is None]
                      for tag in ("SecuredDebt", "UnsecuredDebt")}
        self.whole_equity, self.minority = ([f for f in _facts_for(raw, tag, "USD", as_of) if f.start is None] for tag in (
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "MinorityInterest"))
        for tag in SHORT_DEBT_PARTS:
            self.parts += [f for f in _facts_for(raw, tag, "USD", as_of) if f.start is None]

    def flow(self, line: str, end: date, low: int, high: int, start: date | None = None) -> Fact | None:
        """The amount for a period of ``low``-``high`` days finishing at ``end``."""
        for facts in self.flows[line]:
            hits = [f for f in facts if abs((f.end - end).days) <= 6 and low <= f.days <= high
                    and (start is None or abs((f.start - start).days) <= 10)]
            if hits:
                # A quarterly report that repeats a full year is often mislabelled, so an annual one comes first.
                annual = [f for f in hits if f.form.startswith(ANNUAL_FORMS)] if low >= 340 else []
                return max(annual or hits, key=lambda f: f.value if line == "revenue" else (f.filed, f.value))
        return None

    def balance(self, line: str, end: date) -> Fact | None:
        for facts in self.balances[line]:
            hits = [f for f in facts if abs((f.end - end).days) <= 6]
            if hits:
                return max(hits, key=lambda f: (f.filed, f.value) if line != "short_investments" else (f.value, f.filed))
        return None

    def year_ends(self) -> list[date]:
        ends: set[date] = set()
        for line in ("net_income", "revenue", "operating_cash_flow", "pretax_income"):
            for facts in self.flows[line]:
                ends |= {f.end for f in facts if 340 <= f.days <= 385 and f.form.startswith(ANNUAL_FORMS)}
        merged: list[date] = []
        for end in sorted(ends):
            if merged and (end - merged[-1]).days < 200:
                # Two candidates for one year: a changed fiscal year or a typing
                # slip in a filing. Keep the later one.
                merged[-1] = end
            else:
                merged.append(end)
        return merged

    def latest_balance_date(self) -> date | None:
        ends = [f.end for facts in self.balances["assets"] for f in facts]
        return max(ends) if ends else None


def _origin(fact: Fact) -> Origin:
    return Origin(fact.tag, fact.form, fact.accession, fact.filed)


def _owners_equity(ledger: Ledger, period: Period) -> None:
    """Leave out the part of subsidiaries that belongs to others, and undo a wrong label."""
    def at_end(facts: list[Fact]) -> Fact | None:
        hits = [f for f in facts if abs((f.end - period.end).days) <= 6]
        return max(hits, key=lambda f: f.filed) if hits else None
    whole, others, own = at_end(ledger.whole_equity), at_end(ledger.minority), period.origins.get("equity")
    if not whole or not own:
        return
    if own.tag == whole.tag and others and 0 < others.value < abs(whole.value):
        period.lines["equity"] = whole.value - others.value
    elif own.tag != whole.tag and period.lines["equity"] < 0 < whole.value and not ledger.minority:
        # Nobody else owns a part, so the two must be equal. The negative one is another item, wrongly labelled.
        period.lines["equity"], period.origins["equity"] = whole.value, _origin(whole)


def _add_balances(ledger: Ledger, period: Period) -> None:
    for line in BALANCE_LINES:
        fact = ledger.balance(line, period.end)
        if fact:
            period.lines[line] = fact.value
            period.origins[line] = _origin(fact)
    _owners_equity(ledger, period)
    # Companies that report the current part of long-term debt and separate
    # short-term borrowings owe both.
    origin = period.origins.get("short_debt")
    if origin and origin.tag.startswith("LongTermDebt"):
        for tag in SHORT_DEBT_PARTS:
            hits = [f for f in ledger.parts if f.tag == tag and abs((f.end - period.end).days) <= 6]
            if hits:
                period.lines["short_debt"] += max(hits, key=lambda f: f.filed).value
                break
    # "LongTermDebt" already includes the current part.
    origin = period.origins.get("long_debt")
    if origin and origin.tag == "LongTermDebt":
        current = ledger.balance("short_debt", period.end)
        if current and current.tag.startswith("LongTermDebt"):
            period.lines["long_debt"] = max(0.0, period.lines["long_debt"] - current.value)
    # Property trusts often report secured and unsecured borrowing side by side.
    if origin and origin.tag in ("SecuredDebt", "UnsecuredDebt", "SeniorNotes"):
        both = 0.0
        for facts in ledger.debts.values():
            hits = [f for f in facts if abs((f.end - period.end).days) <= 6]
            both += max(hits, key=lambda f: f.filed).value if hits else 0.0
        period.lines["long_debt"] = max(period.lines["long_debt"], both)
    if "liabilities" not in period.lines and {"assets", "equity"} <= period.lines.keys():
        period.lines["liabilities"] = period.lines["assets"] - period.lines["equity"]
        period.origins["liabilities"] = Origin("Assets - StockholdersEquity", filed=period.filed)


def _one_cost_line(sic: int | None) -> bool:
    """Makers, sellers and software companies report all cost of sales in one line.
    Others, such as health insurers and oil producers, spread it over several."""
    return sic is not None and (2000 <= sic < 4000 and sic // 100 != 29 or 5000 <= sic < 6000 or 7370 <= sic < 7380)


def _fill_gaps(period: Period, sic: int | None) -> None:
    """Work out lines a company leaves out from the ones it reports."""
    lines, origins = period.lines, period.origins
    income, common = lines.get("net_income"), lines.get("common_income")
    if income is not None and common is not None and 0 < income - common < 0.6 * abs(income):
        lines["net_income"], origins["net_income"] = common, origins["common_income"]
    if "deposits" in lines and {"net_interest_income", "other_bank_income"} <= lines.keys():
        lines["revenue"] = lines["net_interest_income"] + lines["other_bank_income"]
        origins["revenue"] = Origin("InterestIncomeExpenseNet + NoninterestIncome", filed=period.filed)
    if "gross_profit" not in lines and {"revenue", "cost_of_revenue"} <= lines.keys() and _one_cost_line(sic):
        lines["gross_profit"] = lines["revenue"] - lines["cost_of_revenue"]
        origins["gross_profit"] = Origin("Revenue - CostOfRevenue", filed=period.filed)
    if "pretax_income" not in lines:
        return
    before_interest = lines["pretax_income"] + max(0.0, lines.get("interest_expense", 0.0))
    operating = lines.get("operating_income")
    if operating is not None and {"revenue", "all_costs"} <= lines.keys():
        # When the costs run straight down to pretax profit, the company shows no operating profit, and one that is
        # far off is the total of its divisions before head office costs. DXC and LTC Properties report it that way.
        straight = abs(lines["revenue"] - lines["all_costs"] - lines["pretax_income"]) <= 0.002 * abs(lines["revenue"])
        if straight and operating - before_interest > 0.1 * abs(operating):
            operating = None
    if operating is None:
        lines["operating_income"] = before_interest
        origins["operating_income"] = Origin("PretaxIncome + InterestExpense", filed=period.filed)


def _finish(period: Period) -> None:
    """Last step, after the twelve months have been added up from the separate lines."""
    lines, origins = period.lines, period.origins
    if "software" in lines and "capex" in lines and origins["capex"].tag == "PaymentsToAcquirePropertyPlantAndEquipment":
        lines["capex"] += lines["software"]
    for line in HELPERS:
        lines.pop(line, None)
        origins.pop(line, None)


def _annual(ledger: Ledger, end: date, sic: int | None) -> Period | None:
    lines, origins, filed = {}, {}, []
    for line in ledger.flows:
        fact = ledger.flow(line, end, 340, 385)
        if fact:
            lines[line], origins[line] = fact.value, _origin(fact)
            filed.append(fact.filed)
    if "net_income" not in lines and "revenue" not in lines:
        return None
    if "diluted_shares" not in lines and lines.get("net_income"):
        # Companies with several share classes may leave out the total count.
        # Profit divided by profit per share gives it back.
        hits = [f for f in ledger.per_share if abs((f.end - end).days) <= 6 and 340 <= f.days <= 385]
        if hits:
            each = max(hits, key=lambda f: f.filed)
            if abs(each.value) >= 0.2 and each.value * lines["net_income"] > 0:
                lines["diluted_shares"] = lines.get("common_income", lines["net_income"]) / each.value
                origins["diluted_shares"] = Origin("NetIncomeLoss / " + each.tag, each.form, each.accession, each.filed)
    period = Period(end, max(filed), lines, origins)
    _add_balances(ledger, period)
    _fill_gaps(period, sic)
    return period


def _same_part(ledger: Ledger, line: str, end: date, year_ago: date, elapsed: int,
               tag: str) -> tuple[Fact | None, Fact | None]:
    """This year so far and the same part of last year, both under one tag.
    The tag of the full year comes first, so that like is taken from like."""
    everything = [f for facts in ledger.flows[line] for f in facts if abs(f.days - elapsed) <= 12]
    recent = [f for f in everything if abs((f.end - end).days) <= 6]
    order = {t: i for i, t in enumerate(t for group in TAGS[line] for t in group)}
    for now in sorted(recent, key=lambda f: (f.tag != tag, order[f.tag], -f.filed.toordinal())):
        hits = [f for f in everything if f.tag == now.tag and abs((f.end - year_ago).days) <= 10
                and abs(f.days - now.days) <= 10]
        if hits:
            return now, max(hits, key=lambda f: f.filed)
    return None, None


def _trailing(ledger: Ledger, year: Period, sic: int | None) -> Period:
    """Last twelve months: full year + this year so far - same part of last year."""
    balance_date = ledger.latest_balance_date()
    if not balance_date or (balance_date - year.end).days < 60:
        return year
    elapsed = (balance_date - year.end).days
    if elapsed > 300:
        return year  # The next annual report is late or missing; the page warns by age.
    lines, origins, filed = {}, {}, [year.filed]
    try:
        year_ago = balance_date.replace(year=balance_date.year - 1)
    except ValueError:
        year_ago = balance_date - timedelta(days=366)
    for line in ledger.flows:
        if line == "diluted_shares":
            quarter = ledger.flow(line, balance_date, 75, 105) or ledger.flow(line, balance_date, elapsed - 12, elapsed + 12)
            if quarter:
                lines[line], origins[line] = quarter.value, _origin(quarter)
            continue
        full = year.lines.get(line)
        if full is None or line not in year.origins:
            continue
        now, before = _same_part(ledger, line, balance_date, year_ago, elapsed, year.origins[line].tag)
        if now and before:
            lines[line] = full + now.value - before.value
            origins[line] = _origin(now)
            filed.append(now.filed)
    # Banks change how they total their revenue between reports, and no rule here uses it.
    sales_lost = "revenue" in year.lines and "revenue" not in lines and not ledger.balance("deposits", balance_date)
    if "net_income" not in lines or sales_lost or (
        "operating_cash_flow" in year.lines and "operating_cash_flow" not in lines
    ):
        return year
    # A yearly figure stands in for small lines the quarterly report skips.
    for line in ("interest_expense", "stock_pay", "depreciation", "property_sale_gains", "property_impairment",
                 "income_tax"):
        if line not in lines and line in year.lines:
            lines[line], origins[line] = year.lines[line], year.origins[line]
    period = Period(balance_date, max(filed), lines, origins)
    _add_balances(ledger, period)
    _fill_gaps(period, sic)
    return period


def _shares(raw: dict, as_of: date) -> Fact | None:
    concept = raw.get("facts", {}).get("dei", {}).get("EntityCommonStockSharesOutstanding", {})
    rows = [r for r in concept.get("units", {}).get("shares", [])
            if r.get("val") and date.fromisoformat(r["filed"]) <= as_of]
    if not rows:
        return None
    row = max(rows, key=lambda r: (r["end"], r["filed"], r["val"]))
    return Fact(None, date.fromisoformat(row["end"]), float(row["val"]),
                date.fromisoformat(row["filed"]), row.get("form", ""), row.get("accn", ""),
                "EntityCommonStockSharesOutstanding")


def _repair_share_scale(periods: list[Period], shares: Fact | None) -> None:
    """Some companies file average shares in thousands or millions by mistake."""
    if not shares:
        return
    for period in periods:
        count = period.lines.get("diluted_shares")
        if count is None:
            continue
        for scale in (1e3, 1e6):
            if count < 1e5 and 0.1 < count * scale / shares.value < 10:
                period.lines["diluted_shares"] = count * scale
                break


def build(raw: dict, symbol: str, as_of: date, sic: int | None = None, name: str = "",
          keep_years: int = 11) -> Financials:
    """Financials known on ``as_of``. Raises NotFound when there is no annual report."""
    ledger = Ledger(raw, as_of)
    periods = [p for p in (_annual(ledger, end, sic) for end in ledger.year_ends()[-keep_years:]) if p]
    if not periods:
        raise NotFound("no_statements", symbol, symbol=symbol)
    latest = _trailing(ledger, periods[-1], sic)
    for period in [*periods, latest]:
        _finish(period)
    result = Financials(symbol=symbol, name=tidy_name(name or raw.get("entityName", symbol)), currency="USD",
                        source="sec", sic=sic, cik=raw.get("cik"), years=periods, latest=latest)
    try:
        before = latest.end.replace(year=latest.end.year - 1)
    except ValueError:
        before = latest.end - timedelta(days=366)
    ago = Period(before, latest.filed)
    _add_balances(ledger, ago)
    if not ago.lines and len(periods) > 1 and latest is periods[-1]:
        ago = periods[-2]
    result.year_ago = ago if ago.lines else None
    shares = _shares(raw, as_of)
    _repair_share_scale(periods + [latest], shares)
    fallback = latest.get("diluted_shares")
    # The cover page may count one share class only. The average covers them all.
    partial = shares and fallback and shares.value < 0.7 * fallback
    if shares and not partial and (latest.end - shares.end).days < 200:
        result.shares, result.shares_date, result.shares_filed = shares.value, shares.end, shares.filed
    elif fallback:
        result.shares, result.shares_date, result.shares_filed = fallback, latest.end, latest.filed
        result.notes.append("shares_from_average")
    return result


# ---- Downloads -----------------------------------------------------------

def tickers() -> dict[str, dict]:
    """Symbol -> company number and name, for every company that files with the SEC."""
    reply = documents().get("https://www.sec.gov/files/company_tickers.json", max_age=7 * DAY)
    return {row["ticker"].upper(): {"cik": int(row["cik_str"]), "name": row["title"]}
            for row in reply.data.values()}


# New holding companies whose history was filed under the old company's number.
PREDECESSORS = {2115436: 34088}  # ExxonMobil Holdings, 2026


def merge_facts(old: dict, new: dict) -> dict:
    """One record from a company and the one it replaced."""
    merged = {"cik": new.get("cik"), "entityName": new.get("entityName"), "facts": {}}
    for raw in (old, new):
        for area, tags in raw.get("facts", {}).items():
            for tag, body in tags.items():
                units = merged["facts"].setdefault(area, {}).setdefault(tag, {"units": {}})["units"]
                for unit, rows in body.get("units", {}).items():
                    units[unit] = units.get(unit, []) + rows
    return merged


def _accessions(raw: dict) -> set[str]:
    return {row["accn"] for tags in raw.get("facts", {}).values() for body in tags.values()
            for rows in body.get("units", {}).values() for row in rows}


def _only(raw: dict, accessions: set[str]) -> dict:
    """The part of a record that comes from the given reports."""
    kept: dict = {"facts": {}}
    for area, tags in raw.get("facts", {}).items():
        for tag, body in tags.items():
            for unit, rows in body.get("units", {}).items():
                rows = [row for row in rows if row["accn"] in accessions]
                if rows:
                    kept["facts"].setdefault(area, {}).setdefault(tag, {"units": {}})["units"][unit] = rows
    return kept


def _co_registrant(report: Filing) -> int | None:
    """The other company number a joint report was stored under."""
    end = date.fromisoformat(report.period)
    # The SEC names a balance sheet date after the closest end of a quarter.
    ends = [date(y, m, d) for y in (end.year - 1, end.year) for m, d in ((3, 31), (6, 30), (9, 30), (12, 31))]
    near = min(ends, key=lambda q: abs((q - end).days))
    frame = source().get(f"https://data.sec.gov/api/xbrl/frames/us-gaap/Assets/USD/CY{near.year}Q{near.month // 3}I.json",
                         max_age=DAY)
    return next((row["cik"] for row in frame.data["data"] if row["accn"] == report.accession), None)


def with_joint_reports(raw: dict, cik: int, fresh: bool = False) -> tuple[dict, Filing | None]:
    """Adds reports the SEC keeps under another number, and names the newest
    report that is still missing, if any.

    A parent and its subsidiary may file one joint report. Since 2026 the SEC
    lists the figures of many such reports only under the subsidiary, so the
    parent's own record silently stops growing."""
    listed = [f for f in filings(submissions(cik, 0 if fresh else 6 * 3600).data) if f.period]
    known = _accessions(raw)
    if not listed or listed[0].accession in known:
        return raw, None
    try:
        other = _co_registrant(listed[0])
    except NotFound:
        other = None
    if other and other != cik:
        shared = source().get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{other:010d}.json", max_age=DAY, fresh=fresh)
        raw = {**merge_facts(raw, _only(shared.data, {f.accession for f in listed} - known)), "cik": cik,
               "entityName": raw.get("entityName")}
        if listed[0].accession in _accessions(raw):
            return raw, None
    return raw, listed[0]


def company_facts(cik: int, fresh: bool = False) -> tuple[Reply, Filing | None]:
    """Every figure a company reported, and its newest report if that is not included yet."""
    reply = source().get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
                         max_age=DAY, fresh=fresh)
    raw, stale, missing = reply.data, reply.stale, None
    if cik in PREDECESSORS:
        old = source().get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{PREDECESSORS[cik]:010d}.json",
                           max_age=90 * DAY)
        raw = merge_facts(old.data, raw)
    try:
        raw, missing = with_joint_reports(raw, cik, fresh)
    except SourceError as error:
        log.info("Joint reports not checked for %s: %s", cik, error)
        stale = True
    return Reply(raw, reply.fetched, stale), missing


def submissions(cik: int, max_age: float = 6 * 3600) -> Reply:
    return source().get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", max_age=max_age)


@dataclass(frozen=True)
class Filing:
    form: str
    filed: date
    period: str
    accession: str
    url: str


def filings(record: dict, forms: tuple[str, ...] = ("10-K", "10-Q")) -> list[Filing]:
    recent = record["filings"]["recent"]
    cik = int(record["cik"])
    found = []
    for i, form in enumerate(recent["form"]):
        if form in forms:
            accession = recent["accessionNumber"][i]
            found.append(Filing(form, date.fromisoformat(recent["filingDate"][i]), recent["reportDate"][i],
                                accession, document_url(cik, accession, recent["primaryDocument"][i])))
    return found


def document_url(cik: int, accession: str, document: str = "") -> str:
    folder = accession.replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{document or accession + '-index.htm'}"


_ITEM = re.compile(r"^\s*item\s+(\d{1,2}[ab]?)\s*[.:\-\u2013\u2014]?\s*(.*)$", re.I)


def _plain_text(raw: bytes) -> str:
    text = raw.decode("utf-8", "replace")
    text = re.sub(r"(?is)<(script|style|ix:header).*?</\1>", " ", text)
    text = re.sub(r"(?i)</(p|div|tr|h\d|li|table)>|<br\s*/?>", "\n", text)
    text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", text)).replace("\xa0", " ")
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def filing_sections(url: str) -> dict[str, str]:
    """Text of a report split by item number, e.g. {"1": business, "1A": risks, "7": results}."""
    reply = documents().get(url, max_age=365 * DAY, parse=_plain_text)
    sections: dict[str, list[str]] = defaultdict(list)
    best: dict[str, str] = {}
    current = None

    def close():
        # The table of contents lists the same items, so the longest text wins.
        if current:
            body = "\n".join(sections.pop(current, []))
            if len(body) > len(best.get(current, "")):
                best[current] = body

    for line in reply.data.splitlines():
        match = _ITEM.match(line)
        if match and len(line) < 200:
            close()
            current = match.group(1).upper()
        if current:
            sections[current].append(line)
    close()
    if not best:
        raise SourceError("source_unreadable", f"no items found in {url}", source="SEC")
    return best
