"""Prices, dividends and, for companies outside the SEC, statements from Yahoo.

Yahoo's service is unofficial and for personal use. It can change without
notice, so every reader here checks what it got and raises SourceError instead
of passing on an empty answer.
"""
from __future__ import annotations

import bisect
import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from functools import wraps

from ..errors import NotFound, SourceError, StockerError
from ..financials import Financials, Origin, Period
from ..net import Reply, Source

log = logging.getLogger(__name__)

AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
         "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
HOST = "https://query1.finance.yahoo.com"
_source: Source | None = None
_crumb: str | None = None
_crumb_lock = threading.Lock()


def source() -> Source:
    global _source
    if _source is None:
        _source = Source("Yahoo", AGENT, per_second=8)
    return _source


@dataclass
class History:
    """Daily prices. ``close`` is adjusted for splits, ``total`` also for dividends."""

    symbol: str
    currency: str
    days: list[date]
    close: list[float]
    total: list[float]
    dividends: list[tuple[date, float]] = field(default_factory=list)
    splits: list[tuple[date, float]] = field(default_factory=list)
    price: float | None = None  # newest traded price
    price_time: datetime | None = None
    name: str = ""
    exchange: str = ""
    kind: str = ""
    fetched: datetime | None = None
    stale: bool = False

    def _index(self, day: date, max_gap: int = 7) -> int | None:
        i = bisect.bisect_right(self.days, day) - 1
        if i < 0 or (day - self.days[i]).days > max_gap:
            return None
        return i

    def close_on(self, day: date) -> float | None:
        i = self._index(day)
        return None if i is None else self.close[i]

    def total_on(self, day: date) -> float | None:
        i = self._index(day)
        return None if i is None else self.total[i]

    def split_factor(self, after: date, until: date | None = None) -> float:
        """How many of today's shares one share from ``after`` became."""
        factor = 1.0
        for day, ratio in self.splits:
            if day > after and (until is None or day <= until):
                factor *= ratio
        return factor

    def until(self, day: date) -> "History":
        """The history as it looked on a past day, for tests on the past."""
        i = bisect.bisect_right(self.days, day)
        return History(self.symbol, self.currency, self.days[:i], self.close[:i], self.total[:i],
                       [d for d in self.dividends if d[0] <= day], self.splits,
                       self.close[i - 1] if i else None, None, self.name, self.exchange, self.kind)


def _readable(function):
    """An answer in a shape Stocker does not know is a failure of the source, and is reported as one."""
    @wraps(function)
    def guarded(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
            log.exception("Yahoo answer not understood: %s", function.__name__)
            raise SourceError("source_unreadable", f"{type(error).__name__}: {error}", source="Yahoo Finance") from error
    return guarded


def _parse_history(symbol: str, reply: Reply) -> History:
    chart = (reply.data or {}).get("chart", {})
    if not chart.get("result"):
        raise NotFound("no_prices", str(chart.get("error")), symbol=symbol)
    result = chart["result"][0]
    meta = result["meta"]
    stamps = result.get("timestamp") or []
    closes = result["indicators"]["quote"][0].get("close") or []
    totals = (result["indicators"].get("adjclose") or [{}])[0].get("adjclose") or closes
    offset = timedelta(seconds=meta.get("gmtoffset", 0))
    days, close, total = [], [], []
    for stamp, price, full in zip(stamps, closes, totals):
        if price is None or full is None or price <= 0:
            continue
        day = (datetime.fromtimestamp(stamp, timezone.utc) + offset).date()
        if days and day == days[-1]:
            close[-1], total[-1] = price, full
        else:
            days.append(day)
            close.append(price)
            total.append(full)
    if not days:
        raise NotFound("no_prices", "empty history", symbol=symbol)
    events = result.get("events") or {}

    def when(row):
        return (datetime.fromtimestamp(row["date"], timezone.utc) + offset).date()

    dividends = sorted((when(r), float(r["amount"])) for r in events.get("dividends", {}).values())
    splits = sorted((when(r), r["numerator"] / r["denominator"])
                    for r in events.get("splits", {}).values() if r.get("denominator"))
    currency = meta.get("currency") or "USD"
    price = meta.get("regularMarketPrice")
    if currency == "GBp":  # London quotes in pence.
        currency = "GBP"
        close = [c / 100 for c in close]
        total = [t / 100 for t in total]
        dividends = [(d, a / 100) for d, a in dividends]
        price = price / 100 if price else price
    moment = meta.get("regularMarketTime")
    return History(symbol, currency, days, close, total, dividends, splits, price or close[-1],
                   datetime.fromtimestamp(moment, timezone.utc) if moment else None,
                   meta.get("longName") or meta.get("shortName") or symbol,
                   meta.get("fullExchangeName", ""), meta.get("instrumentType", ""),
                   reply.fetched, reply.stale)


@_readable
def history(symbol: str, fresh: bool = False) -> History:
    """All daily prices, dividends and splits Yahoo has."""
    start = 946684800  # 2000-01-01; "range=max" would switch to monthly prices.
    end = int((datetime.now(timezone.utc) + timedelta(days=2)).replace(
        hour=0, minute=0, second=0, microsecond=0).timestamp())
    reply = source().get(f"{HOST}/v8/finance/chart/{symbol}",
                         {"period1": start, "period2": end, "interval": "1d", "events": "div,split"},
                         max_age=3600, fresh=fresh, passing=("period2",))
    return _parse_history(symbol, reply)


def _secret(renew: bool = False) -> str:
    """Yahoo's quote service wants a cookie and a matching short code."""
    global _crumb
    with _crumb_lock:
        if _crumb is None or renew:
            session = source().session
            try:
                session.get("https://fc.yahoo.com/", timeout=15)
                answer = session.get(f"{HOST}/v1/test/getcrumb", timeout=15)
            except Exception as error:
                raise SourceError("source_unreachable", str(error), source="Yahoo") from error
            if answer.status_code != 200 or not answer.text or "<" in answer.text:
                raise SourceError("source_unreachable", f"code HTTP {answer.status_code}", source="Yahoo")
            _crumb = answer.text.strip()
        return _crumb


@_readable
def quotes(symbols: list[str]) -> dict[str, dict]:
    """Yahoo's own summary, used as a second opinion on market value."""
    found = {}
    for i in range(0, len(symbols), 50):
        batch = ",".join(symbols[i:i + 50])
        for renew in (False, True):
            try:
                raw = source().fetch(f"{HOST}/v7/finance/quote", {"symbols": batch, "crumb": _secret(renew)}, tries=2)
                break
            except SourceError:
                if renew:
                    raise
        for row in json.loads(raw).get("quoteResponse", {}).get("result", []):
            found[row["symbol"]] = row
    return found


def summary(symbol: str, modules: str) -> dict:
    for renew in (False, True):
        try:
            crumb = _secret(renew)
        except SourceError as error:
            log.warning("Yahoo gave no code: %s", error.detail)
            crumb = ""  # The request will fail too, but a saved copy may exist.
        try:
            reply = source().get(f"{HOST}/v10/finance/quoteSummary/{symbol}",
                                 {"modules": modules, "crumb": crumb}, max_age=12 * 3600,
                                 passing=("crumb",))
            return (reply.data["quoteSummary"]["result"] or [{}])[0]
        except NotFound:
            return {}
        except SourceError:
            if renew:
                raise
    return {}


@_readable
def search(words: str) -> list[dict]:
    reply = source().get(f"{HOST}/v1/finance/search",
                         {"q": words, "quotesCount": 12, "newsCount": 0}, max_age=7 * 86400)
    return [{"symbol": q["symbol"], "name": q.get("longname") or q.get("shortname") or q["symbol"],
             "exchange": q.get("exchDisp", "")}
            for q in reply.data.get("quotes", []) if q.get("quoteType") == "EQUITY" and q.get("symbol")]


@_readable
def news(symbol: str, count: int = 8) -> list[dict]:
    reply = source().get(f"{HOST}/v1/finance/search",
                         {"q": symbol, "quotesCount": 0, "newsCount": count}, max_age=3 * 3600)
    return [{"title": n["title"], "publisher": n.get("publisher", ""), "url": n["link"],
             "date": datetime.fromtimestamp(n["providerPublishTime"], timezone.utc).date().isoformat()}
            for n in reply.data.get("news", []) if str(n.get("link", "")).startswith("https://")]


def exchange_rate(base: str, quote: str) -> tuple[float, date]:
    """How many ``quote`` one ``base`` buys, and the day of that rate."""
    if base == quote:
        return 1.0, date.today()
    pair = history(f"{base}{quote}=X")
    return pair.close[-1], pair.days[-1]


# ---- Statements for companies that do not report to the SEC ---------------

_LINES = {
    "OperatingRevenue": "revenue", "TotalRevenue": "revenue",
    "CostOfRevenue": "cost_of_revenue", "GrossProfit": "gross_profit",
    "OperatingIncome": "operating_income", "PretaxIncome": "pretax_income", "TaxProvision": "income_tax",
    "NetIncomeCommonStockholders": "net_income", "InterestExpense": "interest_expense",
    "OperatingCashFlow": "operating_cash_flow", "CapitalExpenditure": "capex",
    "ReconciledDepreciation": "depreciation", "StockBasedCompensation": "stock_pay",
    "CashDividendsPaid": "dividends", "RepurchaseOfCapitalStock": "buybacks",
    "NetInterestIncome": "net_interest_income", "OrdinarySharesNumber": "diluted_shares",
    "TotalAssets": "assets", "CurrentAssets": "current_assets",
    "TotalLiabilitiesNetMinorityInterest": "liabilities", "CurrentLiabilities": "current_liabilities",
    "StockholdersEquity": "equity", "PreferredStockEquity": "preferred_stock", "CashAndCashEquivalents": "cash",
    "OtherShortTermInvestments": "short_investments", "LongTermDebt": "long_debt",
    "CurrentDebt": "short_debt", "AccountsReceivable": "receivables", "Inventory": "inventory",
    "TotalDebt": "all_debt", "Goodwill": "goodwill", "OtherIntangibleAssets": "intangibles",
}
_BALANCE = {"assets", "current_assets", "liabilities", "current_liabilities", "equity", "cash",
            "short_investments", "long_debt", "short_debt", "receivables", "inventory", "goodwill", "intangibles",
            "all_debt", "preferred_stock"}
_SPENT = {"capex", "dividends", "buybacks"}  # Yahoo shows these as negative numbers.


def _timeseries(symbol: str, kinds: list[str]) -> dict[str, list[tuple[date, float, str]]]:
    types = ",".join(f"{kind}{name}" for kind in kinds for name in _LINES)
    now = int(datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    reply = source().get(
        f"https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/{symbol}",
        {"symbol": symbol, "type": types, "period1": 1262304000, "period2": now + 2 * 86400}, max_age=86400,
        passing=("period2",))
    found: dict[str, list] = {}
    for block in reply.data.get("timeseries", {}).get("result") or []:
        kind = block["meta"]["type"][0]
        rows = [(date.fromisoformat(r["asOfDate"]), float(r["reportedValue"]["raw"]), r.get("currencyCode", ""))
                for r in block.get(kind) or [] if r and r.get("reportedValue")]
        if rows:
            found[kind] = sorted(rows)
    return found


@_readable
def debt_and_shares(symbol: str) -> dict[str, tuple[date, float]]:
    """Newest quarterly debt Yahoo shows, for US companies whose filing splits it by segment."""
    rows = _timeseries(symbol, ["quarterly"])
    found = {}
    for name in ("LongTermDebt", "CurrentDebt"):
        series = rows.get(f"quarterly{name}")
        if series:
            found[_LINES[name]] = (series[-1][0], series[-1][1])
    return found


@_readable
def statements(symbol: str, name: str) -> Financials:
    rows = _timeseries(symbol, ["annual", "quarterly", "trailing"])
    if "annualNetIncomeCommonStockholders" not in rows or "annualTotalAssets" not in rows:
        raise NotFound("no_statements", symbol, symbol=symbol)
    currency = rows["annualTotalAssets"][-1][2] or "USD"

    def fill(period: Period, kind: str, wanted) -> None:
        for key, line in _LINES.items():
            if not wanted(line):
                continue
            for day, value, _ in rows.get(f"{kind}{key}", []):
                if abs((day - period.end).days) <= 6:
                    period.lines[line] = abs(value) if line in _SPENT else value
                    # Yahoo restates old share counts for later splits, so they count as of today.
                    period.origins[line] = Origin(f"Yahoo {key}", filed=date.today() if line == "diluted_shares" else None)
        # Some companies show one total for debt and rents, and no split.
        whole, origin = period.lines.pop("all_debt", None), period.origins.pop("all_debt", None)
        if whole is not None and not {"long_debt", "short_debt"} & period.lines.keys():
            period.lines["long_debt"], period.origins["long_debt"] = whole, origin

    years = []
    for end, _, _ in rows["annualNetIncomeCommonStockholders"]:
        # Yahoo gives no publication date. Ninety days is a cautious stand-in.
        period = Period(end, end + timedelta(days=90))
        fill(period, "annual", lambda line: True)
        years.append(period)
    latest = years[-1]
    trailing = rows.get("trailingNetIncomeCommonStockholders")
    quarterly = rows.get("quarterlyTotalAssets")
    if trailing and quarterly and trailing[-1][0] > latest.end and abs((quarterly[-1][0] - trailing[-1][0]).days) <= 6:
        period = Period(trailing[-1][0], trailing[-1][0] + timedelta(days=60))
        fill(period, "trailing", lambda line: line not in _BALANCE)
        fill(period, "quarterly", lambda line: line in _BALANCE or line == "diluted_shares")
        if "net_income" in period.lines and "assets" in period.lines:
            latest = period
    result = Financials(symbol, name, currency, "yahoo", years=years, latest=latest)
    if latest is not years[-1] and (latest.end - years[-1].end).days <= 300:
        # Interim reports outside the US often leave out the split of the debt.
        borrowed = [line for line in ("long_debt", "short_debt") if line in latest.lines]
        if not borrowed:
            for line in ("long_debt", "short_debt"):
                if line in years[-1].lines:
                    latest.lines[line], latest.origins[line] = years[-1].lines[line], years[-1].origins[line]
                    borrowed.append(line)
            if borrowed:
                result.notes.append("debt_from_year_end")
    if latest is years[-1]:
        result.year_ago = years[-2] if len(years) > 1 else None
    else:
        ago = Period(latest.end - timedelta(days=365), latest.filed)
        fill(ago, "quarterly", lambda line: line in _BALANCE)
        result.year_ago = ago if ago.lines else years[-1]
    for period in years + [latest]:
        if "operating_income" not in period.lines and "pretax_income" in period.lines:
            period.lines["operating_income"] = period.lines["pretax_income"] + abs(period.lines.get("interest_expense", 0))
    result.shares = latest.get("diluted_shares") or years[-1].get("diluted_shares")
    result.shares_date = result.shares_filed = latest.end
    return result


@_readable
def industry(symbol: str) -> str | None:
    """Yahoo's name for the company's industry, such as 'banks-diversified'.

    A failed download is raised, because a bank judged by the rules for a
    factory would get a wrong rating without anyone noticing."""
    return (summary(symbol, "assetProfile").get("assetProfile") or {}).get("industryKey")


def next_report(symbol: str) -> date | None:
    """The next results date Yahoo expects, or None if it does not say."""
    try:
        dates = summary(symbol, "calendarEvents")["calendarEvents"]["earnings"]["earningsDate"]
        days = [datetime.fromtimestamp(d["raw"], timezone.utc).date() for d in dates]
        return min((d for d in days if d >= date.today()), default=None)
    except (KeyError, IndexError, TypeError, StockerError):
        return None
