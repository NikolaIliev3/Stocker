"""Fetches what a page needs, runs the analysis and shapes the answer.

Every figure sent to a page carries its date. When a source fails, the page is
told which one, never given a stand-in number.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone

from . import forward, paths, portfolio, record, risk
from .analysis import economy as economics
from .analysis import peers as peer_table
from .analysis.company import Analysis, analyse
from .analysis.kinds import BANK, INSURER, PROPERTY, UNPROFITABLE, YAHOO_INDUSTRIES, kind
from .analysis.scores import PRICE, QUESTIONS
from .errors import BadInput, NotFound, SourceError, StockerError
from .financials import Financials, tidy_name, total_debt
from .sources import sec, yahoo
from .store import Store, now

log = logging.getLogger(__name__)
FUND = "SPY"  # An S&P 500 fund, so its return includes costs and dividends.
FRESH_FOR = 30 * 60
YEARLY_LINES = ("revenue", "operating_income", "net_income", "operating_cash_flow", "capex", "dividends",
                "buybacks", "assets", "equity", "cash", "long_debt", "short_debt")


def clean_symbol(text: str) -> str:
    symbol = str(text or "").strip().upper().replace(" ", "")
    if not symbol:
        raise BadInput("no_symbol", field="symbol")
    if len(symbol) > 15 or not all(c.isalnum() or c in ".-^=" for c in symbol):
        raise BadInput("bad_symbol", str(text)[:40], symbol=str(text)[:15], field="symbol")
    # US share classes are written BRK.B in papers and BRK-B at the sources.
    head, dot, tail = symbol.rpartition(".")
    return f"{head}-{tail}" if dot and head.isalpha() and tail in ("A", "B") else symbol


class Service:
    def __init__(self, store: Store):
        self.store = store
        self._lock = threading.Lock()
        self._busy: dict[str, threading.Lock] = {}
        self._made: dict[str, tuple[float, Analysis, dict]] = {}
        self._economy: tuple[float, economics.Economy, object] | None = None
        self.rows, self.rows_made = peer_table.bundled()
        self.directory = peer_table.directory()
        self.by_symbol = {r.symbol: r for r in self.rows}
        sec.set_contact(store.setting("sec_contact"))

    # Shared inputs --------------------------------------------------------

    def today(self) -> date:
        return date.today()

    def economy(self):
        with self._lock:
            if self._economy and time.monotonic() - self._economy[0] < 3 * 3600:
                return self._economy[1:]
        found = economics.load()
        with self._lock:
            self._economy = (time.monotonic(), *found)
        return found

    def fund(self) -> yahoo.History:
        return yahoo.history(FUND)

    def _identify(self, symbol: str) -> tuple[int | None, int | None, str]:
        """Company number, industry and name. Unknown ones are looked up."""
        row = self.by_symbol.get(symbol)
        if row:
            return row.cik, row.sic, row.name
        if symbol in self.directory:
            return self.directory[symbol]
        if "." in symbol:
            return None, None, ""
        try:
            found = sec.tickers().get(symbol)
        except StockerError as error:
            log.info("No SEC company list: %s", error)
            return None, None, ""
        if not found:
            return None, None, ""
        about = sec.submissions(found["cik"]).data
        return found["cik"], int(about.get("sic") or 0) or None, about.get("name") or found["name"]

    def financials(self, symbol: str, name: str, fresh: bool = False) -> tuple[Financials, datetime, bool]:
        cik, sic, title = self._identify(symbol)
        if cik:
            try:
                reply, missing = sec.company_facts(cik, fresh)
                data = sec.build(reply.data, symbol, self.today(), sic, title or name)
                if (self.today() - data.latest.end).days > 200:
                    data = self._with_newer_results(data)
                if missing and missing.period > data.latest.end.isoformat() and (self.today() - missing.filed).days > 3:
                    data.notes.append("newest_report_missing")
                self._add_missing_debt(data)
                return data, reply.fetched, reply.stale
            except NotFound:
                pass  # Files without US-standard figures, as many foreign companies do.
        data = yahoo.statements(symbol, name)
        data.name, data.sic = tidy_name(name or data.name), sic or YAHOO_INDUSTRIES.get(yahoo.industry(symbol) or "")
        data.notes.append("lower_quality")
        return data, datetime.now(timezone.utc), False

    def _with_newer_results(self, data: Financials) -> Financials:
        """The SEC's data service sometimes lacks a whole yearly report. Yahoo
        then fills the end of the record, and the page says so."""
        try:
            other = yahoo.statements(data.symbol, data.name)
        except StockerError as error:
            log.info("No newer results for %s: %s", data.symbol, error)
            return data
        if (other.latest.end - data.latest.end).days < 30:
            return data
        if other.currency != data.currency:
            # A foreign company whose US report repeats only a few figures in dollars.
            other.name, other.sic, other.cik = data.name, data.sic, data.cik
            other.notes.append("lower_quality")
            return other
        data.years += [p for p in other.years if (p.end - data.years[-1].end).days > 300]
        data.latest, data.year_ago = other.latest, other.year_ago
        if not data.shares_date or (data.latest.end - data.shares_date).days > 200:
            data.shares, data.shares_date, data.shares_filed = other.shares, other.shares_date, other.shares_filed
        data.notes.append("newest_from_yahoo")
        return data

    def _add_missing_debt(self, data: Financials) -> None:
        if total_debt(data.latest) is not None or kind(data) in (BANK, INSURER):
            return
        try:
            found = yahoo.debt_and_shares(data.symbol)
        except StockerError:
            return
        if "long_debt" in found and abs((found["long_debt"][0] - data.latest.end).days) < 100:
            for line, (_, amount) in found.items():
                data.latest.lines[line] = amount
            data.notes.append("debt_from_yahoo")

    def _market_value(self, data: Financials, prices: yahoo.History) -> tuple[float, list[str]]:
        """In the currency of the statements, checked against a second source."""
        notes, own, other = [], None, None
        if data.shares and data.source == "sec":
            own = data.shares * prices.split_factor(data.shares_filed or data.latest.filed) * prices.price
        try:
            quote = yahoo.quotes([data.symbol]).get(data.symbol, {})
            other = quote.get("marketCap")
        except StockerError as error:
            log.info("No second opinion on market value: %s", error)
        if own and other and abs(own / other - 1) > 0.10:
            notes.append("market_value_differs")
        # With several share classes the filing may count only one of them.
        value = other if other and (not own or abs(own / other - 1) > 0.10) else own
        if not value:
            raise SourceError("no_market_value", data.symbol, source="Yahoo Finance")
        paid = {"GBp": "GBP", "GBX": "GBP", "ILA": "ILS", "ZAc": "ZAR"}.get(prices.currency, prices.currency)
        if paid != data.currency:
            value *= yahoo.exchange_rate(paid, data.currency)[0]
        return value, notes

    # One company ----------------------------------------------------------

    def analysis(self, symbol: str, fresh: bool = False) -> tuple[Analysis, dict]:
        symbol = clean_symbol(symbol)
        with self._lock:
            gate = self._busy.setdefault(symbol, threading.Lock())
        with gate:
            made = self._made.get(symbol)
            if made and not fresh and time.monotonic() - made[0] < FRESH_FOR:
                return made[1], made[2]
            result, extra = self._analyse(symbol, fresh)
            self._made[symbol] = (time.monotonic(), result, extra)
            if len(self._made) > 200:
                self._made.pop(min(self._made, key=lambda s: self._made[s][0]), None)
        record.save(self.store, result, extra["currency"])
        return result, extra

    def _analyse(self, symbol: str, fresh: bool) -> tuple[Analysis, dict]:
        prices = yahoo.history(symbol, fresh)
        if prices.kind and prices.kind not in ("EQUITY",):
            raise BadInput("not_a_company", prices.kind, symbol=symbol)
        with ThreadPoolExecutor(3) as pool:
            figures = pool.submit(self.financials, symbol, prices.name, fresh)
            state = pool.submit(self.economy)
            fund = pool.submit(self.fund)
            data, fetched, old = figures.result()
            economy, rates = state.result()
            market = fund.result()
        if not prices.price:
            raise SourceError("no_price", symbol, source="Yahoo Finance")
        value, notes = self._market_value(data, prices)
        group = kind(data)
        size = data.line("assets") if group in (BANK, INSURER, PROPERTY) else data.line("revenue")
        near = peer_table.choose(self.rows, data.cik or 0, data.sic, group, size) if size and size > 0 else []
        worth: dict[int, float] = {}
        if near:
            try:
                quotes = yahoo.quotes([p.symbol for p in near])
                worth = {p.cik: quotes[p.symbol]["marketCap"] for p in near if quotes.get(p.symbol, {}).get("marketCap")}
            except StockerError as error:
                log.info("No peer prices: %s", error)
                notes.append("no_peer_prices")
        else:
            notes.append("no_peers")
        result = analyse(data, prices, market, rates, value, prices.price, near, worth, self.today())
        result.notes += notes
        return result, {"prices": prices, "economy": economy, "currency": prices.currency, "fetched": fetched,
                        "stale": old or prices.stale}

    def company(self, symbol: str, fresh: bool = False) -> dict:
        result, extra = self.analysis(symbol, fresh)
        prices: yahoo.History = extra["prices"]
        page = self._summary(result, extra)
        data = result.data
        page.update({
            "answers": [{"question": q, "score": a.score, "applies": a.applies,
                         "parts": [asdict(p) for p in a.parts], "peers": result.peer_scores.get(q, [])}
                        for q in QUESTIONS for a in [result.answers[q]]],
            "dupont": result.dupont,
            "views": [{"name": v.name, "low": result.per_share(v.low), "middle": result.per_share(v.middle),
                       "high": result.per_share(v.high), "facts": v.facts} for v in result.value.views]
            if result.value else [],
            "discount_rate": result.value.discount_rate if result.value else None,
            "margin": result.value.margin if result.value else None,
            "growth_in_price": result.value.expected_growth if result.value else None,
            "growth_used": result.value.our_growth if result.value else None,
            "multiple": result.market_value / result.row.earnings
            if result.row and result.row.earnings and result.row.earnings > 0 else None,
            "typical_multiple": next((v.facts["multiple"] for v in result.value.views if v.name == "industry"), None)
            if result.value else None,
            "peers": [{"symbol": p.symbol, "name": p.name} for p in result.peers],
            "warnings": [{"code": w.code, "severe": w.severe, "params": w.params} for w in result.warnings],
            "exposed": extra["economy"].exposed(result.sector),
            "years": [{"end": p.end.isoformat(), **{k: p.lines[k] for k in YEARLY_LINES if k in p.lines}}
                      for p in data.years],
            "latest": {k: v for k, v in data.latest.lines.items()},
            "sources": self._sources(data),
            "history": self._chart(prices),
            "next_report": _iso(yahoo.next_report(result.data.symbol)),
            "ratings": [{"day": r["day"].isoformat(), "verdict": r["verdict"], "price": r["price"]}
                        for r in record.saved(self.store, data.symbol)],
        })
        return page

    def _summary(self, result: Analysis, extra: dict) -> dict:
        prices, value, data = extra["prices"], result.value, result.data
        change = None
        if len(prices.close) > 1 and prices.close[-2]:
            change = prices.price / prices.close[-2] - 1
        return {
            "symbol": data.symbol, "name": tidy_name(prices.name) or data.name, "exchange": prices.exchange,
            "kind": result.kind, "sector": result.sector, "source": data.source, "currency": prices.currency,
            "statement_currency": data.currency, "price": result.price, "change": change,
            "price_time": prices.price_time.isoformat() if prices.price_time else None,
            "market_value": result.market_value, "period_end": data.latest.end.isoformat(),
            "filed": data.latest.filed.isoformat(), "fetched": extra["fetched"].isoformat(),
            "stale": extra["stale"], "notes": result.notes,
            "verdict": result.rating.verdict, "reasons": result.rating.reasons,
            "range": {name: result.per_share(getattr(value, name)) for name in ("low", "buy_below", "middle", "high")}
            if value else None,
            "scores": {q: a.score for q, a in result.answers.items()},
            "trend": asdict(result.trend) if result.trend else None,
            "watched": bool(self.store.rows("SELECT 1 FROM watched WHERE symbol = ?", data.symbol)),
        }

    @staticmethod
    def _sources(data: Financials) -> dict[str, dict]:
        """For each line, the filing it came from."""
        found = {}
        for line, origin in data.latest.origins.items():
            link = sec.document_url(data.cik, origin.accession) if data.cik and origin.accession else None
            found[line] = {"tag": origin.tag, "form": origin.form, "filed": _iso(origin.filed), "link": link}
        return found

    @staticmethod
    def _chart(prices: yahoo.History, years: int = 5) -> list[list]:
        """One closing price a week."""
        since = prices.days[-1] - timedelta(days=365 * years)
        weeks = {d - timedelta(days=d.weekday()): [d.isoformat(), round(c, 4)]
                 for d, c in zip(prices.days, prices.close, strict=True) if d >= since}
        return list(weeks.values())

    def cik(self, symbol: str) -> int | None:
        return self._identify(symbol)[0]

    def holding(self, symbol: str) -> dict | None:
        """What the user owns of one company, for a question that needs it."""
        position = self._book()[0].positions.get(symbol)
        if not position or position.shares <= portfolio.TINY:
            return None
        return {"shares": round(position.shares, 4), "paid_dollars": round(position.cost, 2),
                "first_bought": _iso(position.first), "dividends_dollars": round(position.dividends, 2)}

    # Watched companies ----------------------------------------------------

    def watch(self, symbol: str, on: bool) -> None:
        symbol = clean_symbol(symbol)
        if on:
            name = yahoo.history(symbol).name  # Fails here when there is no such symbol.
            self.store.run("INSERT INTO watched VALUES (?, ?, ?) ON CONFLICT (symbol) DO UPDATE SET name = excluded.name",
                           symbol, name, now())
        else:
            self.store.run("DELETE FROM watched WHERE symbol = ?", symbol)

    def many(self, symbols: list[str]) -> list[dict]:
        """Short results for a list. One failure does not hide the rest."""
        def one(symbol: str) -> dict:
            try:
                return self._summary(*self.analysis(symbol))
            except StockerError as error:
                return {"symbol": symbol, "error": error.as_dict()}
            except Exception as error:
                log.exception("Analysis of %s failed", symbol)
                return {"symbol": symbol,
                        "error": {"code": "failed", "params": {}, "detail": f"{type(error).__name__}: {error}"}}
        with ThreadPoolExecutor(4) as pool:
            return list(pool.map(one, symbols))

    def companies(self) -> list[dict]:
        rows = self.store.rows("SELECT symbol FROM watched ORDER BY symbol")
        held = [p.symbol for p in self._book()[0].held()]
        return self.many(sorted({r["symbol"] for r in rows} | set(held)))

    def search(self, words: str) -> list[dict]:
        words = words.strip()
        return yahoo.search(words)[:8] if words else []

    # Portfolio ------------------------------------------------------------

    def _rate(self, currency: str, day: date) -> float:
        """Dollars for one unit of a currency on a day."""
        paid, scale = {"GBp": ("GBP", 0.01), "GBX": ("GBP", 0.01), "ILA": ("ILS", 0.01),
                       "ZAc": ("ZAR", 0.01)}.get(currency, (currency, 1.0))
        if paid == "USD":
            return scale
        rate = yahoo.history(f"{paid}USD=X").close_on(day)
        if not rate:
            raise SourceError("no_exchange_rate", f"{paid} {day}", source="Yahoo Finance", currency=paid)
        return rate * scale

    def _book(self) -> tuple[portfolio.Book, dict[str, yahoo.History], list[dict], list[str]]:
        rows = self.store.transactions()
        symbols = sorted({r["symbol"] for r in rows if r["symbol"]})
        histories, failed = {}, []

        def load(symbol: str):
            try:
                return symbol, yahoo.history(symbol)
            except StockerError:
                return symbol, None
        with ThreadPoolExecutor(6) as pool:
            for symbol, history in pool.map(load, symbols):
                if history is None:
                    failed.append(symbol)
                else:
                    histories[symbol] = history
        return portfolio.replay(rows, histories, self._rate, self.today()), histories, rows, failed

    def portfolio(self) -> dict:
        book, histories, rows, failed = self._book()
        today = self.today()
        values = {}
        for p in book.held():
            history = histories.get(p.symbol)
            if history and history.price:
                values[p.symbol] = p.shares * history.price * self._rate(history.currency, today)
        unpriced = [p.symbol for p in book.held() if p.symbol not in values]
        total = sum(values.values()) + book.cash
        holdings = []
        reports = {r["symbol"]: r for r in self.many(list(values))}
        for p in sorted(book.held(), key=lambda p: -values.get(p.symbol, 0)):
            value, report = values.get(p.symbol), reports.get(p.symbol, {})
            weight = value / total if value and total > 0 else None
            advice = None
            if value and "verdict" in report:
                bought = record.at_purchase(self.store, p.symbol, p.first)
                limits = report["range"]
                advice = asdict(portfolio.advise(report["verdict"], report["reasons"], report["price"],
                                                 limits["high"] if limits else None, weight or 0, bought,
                                                 report["scores"], len(book.held())))
            holdings.append({
                "symbol": p.symbol,
                "name": report.get("name") or (histories[p.symbol].name if p.symbol in histories else ""),
                "shares": p.shares, "cost": p.cost, "value": value, "weight": weight, "dividends": p.dividends,
                "realised": p.realised, "gain": value - p.cost if value is not None else None, "first": _iso(p.first),
                "advice": advice, "report": report, "sector": report.get("sector", "other")})
        fund = self.fund()
        same = portfolio.same_money_in(fund, book.flows, today) if book.flows and not unpriced else None
        measured = risk.measure(values, histories, fund, today) if values else None
        sectors: dict[str, float] = {}
        for h in holdings:
            if h["weight"]:
                sectors[h["sector"]] = sectors.get(h["sector"], 0) + h["weight"]
        return {
            "holdings": holdings, "cash": book.cash, "total": None if unpriced else total, "unpriced": unpriced,
            "paid_in": sum(a for _, a in book.flows), "failed": failed,
            "yearly": None if unpriced else portfolio.yearly_return(book.flows, total, today),
            "fund": same, "fund_yearly": portfolio.yearly_return(book.flows, same, today) if same else None,
            "dividends": sum(p.dividends for p in book.positions.values()),
            "realised": sum(p.realised for p in book.positions.values()),
            "risk": _plain(asdict(measured)) if measured else None, "sectors": sectors,
            "transactions": [_plain(r) for r in reversed(rows)],
            "estimated_dividends": [_plain(d) for d in book.dividends if d.get("estimated")],
            "currency": self.currency(), "moved": self.store.setting("old_data_moved"),
        }

    def currency(self) -> dict:
        """The money the user wants to see, with today's rate against the dollar."""
        code = self.store.setting("currency", "USD")
        if code == "USD":
            return {"code": "USD", "rate": 1.0, "day": None}
        rate, day = yahoo.exchange_rate("USD", code)
        return {"code": code, "rate": rate, "day": day.isoformat()}

    def add_transaction(self, entry: dict) -> int:
        kind_ = entry.get("kind")
        if kind_ not in ("buy", "sell", "dividend", "deposit", "withdrawal"):
            raise BadInput("bad_entry", "kind", field="kind")
        try:
            day = date.fromisoformat(str(entry.get("day")))
        except ValueError as error:
            raise BadInput("bad_entry", "day", field="day") from error
        if day > self.today() or day.year < 1980:
            raise BadInput("bad_entry", "day", field="day")
        note = str(entry.get("note") or "")[:500]
        if kind_ in ("deposit", "withdrawal", "dividend"):
            amount = _number(entry, "amount")
        if kind_ in ("deposit", "withdrawal"):
            currency = entry.get("currency") or "USD"
            if currency not in ("USD", "EUR"):
                raise BadInput("bad_entry", "currency", field="currency")
            rate = self._rate(currency, day)
            if kind_ == "withdrawal":
                self._check(lambda rows: rows + [_row(kind_, day, amount * rate)])
            return self.store.add_transaction(kind_, day, amount, currency, rate, note=note)
        symbol = clean_symbol(entry.get("symbol"))
        prices = yahoo.history(symbol)
        rate = self._rate(prices.currency, day)
        if kind_ == "dividend":
            return self.store.add_transaction(kind_, day, amount, prices.currency, rate, symbol, note=note)
        shares, price = _number(entry, "shares"), _number(entry, "price")
        fee = _number(entry, "fee", zero=True) if entry.get("fee") not in (None, "") else 0.0
        amount = shares * price + (fee if kind_ == "buy" else -fee)
        if amount <= 0:
            raise BadInput("bad_entry", "fee", field="fee")
        # A price far from the market that day is nearly always a typing slip.
        # Prices from the source are adjusted for later splits, so undo that.
        traded = prices.close_on(day)
        if traded and not entry.get("confirmed"):
            traded *= prices.split_factor(day)
            if not 0.6 < price / traded < 1.67:
                raise BadInput("price_unlikely", symbol, symbol=symbol, price=price, market=round(traded, 2),
                               currency=prices.currency)
        if kind_ == "sell":
            self._check(lambda rows: rows + [_row(kind_, day, amount * rate, symbol, shares)])
            return self.store.add_transaction(kind_, day, amount, prices.currency, rate, symbol, shares, price, note)
        with self.store.changes():
            short = portfolio.missing_cash(self.store.transactions(), amount * rate, day)
            made = self.store.add_transaction(kind_, day, amount, prices.currency, rate, symbol, shares, price, note)
            if short > 0.005:
                self.store.add_transaction("deposit", day, short, "USD", 1.0, source="automatic", parent=made)
        return made

    def _check(self, change) -> None:
        """Refuse an entry that would sell shares never owned or spend missing cash."""
        rows = self.store.transactions()
        histories = {s: yahoo.history(s) for s in {r["symbol"] for r in change(rows) if r["symbol"]}}
        before = portfolio.replay(rows, histories, self._rate, self.today()).lowest_cash
        after = portfolio.replay(change(rows), histories, self._rate, self.today()).lowest_cash
        if after < min(before, 0) - 0.01:
            raise BadInput("not_enough_cash", "", short=-after)

    def delete_transaction(self, number: int) -> None:
        rows = self.store.transactions()
        if not any(r["id"] == number for r in rows):
            raise NotFound("no_entry", str(number))
        gone = {number} | {r["id"] for r in rows if r["parent"] == number}
        self._check(lambda all_rows: [r for r in all_rows if r["id"] not in gone])
        with self.store.changes():
            for one in gone:
                self.store.run("DELETE FROM transactions WHERE id = ?", one)

    # Ideas ----------------------------------------------------------------

    def ideas(self, wanted: int = 24) -> dict:
        """Good companies whose price looks low, from the table of all US companies.

        The table gives a first list. Every company shown then gets the same full
        analysis as its own page, so a rating here always matches the page.
        """
        def good(r: peer_table.Row) -> bool:
            m = r.measures
            if not r.earnings or r.earnings <= 0 or not r.shares or r.kind == UNPROFITABLE:
                return False
            if r.end < (self.today() - timedelta(days=200)).isoformat():
                return False
            if r.kind in (BANK, INSURER):
                return m.get("return_on_equity", 0) > 0.10 and m.get("equity_to_assets", 0) > 0.07 and r.size > 1e10
            if r.kind == PROPERTY:
                return m.get("debt_to_assets", 1) < 0.5 and m.get("payout", 9) < 0.9 and r.size > 2e9
            return (r.size > 1e9 and m.get("return_on_capital", 0) > 0.12 and m.get("interest_cover", 0) > 4
                    and m.get("cash_per_profit", 0) > 0.8 and m.get("sales_growth", -1) > 0.0
                    and m.get("profit_growth", -1) > 0.0)
        first = [r for r in self.rows if good(r)]
        quotes = yahoo.quotes([r.symbol for r in first])
        cheap = []
        for row in first:
            value = quotes.get(row.symbol, {}).get("marketCap")
            if value and value > 1e9:
                cheap.append((row.earnings / value + 0.5 * min(0.15, row.measures.get("sales_growth", 0)), row))
        cheap.sort(key=lambda pair: -pair[0])
        reports = self.many([row.symbol for _, row in cheap[:wanted * 2]])
        order = {"attractive": 0, "fair": 1}
        shown = [r for r in reports if r.get("verdict") in order and r["range"] and r["price"] <= r["range"]["middle"]]

        def strength(report: dict) -> float:
            """Best business first. The widest gap to the estimate is often a figure that misleads."""
            marks = [v for q, v in report["scores"].items() if q != PRICE and v is not None]
            return sum(marks) / len(marks) if marks else 0.0
        shown.sort(key=lambda r: (order[r["verdict"]], -strength(r)))
        return {"looked_at": len(self.rows), "passed": len(first), "priced": len(cheap),
                "failed": [r["symbol"] for r in reports if "error" in r], "companies": shown[:wanted],
                "table_made": _iso(self.rows_made), "made": now(), "past": _past_test()}

    # Economy, record, alerts ------------------------------------------------

    def economy_page(self) -> dict:
        state, rates = self.economy()
        return {"gauges": [_plain(asdict(g)) for g in state.gauges.values()], "pressures": state.pressures,
                "exposed": {p: economics.EXPOSED[p] for p in state.pressures}, "missing": state.missing,
                "stale": state.stale, "ten_year": rates.ten_year, "credit_spread": rates.credit_spread,
                "asked_return": rates.ten_year + 0.045}

    def track_record(self) -> dict:
        rows, today = record.saved(self.store), self.today()
        first_span = timedelta(days=min(record.SPANS.values()))
        old = sorted({r["symbol"] for r in rows if r["day"] + first_span <= today})

        def load(symbol: str) -> yahoo.History | None:
            try:
                return yahoo.history(symbol)
            except StockerError:
                return None  # The page says which ones have no price.
        with ThreadPoolExecutor(8) as pool:
            histories = dict(zip(old, pool.map(load, old), strict=True))
        fund = self.fund() if old else None
        shown, results = [], []
        for row in rows:
            symbol, history = row["symbol"], histories.get(row["symbol"])
            found = record.outcome(row, history, fund, today) if history else {}
            results.append((row["verdict"], found))
            due = [m for m, days in record.SPANS.items() if row["day"] + timedelta(days=days) <= today]
            shown.append({"symbol": symbol, "day": row["day"].isoformat(), "verdict": row["verdict"],
                          "price": row["price"], "currency": row["currency"], "middle": row["middle"],
                          "outcomes": found, "no_price": [m for m in due if m not in found]})
        archive = self.store.rows("SELECT kind, symbol, day, body FROM archive ORDER BY day DESC LIMIT 500")
        return {"ratings": shown[::-1], "summary": record.summarise(results), "archive": archive,
                "past": _past_test(), "first": rows[0]["day"].isoformat() if rows else None}

    def check_alerts(self) -> int:
        """Compare holdings and watched companies with what was last seen."""
        held = {p.symbol for p in self._book()[0].held()}
        symbols = held | {r["symbol"] for r in self.store.rows("SELECT symbol FROM watched")}
        added = 0
        seen = self.store.setting("last_periods", {})
        for report in self.many(sorted(symbols)):
            if "error" in report:
                continue
            symbol, price, limits = report["symbol"], report["price"], report["range"]
            found = []
            if symbol in seen and report["period_end"] > seen[symbol]:
                found.append(("results", report["period_end"], {"period": report["period_end"]}))
            seen[symbol] = report["period_end"]
            if report["verdict"] == "attractive":
                found.append(("buy_below", report["period_end"], {"price": price, "limit": limits["buy_below"]}))
            if symbol in held and report["verdict"] == "avoid":
                found.append(("case_broken", report["period_end"], {"reason": report["reasons"][0]}))
            if symbol in held and limits and price > limits["high"]:
                found.append(("above_range", report["period_end"], {"price": price, "limit": limits["high"]}))
            for what, mark, params in found:
                # The key holds the reporting period, so one event is told once.
                key = f"{symbol}:{what}:{mark}"
                with self.store.changes():  # The button and the timer may both be checking.
                    if self.store.rows("SELECT 1 FROM alerts WHERE key = ?", key):
                        continue
                    self.store.run("INSERT INTO alerts (key, symbol, kind, made, params) VALUES (?,?,?,?,?)", key,
                                   symbol, what, now(), _json({**params, "currency": report["currency"]}))
                    added += 1
        next_round = forward.due(self.store)
        if next_round and self.today() >= next_round:
            with self.store.changes():
                key = f"test:{next_round}"
                if not self.store.rows("SELECT 1 FROM alerts WHERE key = ?", key):
                    self.store.run("INSERT INTO alerts (key, symbol, kind, made, params) VALUES (?,?,?,?,?)", key, "",
                                   "test_due", now(), "{}")
                    added += 1
        self.store.set("last_periods", seen)
        self.store.set("alerts_checked", now())
        return added


def _past_test() -> dict | None:
    """Results of running the rules on past dates, made before release."""
    path = paths.BUNDLED / "past_test.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def _iso(day: date | None) -> str | None:
    return day.isoformat() if day else None


def _plain(value):
    """Dates as text, tuples as lists, at any depth."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value.isoformat() if isinstance(value, (date, datetime)) else value


def _number(entry: dict, name: str, zero: bool = False) -> float:
    try:
        value = float(str(entry.get(name)).replace(",", "."))
    except ValueError as error:
        raise BadInput("bad_entry", name, field=name) from error
    if not (value >= 0 if zero else value > 0) or value > 1e12 or value != value:
        raise BadInput("bad_entry", name, field=name)
    return value


def _row(kind_: str, day: date, dollars: float, symbol: str | None = None, shares: float | None = None) -> dict:
    return {"id": 10**12, "kind": kind_, "day": day, "amount": dollars, "rate": 1.0, "symbol": symbol,
            "shares": shares, "currency": "USD", "parent": None}
