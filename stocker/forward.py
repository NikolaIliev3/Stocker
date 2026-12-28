"""The forward test: Stocker, Claude and an S&P 500 fund side by side.

The rules are in docs/forward-test.md and were written before the first view.
Only what is said before the result is known counts, so the database refuses to
change or delete a round, a rating or a view.
"""
from __future__ import annotations

import bisect
import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from statistics import mean

from .claude_reader import Reader
from .errors import BadInput, StockerError
from .record import SPANS
from .sources import yahoo
from .store import Store, now

log = logging.getLogger(__name__)
LIST = """KO GOOGL HD MCD PG META MSFT AMZN MS AAPL PEP WMT ABBV AMD DELL JPM NVDA CRM GS PFE CAT DE UPS FDX LOW COST
XOM CVX V MA BLK LMT RTX TSLA JNJ TGT TXN MDLZ SPGI ABT AMGN AXP BA BAC BMY C GE HON INTC LLY MRK NKE SBUX TMO UNH WFC
NOC BRK-B VLO NET EBAY MMM SONY CSCO""".split()
SMALLEST, LARGEST = 10, 100
BETWEEN = timedelta(days=91)
OPEN_FOR = timedelta(days=14)
AHEAD, BEHIND = 55, 45  # percent
COST = 0.001  # for each purchase and each sale
ROUNDS_NEEDED, ROUNDS_AHEAD, SPOKEN_ABOUT = 12, 2 / 3, 0.9
SIDES = ("stocker", "claude")
AT_ONCE = 2
# Trouble that every other company would meet too.
STOPS = {"claude_not_installed", "claude_sign_in", "claude_not_plan", "claude_account", "claude_plan_limit",
         "claude_plan_limit_until", "claude_extra_usage", "claude_no_connection", "claude_no_model",
         "claude_program_failed", "test_closed"}


def stance(chance: int) -> str:
    return "ahead" if chance >= AHEAD else "behind" if chance <= BEHIND else "undecided"


def picked(side: str, view: dict) -> bool:
    return view["verdict"] == ("attractive" if side == "stocker" else "ahead")


def due(store: Store) -> date | None:
    """The first day on which the next round may start. None before the first."""
    rows = store.rows("SELECT MAX(day) AS day FROM rounds")
    return date.fromisoformat(rows[0]["day"]) + BETWEEN if rows[0]["day"] else None


def lead(history: yahoo.History, fund: yahoo.History, said: date, months: int, today: date) -> float | None:
    """Return after costs since the first close after ``said``, less the fund's.
    None while it is too early. Raises LookupError where a price is missing."""
    end = None
    i = bisect.bisect_right(history.days, said)
    if i < len(history.days):
        end = history.days[i] + timedelta(days=SPANS[months])
    if (end or said + timedelta(days=SPANS[months])) >= today:
        return None
    if end is None or (history.days[i] - said).days > 10:
        raise LookupError("no first price")
    if history.days[-1] < end - timedelta(days=7):
        if history.stale:
            raise LookupError("old prices")
        last = history.total[-1]  # It no longer trades: its last price counts.
    else:
        last = history.total_on(end)
    before, after = fund.total_on(history.days[i]), fund.total_on(end)
    if not (last and history.total[i] and before and after):
        raise LookupError("no price")
    return last / history.total[i] * (1 - COST) ** 2 - after / before


class Forward:
    def __init__(self, store: Store, service, reader: Reader):
        self.store, self.service, self.reader = store, service, reader
        self._lock = threading.Lock()
        self._run: dict | None = None
        self._halt = threading.Event()
        self.wait = 30.0  # seconds before a busy Claude is asked again

    # The list ---------------------------------------------------------------

    def symbols(self) -> list[str]:
        return self.store.setting("test_list") or list(LIST)

    def set_symbols(self, text: str) -> list[str]:
        from .service import clean_symbol
        wanted = list(dict.fromkeys(clean_symbol(s) for s in re.split(r"[\s,;]+", text) if s))
        if not SMALLEST <= len(wanted) <= LARGEST:
            raise BadInput("test_list_size", field="test_list", least=SMALLEST, most=LARGEST, count=len(wanted))
        known = set(self.symbols())
        found = self.service.many([s for s in wanted if s not in known])
        wrong = [r["symbol"] for r in found if "error" in r or r["currency"] != "USD"]
        if wrong:
            raise BadInput("test_list_unknown", field="test_list", symbols=", ".join(wrong))
        self.store.set("test_list", wanted)
        return wanted

    # Rounds ------------------------------------------------------------------

    def _rounds(self) -> list[dict]:
        rows = self.store.rows("SELECT * FROM rounds ORDER BY id")
        for row in rows:
            row["day"], row["symbols"] = date.fromisoformat(row["day"]), json.loads(row["symbols"])
        return rows

    def _views(self, number: int) -> dict[str, dict[str, dict]]:
        found: dict[str, dict[str, dict]] = {side: {} for side in SIDES}
        for row in self.store.rows("SELECT * FROM views WHERE round = ? ORDER BY id", number):
            row["day"], row["body"] = date.fromisoformat(row["day"]), json.loads(row["body"])
            found[row["side"]][row["symbol"]] = row
        return found

    def _is_open(self, round_: dict) -> bool:
        return self.service.today() <= round_["day"] + OPEN_FOR

    def begin(self) -> None:
        """Start a round with Stocker's own ratings, which cost nothing."""
        with self._lock:
            self._not_running()
            first_day = due(self.store)
            if first_day and self.service.today() < first_day:
                raise BadInput("test_too_early", day=first_day.isoformat())
            self.store.run("INSERT INTO rounds (day, symbols) VALUES (?, ?)", self.service.today().isoformat(),
                           json.dumps(self.symbols()))
            self._launch("stocker")

    def go_on(self, side: str, language: str = "en") -> None:
        if side not in SIDES:
            raise BadInput("bad_entry", side, field="side")
        if side == "claude":
            self.reader.require()
        with self._lock:
            self._not_running()
            self._launch(side, language)

    def pause(self) -> None:
        self._halt.set()

    def _not_running(self) -> None:
        if self._run and self._run["running"]:
            raise BadInput("test_running")

    def _launch(self, side: str, language: str = "en") -> None:
        rounds = self._rounds()
        if not rounds or not self._is_open(rounds[-1]):
            raise BadInput("test_closed")
        round_ = rounds[-1]
        said = self._views(round_["id"])[side]
        left = [s for s in round_["symbols"] if s not in said]
        self._halt.clear()
        self._run = run = {"side": side, "total": len(left), "done": 0, "failed": {}, "stopped": None,
                           "running": True, "at": []}
        threading.Thread(target=self._work, args=(run, round_, left, language), daemon=True).start()

    def _work(self, run: dict, round_: dict, left: list[str], language: str) -> None:
        def one(symbol: str) -> None:
            if self._halt.is_set():
                return
            run["at"].append(symbol)
            try:
                if not self._is_open(round_):
                    raise BadInput("test_closed")
                (self._rate if run["side"] == "stocker" else self._ask)(round_, symbol, language)
                run["done"] += 1
            except StockerError as error:
                if error.code in STOPS:
                    self._halt.set()
                    run["stopped"] = error.as_dict()
                else:
                    run["failed"][symbol] = error.as_dict()
            except Exception as error:  # noqa: BLE001 - one company must not end the round
                log.exception("Forward test failed for %s", symbol)
                run["failed"][symbol] = {"code": "failed", "params": {}, "detail": f"{type(error).__name__}: {error}"}
            finally:
                run["at"].remove(symbol)
        try:
            with ThreadPoolExecutor(4 if run["side"] == "stocker" else AT_ONCE) as pool:
                list(pool.map(one, left))
        finally:
            run["running"] = False

    def _save(self, round_: dict, symbol: str, side: str, verdict: str, price: float, body: dict,
              chance: int | None = None) -> None:
        self.store.run("INSERT INTO views (round, symbol, side, day, made, price, verdict, chance, body)"
                       " VALUES (?,?,?,?,?,?,?,?,?)", round_["id"], symbol, side, self.service.today().isoformat(), now(),
                       price, verdict, chance, json.dumps(body, ensure_ascii=False))

    def _rate(self, round_: dict, symbol: str, language: str) -> None:
        report = self.service.many([symbol])[0]
        if "error" in report:
            error = report["error"]
            raise StockerError(error["code"], error["detail"], **error["params"])
        if report["currency"] != "USD":
            raise BadInput("test_not_dollars")
        self._save(round_, symbol, "stocker", report["verdict"], report["price"],
                   {k: report[k] for k in ("name", "reasons", "range", "scores", "period_end")})

    def _ask(self, round_: dict, symbol: str, language: str) -> None:
        for left in (2, 1, 0):
            try:
                page, given = self.reader.answer(symbol, "view", language)
                break
            except StockerError as error:
                if error.code != "claude_busy" or not left or self._halt.wait(self.wait):
                    raise
        chance = given["content"]["chance"]
        if isinstance(chance, bool) or not isinstance(chance, int) or not 1 <= chance <= 99:
            raise StockerError("claude_incomplete", f"chance {chance!r}")
        self._save(round_, symbol, "claude", stance(chance), page["price"], {**given, "language": language}, chance)

    # Results --------------------------------------------------------------------

    def page(self) -> dict:
        today, rounds = self.service.today(), self._rounds()
        views = {r["id"]: self._views(r["id"]) for r in rounds}
        first_day = due(self.store)
        shown = []
        for round_ in reversed(rounds):
            mine = views[round_["id"]]
            shown.append({
                "id": round_["id"], "day": round_["day"].isoformat(), "open": self._is_open(round_),
                "closes": (round_["day"] + OPEN_FOR).isoformat(), "count": len(round_["symbols"]),
                "missing": {side: sum(s not in mine[side] for s in round_["symbols"]) for side in SIDES},
                "companies": [{"symbol": s, "name": mine["stocker"][s]["body"]["name"] if s in mine["stocker"] else s,
                               **{side: self._shown(mine[side].get(s)) for side in SIDES}} for s in round_["symbols"]]})
        run = self._run
        return {"symbols": self.symbols(), "rounds": shown, "results": self._results(rounds, views, today),
                "next": first_day.isoformat() if first_day else None, "may_start": not first_day or today >= first_day,
                "needed": ROUNDS_NEEDED, "running": {**run, "at": list(run["at"]), "failed": dict(run["failed"])}
                if run else None}

    @staticmethod
    def _shown(view: dict | None) -> dict | None:
        if not view:
            return None
        kept = {"day": view["day"].isoformat(), "price": view["price"], "verdict": view["verdict"],
                "chance": view["chance"]}
        if view["side"] == "claude":
            body = view["body"]
            kept.update({k: body[k] for k in ("content", "model", "report_problem")})
            named = set(re.findall(r"\{\{\s*(\w+)\s*\}\}", json.dumps(body["content"])))
            kept["figures"] = {name: figure for name, figure in body["figures"].items() if name in named}
        return kept

    def _results(self, rounds: list[dict], views: dict, today: date) -> dict:
        shortest = timedelta(days=min(SPANS.values()))
        old = {s for r in rounds for side in SIDES for s, v in views[r["id"]][side].items() if v["day"] + shortest < today}
        if not old:
            return {}
        fund = self.service.fund()

        def load(symbol: str) -> yahoo.History | None:
            try:
                return yahoo.history(symbol)
            except StockerError as error:
                log.warning("No prices for %s in the forward test: %s", symbol, error)
                return None
        with ThreadPoolExecutor(8) as pool:
            histories = dict(zip(sorted(old), pool.map(load, sorted(old)), strict=True))

        def leads(said: dict[str, dict], months: int) -> tuple[list[float], int] | None:
            """Leads and the number without a price. None while one is too early."""
            found, lost = [], 0
            for symbol, view in said.items():
                if view["day"] + timedelta(days=SPANS[months]) >= today:
                    return None
                history = histories.get(symbol)
                try:
                    one = lead(history, fund, view["day"], months, today) if history else 0.0
                except LookupError:
                    history = None
                if not history:
                    lost += 1
                elif one is None:
                    return None
                else:
                    found.append(one)
            return found, lost

        table: dict[str, dict] = {}
        for months in SPANS:
            for round_ in rounds:
                sides = views[round_["id"]]
                everyone = leads(sides["stocker"], months)
                for side in SIDES:
                    said = sides[side]
                    if len(said) < SPOKEN_ABOUT * len(round_["symbols"]):
                        continue
                    picks = {s: v for s, v in said.items() if picked(side, v)}
                    # Nothing picked means the fund is held, so there must still be a result to wait for.
                    if leads(said, months) is None or not everyone or not everyone[0]:
                        continue
                    found, lost = leads(picks, months)
                    if picks and not found:
                        continue
                    table.setdefault(str(months), {}).setdefault(side, []).append(
                        {"round": round_["id"], "lead": mean(found) if found else 0.0, "picks": len(picks), "lost": lost,
                         "list": mean(everyone[0])})
        return {months: {side: self._judge(rows) for side, rows in sides.items()} for months, sides in table.items()}

    @staticmethod
    def _judge(rows: list[dict]) -> dict:
        average, whole = mean(r["lead"] for r in rows), mean(r["list"] for r in rows)
        ahead = sum(r["lead"] > 0 for r in rows)
        enough = len(rows) >= ROUNDS_NEEDED
        return {"rounds": len(rows), "average": average, "list": whole, "ahead": ahead, "enough": enough,
                "passed": enough and average > 0 and average > whole and ahead >= ROUNDS_AHEAD * len(rows),
                "lost": sum(r["lost"] for r in rows), "each": rows}
