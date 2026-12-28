"""The forward test: what is kept, when it counts, and that nothing can be changed afterwards."""
import re
import sqlite3
import time
from datetime import date, timedelta

import pytest
from conftest import TODAY, prices, steady_firm

from stocker import forward, paths, store
from stocker import service as service_module
from stocker.claude_code import Answer, Unavailable
from stocker.claude_reader import Reader
from stocker.errors import BadInput, StockerError
from stocker.sources.yahoo import History

SYMBOLS = ["GOOD", "BIG", "THIRD"]


def view(chance):
    point = [{"text": "Sales grow.", "source": None}]
    return {"summary": "Earns {{return_on_capital}}.", "case_for": point, "case_against": point, "chance": chance}


@pytest.fixture
def trial(world, monkeypatch):
    """A test on three companies, with a day that can be moved and Claude's answers set by hand."""
    world.shares["THIRD"], world.figures["THIRD"] = prices("THIRD", first=30, yearly=0.2), steady_firm(last=date(2026, 3, 31))
    world.figures["THIRD"].symbol, world.figures["THIRD"].name = "THIRD", "Third Company"
    world.day, world.sent = date(2025, 1, 6), []
    world.answers = {"GOOD": 62, "BIG": 50, "THIRD": 30}
    monkeypatch.setattr(service_module.Service, "today", lambda self: world.day)
    world.store.set("test_list", SYMBOLS)

    def ask(rules, text, schema, tell):
        symbol = re.search(r"your view on .* \((\w+)\)", text).group(1)
        world.sent.append((symbol, rules, text))
        said = world.answers[symbol]
        said = said.pop(0) if isinstance(said, list) else said
        if isinstance(said, Exception):
            raise said
        return Answer(view(said), "claude-opus-5-6")
    made = forward.Forward(world.store, world.service, Reader(world.store, world.service, ask, lambda: None))
    made.wait = 0.0

    def run(what, *args):
        getattr(made, what)(*args)
        for _ in range(1000):
            if not made._run["running"]:
                return made._run
            time.sleep(0.01)
        raise AssertionError("no end")
    made.run, made.world = run, world
    return made


def test_a_round_from_start_to_end(trial, monkeypatch):
    monkeypatch.setattr(forward, "AT_ONCE", 1)
    assert trial.page()["may_start"] and trial.page()["rounds"] == [] and trial.page()["results"] == {}
    assert trial.run("begin")["done"] == 3
    page = trial.page()["rounds"][0]
    assert page["missing"] == {"stocker": 0, "claude": 3} and page["companies"][0]["claude"] is None
    assert trial.run("go_on", "claude")["done"] == 3
    page = trial.page()
    round_ = page["rounds"][0]
    assert {c["symbol"]: c["claude"]["verdict"] for c in round_["companies"]} == {
        "GOOD": "ahead", "BIG": "undecided", "THIRD": "behind"}
    assert round_["missing"]["claude"] == 0 and page["next"] == "2025-04-07" and not page["may_start"]
    assert set(round_["companies"][0]["claude"]["figures"]) == {"return_on_capital"}  # Only what the text names.


def test_claude_does_not_see_what_stocker_thinks(trial):
    trial.run("begin")
    trial.run("go_on", "claude")
    for _, rules, text in trial.world.sent:
        assert "at most 2 times" in rules and "Do not give a rating" not in rules and "from 1 to 99" in rules
        assert not any(name in text for name in ("buy_below", "middle_value", "cautious_value", "hopeful_value", "attractive"))
        assert not any(w in text.lower() for w in ("verdict", "holding", "chance"))
    # One company at a time: the others on the list are not named.
    assert all(sum(f"({s})" in text for s in SYMBOLS) == 1 for _, _, text in trial.world.sent)


@pytest.mark.parametrize("change", ["UPDATE views SET chance = 99", "DELETE FROM views", "UPDATE rounds SET day = '2020-01-01'",
                                    "DELETE FROM rounds"])
def test_nothing_can_be_changed_afterwards(trial, change):
    trial.run("begin")
    trial.run("go_on", "claude")
    before = trial.page()["rounds"]
    with pytest.raises(sqlite3.DatabaseError):
        trial.store.run(change)
    assert trial.page()["rounds"] == before


def test_rounds_keep_their_distance(trial):
    trial.run("begin")
    trial.world.day += timedelta(days=90)
    with pytest.raises(BadInput) as caught:
        trial.begin()
    assert caught.value.code == "test_too_early" and caught.value.params["day"] == "2025-04-07"
    trial.world.day += timedelta(days=1)
    assert trial.run("begin")["done"] == 3 and len(trial.page()["rounds"]) == 2


def test_a_round_closes_after_two_weeks(trial):
    trial.run("begin")
    trial.world.day += timedelta(days=15)
    with pytest.raises(BadInput) as caught:
        trial.go_on("claude")
    assert caught.value.code == "test_closed" and not trial.page()["rounds"][0]["open"]


def test_a_round_that_closes_while_claude_works(trial, monkeypatch):
    monkeypatch.setattr(forward, "AT_ONCE", 1)
    trial.run("begin")
    real = trial.reader.answer

    def slow(symbol, *rest):
        found = real(symbol, *rest)
        trial.world.day = date(2025, 2, 20)
        return found
    trial.reader.answer = slow
    run = trial.run("go_on", "claude")
    assert run["stopped"]["code"] == "test_closed"


def test_a_spent_allowance_stops_the_round_and_it_goes_on_later(trial, monkeypatch):
    monkeypatch.setattr(forward, "AT_ONCE", 1)
    trial.run("begin")
    trial.world.answers["BIG"] = [Unavailable("claude_plan_limit_until", time="2025-01-06T15:00:00+00:00"), 70]
    run = trial.run("go_on", "claude")
    assert run["stopped"]["code"] == "claude_plan_limit_until" and run["done"] == 1 and run["failed"] == {}
    # A restart of Stocker loses nothing.
    again = forward.Forward(trial.store, trial.service, trial.reader)
    assert again.page()["rounds"][0]["missing"]["claude"] == 2 and again.page()["running"] is None
    run = trial.run("go_on", "claude")
    assert (run["total"], run["done"], run["stopped"]) == (2, 2, None)


def test_one_company_that_fails_does_not_stop_the_rest(trial):
    trial.run("begin")
    trial.world.answers["BIG"] = Unavailable("claude_refused")
    trial.world.answers["THIRD"] = ValueError("a mistake")
    run = trial.run("go_on", "claude")
    assert run["done"] == 1 and {s: e["code"] for s, e in run["failed"].items()} == {"BIG": "claude_refused", "THIRD": "failed"}
    assert trial.page()["rounds"][0]["missing"]["claude"] == 2


def test_a_busy_claude_is_asked_again(trial):
    trial.run("begin")
    busy = Unavailable("claude_busy")
    trial.world.answers.update(GOOD=[busy, busy, 80], BIG=[busy, busy, busy, 80])
    run = trial.run("go_on", "claude")
    assert run["done"] == 2 and run["failed"]["BIG"]["code"] == "claude_busy"


@pytest.mark.parametrize("chance", [0, 100, -5, True, "60", None])
def test_impossible_chances_are_not_kept(trial, chance):
    trial.run("begin")
    trial.world.answers["GOOD"] = chance
    assert trial.run("go_on", "claude")["failed"]["GOOD"]["code"] == "claude_incomplete"


def test_pause_and_no_second_run(trial, monkeypatch):
    monkeypatch.setattr(forward, "AT_ONCE", 1)
    trial.run("begin")
    real = trial.reader.answer

    def slow(symbol, *rest):
        with pytest.raises(BadInput) as caught:
            trial.go_on("claude")
        assert caught.value.code == "test_running"
        trial.pause()
        return real(symbol, *rest)
    trial.reader.answer = slow
    run = trial.run("go_on", "claude")
    assert run["done"] == 1 and run["stopped"] is None and trial.page()["rounds"][0]["missing"]["claude"] == 2


def test_claude_that_is_not_connected_is_told_at_once(trial):
    trial.run("begin")

    def no():
        raise Unavailable("claude_sign_in")
    trial.reader.require = no
    with pytest.raises(StockerError) as caught:
        trial.go_on("claude")
    assert caught.value.code == "claude_sign_in"


def test_stocker_side_says_what_it_could_not_rate(trial):
    del trial.world.figures["BIG"]
    trial.world.shares["THIRD"].currency = "EUR"
    trial.service._made.clear()
    run = trial.run("begin")
    assert run["done"] == 1 and {s: e["code"] for s, e in run["failed"].items()} == {
        "BIG": "no_statements", "THIRD": "test_not_dollars"}


# Results ---------------------------------------------------------------------------

def walk(rate, start=date(2025, 1, 1), end=date(2026, 6, 30)):
    return prices("X", start, end, yearly=rate)


def test_lead_starts_with_the_next_close_and_pays_costs():
    monday = date(2025, 1, 6)
    share, fund = walk(0.30), walk(0.10)
    share.total[share.days.index(monday)] = 1.0  # The price of the day itself must not be used.
    found = forward.lead(share, fund, monday, 12, TODAY)
    assert found == pytest.approx(1.30 * 0.999 ** 2 - 1.10, abs=0.002)
    # Named on a Saturday, bought on Monday.
    share.total[share.days.index(monday)] = share.close[share.days.index(monday)]
    start = share.days.index(monday)
    gain = share.total_on(monday + timedelta(days=91)) / share.total[start]
    base = fund.total_on(monday + timedelta(days=91)) / fund.total[start]
    assert forward.lead(share, fund, date(2025, 1, 4), 3, TODAY) == pytest.approx(gain * 0.999 ** 2 - base)


def test_lead_waits_for_the_last_day():
    share = walk(0.1)
    end = date(2025, 1, 7) + timedelta(days=365)
    assert forward.lead(share, share, date(2025, 1, 6), 12, end) is None
    assert forward.lead(share, share, date(2025, 1, 6), 12, end + timedelta(days=1)) is not None


def test_a_share_that_stopped_trading_counts_at_its_last_price():
    fund, gone = walk(0.0), walk(-0.9, end=date(2025, 6, 2))
    found = forward.lead(gone, fund, date(2025, 1, 6), 12, TODAY)
    assert found == pytest.approx(gone.total[-1] / gone.total[4] * 0.999 ** 2 - 1)
    gone.stale = True  # Old saved prices say nothing about whether it still trades.
    with pytest.raises(LookupError):
        forward.lead(gone, fund, date(2025, 1, 6), 12, TODAY)
    with pytest.raises(LookupError):
        forward.lead(History("X", "USD", [], [], []), fund, date(2025, 1, 6), 12, TODAY)


def test_results_side_by_side(trial):
    trial.run("begin")
    trial.run("go_on", "claude")
    trial.world.day = date(2025, 4, 1)
    assert trial.page()["results"] == {}
    trial.world.day = TODAY
    results = trial.page()["results"]
    assert set(results) == {"3", "6", "12"}
    year = results["12"]
    # Claude picked GOOD, which grows like the fund, so only the costs are left.
    assert year["claude"]["average"] == pytest.approx(1.07 * (0.999 ** 2 - 1), abs=1e-3)
    assert year["claude"]["list"] == pytest.approx((0.13) / 3, abs=0.01) and year["claude"]["ahead"] == 0
    assert not year["claude"]["enough"] and not year["claude"]["passed"]
    picked = [c["symbol"] for c in trial.page()["rounds"][0]["companies"] if c["stocker"]["verdict"] == "attractive"]
    assert year["stocker"]["each"][0]["picks"] == len(picked)
    if not picked:
        assert year["stocker"]["average"] == 0


def test_a_missing_price_is_counted_and_not_hidden(trial):
    trial.run("begin")
    trial.world.answers["THIRD"] = 90
    trial.run("go_on", "claude")
    trial.world.day = TODAY
    del trial.world.shares["THIRD"]
    year = trial.page()["results"]["12"]["claude"]
    assert year["lost"] == 1 and year["each"][0]["picks"] == 2


def test_a_side_that_was_mostly_silent_does_not_count(trial):
    trial.run("begin")
    trial.world.answers["BIG"] = Unavailable("claude_refused")
    trial.run("go_on", "claude")
    trial.world.day = TODAY
    assert "claude" not in trial.page()["results"]["12"] and "stocker" in trial.page()["results"]["12"]


def rows(leads, whole=0.0):
    return [{"round": i, "lead": x, "picks": 5, "lost": 0, "list": whole} for i, x in enumerate(leads)]


@pytest.mark.parametrize("leads, whole, enough, passed", [
    ([0.1] * 11, 0, False, False), ([0.1] * 12, 0, True, True), ([0.1] * 12, 0.2, True, False),
    ([0.5] * 7 + [-0.01] * 5, 0, True, False), ([0.1] * 8 + [-0.01] * 4, 0, True, True), ([-0.1] * 12, -0.2, True, False),
])
def test_when_a_side_has_passed(leads, whole, enough, passed):
    found = forward.Forward._judge(rows(leads, whole))
    assert (found["enough"], found["passed"]) == (enough, passed)


# The list, the reminder and older files ------------------------------------------------

def test_the_list_from_the_start(trial):
    trial.store.run("DELETE FROM settings WHERE key = 'test_list'")
    assert len(trial.symbols()) == len(set(trial.symbols())) == 64 and "BRK-B" in trial.symbols()


def test_changing_the_list(trial, monkeypatch):
    monkeypatch.setattr(forward, "SMALLEST", 2)
    trial.run("begin")
    assert trial.set_symbols(" good, big;GOOD\n") == ["GOOD", "BIG"]
    assert len(trial.page()["rounds"][0]["companies"]) == 3
    for text, code in (("GOOD", "test_list_size"), ("GOOD BIG NOPE", "test_list_unknown"), ("GOOD B$G", "bad_symbol"),
                       ("", "test_list_size"), (" ".join(f"A{i}" for i in range(101)), "test_list_size")):
        with pytest.raises(BadInput) as caught:
            trial.set_symbols(text)
        assert caught.value.code == code
    assert trial.symbols() == ["GOOD", "BIG"]


def test_the_next_round_is_announced_once(trial):
    trial.service.check_alerts()
    trial.run("begin")
    trial.service.check_alerts()
    assert trial.store.rows("SELECT 1 FROM alerts WHERE kind = 'test_due'") == []
    trial.world.day += timedelta(days=91)
    trial.service.check_alerts()
    trial.service.check_alerts()
    assert len(trial.store.rows("SELECT 1 FROM alerts WHERE kind = 'test_due'")) == 1


def test_a_file_of_the_first_format_is_brought_up_to_date(own_folder):
    old = sqlite3.connect(paths.database())
    old.executescript(store.FIRST)
    old.execute("INSERT INTO watched VALUES ('GOOD', 'Good', '2026-01-01')")
    old.execute("PRAGMA user_version = 1")
    old.commit()
    old.close()
    for _ in range(2):
        opened = store.Store()
        assert opened.rows("SELECT symbol FROM watched") == [{"symbol": "GOOD"}]
        assert opened.rows("SELECT * FROM rounds") == [] and opened.rows("PRAGMA user_version")[0]["user_version"] == 2
        opened.close()


def test_the_pages_of_the_window(web, world, monkeypatch):
    world.store.set("test_list", ["GOOD", "BIG"])
    assert web.get("/api/test").get_json()["may_start"] is True
    assert web.send("/api/test/begin").status_code == 200
    for _ in range(500):
        if not web.get("/api/test").get_json()["running"]["running"]:
            break
        time.sleep(0.01)
    assert web.get("/api/test").get_json()["rounds"][0]["missing"]["stocker"] == 0
    assert web.send("/api/test/begin").get_json()["error"]["code"] == "test_too_early"
    assert web.send("/api/test/other").status_code == 400 and web.send("/api/test/pause").status_code == 200
    assert web.send("/api/test/list", {"symbols": "GOOD"}).get_json()["error"]["code"] == "test_list_size"
    assert web.post("/api/test/begin").status_code == 403
