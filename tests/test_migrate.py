"""The old app's data must arrive complete, or be named as unreadable."""
import json
import zipfile
from datetime import date

import pytest

from stocker import migrate, portfolio

HOLDINGS = {"holdings": [
    {"symbol": "aapl", "quantity": 10, "buy_price": 150.5, "buy_date": "2025-03-04T10:00:00", "notes": "дългосрочно"},
    {"symbol": "KO", "quantity": "3.5", "buy_price": "60", "buy_date": "2025-05-06"},
]}


def put(folder, name, data, encoding="utf-8"):
    (folder / name).write_bytes(json.dumps(data, ensure_ascii=False).encode(encoding))


def test_totals_are_the_same(own_folder, store):
    put(own_folder, "holdings.json", HOLDINGS)
    summary = migrate.run(store)
    before = sum(float(h["quantity"]) * float(h["buy_price"]) for h in HOLDINGS["holdings"])
    book = portfolio.replay(store.transactions(), today=date(2026, 6, 30))
    assert summary.holdings == 2 and not summary.skipped
    assert sum(x.cost for x in book.held()) == pytest.approx(before) == pytest.approx(summary.holdings_cost)
    assert {x.symbol: x.shares for x in book.held()} == {"AAPL": 10, "KO": 3.5}
    assert book.cash == pytest.approx(0)
    assert store.transactions()[0]["note"] == "дългосрочно" or store.transactions()[1]["note"] == "дългосрочно"


def test_old_windows_letters(own_folder, store):
    put(own_folder, "holdings.json", HOLDINGS, "cp1251")
    assert migrate.run(store).holdings == 2
    assert "дългосрочно" in {r["note"] for r in store.transactions()}


def test_copy_is_made_first_and_old_files_stay(own_folder, store):
    put(own_folder, "holdings.json", HOLDINGS)
    (own_folder / "ml").mkdir()
    put(own_folder / "ml", "state.json", {"a": 1})
    (own_folder / "ml" / "model.pkl").write_bytes(b"x")
    before = (own_folder / "holdings.json").read_bytes()
    summary = migrate.run(store)
    with zipfile.ZipFile(summary.backup) as archive:
        assert set(archive.namelist()) == {"holdings.json", "ml/state.json"}
        assert archive.read("holdings.json") == before
    assert (own_folder / "holdings.json").read_bytes() == before


def test_runs_once(own_folder, store):
    put(own_folder, "holdings.json", HOLDINGS)
    assert migrate.run(store) and migrate.run(store) is None
    assert len([r for r in store.transactions() if r["kind"] == "buy"]) == 2


def test_nothing_to_move(store):
    assert migrate.run(store) is None


def test_unreadable_lines_are_named_and_the_rest_moves(own_folder, store):
    broken = {"holdings": HOLDINGS["holdings"] + [{"symbol": "X", "quantity": 0, "buy_price": 5}, {"quantity": 1}, "text",
                                                  {"symbol": "Y", "quantity": float("nan"), "buy_price": 5}]}
    put(own_folder, "holdings.json", broken)
    (own_folder / "predictions.json").write_text("{half", encoding="utf-8")
    summary = migrate.run(store)
    assert summary.holdings == 2 and len(summary.skipped) == 5
    assert "predictions.json" in summary.skipped


@pytest.mark.parametrize("name, data", [
    ("monitored_stocks.json", ["AAPL", "KO"]), ("preferences.json", ["x"]), ("holdings.json", 5), ("alerts.json", "x"),
    ("portfolio.json", {"trades": 7}), ("predictions.json", {"predictions": None}), ("monitored_stocks.json", None),
])
def test_unexpected_shapes_do_not_stop_the_start(own_folder, store, name, data):
    put(own_folder, name, data)
    summary = migrate.run(store)
    assert summary is not None


def test_everything_else_is_kept_as_an_archive(own_folder, store):
    put(own_folder, "predictions.json", {"predictions": [{"symbol": "AAPL", "timestamp": "2025-02-03T09:00:00Z", "action": "BUY"}]})
    put(own_folder, "portfolio.json", {"trades": [{"symbol": "KO", "date": "2025-01-01"}]})
    put(own_folder, "monitored_stocks.json", {"NKE": {"symbol": "NKE"}})
    put(own_folder, "preferences.json", {"language": "bg", "theme": "dark", "currency": "BGN"})
    summary = migrate.run(store)
    assert (summary.predictions, summary.trades, summary.watched) == (1, 1, 1)
    assert store.rows("SELECT day FROM archive WHERE kind = 'prediction'")[0]["day"] == "2025-02-03"
    assert (store.setting("language"), store.setting("theme"), store.setting("currency")) == ("bg", "dark", "EUR")


def test_failure_leaves_nothing_half_done(own_folder, store, monkeypatch):
    put(own_folder, "holdings.json", HOLDINGS)
    put(own_folder, "preferences.json", {"language": "bg"})
    real = store.set

    def fail(key, value):
        if key == "language":
            raise OSError("disk full")
        real(key, value)
    monkeypatch.setattr(store, "set", fail)
    with pytest.raises(OSError):
        migrate.run(store)
    assert store.transactions() == [] and store.setting(migrate.DONE) is None
    monkeypatch.setattr(store, "set", real)
    assert migrate.run(store).holdings == 2
