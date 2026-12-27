"""The start of the program, without a real window."""
import json
import threading
import urllib.request

import pytest

from stocker import window


@pytest.fixture
def started(monkeypatch, own_folder):
    """Runs the real start and calls ``during`` in place of the window."""
    monkeypatch.setattr(window, "_keep_checking", lambda service: None)
    monkeypatch.setattr(window, "_log_to_file", lambda: None)

    def go(during):
        seen = {}

        def show(address, way=None):
            seen["result"] = during(address)
        monkeypatch.setattr(window, "show", show)
        seen["code"] = window.run()
        return seen
    return go


def settings(address):
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    opener.open(address).read()
    return json.loads(opener.open(address.split("/?")[0] + "/api/settings").read())


def test_starts_and_stops(started, own_folder):
    seen = started(settings)
    assert seen["code"] == 0 and seen["result"]["language"] == "en" and seen["result"]["move_problem"] is None
    assert not (own_folder / "running.json").exists()
    assert started(settings)["code"] == 0  # The lock is free again.


def test_old_data_that_cannot_be_moved_is_told_and_does_not_stop_the_start(started, monkeypatch):
    monkeypatch.setattr(window.migrate, "run", lambda store: 1 / 0)
    assert "ZeroDivisionError" in started(settings)["result"]["move_problem"]
    monkeypatch.setattr(window.migrate, "run", lambda store: None)
    assert started(settings)["result"]["move_problem"] is None


def test_second_copy_shows_the_first(started, monkeypatch):
    def during(address):
        shown = []
        monkeypatch.setattr(window, "show", lambda a, way=None: shown.append(a))
        done = []
        thread = threading.Thread(target=lambda: done.append(window.run()))
        thread.start()
        thread.join(10)
        return shown, done, address
    shown, done, address = started(during)["result"]
    assert shown == [address] and done == [0]


def test_self_check(monkeypatch):
    monkeypatch.setenv("STOCKER_HOME", "x")
    assert window.self_check() == 0


def test_data_of_a_newer_version_is_not_touched(store, own_folder):
    from stocker.store import Store
    store.run("PRAGMA user_version = 99")
    with pytest.raises(RuntimeError):
        Store()
