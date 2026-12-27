"""What happens to saved copies when a source is down, on this day and on later days."""
import json
import os
import time
from datetime import datetime, timedelta, timezone

import pytest

from stocker import net
from stocker.errors import SourceError
from stocker.sources import yahoo


class Line:
    """A connection that can be cut."""

    def __init__(self, answer):
        self.answer, self.up, self.asked, self.headers = answer, True, 0, {}

    def get(self, url, params=None, timeout=None):
        self.asked += 1
        if not self.up:
            raise net.requests.ConnectionError("cut")
        found = type("Found", (), {})()
        found.status_code, found.content, found.text = 200, json.dumps(self.answer).encode(), "code"
        return found


@pytest.fixture
def line(monkeypatch):
    monkeypatch.setattr(net.time, "sleep", lambda s: None)
    made = Line({})
    monkeypatch.setattr(yahoo, "_source", net.Source("Yahoo Finance", "x", 1e6, session=made))
    monkeypatch.setattr(yahoo, "_crumb", None)
    return made


def chart(price):
    return {"chart": {"result": [{"meta": {"currency": "USD", "regularMarketPrice": price}, "timestamp": [1750000000],
                                  "indicators": {"quote": [{"close": [price]}]}}]}}


def age(days):
    from stocker import paths
    for path in paths.cache_dir().iterdir():
        then = time.time() - days * 86400
        os.utime(path, (then, then))


def test_yesterdays_prices_are_used_when_yahoo_is_down_today(line, monkeypatch):
    line.answer = chart(10.0)
    assert not yahoo.history("A").stale
    age(1)
    tomorrow = datetime.now(timezone.utc) + timedelta(days=1)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return tomorrow
    monkeypatch.setattr(yahoo, "datetime", Clock)
    line.up = False
    found = yahoo.history("A")
    assert found.stale and found.price == 10.0


def test_industry_survives_an_outage_but_is_never_guessed(line):
    line.answer = {"quoteSummary": {"result": [{"assetProfile": {"industryKey": "banks-diversified"}}]}}
    assert yahoo.industry("BNP.PA") == "banks-diversified"
    line.up, yahoo._crumb = False, None
    age(3)
    assert yahoo.industry("BNP.PA") == "banks-diversified"
    with pytest.raises(SourceError):
        yahoo.industry("HSBA.L")


@pytest.mark.parametrize("answer", [
    [1], {"chart": 3}, {"chart": {"result": [{}]}}, {"chart": {"result": [{"meta": {}, "indicators": {}}]}}])
def test_unknown_answers_are_named_as_unreadable(line, answer):
    line.answer = answer
    with pytest.raises(SourceError) as caught:
        yahoo.history("A")
    assert caught.value.code in ("source_unreadable", "no_prices")


def test_old_copies_are_removed(line):
    line.answer = chart(1.0)
    yahoo.history("A")
    assert net.tidy() == 0
    age(200)
    assert net.tidy() == 1
