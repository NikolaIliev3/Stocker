"""Claude's reading: what is sent, what is checked and what is kept."""
import json
import time

import pytest

from stocker import claude_reader as cr
from stocker.claude_code import Answer, Unavailable
from stocker.errors import BadInput

READING = {"summary": "A sound maker of goods. It earns {{return_on_capital}} on its money.",
           "case_for": [{"text": "Sales reached 1,234 million dollars last spring.", "source": "https://news.example/a"}],
           "case_against": [{"text": "Debt is 77% of sales.", "source": None}],
           "would_change": [{"text": "A lost customer would hurt.", "source": "https://invented.example/x"}],
           "next_dates": [{"date": "2026-07-28", "text": "Results.", "source": None}],
           "doubts": [{"text": "The figure {{made_up}} may mislead.", "source": None}]}
ANSWER = {"answer": [{"text": "Yes.", "source": None}], "not_known": []}


class Claude:
    """Answers in place of Claude Code and remembers what it was sent."""

    def __init__(self):
        self.sent, self.answers, self.error = [], [], None

    def __call__(self, rules, text, schema, tell):
        self.sent.append({"rules": rules, "text": text, "schema": schema})
        tell("reading")
        if self.error:
            raise Unavailable(self.error)
        return Answer(self.answers.pop(0), "claude-opus-5-6", {"https://news.example/a"})


@pytest.fixture
def claude(world):
    made = Claude()
    made.world = world
    made.reader = cr.Reader(world.store, world.service, made, lambda: None)

    def ask(kind="reading", language="en", question="", holding=False):
        job = made.reader.start("GOOD", kind, language, question, holding)
        for _ in range(500):
            if job.state in ("done", "failed"):
                return job
            time.sleep(0.01)
        raise AssertionError("no end")
    made.ask = ask
    return made


def test_reading_is_checked_and_kept(claude):
    claude.answers = [READING]
    job = claude.ask()
    assert job.state == "done", job.error
    body = claude.reader.saved("GOOD", "en")["reading"]["body"]
    flags = {name: [f["code"] for p in points for f in p["flags"]]
             for name, points in body["content"].items() if isinstance(points, list)}
    assert body["content"]["summary"]["flags"] == []
    assert flags == {"case_for": ["figure_from_source"], "case_against": ["figure_not_confirmed"],
                     "would_change": ["link_not_seen"], "next_dates": [], "doubts": ["unknown_figure"]}
    assert body["content"]["would_change"][0]["source"] is None


def test_request_follows_the_rules(claude):
    claude.answers = [READING, ANSWER]
    claude.ask(language="bg")
    claude.ask("question", question="Is it {safe}?")
    first, second = claude.sent
    assert first["text"].endswith("Write in Bulgarian.") and "Is it {safe}?" in second["text"]
    assert "at most 6 times" in first["rules"] and "at most 3 times" in second["rules"]
    assert "Do not give a rating" in first["rules"] and "{searches}" not in first["rules"]


def test_holding_stays_here_unless_included(claude):
    from datetime import date
    price = claude.world.shares["GOOD"].close_on(date(2025, 1, 2))
    claude.world.service.add_transaction({"kind": "buy", "symbol": "GOOD", "day": "2025-01-02", "shares": 731.25, "price": price})
    claude.answers = [READING, ANSWER, ANSWER]
    claude.ask()
    claude.ask("question", question="Is it safe?")
    assert "731.25" not in json.dumps(claude.sent)
    claude.ask("question", question="Is my holding safe?", holding=True)
    assert "731.25" in claude.sent[-1]["text"]


def test_other_companies_owned_are_not_sent(claude):
    claude.world.service.watch("BIG", True)
    claude.answers = [READING]
    claude.ask()
    assert "BIG" not in claude.sent[0]["text"]


def test_an_answer_with_a_part_missing_is_not_kept(claude):
    claude.answers = [{"summary": "only"}]
    job = claude.ask()
    assert (job.state, job.error["code"]) == ("failed", "claude_incomplete")
    assert claude.reader.saved("GOOD", "en")["reading"] is None


def test_a_failure_reaches_the_page(claude):
    claude.error = "claude_plan_limit"
    assert claude.ask().error["code"] == "claude_plan_limit"
    claude.error = None  # Nothing left to answer with: a mistake inside Stocker.
    assert claude.ask().error["code"] == "claude_failed"


def test_bad_questions(claude):
    for question in ("", "a", "x" * 1001):
        with pytest.raises(BadInput):
            claude.reader.start("GOOD", "question", "en", question)


def test_views_cannot_be_asked_for_as_readings(claude):
    with pytest.raises(BadInput):
        claude.reader.start("GOOD", "view", "en")


def test_company_page_works_without_claude(web, claude):
    claude.error = "claude_no_connection"
    assert web.get("/api/company/GOOD").status_code == 200


FACTS = {"margin": {"value": 0.123, "unit": "percent"}, "sales": {"value": 45.2e9, "unit": "USD"},
         "times": {"value": 8.4, "unit": "number"}}


@pytest.mark.parametrize("text, strange", [
    ("Margin was 12.3%.", []), ("Марж 12,3 %.", []), ("Sales of $45.2 billion.", []), ("Приходи 45,2 млрд. долара.", []),
    ("Sales of 48 billion.", ["48 billion"]), ("It has 3 plants since 2019.", []), ("Cover is 8.4 times.", []),
    ("Margin was 21.3%.", ["21.3%"]), ("Debt of 1,900 million.", ["1,900 million"]), ("A 2025% rise.", ["2025%"]),
    ("Uses {{margin}} well.", []), ("In 2024, 640 stores.", ["640"]),
    ("In 2025, 45.2 billion.", []), ("Приходи 45 200 млн.", []), ("Приходи 48 200 млн.", ["48 200 млн"]),
])
def test_numbers_in_text(text, strange):
    assert [s.replace("\u00a0", " ") for s in cr.loose_numbers(text, FACTS)] == strange
