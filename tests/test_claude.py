"""Claude's reading, through the real library with a stand-in for the service's answers."""
import json
import time

import anthropic
import httpx2
import pytest

from stocker import claude_reader as cr
from stocker.errors import BadInput, StockerError

READING = {"summary": "A sound maker of goods. It earns {{return_on_capital}} on its money.",
           "case_for": [{"text": "Sales reached 1,234 million dollars last spring.", "source": "https://news.example/a"}],
           "case_against": [{"text": "Debt is 77% of sales.", "source": None}],
           "would_change": [{"text": "A lost customer would hurt.", "source": "https://invented.example/x"}],
           "next_dates": [{"date": "2026-07-28", "text": "Results.", "source": None}],
           "doubts": [{"text": "The figure {{made_up}} may mislead.", "source": None}]}
FOUND = {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "caller": {"type": "direct"},
         "content": [{"type": "web_search_result", "url": "https://news.example/a", "title": "A", "encrypted_content": "x",
                      "page_age": None}]}


class Service:
    """Answers like the Claude API and remembers what it was sent."""

    def __init__(self):
        self.sent, self.answers, self.error = [], [], None

    def client(self):
        return anthropic.Anthropic(api_key="test", max_retries=0,
                                   http_client=httpx2.Client(transport=httpx2.MockTransport(self.handle)))

    def handle(self, request):
        self.sent.append((json.loads(request.content), dict(request.headers)))
        if self.error == "cut":
            raise httpx2.ConnectError("no internet")
        if self.error:
            status, kind, text = self.error
            return httpx2.Response(status, json={"type": "error", "error": {"type": kind, "message": text}})
        blocks, stop = self.answers.pop(0)
        events = [("message_start", {"message": {"id": "msg_1", "type": "message", "role": "assistant", "model": cr.MODEL,
                                                 "content": [], "stop_reason": None, "stop_sequence": None,
                                                 "usage": {"input_tokens": 10_000, "output_tokens": 1}}})]
        for i, block in enumerate(blocks):
            start = {**block, "text": ""} if block["type"] == "text" else block
            events.append(("content_block_start", {"index": i, "content_block": start}))
            if block["type"] == "text":
                events.append(("content_block_delta", {"index": i, "delta": {"type": "text_delta", "text": block["text"]}}))
            events.append(("content_block_stop", {"index": i}))
        events += [("message_delta", {"delta": {"stop_reason": stop, "stop_sequence": None},
                                      "usage": {"output_tokens": 2000, "server_tool_use": {"web_search_requests": 2}}}),
                   ("message_stop", {})]
        text = "".join(f"event: {n}\ndata: {json.dumps({'type': n, **d})}\n\n" for n, d in events)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=text)


def said(body, stop="end_turn", *before):
    return [*before, {"type": "text", "text": body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)}], stop


@pytest.fixture
def claude(world):
    made = Service()
    made.world = world
    made.reader = cr.Reader(world.store, world.service, made.client)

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
    claude.answers = [said(READING, "end_turn", FOUND)]
    job = claude.ask()
    assert job.state == "done", job.error
    body = claude.reader.saved("GOOD", "en")["reading"]["body"]
    flags = {name: [f["code"] for p in points for f in p["flags"]]
             for name, points in body["content"].items() if isinstance(points, list)}
    assert body["content"]["summary"]["flags"] == []
    assert flags == {"case_for": ["figure_from_source"], "case_against": ["figure_not_confirmed"],
                     "would_change": ["link_not_seen"], "next_dates": [], "doubts": ["unknown_figure"]}
    assert body["content"]["would_change"][0]["source"] is None
    # 10,000 tokens in, 2,000 out and two searches.
    assert cr.spent(claude.world.store) == pytest.approx(0.04 + 0.04 + 0.02)


def test_request_follows_the_rules(claude):
    claude.answers = [said(READING)]
    claude.ask(language="bg")
    body, headers = claude.sent[0]
    assert body["model"] == "claude-opus-5-6" and body["output_config"]["effort"] == "medium"
    assert not {"temperature", "tool_choice", "top_p"} & body.keys()
    assert body["fallbacks"] == "default" and "server-side-fallback" in headers["anthropic-beta"]
    assert "Bulgarian" in body["messages"][0]["content"][-1]["text"]


def test_holding_stays_here_unless_included(claude):
    from datetime import date
    price = claude.world.shares["GOOD"].close_on(date(2025, 1, 2))
    claude.world.service.add_transaction({"kind": "buy", "symbol": "GOOD", "day": "2025-01-02", "shares": 731.25, "price": price})
    answer = {"answer": [{"text": "Yes.", "source": None}], "not_known": []}
    claude.answers = [said(READING), said(answer), said(answer)]
    claude.ask()
    claude.ask("question", question="Is it safe?")
    assert "731.25" not in json.dumps([b for b, _ in claude.sent])
    claude.ask("question", question="Is my holding safe?", holding=True)
    assert "731.25" in json.dumps(claude.sent[-1][0])


def test_other_companies_owned_are_not_sent(claude):
    claude.world.service.watch("BIG", True)
    claude.answers = [said(READING)]
    claude.ask()
    assert "BIG" not in json.dumps(claude.sent[0][0]["messages"])


def test_paused_search_is_continued(claude):
    claude.answers = [([FOUND], "pause_turn"), said(READING)]
    assert claude.ask().state == "done"
    assert claude.sent[1][0]["messages"][-1]["role"] == "assistant"


@pytest.mark.parametrize("answer, code", [
    (said(READING, "refusal"), "claude_refused"), (said(READING, "max_tokens"), "claude_incomplete"),
    (said(READING, "schema_enforcement_failed"), "claude_incomplete"), (said('{"summary": "cut'), "claude_incomplete"),
    (said({"summary": "only"}), "claude_incomplete"), (said("[]"), "claude_incomplete"), (([], "end_turn"), "claude_incomplete"),
])
def test_unusable_answers_are_not_kept_but_are_paid_for(claude, answer, code):
    claude.answers = [answer]
    job = claude.ask()
    assert (job.state, job.error["code"]) == ("failed", code)
    assert claude.reader.saved("GOOD", "en")["reading"] is None
    assert cr.spent(claude.world.store) > 0


@pytest.mark.parametrize("error, code", [
    ("cut", "claude_no_connection"), ((401, "authentication_error", "invalid x-api-key"), "claude_key_refused"),
    ((429, "rate_limit_error", "slow down"), "claude_busy"), ((529, "overloaded_error", "busy"), "claude_busy"),
    ((400, "invalid_request_error", "Your credit balance is too low"), "claude_no_credit"),
    ((400, "invalid_request_error", "other"), "claude_failed"),
])
def test_every_failure_has_its_own_explanation(claude, error, code):
    claude.error = error
    assert claude.ask().error["code"] == code


def test_monthly_limit(claude):
    claude.world.store.set("claude_limit", 0.5)
    with pytest.raises(StockerError) as caught:
        claude.reader.start("GOOD", "reading", "en")
    assert caught.value.code == "claude_limit" and claude.sent == []


def test_bad_questions(claude):
    for question in ("", "a", "x" * 1001):
        with pytest.raises(BadInput):
            claude.reader.start("GOOD", "question", "en", question)


def test_no_key(monkeypatch, tmp_path):
    monkeypatch.setattr(cr.keyring, "get_password", lambda *_: None)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    with pytest.raises(StockerError) as caught:
        cr.test_key()
    assert caught.value.code == "claude_no_key"


def test_company_page_works_without_claude(web, claude):
    claude.error = "cut"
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
