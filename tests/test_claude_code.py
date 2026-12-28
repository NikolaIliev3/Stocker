"""Claude Code: a stand-in program that prints what the real one prints, and the real one where it is installed."""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from stocker import claude_code as cc

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["summary", "chance"],
          "properties": {"summary": {"type": "string"}, "chance": {"type": "integer"}}}
INIT = {"type": "system", "subtype": "init", "apiKeySource": "none", "model": "claude-opus-5-6"}
SEARCH = {"type": "assistant", "message": {"model": "claude-opus-5-6", "content": [
    {"type": "tool_use", "id": "a", "name": "WebSearch", "input": {"query": "x"}}]}}
FOUND = {"type": "user", "message": {"role": "user", "content": []}, "tool_use_result": {"query": "x", "results": [
    {"tool_use_id": "s", "content": [{"title": "A", "url": "https://news.example/a"}]}, "Words."]}}
WRITE = {"type": "assistant", "message": {"model": "claude-opus-5-6", "content": [
    {"type": "tool_use", "id": "b", "name": "StructuredOutput", "input": {}}]}}
DONE = {"type": "result", "subtype": "success", "is_error": False, "stop_reason": "tool_use", "result": "{}",
        "structured_output": {"summary": "Добра", "chance": 61}}


def failed(kind, text="words", **more):
    return [{"type": "assistant", "error": kind, "message": {"model": "<synthetic>", "content": []}},
            {"type": "result", "subtype": "success", "is_error": True, "stop_reason": "stop_sequence", "result": text, **more}]


@pytest.fixture
def program(tmp_path, monkeypatch):
    """Prints the given events and notes how it was called."""
    script, plan = tmp_path / "claude.py", tmp_path / "plan.json"
    script.write_text("""import json, os, sys, time
plan = json.load(open(sys.argv[1], encoding='utf-8'))
args = sys.argv[2:]
if args[:2] == ['auth', 'status']:
    print(plan['status'] if isinstance(plan['status'], str) else json.dumps(plan['status'])); sys.exit(0)
text = sys.stdin.buffer.read().decode('utf-8')
json.dump({'args': args, 'text': text, 'env': sorted(os.environ), 'cwd': os.getcwd()}, open(sys.argv[1] + '.seen', 'w'))
for event in plan['events']:
    print(event if isinstance(event, str) else json.dumps(event), flush=True)
sys.stderr.write(plan.get('stderr', ''))
sys.stderr.flush()
time.sleep(plan.get('sleep', 0))
""", encoding="utf-8")

    class Program:
        seen = property(lambda self: json.loads((tmp_path / "plan.json.seen").read_text()))

        def set(self, events=(), status=None, **more):
            signed_in = {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty", "subscriptionType": "pro"}
            plan.write_text(json.dumps({"events": list(events), "status": signed_in if status is None else status, **more}),
                            encoding="utf-8")
            cc._known = None
    monkeypatch.setattr(cc, "command", lambda: [sys.executable, str(script), str(plan)])
    made = Program()
    made.set()
    yield made
    cc._known = None


def test_an_answer(program, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK"):
        monkeypatch.setenv(name, "x")
    program.set(["not json", INIT, SEARCH, FOUND, WRITE, DONE])
    states = []
    answer = cc.ask("Правила", "Текст „с кавички“ \"quotes\" % ^ &" + "д" * 200_000, SCHEMA, states.append)
    assert answer.body == {"summary": "Добра", "chance": 61} and answer.model == "claude-opus-5-6"
    assert answer.links == {"https://news.example/a"}
    assert states == ["reading", "searching", "reading", "writing"]
    seen = program.seen
    assert len(seen["text"]) > 200_000 and seen["args"][seen["args"].index("--system-prompt") + 1] == "Правила"
    # Nothing that would charge a key reaches the program, and it can only search.
    assert not [n for n in seen["env"] if n.startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_"))]
    assert seen["args"][seen["args"].index("--tools") + 1] == "WebSearch" and "--no-session-persistence" in seen["args"]
    assert os.path.basename(seen["cwd"]) == "claude"


@pytest.mark.parametrize("status, state, code", [
    ({"loggedIn": False, "authMethod": "none"}, "signed_out", "claude_sign_in"),
    ({"loggedIn": True, "authMethod": "api_key", "apiProvider": "firstParty"}, "paid_key", "claude_not_plan"),
    ({"loggedIn": True, "authMethod": "console", "apiProvider": "firstParty"}, "paid_key", "claude_not_plan"),
    ({"loggedIn": True, "authMethod": "third_party", "apiProvider": "bedrock"}, "paid_key", "claude_not_plan"),
    ("garbage", "broken", "claude_program_failed"), ([1], "signed_out", "claude_sign_in"),
])
def test_only_a_subscription_is_used(program, status, state, code):
    program.set([INIT, DONE], status)
    assert cc.status()["state"] == state
    with pytest.raises(cc.Unavailable) as caught:
        cc.ask("r", "t", SCHEMA)
    assert caught.value.code == code
    with pytest.raises(FileNotFoundError):
        assert program.seen


def test_sign_in_is_noticed_at_once(program):
    program.set([INIT, DONE], {"loggedIn": False})
    assert cc.status()["state"] == "signed_out"
    known = cc._known
    program.set([INIT, DONE])
    cc._known = known
    assert cc.ask("r", "t", SCHEMA).body["chance"] == 61


def test_not_installed(monkeypatch):
    monkeypatch.setattr(cc, "command", lambda: None)
    cc._known = None
    for use in (lambda: cc.ask("r", "t", SCHEMA), cc.open_window):
        with pytest.raises(cc.Unavailable) as caught:
            use()
        assert caught.value.code == "claude_not_installed"
    cc._known = None


@pytest.mark.parametrize("events, code", [
    ([{**INIT, "apiKeySource": "ANTHROPIC_API_KEY"}, DONE], "claude_not_plan"),
    ([INIT, {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "isUsingOverage": True}}, DONE],
     "claude_extra_usage"),
    ([INIT, *failed("authentication_failed")], "claude_sign_in"), ([INIT, *failed("billing_error")], "claude_account"),
    ([INIT, *failed("rate_limit")], "claude_plan_limit"), ([INIT, *failed("overloaded")], "claude_busy"),
    ([INIT, *failed("server_error")], "claude_busy"), ([INIT, *failed("model_not_found")], "claude_no_model"),
    ([INIT, *failed("max_output_tokens")], "claude_incomplete"),
    ([INIT, *failed("unknown", "Unable to connect to API")], "claude_no_connection"),
    ([INIT, *failed("unknown", "odd")], "claude_failed"),
    ([INIT, *failed("unknown", "no", stop_reason="refusal")], "claude_refused"),
    ([INIT, {"type": "result", "is_error": False, "subtype": "error_max_structured_output_retries"}], "claude_incomplete"),
    ([INIT], "claude_program_failed"), ([], "claude_program_failed"),
])
def test_every_failure_has_its_own_reason(program, events, code):
    program.set(events, stderr="what went wrong")
    with pytest.raises(cc.Unavailable) as caught:
        cc.ask("r", "t", SCHEMA)
    assert caught.value.code == code
    if code == "claude_program_failed":
        assert "what went wrong" in caught.value.detail


@pytest.mark.parametrize("stamp", [1_798_446_000, 1_798_446_000_000])
def test_a_spent_allowance_says_when_it_returns(program, stamp):
    limit = {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "resetsAt": stamp}}
    program.set([INIT, limit, *failed("rate_limit")])
    with pytest.raises(cc.Unavailable) as caught:
        cc.ask("r", "t", SCHEMA)
    assert caught.value.code == "claude_plan_limit_until" and caught.value.params["time"].startswith("2026-12-28T")


def test_a_program_that_hangs_is_stopped(program):
    program.set([INIT], sleep=60)
    with pytest.raises(cc.Unavailable) as caught:
        cc.ask("r", "t", SCHEMA, longest=1.5)
    assert caught.value.code == "claude_too_slow"


# The real program, against a stand-in for Anthropic's service --------------------------------

class Service(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_error(404)

    def do_POST(self):
        sent = json.loads(self.rfile.read(int(self.headers["content-length"])) or b"{}")
        self.server.sent.append(sent)
        tools, talk = [t.get("name") for t in sent.get("tools", [])], json.dumps(sent.get("messages"))
        stop = "tool_use"
        if tools == ["web_search"]:
            blocks, stop = [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "x"}},
                            {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [
                                {"type": "web_search_result", "url": "https://news.example/a", "title": "A",
                                 "encrypted_content": "x", "page_age": None}]}, {"type": "text", "text": "Found."}], "end_turn"
        elif "toolu_s" not in talk:
            blocks = [{"type": "tool_use", "id": "toolu_s", "name": "WebSearch", "input": {"query": "news"}}]
        elif "toolu_o" not in talk:
            blocks = [{"type": "tool_use", "id": "toolu_o", "name": "StructuredOutput",
                       "input": {"summary": "Добра „компания“", "chance": 61}}]
        else:
            blocks, stop = [{"type": "text", "text": "Done"}], "end_turn"
        events = [("message_start", {"message": {"id": f"msg_{len(self.server.sent)}", "type": "message", "role": "assistant",
                                                 "model": sent.get("model"), "content": [], "stop_reason": None,
                                                 "stop_sequence": None, "usage": {"input_tokens": 9, "output_tokens": 1}}})]
        for i, block in enumerate(blocks):
            empty = {"text": {**block, "text": ""}}.get(block["type"], {**block, "input": {}} if "input" in block else block)
            events.append(("content_block_start", {"index": i, "content_block": empty}))
            if block["type"] == "text":
                events.append(("content_block_delta", {"index": i, "delta": {"type": "text_delta", "text": block["text"]}}))
            elif "input" in block:
                events.append(("content_block_delta", {"index": i, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(block["input"])}}))
            events.append(("content_block_stop", {"index": i}))
        events += [("message_delta", {"delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 5}}),
                   ("message_stop", {})]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for name, data in events:
            self.wfile.write(f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n".encode())


@pytest.fixture
def real(tmp_path, monkeypatch):
    if not cc.command():
        pytest.skip("Claude Code is not installed here")
    service = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    service.sent = []
    threading.Thread(target=service.serve_forever, daemon=True).start()
    program = cc.command()
    home = tmp_path / "дом"
    home.mkdir()
    # An empty home, so that no sign-in of this computer is used.
    plain = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE"))}
    plain |= {"HOME": str(home), "USERPROFILE": str(home), "CLAUDE_CONFIG_DIR": str(home / ".claude"),
              "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
    service.keyed = plain | {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{service.server_port}", "ANTHROPIC_API_KEY": "sk-ant-x"}
    monkeypatch.setattr(cc, "command", lambda: program)
    monkeypatch.setattr(cc, "_surroundings", lambda: plain)
    cc._known = None
    yield service
    service.shutdown()
    service.server_close()
    cc._known = None


def test_the_real_program_understands_stocker(real, monkeypatch):
    monkeypatch.setattr(cc, "_surroundings", lambda: real.keyed)
    monkeypatch.setattr(cc, "require", lambda: None)
    monkeypatch.setattr(cc, "ON_THE_PLAN", ("ANTHROPIC_API_KEY",))
    rules = "Правила с \"кавички\", 100% и {скоби}.\n- Втори ред \\ ^ & | <край>"
    answer = cc.ask(rules, "Фигури: „данни“ " + "ж" * 50_000, SCHEMA)
    assert answer.body == {"summary": "Добра „компания“", "chance": 61}
    assert answer.links == {"https://news.example/a"} and "opus" in answer.model
    first = next(s for s in real.sent if "StructuredOutput" in [t.get("name") for t in s.get("tools", [])])
    assert rules in "".join(b["text"] for b in first["system"]) and "ж" * 50_000 in json.dumps(first["messages"], ensure_ascii=False)
    tools = {t.get("name") for t in first["tools"]}
    assert not tools & {"Bash", "PowerShell", "Read", "Write", "Edit", "WebFetch"} and "WebSearch" in tools


def test_the_real_program_signed_out(real):
    assert cc.status(fresh=True)["state"] == "signed_out"


def test_the_real_program_refuses_a_paid_key(real, monkeypatch):
    """The two guards against a paid key, each on its own."""
    monkeypatch.setattr(cc, "_surroundings", lambda: real.keyed)
    assert cc.status(fresh=True)["state"] == "paid_key"
    monkeypatch.setattr(cc, "require", lambda: None)
    with pytest.raises(cc.Unavailable) as caught:
        cc.ask("r", "t", SCHEMA)
    assert caught.value.code == "claude_not_plan"


def test_version_is_known(real):
    said = subprocess.run([*cc.command(), "--version"], capture_output=True, text=True, timeout=60, check=True)
    assert "Claude Code" in said.stdout
