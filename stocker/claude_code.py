"""Runs Claude through Claude Code, on the user's own Claude subscription.

Claude Code is Anthropic's program. The user installs it and signs in to it
themselves, and Stocker never sees that sign-in. Stocker refuses to run when
the sign-in is a paid key, and stops when Claude reports use beyond the plan.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import paths
from .errors import StockerError

log = logging.getLogger(__name__)
MODEL = "opus"  # The newest Opus, which is part of the paid plans.
LONGEST = 15 * 60
SIGN_IN_FRESH_FOR = 60
# Where Claude Code says a request is charged. These two mean the plan.
ON_THE_PLAN = ("none", "oauth")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_REASONS = {
    "authentication_failed": "claude_sign_in", "oauth_org_not_allowed": "claude_sign_in",
    "billing_error": "claude_account", "account_on_hold": "claude_account", "rate_limit": "claude_plan_limit",
    "overloaded": "claude_busy", "server_error": "claude_busy", "max_output_tokens": "claude_incomplete",
    "model_not_found": "claude_no_model",
}


class Unavailable(StockerError):
    """Claude could not be used. Everything else in Stocker still works."""

    status = 503


@dataclass
class Answer:
    body: dict
    model: str
    links: set[str] = field(default_factory=set)


# The program and its sign-in --------------------------------------------------

def command() -> list[str] | None:
    """The installed program. Its npm version is a script that would pass text
    through the Windows command prompt, so the program behind it is used."""
    name = "claude.exe" if os.name == "nt" else "claude"
    places = [Path.home() / ".local" / "bin" / name]
    if os.name == "nt":
        places.append(Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / name)
        script = shutil.which("claude.cmd")
        if script:
            places.append(Path(script).parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / name)
    found = shutil.which(name)
    for place in ([Path(found)] if found else []) + places:
        if place.is_file():
            return [str(place)]
    return None


def _surroundings() -> dict[str, str]:
    """Without the settings that would send requests to a paid key or service."""
    return {k: v for k, v in os.environ.items()
            if not k.upper().startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_"))}


def _folder() -> Path:
    """An empty folder, so that Claude Code finds no files of the user."""
    folder = paths.data_dir() / "claude"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


_known: tuple[float, dict] | None = None


def status(fresh: bool = False) -> dict:
    """Whether Claude can be used: missing, signed_out, paid_key, or ready."""
    global _known
    if _known and not fresh and time.monotonic() - _known[0] < SIGN_IN_FRESH_FOR:
        return _known[1]
    found = {"state": _state()}
    _known = (time.monotonic(), found)
    return found


def _state() -> str:
    program = command()
    if not program:
        return "missing"
    try:
        said = subprocess.run([*program, "auth", "status"], capture_output=True, timeout=30, cwd=_folder(),
                              env=_surroundings(), creationflags=NO_WINDOW, stdin=subprocess.DEVNULL, check=False)
        found = json.loads(said.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError) as error:
        log.warning("Claude Code did not say who is signed in: %s", error)
        return "broken"
    if not isinstance(found, dict) or not found.get("loggedIn"):
        return "signed_out"
    on_plan = found.get("subscriptionType") or found.get("authMethod") in ("claude.ai", "oauth_token")
    return "ready" if on_plan and found.get("apiProvider", "firstParty") == "firstParty" else "paid_key"


_STATE_ERRORS = {"missing": "claude_not_installed", "signed_out": "claude_sign_in", "paid_key": "claude_not_plan",
                 "broken": "claude_program_failed"}


def require() -> None:
    # A problem is looked at again, because the user may have just repaired it.
    if status()["state"] != "ready" and status(fresh=True)["state"] != "ready":
        raise Unavailable(_STATE_ERRORS[status()["state"]])


def open_window() -> None:
    """Open Claude Code in a window of its own, where the user signs in."""
    program = command()
    if not program:
        raise Unavailable("claude_not_installed")
    try:
        subprocess.Popen(program, cwd=_folder(), env=_surroundings(),
                         creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
    except OSError as error:
        raise Unavailable("claude_program_failed", str(error)) from error


# Asking ---------------------------------------------------------------------------

def ask(rules: str, text: str, schema: dict, tell: Callable[[str], None] = lambda state: None,
        longest: float = LONGEST) -> Answer:
    """One request. ``tell`` hears "reading", "searching" and "writing"."""
    require()
    program = command() or []
    line = [*program, "-p", "--output-format", "stream-json", "--verbose", "--model", MODEL, "--effort", "medium",
            # Only a web search. No files, no commands, no other settings, nothing kept.
            "--tools", "WebSearch", "--allowedTools", "WebSearch", "--permission-mode", "dontAsk", "--safe-mode",
            "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence",
            "--system-prompt", rules, "--json-schema", json.dumps(schema)]
    try:
        running = subprocess.Popen(line, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   cwd=_folder(), env=_surroundings(), creationflags=NO_WINDOW)
    except OSError as error:
        raise Unavailable("claude_program_failed", str(error)) from error
    late = threading.Event()

    def stop() -> None:
        late.set()
        running.kill()
    timer = threading.Timer(longest, stop)
    timer.start()
    errors: list[bytes] = []
    listener = threading.Thread(target=lambda: errors.append(running.stderr.read()), daemon=True)
    writer = threading.Thread(target=_write, args=(running, text), daemon=True)
    listener.start()
    writer.start()
    try:
        answer = _listen(running.stdout, tell)
    finally:
        timer.cancel()
        if running.poll() is None:
            try:  # A finished answer needs a moment to close by itself.
                running.wait(10 if sys.exc_info()[0] is None else 0)
            except subprocess.TimeoutExpired:
                running.kill()
                running.wait()
        listener.join(5)
        for pipe in (running.stdout, running.stderr):
            pipe.close()
    if late.is_set() and answer is None:
        raise Unavailable("claude_too_slow")
    if answer is None:
        said = b"".join(errors).decode("utf-8", "replace").strip()
        raise Unavailable("claude_program_failed", said[:500] or f"exit {running.returncode}")
    return answer


def _write(running: subprocess.Popen, text: str) -> None:
    try:
        running.stdin.write(text.encode("utf-8"))
        running.stdin.close()
    except OSError:  # It ended before reading everything. The answer says why.
        pass


def _listen(lines, tell: Callable[[str], None]) -> Answer | None:
    links: set[str] = set()
    model, trouble, reset = "", None, None
    for raw in lines:
        try:
            event = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            if event.get("apiKeySource", "none") not in ON_THE_PLAN:
                raise Unavailable("claude_not_plan", str(event["apiKeySource"]))
            tell("reading")
        elif kind == "rate_limit_event":
            info = event.get("rate_limit_info") or {}
            if info.get("isUsingOverage"):
                raise Unavailable("claude_extra_usage")
            if info.get("status") == "rejected":
                reset = _time(info.get("resetsAt"))
        elif kind == "assistant":
            message = event.get("message") or {}
            trouble = event.get("error") or trouble
            if message.get("model") and message["model"] != "<synthetic>":
                model = message["model"]
            for block in message.get("content") or []:
                if block.get("type") == "tool_use":
                    tell({"WebSearch": "searching", "StructuredOutput": "writing"}.get(block.get("name"), "reading"))
        elif kind == "user":
            links |= _links(event.get("tool_use_result"))
            tell("reading")
        elif kind == "result":
            body = event.get("structured_output")
            if not event.get("is_error") and isinstance(body, dict):
                return Answer(body, model, links)
            said = str(event.get("result") or "")
            if event.get("stop_reason") == "refusal":
                raise Unavailable("claude_refused")
            if event.get("is_error"):
                raise _explain(trouble, said, reset)
            raise Unavailable("claude_incomplete", said[:300] or str(event.get("subtype")))
    return None


def _explain(trouble: str | None, said: str, reset: str | None) -> Unavailable:
    code = _REASONS.get(trouble or "")
    if not code:
        code = "claude_no_connection" if any(w in said.lower() for w in ("connect", "network", "internet")) \
            else "claude_failed"
    if code == "claude_plan_limit" and reset:
        return Unavailable("claude_plan_limit_until", said[:300], time=reset)
    return Unavailable(code, said[:300])


def _time(stamp) -> str | None:
    if not isinstance(stamp, (int, float)) or stamp <= 0:
        return None
    if stamp > 1e11:  # Some versions give thousandths of a second.
        stamp /= 1000
    return datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec="seconds")


def _links(result) -> set[str]:
    """Every page a search returned, so that an invented link stands out."""
    found = set()
    results = result.get("results") if isinstance(result, dict) else None
    for part in results if isinstance(results, list) else []:
        pages = part.get("content") if isinstance(part, dict) else None
        found |= {p["url"] for p in pages if isinstance(p, dict) and p.get("url")} if isinstance(pages, list) else set()
    return found
