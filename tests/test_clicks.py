"""Every button, link, form and list is used in a real browser, in both languages.

Needs the ``playwright`` package and a Chromium or Edge browser. Without them
these tests are skipped and named as skipped.
"""
import os
import re
import threading
from datetime import date

import pytest
from conftest import World  # noqa: F401 - the stand-in sources come from there

playwright = pytest.importorskip("playwright.sync_api")
from werkzeug.serving import make_server  # noqa: E402

from stocker import claude_code, claude_reader, forward, server, update  # noqa: E402

PAGES = ["portfolio", "companies", "ideas", "economy", "record", "alerts", "settings", "company/GOOD", "compare/GOOD,BIG",
         "company/NOPE"]
RAW = r"/\b[a-z_]+(\.[a-z_]+)+\b|undefined|NaN|\[object|\{[a-z]+\}/g"


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        ways = [{"executable_path": os.environ["STOCKER_BROWSER"]}] if os.environ.get("STOCKER_BROWSER") else [{}, {"channel": "msedge"}]
        for way in ways:
            try:
                made = p.chromium.launch(args=["--no-proxy-server"], **way)
            except playwright.Error:
                continue
            yield made
            made.close()
            return
        pytest.skip("no browser")


def answer(rules, text, schema, tell):
    """Gives the same answer at once, without Claude."""
    point = [{"text": "Earns {{return_on_capital}} and 77% more.", "source": None}]
    parts = {"summary": point[0]["text"], "case_state": "holds", "chance": 62 if "(GOOD)" in text else 41,
             "next_dates": [{"date": "2026-07-28", **point[0]}]}
    return claude_code.Answer({name: parts.get(name, point) for name in schema["required"]}, "claude-opus-5-6")


@pytest.fixture
def window(world, store, browser, monkeypatch):
    """The real pages on the real server, with stand-in sources."""
    world.claude = "ready"
    monkeypatch.setattr(claude_code, "status", lambda fresh=False: {"state": world.claude})
    monkeypatch.setattr(claude_code, "open_window", lambda: None)
    world.store.set("test_list", ["GOOD", "BIG"])
    monkeypatch.setattr(update, "look", lambda: {"current": "3.0.0", "newest": "3.1.0", "managed_by_git": False})
    monkeypatch.setattr(update, "install", lambda: {"installed": "3.1.0"})
    price = world.shares["GOOD"].close_on(date(2025, 1, 2))
    world.service.add_transaction({"kind": "buy", "symbol": "GOOD", "day": "2025-01-02", "shares": "10", "price": price})
    world.service.watch("BIG", True)
    web = make_server("127.0.0.1", 0, server.create(store, service=world.service, reader=claude_reader.Reader(store, world.service, answer, lambda: None), key="k"),
                      threaded=True)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{web.server_port}/"
    context = browser.new_context(viewport={"width": 1360, "height": 880}, accept_downloads=True)
    page = context.new_page()
    page.set_default_timeout(8000)
    page.problems = []
    page.on("pageerror", lambda e: page.problems.append(str(e)))
    # A refused request is written to the console by the browser itself; pages show those to the user.
    page.on("console", lambda m: page.problems.append(m.text)
            if m.type == "error" and "Failed to load resource" not in m.text else None)
    page.goto(base + "?key=k")
    page.base = base

    def go(place):
        page.goto("about:blank")
        page.goto(base + "#/" + place)
        page.wait_for_selector(".page h1, .page .problem")
        page.wait_for_function("() => !document.querySelector('.page .loading')")
    page.go = go
    page.world = world
    yield page
    context.close()
    web.shutdown()


def set_language(page, language):
    page.evaluate("""l => fetch('/api/settings', {method: 'POST', headers: {'Content-Type': 'application/json',
        'X-Stocker': '1'}, body: JSON.stringify({language: l})})""", language)


def raw(page):
    text = page.evaluate("() => document.body.innerText")
    found = page.evaluate(f"t => [...t.matchAll({RAW})].map(m => m[0])", text)
    return [w for w in found if not re.search(r"\.(com|gov|org|zip|db|csv|json|py)$|stocker|claude\.(com|ai)", w)]


@pytest.mark.parametrize("language", ["en", "bg"])
@pytest.mark.parametrize("place", PAGES)
def test_every_control_on_every_page(window, language, place):
    """Presses each control once, starting from a fresh page each time."""
    set_language(window, language)
    window.go(place)
    count = window.locator(".page button, .page summary, .page input[type=radio]").count()
    assert raw(window) == [], place
    wide = window.evaluate("() => document.documentElement.scrollWidth > innerWidth + 1")
    assert not wide
    for i in range(count):
        window.go(place)
        controls = window.locator(".page button, .page summary, .page input[type=radio]")
        if i >= controls.count():
            break
        control = controls.nth(i)
        if not control.is_visible() and control.evaluate("e => e.type !== 'radio'"):
            continue
        name = control.evaluate("e => e.innerText || e.name + '=' + e.value")
        control.evaluate("e => e.click()")
        window.wait_for_timeout(60)
        assert raw(window) == [], (place, name)
        assert window.problems == [], (place, name)
        set_language(window, language)


def test_links_lead_to_pages(window):
    window.go("company/GOOD")
    for link in window.locator("a[href^='#/']").evaluate_all("all => all.map(a => a.getAttribute('href'))"):
        window.go(link[2:])
        assert window.locator(".page h1, .page .problem").count() >= 1, link
    assert window.problems == []


def test_a_purchase_from_start_to_end(window):
    window.go("portfolio")
    window.locator(".page button.main").first.click()
    form = window.locator("dialog")
    form.locator("[name=day]").fill("2025-06-02")  # The stand-in world lives in June 2026.
    form.locator("button[type=submit]").click()
    window.wait_for_function("() => document.querySelector('dialog [role=alert]').textContent.includes('Choose a company')")
    form.locator("input[role=combobox]").fill("goo")
    form.locator("li[role=option]").first.click()
    form.locator("[name=shares]").fill("2,5")
    form.locator("[name=price]").fill("1")
    form.locator("button[type=submit]").click()
    window.wait_for_function("() => document.querySelector('dialog [role=alert]').textContent.length > 20")
    price = window.world.shares["GOOD"].close_on(date(2025, 6, 2))
    form.locator("[name=price]").fill(f"{price:.2f}")
    form.locator("button[type=submit]").click()
    form.wait_for(state="detached")
    rows = [r for r in window.world.store.transactions() if r["kind"] == "buy"]
    assert [r["shares"] for r in rows] == [10, 2.5] and window.problems == []


@pytest.mark.parametrize("kind, fields", [
    ("sell", {"shares": "4", "price": "14"}), ("dividend", {"amount": "3.2"}), ("deposit", {"amount": "100"}),
    ("withdrawal", {"amount": "50"}),
])
def test_other_entries(window, kind, fields):
    window.world.service.add_transaction({"kind": "deposit", "day": "2025-01-02", "amount": "60"})
    before = len(window.world.store.transactions())
    window.go("portfolio")
    window.locator(".page button.main").first.click()
    form = window.locator("dialog")
    form.locator(f"input[value={kind}]").check(force=True)
    if kind in ("sell", "dividend"):
        form.locator("input[role=combobox]").fill("GOOD")
        window.wait_for_timeout(400)
        form.locator("li[role=option]").first.click()
    form.locator("[name=day]").fill("2025-06-02")
    for name, value in fields.items():
        form.locator(f"[name={name}]").fill(value)
    form.locator("button[type=submit]").click()
    form.wait_for(state="detached")
    assert len(window.world.store.transactions()) == before + 1


def test_reading_question_and_check(window):
    window.go("company/GOOD")
    panel = window.locator("section.claude")
    panel.locator("button.main").click()
    panel.locator("text=Earns").first.wait_for()
    assert panel.locator("b.figure").count() > 0
    panel.locator("textarea").fill("What do they sell?")
    panel.locator("form button").click()
    panel.locator("details.asked").wait_for()
    assert "What do they sell?" in panel.inner_text() and window.problems == []


def test_a_round_of_the_forward_test(window, monkeypatch):
    monkeypatch.setattr(forward, "SMALLEST", 1)
    window.go("record")
    box = window.locator("section.forward")
    box.get_by_text("Start the first round").click()
    box.get_by_text("Ask Claude about 2 companies").click()
    box.locator(".chance").first.wait_for(state="attached")
    box.locator("details.round > summary").click()
    box.locator(".chance").first.wait_for()
    window.wait_for_function("() => document.querySelectorAll('.forward .chance').length === 2")
    assert [t.split()[0] for t in box.locator(".chance").all_inner_texts()] == ["62%", "41%"]
    box.locator(".reasons summary").first.click()
    assert box.locator(".reasons b.figure").first.is_visible() and "next round can start" in box.inner_text()
    box.locator("form").evaluate("e => { e.closest('details').open = true; }")
    box.locator("textarea").fill("GOOD NOPE")
    box.locator("form button").click()
    window.wait_for_function("() => document.querySelector('.forward form [role=alert]').textContent.includes('NOPE')")
    box.locator("textarea").fill("GOOD")
    box.locator("form button").click()
    box.get_by_text("The list: 1 company").wait_for()
    assert window.problems == [] and raw(window) == []


def test_a_click_is_not_lost_while_a_round_is_drawn_again(window):
    window.go("record")
    box = window.locator("section.forward")
    box.get_by_text("Start the first round").click()
    box.get_by_text("Ask Claude about 2 companies").wait_for()
    test = window.evaluate("() => fetch('/api/test').then((r) => r.json())")
    test["running"].update(running=True, side="claude", at=["GOOD"])
    asked = []
    window.route("**/api/test", lambda route: (asked.append(1), route.fulfill(json=test)))
    window.go("record")
    place = box.locator("details.round > summary").bounding_box()
    window.mouse.move(place["x"] + 40, place["y"] + place["height"] / 2)
    window.mouse.down()
    window.wait_for_timeout(3200)
    window.mouse.up()
    assert box.locator("details.round").evaluate("e => e.open")
    before = len(asked)
    window.wait_for_timeout(3200)
    assert len(asked) > before and box.locator("details.round").evaluate("e => e.open")


@pytest.mark.parametrize("language", ["en", "bg"])
@pytest.mark.parametrize("state", ["missing", "signed_out", "paid_key", "broken"])
def test_claude_that_is_not_connected_is_explained(window, state, language):
    window.world.claude = state
    set_language(window, language)
    window.go("settings")
    box = window.locator(".connection")
    box.locator("p.mark").wait_for()
    assert box.locator("code").count() == (state == "missing") and raw(window) == []
    window.world.claude = "ready"
    box.locator("button").last.click()
    box.locator("p.connected").wait_for()
    window.world.claude = state
    window.go("company/GOOD")
    window.locator("section.claude a[href='#/settings']").wait_for()
    assert window.problems == []


def test_settings_are_kept(window):
    window.go("settings")
    window.locator("input[type=email]").fill("not an address")
    window.locator("section:has(input[type=email]) form button").click()
    window.locator("#notes .bad").wait_for()
    window.locator("input[type=email]").fill("a@example.org")
    window.locator("section:has(input[type=email]) form button").click()
    window.locator("#notes .good").wait_for()
    window.locator("input[name=theme][value=dark]").check(force=True)
    window.wait_for_function("() => document.documentElement.dataset.theme === 'dark'")
    window.locator("input[name=language][value=bg]").check(force=True)
    window.wait_for_function("() => document.documentElement.lang === 'bg'")
    assert window.world.store.setting("sec_contact") == "a@example.org"


@pytest.mark.parametrize("down, place", [
    ("prices", "company/GOOD"), ("statements", "company/GOOD"), ("economy", "economy"), ("prices", "portfolio"),
    ("quotes", "ideas"), ("prices", "record"), ("news", "company/GOOD"), ("search", "companies"),
])
def test_a_source_that_is_down_is_named(window, down, place):
    window.world.down = {down}
    window.world.service._made.clear()
    window.go(place)
    if place == "ideas":
        window.locator(".page button.main").click()
    if place == "companies":
        window.locator("input[role=combobox]").first.fill("goo")
    said = "could not|cannot|did not answer|not available|unavailable|no price|does not answer|did not give"
    window.wait_for_function("(said) => new RegExp(said).test(document.body.innerText)", arg=said, timeout=15_000)
    assert window.problems == [] and raw(window) == []


def test_closed_program_is_explained(window):
    window.go("companies")
    window.route("**/api/**", lambda route: route.abort())
    window.evaluate("location.hash = '#/economy'")
    window.locator(".page .problem").wait_for()
    assert "Stocker" in window.locator(".page .problem").inner_text()
