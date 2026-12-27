"""The local server: who may ask, what it accepts and what it sends."""
import io
import zipfile

import pytest

from stocker import claude_reader


def test_only_the_window_with_the_key(web):
    other = web.app.test_client()
    assert other.get("/").status_code == other.get("/api/settings").status_code == 403
    assert other.get("/?key=wrong").status_code == 403
    assert web.get("/").status_code == 200


def test_other_names_for_this_computer_are_refused(web):
    assert web.get("/api/settings", headers={"Host": "evil.example"}).status_code == 404


def test_writing_needs_the_mark_and_the_same_origin(web):
    assert web.post("/api/settings", json={"theme": "dark"}).status_code == 403
    assert web.post("/api/settings", json={"theme": "dark"},
                    headers={"X-Stocker": "1", "Origin": "https://evil.example"}).status_code == 403
    assert web.send("/api/settings", {"theme": "dark"}).get_json()["theme"] == "dark"


def test_no_outside_content(web):
    rules = web.get("/").headers["Content-Security-Policy"]
    assert "default-src 'self'" in rules and "unsafe" not in rules
    assert web.get("/files/../server.py").status_code == 404 and web.get("/files/%2e%2e/server.py").status_code == 404


@pytest.mark.parametrize("sent, code", [
    ({"language": "de"}, "bad_entry"), ({"claude_limit": "-1"}, "bad_entry"), ({"claude_limit": "nan"}, "bad_entry"),
    ({"sec_contact": "no at"}, "bad_email"), ({"other": 1}, "bad_entry"), ({"language": ["en"]}, "bad_entry"),
])
def test_bad_settings(web, sent, code):
    answer = web.send("/api/settings", sent)
    assert answer.status_code == 400 and answer.get_json()["error"]["code"] == code


def test_bad_body(web):
    answer = web.post("/api/transactions", data="not json", headers={"X-Stocker": "1", "Content-Type": "application/json"})
    assert answer.status_code == 400


def test_failures_are_explained_not_hidden(web, world):
    world.down = {"statements"}
    answer = web.get("/api/company/GOOD")
    assert answer.status_code == 502 and answer.get_json()["error"]["code"] == "source_unreachable"
    assert web.get("/api/nothing").get_json()["error"]["code"] == "not_found"


def test_unexpected_failure_carries_its_detail(web, world, monkeypatch):
    monkeypatch.setattr(world.service, "ideas", lambda: 1 / 0)
    answer = web.get("/api/ideas")
    assert answer.status_code == 500 and "ZeroDivisionError" in answer.get_json()["error"]["detail"]


def test_every_page_answers(web):
    for name in ("companies", "portfolio", "economy", "record", "alerts", "settings", "company/GOOD", "news/GOOD", "holding/GOOD",
                 "search?q=go"):
        assert web.get("/api/" + name).status_code == 200, name


def test_transactions_file(web):
    entry = {"kind": "deposit", "day": "2025-01-02", "amount": "5", "note": "=1+1 бележка"}
    assert web.send("/api/transactions", entry).status_code == 201
    text = web.get("/api/transactions.csv").data.decode("utf-8")
    assert text.startswith("\ufeffday") and "'=1+1 бележка" in text


def test_copy_of_the_data_opens(web, tmp_path):
    import sqlite3
    web.send("/api/watch", {"symbol": "GOOD", "on": True})
    path = web.send("/api/backup", {}).get_json()["path"]
    with zipfile.ZipFile(path) as archive:
        archive.extractall(tmp_path)
    copy = sqlite3.connect(tmp_path / "stocker.db")
    assert copy.execute("SELECT symbol FROM watched").fetchall() == [("GOOD",)]
    copy.close()


def test_key_is_never_sent_back(web, monkeypatch):
    kept = {}
    monkeypatch.setattr(claude_reader.keyring, "set_password", lambda s, a, k: kept.update(key=k))
    monkeypatch.setattr(claude_reader.keyring, "get_password", lambda s, a: kept.get("key"))
    answer = web.send("/api/claude-key", {"key": "sk-ant-" + "x" * 30})
    assert answer.get_json()["claude_key"] is True and b"sk-ant" not in answer.data
    assert b"sk-ant" not in web.get("/api/settings").data
    assert web.send("/api/claude-key", {"key": "short"}).status_code == 400


# Updates --------------------------------------------------------------------------------

def release(files: dict) -> bytes:
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return raw.getvalue()


GOOD = {"stocker/__init__.py": "__version__ = '99.0.0'", "stocker/new.py": "", "requirements.txt": "requests"}


@pytest.fixture
def updates(monkeypatch, tmp_path):
    import hashlib

    from stocker import net, update
    home = tmp_path / "Програма"
    (home / "stocker").mkdir(parents=True)
    (home / "stocker" / "__init__.py").write_text("old")
    made = type("Made", (), {"raw": release(GOOD), "digest": None, "ran": [], "home": home})()

    class Web:
        def get(self, url, **_):
            digest = made.digest or "sha256:" + hashlib.sha256(made.raw).hexdigest()
            return net.Reply({"assets": [{"name": "stocker-99.0.0.zip", "digest": digest, "browser_download_url": "x"}]}, None)

        def fetch(self, url):
            return made.raw
    monkeypatch.setattr(update, "source", Web)
    monkeypatch.setattr(update, "root", lambda: home)
    monkeypatch.setattr(update, "_run", lambda command, folder, seconds: made.ran.append(command))
    made.module = update
    return made


def test_update_takes_over_and_keeps_the_old_version(updates):
    assert updates.module.install() == {"installed": "99.0.0"}
    assert "99" in (updates.home / "stocker" / "__init__.py").read_text()
    assert (updates.home / "stocker.previous" / "__init__.py").read_text() == "old"
    assert any("--self-check" in c for c in updates.ran)


@pytest.mark.parametrize("change", [
    {"digest": "sha256:" + "0" * 64}, {"raw": b"not a zip"}, {"raw": release({**GOOD, "../evil.py": ""})},
    {"raw": release({**GOOD, "C:/evil.py": ""})}, {"raw": release({"readme": ""})},
])
def test_damaged_update_changes_nothing(updates, change):
    from stocker.errors import StockerError
    for name, value in change.items():
        setattr(updates, name, value)
    with pytest.raises(StockerError):
        updates.module.install()
    assert (updates.home / "stocker" / "__init__.py").read_text() == "old"
    assert not (updates.home / "stocker.new").exists()


def test_update_that_fails_its_test_changes_nothing(updates, monkeypatch):
    from stocker.errors import SourceError

    def fail(*_):
        raise SourceError("update_failed", "x", source="GitHub")
    monkeypatch.setattr(updates.module, "_run", fail)
    with pytest.raises(SourceError):
        updates.module.install()
    assert (updates.home / "stocker" / "__init__.py").read_text() == "old"


def test_release_without_a_fingerprint_is_ignored(updates):
    updates.digest = "none"
    assert updates.module.look()["newest"] is None
