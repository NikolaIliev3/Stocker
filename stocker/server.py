"""The local web server behind the window. It answers only this computer, and
only the window that holds the key made at start."""
from __future__ import annotations

import csv
import hmac
import io
import json
import logging
import secrets
import zipfile
from datetime import datetime

from flask import Flask, Response, g, jsonify, redirect, request, send_from_directory

from . import __version__, claude_reader, paths, update
from .errors import BadInput, StockerError
from .service import Service, clean_symbol
from .sources import sec, yahoo
from .store import Store

log = logging.getLogger(__name__)
COOKIE = "stocker_key"
CONTENT_RULES = ("default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; font-src 'self'; "
                 "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
CHOICES = {"language": ("en", "bg"), "theme": ("light", "dark", "system"), "currency": ("USD", "EUR")}


def create(store: Store, service: Service | None = None, reader: claude_reader.Reader | None = None,
           key: str | None = None) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.json.sort_keys = False
    key = key or secrets.token_urlsafe(32)
    service = service or Service(store)
    reader = reader or claude_reader.Reader(store, service)
    app.extensions["stocker"] = {"key": key, "service": service, "reader": reader, "store": store}

    @app.before_request
    def guard():
        # A web page elsewhere could point a name at 127.0.0.1, so the name is checked too.
        host = (request.host or "").rsplit(":", 1)[0]
        if host not in ("127.0.0.1", "localhost"):
            return Response("Not found", 404)
        given = request.args.get("key") if request.path == "/" else None
        if given and hmac.compare_digest(given, key):
            answer = redirect("/")
            answer.set_cookie(COOKIE, key, httponly=True, samesite="Strict")
            return answer
        if not hmac.compare_digest(request.cookies.get(COOKIE, ""), key):
            return Response("Open Stocker from its own window.", 403)
        if request.method != "GET":
            origin = request.headers.get("Origin")
            if request.headers.get("X-Stocker") != "1" or (origin and origin != request.host_url.rstrip("/")):
                return Response("Not allowed", 403)
        g.language = store.setting("language", "en")
        return None

    @app.after_request
    def headers(answer: Response) -> Response:
        answer.headers["Content-Security-Policy"] = CONTENT_RULES
        answer.headers["X-Content-Type-Options"] = "nosniff"
        answer.headers["Referrer-Policy"] = "no-referrer"
        answer.headers["Cache-Control"] = "no-store" if request.path.startswith("/api/") else "no-cache"
        return answer

    @app.errorhandler(StockerError)
    def known(error: StockerError):
        return jsonify(error=error.as_dict()), error.status

    @app.errorhandler(Exception)
    def unknown(error: Exception):
        code = getattr(error, "code", None)
        if isinstance(code, int):
            name = "not_found" if code == 404 else "failed"
            return jsonify(error={"code": name, "params": {}, "detail": str(error)}), code
        log.exception("Request failed: %s", request.path)
        return jsonify(error={"code": "failed", "params": {}, "detail": f"{type(error).__name__}: {error}"}), 500

    def body() -> dict:
        sent = request.get_json(silent=True)
        if not isinstance(sent, dict):
            raise BadInput("bad_entry", "body", field="body")
        return sent

    # Files ----------------------------------------------------------------

    @app.get("/")
    def index():
        return send_from_directory(paths.WEB, "index.html")

    @app.get("/files/<path:name>")
    def files(name: str):
        return send_from_directory(paths.WEB, name)

    # Start and settings -----------------------------------------------------

    def settings() -> dict:
        return {
            "language": store.setting("language", "en"), "theme": store.setting("theme", "system"),
            "currency": store.setting("currency", "USD"), "sec_contact": store.setting("sec_contact") or "",
            "claude_limit": claude_reader.limit(store), "claude_spent": round(claude_reader.spent(store), 4),
            "claude_key": bool(claude_reader.saved_key()), "version": __version__,
            "folder": str(paths.data_dir()), "moved": store.setting("old_data_moved"),
            "moved_seen": store.setting("moved_seen", False), "move_problem": store.setting("move_problem"),
        }

    @app.get("/api/settings")
    def read_settings():
        return jsonify(settings())

    @app.post("/api/settings")
    def write_settings():
        sent = body()
        for name, value in sent.items():
            if name in CHOICES:
                if value not in CHOICES[name]:
                    raise BadInput("bad_entry", name, field=name)
            elif name == "sec_contact":
                value = str(value or "").strip()
                if value and ("@" not in value or " " in value or len(value) > 200 or not value.isascii()):
                    raise BadInput("bad_email", field=name)
                sec.set_contact(value)
            elif name == "claude_limit":
                try:
                    value = float(str(value).replace(",", "."))
                except ValueError as error:
                    raise BadInput("bad_entry", name, field=name) from error
                if not 0 <= value <= 1000:
                    raise BadInput("bad_entry", name, field=name)
            elif name == "moved_seen":
                value = bool(value)
            else:
                raise BadInput("bad_entry", name, field=name)
            store.set(name, value)
        return jsonify(settings())

    @app.post("/api/claude-key")
    def write_key():
        given = str(body().get("key") or "").strip()
        if given and not (given.isascii() and given.isprintable() and 20 <= len(given) <= 300):
            raise BadInput("bad_key")
        claude_reader.save_key(given or None)
        return jsonify(settings())

    @app.post("/api/claude-test")
    def test_key():
        return jsonify(model=claude_reader.test_key())

    # Pages --------------------------------------------------------------------

    @app.get("/api/search")
    def search():
        return jsonify(service.search(request.args.get("q", "")[:60]))

    @app.get("/api/companies")
    def companies():
        return jsonify(service.companies())

    @app.post("/api/watch")
    def watch():
        sent = body()
        service.watch(sent.get("symbol"), bool(sent.get("on")))
        return jsonify(ok=True)

    @app.get("/api/company/<symbol>")
    def company(symbol: str):
        page = service.company(symbol, fresh=request.args.get("fresh") == "1")
        page["claude"] = reader.saved(page["symbol"], g.language)
        return jsonify(page)

    @app.get("/api/holding/<symbol>")
    def holding(symbol: str):
        return jsonify(held=service.holding(clean_symbol(symbol)) is not None)

    @app.get("/api/news/<symbol>")
    def news(symbol: str):
        return jsonify(yahoo.news(clean_symbol(symbol)))

    @app.get("/api/portfolio")
    def portfolio():
        return jsonify(service.portfolio())

    @app.post("/api/transactions")
    def add_transaction():
        return jsonify(id=service.add_transaction(body())), 201

    @app.delete("/api/transactions/<int:number>")
    def delete_transaction(number: int):
        service.delete_transaction(number)
        return jsonify(ok=True)

    @app.get("/api/transactions.csv")
    def export():
        out = io.StringIO()
        writer = csv.writer(out)
        names = ["day", "kind", "symbol", "shares", "price", "amount", "currency", "rate", "note"]
        writer.writerow(names)
        for row in store.transactions():
            writer.writerow([_cell(row[n]) for n in names])
        # The mark at the start makes Excel read Cyrillic notes correctly.
        return Response("\ufeff" + out.getvalue(), mimetype="text/csv; charset=utf-8",
                        headers={"Content-Disposition": "attachment; filename=stocker-transactions.csv"})

    @app.get("/api/ideas")
    def ideas():
        return jsonify(service.ideas())

    @app.get("/api/economy")
    def economy():
        return jsonify(service.economy_page())

    @app.get("/api/record")
    def track_record():
        return jsonify(service.track_record())

    # Alerts ---------------------------------------------------------------------

    @app.get("/api/alerts")
    def alerts():
        rows = store.rows("SELECT * FROM alerts ORDER BY made DESC LIMIT 100")
        for row in rows:
            row["params"] = json.loads(row["params"])
        return jsonify(alerts=rows, unseen=sum(not r["seen"] for r in rows), checked=store.setting("alerts_checked"))

    @app.post("/api/alerts/check")
    def check_alerts():
        return jsonify(added=service.check_alerts())

    @app.post("/api/alerts/seen")
    def seen_alerts():
        store.run("UPDATE alerts SET seen = 1")
        return jsonify(ok=True)

    # Claude -----------------------------------------------------------------------

    @app.post("/api/claude/<symbol>")
    def ask(symbol: str):
        sent = body()
        job = reader.start(clean_symbol(symbol), str(sent.get("kind")), g.language, str(sent.get("question") or ""),
                           bool(sent.get("holding")))
        return jsonify(job=job.number), 202

    @app.get("/api/claude/jobs/<int:number>")
    def job(number: int):
        found = reader.jobs.get(number)
        if not found:
            return jsonify(state="failed", error={"code": "claude_interrupted", "params": {}, "detail": ""})
        return jsonify(state=found.state, error=found.error, result=found.result, symbol=found.symbol, kind=found.kind)

    # Copies and updates --------------------------------------------------------------

    @app.post("/api/backup")
    def backup():
        name = f"stocker-{datetime.now():%Y-%m-%d-%H%M%S}"
        plain = paths.backup_dir() / f"{name}.db"
        store.backup(plain)
        target = plain.with_suffix(".zip")
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(plain, "stocker.db")
        plain.unlink()
        return jsonify(path=str(target))

    @app.get("/api/update")
    def look_for_update():
        return jsonify(update.look())

    @app.post("/api/update")
    def install_update():
        return jsonify(update.install())

    return app


def _cell(value) -> object:
    """Text starting with these signs would run as a formula in Excel."""
    if value is None:
        return ""
    return "'" + value if isinstance(value, str) and value[:1] in "=+-@" else value
