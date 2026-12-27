"""Rates companies on past dates with only the reports published by then, and
compares what followed with an S&P 500 fund.

    python tools/past_test.py prices <folder>   downloads daily prices
    python tools/past_test.py rate <folder>     rates and writes stocker/bundled/past_test.json
    python tools/past_test.py report <folder>   writes that file again from the saved ratings

``<folder>`` is the one tools/build_companies.py uses. The rules are the ones the
app uses, unchanged. Two facts to keep in mind when reading the result: the
companies are those still listed today, and the rules were written by someone who
knew roughly how these years went.
"""
from __future__ import annotations

import gzip
import json
import pickle
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stocker import paths, record  # noqa: E402
from stocker.analysis import company, peers  # noqa: E402
from stocker.analysis.kinds import BANK, INSURER, PROPERTY, kind  # noqa: E402
from stocker.analysis.valuation import Rates  # noqa: E402
from stocker.errors import NotFound, StockerError  # noqa: E402
from stocker.sources import fred, sec, yahoo  # noqa: E402

COST = 0.001  # Taken off for each purchase and each sale.
SMALLEST = 300e6  # Market value on the day. Smaller companies are hard to buy at the shown price.
DATES = [date(y, m, d) for y in range(2012, 2026) for m, d in ((5, 25), (11, 25))]  # After most reports are out.
FUND = "SPY"


def prices(folder: Path) -> None:
    target = folder / "prices"
    target.mkdir(exist_ok=True)
    rows, _ = peers.bundled()
    wanted = [FUND] + [r.symbol for r in rows]
    web = yahoo.source()

    def one(symbol: str) -> str | None:
        path = target / f"{symbol}.pickle"
        if path.exists():
            return None
        try:
            raw = web.fetch(f"{yahoo.HOST}/v8/finance/chart/{symbol}", {
                "period1": 1230768000, "period2": 1830297600, "interval": "1d", "events": "div,split"})
            path.write_bytes(pickle.dumps(yahoo._parse_history(symbol, yahoo.Reply(json.loads(raw), None))))
            return None
        except (StockerError, ValueError) as error:
            return f"{symbol}: {error}"
    with ThreadPoolExecutor(4) as pool:
        problems = [p for p in pool.map(one, wanted) if p]
    print(f"{len(list(target.glob('*.pickle')))} price records, {len(problems)} missing", problems[:20])


def _on(series: list[tuple[date, float]], day: date) -> float:
    return series[bisect_right([d for d, _ in series], day) - 1][1] / 100


def _known(job) -> list[tuple]:
    """Everything known about one company on each date."""
    folder, cik, symbol, sic = job
    raw = json.loads(gzip.decompress((folder / "facts" / f"{cik}.json.gz").read_bytes()))
    raw["cik"] = int(cik)
    history = pickle.loads((folder / "prices" / f"{symbol}.pickle").read_bytes())  # noqa: S301 - written by this script
    found = []
    for day in DATES:
        price = history.close_on(day)
        if not price:
            continue
        try:
            data = sec.build(raw, symbol, day, sic)
        except NotFound:
            continue
        if not data.shares or (day - data.latest.end).days > 400:
            continue
        worth = data.shares * history.split_factor(data.shares_filed) * price
        row = peers.make_row(data, history.split_factor)
        if row:
            found.append((day, data, worth, row))
    # On disk, because all companies on all dates together do not fit in memory.
    (folder / "known" / f"{symbol}.pickle").write_bytes(pickle.dumps(found))
    return [(day, worth, row) for day, _, worth, row in found]


def _judge(job) -> list[tuple]:
    """Rates one company on every date, beside the companies known then."""
    folder, symbol, rates = job
    known = pickle.loads((folder / "known" / f"{symbol}.pickle").read_bytes())  # noqa: S301
    history = pickle.loads((folder / "prices" / f"{symbol}.pickle").read_bytes())  # noqa: S301
    found = []
    for day, data, worth, _ in known:
        if worth < SMALLEST:
            continue
        size = data.line("assets") if kind(data) in (BANK, INSURER, PROPERTY) else data.line("revenue")
        near = peers.choose(ROWS[day], data.cik, data.sic, kind(data), size) if size else []
        then = history.until(day)
        result = company.analyse(data, then, MARKET.until(day), rates[day], worth, then.price, near, WORTH[day], day)
        outcomes = record.outcome({"day": day}, history, MARKET, date.today())
        for outcome in outcomes.values():  # Buy and sell once, against a fund that is simply held.
            outcome["company"] = (1 + outcome["company"]) * (1 - COST) ** 2 - 1
            outcome["ahead"] = outcome["company"] - outcome["market"]
        reason = result.rating.reasons[0] if result.rating.reasons else ""
        found.append((day, symbol, result.rating.verdict, reason, outcomes))
    return found


def rate(folder: Path) -> None:
    global ROWS, WORTH, MARKET
    MARKET = pickle.loads((folder / "prices" / f"{FUND}.pickle").read_bytes())  # noqa: S301
    ten, extra = fred.series("DGS10")[0], fred.series("BAA10Y")[0]
    rates = {day: Rates(_on(ten, day), _on(extra, day)) for day in DATES}
    company.peer_scores = lambda *_: {}  # Only the page needs these, and they take most of the time.
    rows, _ = peers.bundled()
    jobs = [(folder, r.cik, r.symbol, r.sic) for r in rows if (folder / "prices" / f"{r.symbol}.pickle").exists()]
    (folder / "known").mkdir(exist_ok=True)
    ROWS, WORTH = defaultdict(list), defaultdict(dict)
    with ProcessPoolExecutor() as pool:
        for company_known in pool.map(_known, jobs, chunksize=10):
            for day, worth, row in company_known:
                ROWS[day].append(row)
                WORTH[day][row.cik] = worth
    print(f"{len(jobs)} companies read", flush=True)
    with ProcessPoolExecutor() as pool:  # Started now, so that it holds the tables above.
        judged = [r for found in pool.map(_judge, [(folder, j[2], rates) for j in jobs], chunksize=10) for r in found]
    (folder / "past_ratings.pickle").write_bytes(pickle.dumps(judged))
    report(judged)


# The first run, before 60 companies were compared with a second source and the
# reading mistakes found that way were corrected. The rating rules are the same.
FIRST_LEAD = -0.014538


def report(judged: list[tuple]) -> None:
    summary = record.summarise([(verdict, outcomes) for _, _, verdict, _, outcomes in judged])
    # One date with many attractive companies must not outweigh the others, so
    # the main figure is the average over dates of an equal split on each date.
    by_date = defaultdict(list)
    for day, _, verdict, _, outcomes in judged:
        if verdict == "attractive" and 12 in outcomes:
            by_date[day].append(outcomes[12]["ahead"])
    leads = {day: mean(v) for day, v in sorted(by_date.items()) if len(v) >= 5}
    lead = mean(leads.values())
    yearly = defaultdict(list)
    for _, _, verdict, _, outcomes in judged:
        if 12 in outcomes:
            yearly[verdict].append(outcomes[12]["company"])
    fell = {verdict: sum(x < -0.3 for x in v) / len(v) for verdict, v in yearly.items()}
    out = {"from": min(leads).isoformat(), "to": (max(leads) + timedelta(days=365)).isoformat(), "dates": len(leads),
           "companies": len({s for _, s, *_ in judged}), "cost": COST, "beats": lead > 0, "lead": lead,
           "first_lead": FIRST_LEAD,
           "ahead_dates": sum(x > 0 for x in leads.values()), "summary": summary,
           "fell": fell}
    (paths.BUNDLED / "past_test.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "summary"}))
    print(Counter(verdict for _, _, verdict, _, _ in judged))
    for verdict, spans in summary.items():
        print(verdict, {m: (s["count"], round(s["average"], 4), round(s["typical"], 4), round(s["ahead"], 3))
                        for m, s in spans.items()})
    for day, value in leads.items():
        print(day, len(by_date[day]), f"{value:+.1%}")


if __name__ == "__main__":
    def again(folder: Path) -> None:
        report(pickle.loads((folder / "past_ratings.pickle").read_bytes()))  # noqa: S301

    {"prices": prices, "rate": rate, "report": again}[sys.argv[1]](Path(sys.argv[2]))
