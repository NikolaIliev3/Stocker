"""Trains and tests a ranking of companies. The rules are in docs/training.md.

    python tools/train.py gather <folder>   figures and prices for every date
    python tools/train.py choose <folder>   compares the candidates on the older years
    python tools/train.py sealed <folder> <candidate>   the one test on the newer years

``<folder>`` is the one tools/past_test.py uses. Needs numpy and scikit-learn.
"""
from __future__ import annotations

import gzip
import json
import math
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stocker.analysis import peers  # noqa: E402
from stocker.analysis.kinds import sector  # noqa: E402
from stocker.analysis.measures import all_measures, free_cash_flow, split_shares  # noqa: E402
from stocker.errors import NotFound  # noqa: E402
from stocker.financials import liquid_funds, total_debt  # noqa: E402
from stocker.sources import sec, yahoo  # noqa: E402

COST = 0.001
LARGEST, HELD, PER_SECTOR = 1000, 40, 10
FUND, EQUAL_FUND = "SPY", "EQAL"
DATES = [date(y, m, 25) for y in range(2011, 2026) for m in (2, 5, 8, 11) if date(y, m, 25) >= date(2011, 5, 25)]
CHOOSING = [d for d in DATES if date(2014, 11, 1) <= d <= date(2019, 11, 30)]
SEALED = [d for d in DATES if d >= date(2020, 11, 1)]
CANDIDATES = ("fixed", "line", "trees", "both")

FROM_MEASURES = ["return_on_capital", "return_on_equity", "gross_profitability", "operating_margin", "margin_steadiness",
                 "accruals", "cash_per_profit", "sales_growth", "profit_growth", "share_growth", "debt_to_assets",
                 "interest_cover"]
INPUTS = ["profit_yield", "cash_yield", "book_yield", "sales_yield", "operating_yield", "returned_yield", "asset_growth",
          "profit_change", "trend_12", "trend_6", "last_month", "from_high", "swings", "size", *FROM_MEASURES]
# Input -> +1 when more is better. Used by the fixed candidate only.
PARTS = {"cheapness": {"operating_yield": 1, "cash_yield": 1, "profit_yield": 1, "returned_yield": 1},
         "quality": {"return_on_capital": 1, "gross_profitability": 1, "accruals": -1, "margin_steadiness": -1},
         "trend": {"trend_12": 1, "trend_6": 1},
         "shares": {"share_growth": -1, "asset_growth": -1}}


def _inputs(data, history, day: date, worth: float) -> dict[str, float | None]:
    now, found = data.latest, {}
    debt, funds = total_debt(now), liquid_funds(now)
    whole = worth + (debt or 0.0) - (funds or 0.0)

    def per(value: float | None, base: float) -> float | None:
        return None if value is None or base <= 0 else value / base
    found["profit_yield"] = per(now.get("net_income"), worth)
    found["cash_yield"] = per(free_cash_flow(now), worth)
    found["book_yield"] = per(now.get("common_equity"), worth)
    found["sales_yield"] = per(now.get("revenue"), whole)
    found["operating_yield"] = per(now.get("operating_income"), whole)
    back = [now.get("dividends"), now.get("buybacks")]
    found["returned_yield"] = per(sum(b or 0.0 for b in back), worth)
    before = data.year_ago.get("assets") if data.year_ago else None
    found["asset_growth"] = now.get("assets") / before - 1 if before and now.get("assets") else None
    # The last twelve months against the newest full year that ended at least a quarter earlier.
    older = next((p for p in reversed(data.years) if (now.end - p.end).days >= 80), None)
    if older and (now.end - older.end).days <= 400 and None not in (older.get("net_income"), now.get("net_income")):
        change = (now.get("net_income") - older.get("net_income")) / ((now.end - older.end).days / 365.25)
        found["profit_change"] = per(change, worth)
    at = {n: history.total_on(day - timedelta(days=n)) for n in (0, 30, 182, 365)}
    if all(at.values()):
        found["trend_12"], found["trend_6"] = at[30] / at[365] - 1, at[30] / at[182] - 1
        found["last_month"] = at[0] / at[30] - 1
        i = history._index(day)
        year = history.total[max(0, i - 251):i + 1]
        found["from_high"] = year[-1] / max(year)
        found["swings"] = pstdev(b / a - 1 for a, b in zip(year, year[1:]))
    found["size"] = math.log(worth)
    measures = all_measures(data, history.split_factor)
    found.update({name: measures.get(name) for name in FROM_MEASURES})
    return found


def _outcome(history, day: date) -> float | None:
    """Return over the next 12 months. None when they have not passed."""
    end = day + timedelta(days=365)
    if end > date.today():
        return None
    start, finish = history.total_on(day), history.total_on(end)
    return finish / start - 1 if start and finish else None


def _company(job) -> list[tuple]:
    folder, cik, symbol, sic = job
    raw = json.loads(gzip.decompress((folder / "facts" / f"{cik}.json.gz").read_bytes()))
    raw["cik"] = int(cik)
    history = pickle.loads((folder / "prices" / f"{symbol}.pickle").read_bytes())  # noqa: S301 - our own file
    found = []
    for day in DATES:
        price = history.close_on(day)
        if not price:
            continue
        try:
            data = sec.build(raw, symbol, day, sic)
        except NotFound:
            continue
        if not data.shares or (day - data.latest.end).days > 200:
            continue
        shares, average = data.shares * history.split_factor(data.shares_filed), None
        for period in (data.latest, data.years[-1] if data.years else None):
            average = average or (split_shares(period, history.split_factor) if period else None)
        if average and not 0.5 < shares / average < 2:
            shares = average  # A slip on the report's first page, such as thousands written as units.
        worth = shares * price
        if worth < 5e8:
            continue
        inputs = _inputs(data, history, day, worth)
        found.append((day, symbol, sector(sic), worth, [inputs.get(n) for n in INPUTS], _outcome(history, day)))
    return found


def gather(folder: Path) -> None:
    web = yahoo.source()
    path = folder / "prices" / f"{EQUAL_FUND}.pickle"
    if not path.exists():
        raw = web.fetch(f"{yahoo.HOST}/v8/finance/chart/{EQUAL_FUND}", {
            "period1": 1230768000, "period2": 1830297600, "interval": "1d", "events": "div,split"})
        path.write_bytes(pickle.dumps(yahoo._parse_history(EQUAL_FUND, yahoo.Reply(json.loads(raw), None))))
    rows, _ = peers.bundled()
    jobs = [(folder, r.cik, r.symbol, r.sic) for r in rows if (folder / "prices" / f"{r.symbol}.pickle").exists()]
    with ProcessPoolExecutor() as pool:
        found = [r for part in pool.map(_company, jobs, chunksize=10) for r in part]
    table = {}
    for day in DATES:
        chosen = sorted((r for r in found if r[0] == day), key=lambda r: -r[3])[:LARGEST]
        values = np.array([[np.nan if v is None else v for v in r[4]] for r in chosen], dtype=float)
        table[day] = {"symbols": [r[1] for r in chosen], "sectors": [r[2] for r in chosen], "inputs": _ranks(values),
                      "outcomes": np.array([np.nan if r[5] is None else r[5] for r in chosen], dtype=float)}
    (folder / "training.pickle").write_bytes(pickle.dumps(table))
    print(len(jobs), "companies;", {d.isoformat(): len(t["symbols"]) for d, t in table.items()})


def _ranks(values: np.ndarray) -> np.ndarray:
    """0 for the lowest company of the date, 1 for the highest, a half where the figure is missing."""
    out = np.full(values.shape, 0.5)
    for j in range(values.shape[1]):
        known = ~np.isnan(values[:, j])
        if known.sum() > 20:
            order = values[known, j].argsort().argsort()
            out[known, j] = order / (known.sum() - 1)
    return out


def _fitted(kind: str, xs: list[np.ndarray], ys: list[np.ndarray]):
    x, y = np.vstack(xs), np.concatenate(ys)
    if kind == "line":
        from sklearn.linear_model import Ridge
        model = Ridge(alpha=len(y) * 0.01).fit(x - 0.5, y)
        return lambda new: model.predict(new - 0.5)
    from sklearn.ensemble import HistGradientBoostingRegressor
    models = [HistGradientBoostingRegressor(max_iter=150, learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=200,
                                            l2_regularization=10, max_features=0.5, early_stopping=False,
                                            random_state=seed).fit(x, y) for seed in range(5)]
    return lambda new: np.mean([m.predict(new) for m in models], axis=0)


def scores(kind: str, table: dict, day: date) -> np.ndarray:
    """Marks for the companies of one date, from what was known on it."""
    new = table[day]["inputs"]
    if kind == "fixed":
        parts = []
        for group in PARTS.values():
            parts.append(np.mean([new[:, INPUTS.index(n)] * way for n, way in group.items()], axis=0))
        return np.mean([p.argsort().argsort() for p in parts], axis=0)
    if kind == "both":
        return np.mean([scores(k, table, day).argsort().argsort() for k in ("line", "trees")], axis=0)
    xs, ys = [], []
    for past in DATES:
        if past + timedelta(days=366) > day:
            break
        got = table[past]["outcomes"]
        known = ~np.isnan(got)
        xs.append(table[past]["inputs"][known])
        ys.append(got[known].argsort().argsort() / (known.sum() - 1))  # Rank of the outcome, so no single share rules.
    return _fitted(kind, xs, ys)(new)


def buy(marks: np.ndarray, sectors: list[str]) -> list[int]:
    held, count = [], {}
    for i in np.argsort(-marks, kind="stable"):
        if count.get(sectors[i], 0) < PER_SECTOR:
            held.append(int(i))
            count[sectors[i]] = count.get(sectors[i], 0) + 1
        if len(held) == HELD:
            break
    return held


def lead(job) -> tuple:
    """One date: the 40 bought, less costs, against the S&P 500 fund, and all companies against it."""
    folder, kind, day = job
    table = pickle.loads((folder / "training.pickle").read_bytes())  # noqa: S301
    fund = pickle.loads((folder / "prices" / f"{FUND}.pickle").read_bytes())  # noqa: S301
    equal = pickle.loads((folder / "prices" / f"{EQUAL_FUND}.pickle").read_bytes())  # noqa: S301
    row = table[day]
    held = buy(scores(kind, table, day), row["sectors"])
    got = row["outcomes"][held]
    # A share whose prices stop within the year counts as sold at no gain. None of today's list should.
    mine = float(np.mean((1 + np.nan_to_num(got, nan=0.0)) * (1 - COST) ** 2 - 1))
    market = _outcome(fund, day)
    return day, mine - market, float(np.nanmean(row["outcomes"])) - market, (_outcome(equal, day) or math.nan) - market, \
        [row["symbols"][i] for i in held]


def _show(kind: str, rows: list[tuple]) -> float:
    average = mean(r[1] for r in rows)
    print(f"{kind:6} lead {average:+.2%} a year, ahead on {sum(r[1] > 0 for r in rows)} of {len(rows)}, "
          f"all companies {mean(r[2] for r in rows):+.2%}")
    return average


def choose(folder: Path) -> None:
    jobs = [(folder, kind, day) for kind in CANDIDATES for day in CHOOSING]
    with ProcessPoolExecutor() as pool:
        found = list(pool.map(lead, jobs))
    for i, kind in enumerate(CANDIDATES):
        rows = found[i * len(CHOOSING):(i + 1) * len(CHOOSING)]
        _show(kind, rows)
        print("   ", " ".join(f"{r[0]:%y-%m}:{r[1]:+.0%}" for r in rows))
    both = [(r[2], r[3]) for r in found[:len(CHOOSING)] if not math.isnan(r[3])]
    print(f"missing companies flatter by {mean(a - b for a, b in both):+.2%} a year ({len(both)} dates)")


def sealed(folder: Path) -> None:
    kind = sys.argv[3]
    mark = folder / "sealed.json"
    if mark.exists():
        raise SystemExit("The sealed years were already looked at. See " + str(mark))
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(lead, [(folder, kind, day) for day in SEALED]))
    raw = _show(kind, rows)
    flattered = mean(r[2] - r[3] for r in rows if not math.isnan(r[3]))
    leads = np.array([r[1] - flattered for r in rows])
    # Four dates in a row share most of their months, so whole years are drawn together.
    draw = np.random.default_rng(1)
    starts = np.arange(len(leads) - 3)
    means = [np.mean(np.concatenate([leads[s:s + 4] for s in draw.choice(starts, 5)])) for _ in range(20_000)]
    low, high = np.quantile(means, [0.05, 0.95])
    out = {"candidate": kind, "raw": raw, "flattered": flattered, "lead": float(leads.mean()),
           "ahead": int((leads > 0).sum()), "dates": len(leads), "low": float(low), "high": float(high),
           "by_date": {r[0].isoformat(): [r[1], r[2], r[3]] for r in rows}, "held": {r[0].isoformat(): r[4] for r in rows}}
    mark.write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k not in ("held", "by_date")})
    print(" ".join(f"{r[0]:%y-%m}:{r[1]:+.0%}" for r in rows))


if __name__ == "__main__":
    {"gather": gather, "choose": choose, "sealed": sealed}[sys.argv[1]](Path(sys.argv[2]))
