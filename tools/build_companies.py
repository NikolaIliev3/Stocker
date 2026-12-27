"""Builds the table of US companies that ships with Stocker.

Input is a folder with SEC downloads: ``sub/<cik>.json`` (who the company is)
and ``facts/<cik>.json.gz`` (its reported figures). The same code that analyses
one company makes each row, so the table and the pages always agree.

    python tools/build_companies.py <folder>
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stocker.analysis import peers  # noqa: E402
from stocker.errors import NotFound, StockerError  # noqa: E402
from stocker.financials import tidy_name  # noqa: E402
from stocker.sources import sec  # noqa: E402

EXCHANGES = {"NYSE", "Nasdaq", "CBOE"}
SHELLS = {6770, 6221, 6189, 6726}  # Empty shells, commodity pools and trusts of loans.
RATIOS = (1.5, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30, 40, 50, 100)


def inferred_splits(raw: dict):
    """Share splits, read from filings that restate an older period's share count.

    Each yearly report repeats the two years before. When the same year is
    suddenly a round multiple of what was reported earlier, the shares were split.
    """
    seen: dict[tuple, list[tuple[date, float]]] = defaultdict(list)
    tags = raw.get("facts", {}).get("us-gaap", {})
    for tag in ("WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"):
        for row in tags.get(tag, {}).get("units", {}).get("shares", []):
            if row.get("start") and row["val"] > 0:
                seen[tag, row["start"], row["end"]].append((date.fromisoformat(row["filed"]), row["val"]))
    found: list[tuple[date, float]] = []
    for rows in seen.values():
        rows.sort()
        for (_, a), (when, b) in zip(rows, rows[1:]):
            for ratio in RATIOS:
                for factor in (ratio, 1 / ratio):
                    if abs(b / a / factor - 1) < 0.004 and not any(
                        abs((when - d).days) < 400 and abs(f / factor - 1) < 0.01 for d, f in found):
                        found.append((when, factor))

    def factor(after: date) -> float:
        total = 1.0
        for when, ratio in found:
            if when > after:
                total *= ratio
        return total
    return factor


def row(job: tuple[str, str, str], joint: bool = False) -> tuple[str, dict | str]:
    folder, cik, today = job
    about = json.loads((Path(folder) / "sub" / f"{cik}.json").read_text())
    symbol = next((t for t in about["tickers"] if "-P" not in t), None)
    if not symbol:
        return about["tickers"][0], "preferred shares only"
    raw = json.loads(gzip.decompress((Path(folder) / "facts" / f"{cik}.json.gz").read_bytes()))
    old = sec.PREDECESSORS.get(int(cik))
    if old and (Path(folder) / "facts" / f"{old}.json.gz").exists():
        raw = sec.merge_facts(json.loads(gzip.decompress((Path(folder) / "facts" / f"{old}.json.gz").read_bytes())), raw)
    raw["cik"] = int(cik)
    if joint:
        raw, _ = sec.with_joint_reports(raw, int(cik))
    try:
        data = sec.build(raw, symbol, date.fromisoformat(today), int(about.get("sic") or 0) or None, about["name"])
    except NotFound:
        return symbol, "no yearly report"
    if data.latest.end < date.fromisoformat(today) - timedelta(days=300):
        return symbol, "old"
    made = peers.make_row(data, inferred_splits(raw))
    return symbol, made.__dict__ if made else "no size"


def main(folder: str) -> None:
    today = date.today().isoformat()
    jobs = []
    for path in sorted((Path(folder) / "sub").glob("*.json")):
        about = json.loads(path.read_text())
        exchange = next(iter(about.get("exchanges") or []), None)
        if about.get("tickers") and exchange in EXCHANGES and int(about.get("sic") or 0) not in SHELLS \
                and (Path(folder) / "facts" / f"{path.stem}.json.gz").exists():
            jobs.append((folder, path.stem, today))
    rows, skipped = [], defaultdict(int)
    with ProcessPoolExecutor() as pool:
        first = list(pool.map(row, jobs, chunksize=20))
    recent = (date.today() - timedelta(days=200)).isoformat()

    def again(job, made):
        # Old figures often mean that newer reports are kept under a subsidiary's number.
        if made == "old" or (isinstance(made, dict) and made["end"] < recent):
            try:
                return row(job, joint=True)[1]
            except StockerError as error:
                print(f"{job[1]}: {error}")
        return made
    with ThreadPoolExecutor(4) as pool:
        final = list(pool.map(again, jobs, [made for _, made in first]))
    for made in final:
        if isinstance(made, str):
            skipped[made] += 1
        else:
            rows.append(peers.Row(**made))
    rows.sort(key=lambda r: r.symbol)
    symbols = {}
    for path in (Path(folder) / "sub").glob("*.json"):
        about = json.loads(path.read_text())
        for symbol in about.get("tickers") or []:
            symbols[symbol] = (int(path.stem), int(about.get("sic") or 0) or None, tidy_name(about["name"]))
    peers.save_bundle(rows, date.today(), dict(sorted(symbols.items())))
    print(f"{len(rows)} companies of {len(jobs)}, skipped {dict(skipped)}")


if __name__ == "__main__":
    main(sys.argv[1])
