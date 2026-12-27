"""Both languages say everything, and every code Stocker can send has words."""
import json
import re

import pytest

from stocker import claude_reader, paths
from stocker.analysis import economy, kinds, scores

WORDS = {name: json.loads((paths.WEB / "locales" / f"{name}.json").read_text(encoding="utf-8")) for name in ("en", "bg")}
CODE = "\n".join(p.read_text(encoding="utf-8") for p in paths.PACKAGE.rglob("*.py"))
PAGES = "\n".join(p.read_text(encoding="utf-8") for p in paths.WEB.glob("*.js"))


def plain(key):
    return re.sub(r"\.(one|other|few|many|two|zero)$", "", key)


def test_same_keys_and_same_blanks():
    assert WORDS["en"].keys() == WORDS["bg"].keys()
    for key, text in WORDS["en"].items():
        assert set(re.findall(r"\{(\w+)\}", text)) == set(re.findall(r"\{(\w+)\}", WORDS["bg"][key])), key


def test_nothing_left_in_the_other_language():
    for key, text in WORDS["en"].items():
        assert not re.search("[а-яА-Я]", text) or "language" in key or "bg" in key, key
        assert "\u2014" not in text, key
        same = text == WORDS["bg"][key]
        assert not same or not re.search(r"[A-Za-z]{4,}", re.sub(r"\{\w+\}|Stocker|Claude|English|Yahoo Finance|https?\S+", "", text)), (key, text)


def test_every_key_written_in_the_pages_exists():
    keys = set(re.findall(r"\bt\('([\w.]+)'[,)]", PAGES))
    known = {plain(k) for k in WORDS["en"]} | WORDS["en"].keys()
    assert len(keys) > 100 and keys - known == set()


def codes(pattern):
    return set(re.findall(pattern, CODE))


def test_every_error_has_words():
    found = codes(r"(?:SourceError|NotFound|BadInput|StockerError|Unavailable)\(\s*\"(\w+)\"") | codes(r'"code": "([a-z]\w+)"') \
        | codes(r'Unavailable\("(\w+)" if') | codes(r'else "(claude_\w+)"')
    flags = {"link_not_seen", "unknown_figure", "figure_from_source", "figure_not_confirmed"}
    found.discard("USD")
    missing = [c for c in found - flags if f"error.{c}" not in WORDS["en"]]
    assert missing == [] and all(f"flag.{c}" in WORDS["en"] for c in flags)


def test_every_warning_note_and_reason_has_words():
    rules = (paths.PACKAGE / "analysis" / "rating.py").read_text(encoding="utf-8")
    warnings = set(re.findall(r'\badd\("(\w+)"', rules))
    notes = codes(r'notes\.append\("(\w+)"')
    assert len(warnings) > 10 and len(notes) > 7
    severe = set(re.findall(r'\badd\("(\w+)", True', rules))
    reasons = set(re.findall(r'"(\w+)"', " ".join(re.findall(r"Rating\(\w+, \[(.*?)\]\)", rules)))) | severe
    advice = codes(r'Advice\("\w+", \["(\w+)"') | {"too_large", "weaker_business", "weaker_debts", "weaker_cash", "weaker_growth"}
    reasons |= {f"missing_{q}" for q in ("business", "debts", "cash")}
    assert all(f"headline.fair.cheap_but_{q}" in WORDS["en"] for q in ("business", "debts", "cash"))
    known = {plain(k) for k in WORDS["en"]}
    lost = [f"{prefix}.{n}" for prefix, names in (("warning", warnings), ("data", notes), ("reason", reasons), ("advice", advice))
            for n in sorted(names) if f"{prefix}.{n}" not in known]
    assert lost == []


@pytest.mark.parametrize("name", sorted(scores.QUESTIONS))
def test_questions(name):
    assert f"question.{name}" in WORDS["en"] and f"short.{name}" in WORDS["en"]


def test_measures_economy_and_sectors():
    from stocker.analysis.scores import MARKS
    for name in MARKS:
        assert f"measure.{name}" in WORDS["en"], name
    for name, sectors in economy.EXPOSED.items():
        assert f"pressure.{name}" in WORDS["en"] and f"exposed.{name}" in WORDS["en"], name
        assert all(f"sector.{s}" in WORDS["en"] for s in sectors)
    for sic in range(100, 9000, 10):
        assert f"sector.{kinds.sector(sic)}" in WORDS["en"]
    assert f"sector.{kinds.sector(None)}" in WORDS["en"]


def test_percent_lists_agree():
    listed = re.search(r"const PERCENT = new Set\(\[(.*?)\]\)", PAGES).group(1)
    assert set(re.findall(r"'(\w+)'", listed)) == claude_reader.PERCENT
