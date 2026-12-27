"""Reading the SEC's, Yahoo's and FRED's answers, including damaged and missing ones."""
import gzip
import json
import os
from datetime import date, datetime, timedelta, timezone

import pytest
import requests

from stocker import net, paths
from stocker.errors import NotFound, SourceError
from stocker.financials import liquid_funds, tidy_name, total_debt
from stocker.sources import fred, sec, yahoo


def flow(start, end, value, filed, form="10-K", accn="a-1"):
    return {"start": start, "end": end, "val": value, "filed": filed, "form": form, "accn": accn}


def balance(end, value, filed, form="10-K", accn="a-1"):
    return {"end": end, "val": value, "filed": filed, "form": form, "accn": accn}


def filing(tags: dict, shares=None) -> dict:
    facts = {"us-gaap": {t: {"units": {("shares" if "Shares" in t and "PerShare" not in t else "USD"): rows}}
                         for t, rows in tags.items()}}
    if shares:
        facts["dei"] = {"EntityCommonStockSharesOutstanding": {"units": {"shares": shares}}}
    return {"cik": 1, "entityName": "TEST CORP", "facts": facts}


YEARS = [("2023-01-01", "2023-12-31", "2024-02-20"), ("2024-01-01", "2024-12-31", "2025-02-20")]


def two_years(**extra) -> dict:
    tags = {
        "Revenues": [flow(s, e, 100.0 * (i + 1), f) for i, (s, e, f) in enumerate(YEARS)],
        "NetIncomeLoss": [flow(s, e, 10.0 * (i + 1), f) for i, (s, e, f) in enumerate(YEARS)],
        "NetCashProvidedByUsedInOperatingActivities": [flow(s, e, 12.0, f) for s, e, f in YEARS],
        "Assets": [balance(e, 500.0, f) for _, e, f in YEARS],
        "StockholdersEquity": [balance(e, 200.0, f) for _, e, f in YEARS],
    }
    tags.update(extra)
    return filing(tags)


def test_only_reports_published_by_the_day_are_used():
    raw = two_years()
    assert [p.end.year for p in sec.build(raw, "T", date(2025, 2, 19)).years] == [2023]
    assert [p.end.year for p in sec.build(raw, "T", date(2025, 2, 20)).years] == [2023, 2024]


def test_correction_replaces_the_first_figure_only_after_it_was_filed():
    raw = two_years()
    raw["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"].append(
        flow("2024-01-01", "2024-12-31", 5.0, "2025-08-01", "10-K/A", "a-2"))
    assert sec.build(raw, "T", date(2025, 7, 31)).years[-1].get("net_income") == 20
    assert sec.build(raw, "T", date(2025, 8, 1)).years[-1].get("net_income") == 5


def test_proxy_statements_are_ignored():
    raw = two_years()
    raw["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"].append(
        flow("2024-01-01", "2024-12-31", 0.02, "2025-04-01", "DEF 14A", "a-9"))
    assert sec.build(raw, "T", date(2025, 6, 1)).years[-1].get("net_income") == 20


def quarter(tag_rows, year_so_far, last_year, filed="2025-08-01", start="2025-01-01", end="2025-06-30"):
    return tag_rows + [flow(start, end, year_so_far, filed, "10-Q", "q-1"),
                       flow("2024-01-01", "2024-06-30", last_year, filed, "10-Q", "q-1")]


def test_last_twelve_months():
    raw = two_years()
    tags = raw["facts"]["us-gaap"]
    for tag, now, then in (("Revenues", 130.0, 90.0), ("NetIncomeLoss", 15.0, 8.0),
                           ("NetCashProvidedByUsedInOperatingActivities", 9.0, 5.0)):
        tags[tag]["units"]["USD"] = quarter(tags[tag]["units"]["USD"], now, then)
    for tag, value in (("Assets", 550.0), ("StockholdersEquity", 215.0)):
        tags[tag]["units"]["USD"] += [balance("2025-06-30", value, "2025-08-01", "10-Q", "q-1"),
                                      balance("2024-06-30", value - 60, "2024-08-01", "10-Q", "q-0")]
    data = sec.build(raw, "T", date(2025, 9, 1))
    assert data.latest.end == date(2025, 6, 30)
    assert data.latest.get("revenue") == 200 + 130 - 90
    assert data.latest.get("net_income") == 20 + 15 - 8
    assert data.year_ago.end == date(2024, 6, 30)
    assert data.average("equity") == (215 + 155) / 2
    assert data.latest.origins["revenue"].accession == "q-1"


def test_quarter_is_not_mixed_between_two_tags():
    """The half year of one line must come from the same tag this year and last."""
    raw = two_years()
    tags = raw["facts"]["us-gaap"]
    for tag, now, then in (("NetIncomeLoss", 15.0, 8.0), ("NetCashProvidedByUsedInOperatingActivities", 9.0, 5.0)):
        tags[tag]["units"]["USD"] = quarter(tags[tag]["units"]["USD"], now, then)
    tags["Assets"]["units"]["USD"].append(balance("2025-06-30", 550.0, "2025-08-01", "10-Q"))
    tags["Revenues"]["units"]["USD"].append(flow("2025-01-01", "2025-06-30", 130.0, "2025-08-01", "10-Q"))
    tags["SalesRevenueNet"] = {"units": {"USD": [flow("2024-01-01", "2024-06-30", 40.0, "2024-08-01", "10-Q")]}}
    data = sec.build(raw, "T", date(2025, 9, 1))
    assert data.latest.get("revenue") == 200  # The last full year, not 200 + 130 - 40.


def test_wrong_signs_and_missing_minus():
    raw = two_years(PaymentsOfDividends=[flow(*YEARS[1][:2], -7.0, YEARS[1][2])],
                    WeightedAverageNumberOfDilutedSharesOutstanding=[flow(*YEARS[1][:2], -50e6, YEARS[1][2])])
    last = sec.build(raw, "T", date(2025, 6, 1)).years[-1]
    assert last.get("dividends") == 7 and last.get("diluted_shares") == 50e6


def test_shares_in_thousands_are_repaired():
    raw = two_years(WeightedAverageNumberOfDilutedSharesOutstanding=[flow(s, e, 50_000.0, f) for s, e, f in YEARS])
    raw["facts"]["dei"] = {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        balance("2025-02-01", 49e6, "2025-02-20")]}}}
    data = sec.build(raw, "T", date(2025, 3, 1))
    assert data.years[-1].get("diluted_shares") == 50e6 and data.shares == 49e6


def test_debt_parts():
    raw = two_years(LongTermDebt=[balance("2024-12-31", 100.0, "2025-02-20")],
                    LongTermDebtCurrent=[balance("2024-12-31", 30.0, "2025-02-20")],
                    CommercialPaper=[balance("2024-12-31", 20.0, "2025-02-20")])
    last = sec.build(raw, "T", date(2025, 6, 1)).latest
    assert (last.get("long_debt"), last.get("short_debt")) == (70, 50)
    assert total_debt(last) == 120  # 100 in all, of which 30 is due soon, plus 20 of paper.


def test_company_without_annual_report_is_not_found():
    with pytest.raises(NotFound):
        sec.build(filing({"Assets": [balance("2024-12-31", 5.0, "2025-02-20")]}), "T", date(2025, 6, 1))


def test_liquid_funds_need_cash():
    raw = two_years(ShortTermInvestments=[balance("2024-12-31", 9.0, "2025-02-20")])
    assert liquid_funds(sec.build(raw, "T", date(2025, 6, 1)).latest) is None


@pytest.mark.parametrize("given, wanted", [
    ("CATERPILLAR INC", "Caterpillar"), ("The Coca-Cola Company", "Coca-Cola"), ("AT&T INC.", "AT&T"),
    ("JPMORGAN CHASE & CO", "JPMorgan Chase"), ("SAP SE", "SAP"), ("NIKE, Inc.", "Nike"), ("Apple Inc.", "Apple"),
])
def test_names(given, wanted):
    assert tidy_name(given) == wanted


# Yahoo ---------------------------------------------------------------------------

def chart(closes, currency="USD", events=None, start=datetime(2024, 1, 2, 15, tzinfo=timezone.utc), **meta):
    stamps = [int((start + timedelta(days=i)).timestamp()) for i in range(len(closes))]
    return net.Reply({"chart": {"result": [{
        "meta": {"currency": currency, "regularMarketPrice": closes[-1], "instrumentType": "EQUITY", **meta},
        "timestamp": stamps, "events": events or {},
        "indicators": {"quote": [{"close": closes}], "adjclose": [{"adjclose": closes}]}}]}}, None)


def test_pence_become_pounds():
    history = yahoo._parse_history("X.L", chart([250.0, 260.0], "GBp", {"dividends": {"1": {
        "date": int(datetime(2024, 1, 3, 12, tzinfo=timezone.utc).timestamp()), "amount": 5.0}}}))
    assert history.currency == "GBP" and history.close == [2.5, 2.6] and history.price == 2.6
    assert history.dividends[0][1] == 0.05


def test_days_without_a_price_are_skipped():
    history = yahoo._parse_history("X", chart([10.0, None, 0.0, 12.0]))
    assert history.close == [10.0, 12.0]


def test_empty_history_is_an_error():
    with pytest.raises(NotFound):
        yahoo._parse_history("X", chart([None]))
    with pytest.raises(NotFound):
        yahoo._parse_history("X", net.Reply({"chart": {"result": None, "error": "none"}}, None))


def test_old_price_is_not_used_as_todays():
    history = yahoo._parse_history("X", chart([10.0, 11.0]))
    assert history.close_on(date(2024, 1, 6)) == 11.0
    assert history.close_on(date(2024, 3, 1)) is None
    assert history.close_on(date(2023, 1, 1)) is None


def test_split_factor():
    history = yahoo.History("X", "USD", [], [], [], splits=[(date(2020, 8, 31), 4.0), (date(2024, 6, 10), 10.0)])
    assert history.split_factor(date(2019, 1, 1)) == 40
    assert history.split_factor(date(2021, 1, 1)) == 10
    assert history.split_factor(date(2019, 1, 1), date(2021, 1, 1)) == 4


# FRED ------------------------------------------------------------------------------

def test_fred_skips_empty_days_and_refuses_a_web_page():
    assert fred._parse(b"observation_date,DGS10\n2025-01-01,.\n2025-01-02,4.5\n2025-01-03,\n") == [(date(2025, 1, 2), 4.5)]
    for bad in (b"<html>blocked</html>", b"observation_date,DGS10\n", b"observation_date,DGS10\n2025-01-01,.\n"):
        with pytest.raises(ValueError):
            fred._parse(bad)


# Downloads ---------------------------------------------------------------------------

class Session:
    """Answers in order; an exception in the list is raised."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        code, body = answer
        made = requests.Response()
        made.status_code, made._content = code, body
        return made


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(net.time, "sleep", lambda s: None)


def source(*answers):
    return net.Source("Test", "agent", 1000, Session(*answers))


def age_saved_copies(days):
    for path in paths.cache_dir().glob("*.gz"):
        then = datetime.now().timestamp() - days * 86400
        os.utime(path, (then, then))


def test_retry_after_a_hiccup(quick):
    web = source(requests.ConnectionError("cut"), (500, b""), (200, b"[1]"))
    assert web.get("https://x/").data == [1] and web.session.calls == 3


def test_refusal_is_not_retried(quick):
    web = source((403, b""))
    with pytest.raises(SourceError) as caught:
        web.get("https://x/")
    assert caught.value.code == "source_unreachable" and web.session.calls == 1


def test_source_that_does_not_answer_is_left_alone_for_a_while(quick, monkeypatch):
    web = source(requests.ConnectionError("cut"))
    for _ in range(5):
        with pytest.raises(SourceError) as caught:
            web.get("https://x/")
        assert caught.value.code == "source_unreachable"
    assert web.session.calls == 3  # One request with its retries, not five.
    web.session.answers = [(200, b"[1]")]
    later = net.time.monotonic() + net.REST + 1
    monkeypatch.setattr(net.time, "monotonic", lambda: later)
    assert web.get("https://x/").data == [1]


def test_one_broken_page_does_not_stop_the_others(quick):
    web = source((500, b""), (500, b""), (500, b""), (200, b"[1]"))
    with pytest.raises(SourceError):
        web.get("https://x/broken")
    assert web.get("https://x/fine").data == [1]


def test_bad_certificate_is_never_accepted(quick):
    web = source(requests.exceptions.SSLError("bad certificate"))
    with pytest.raises(SourceError) as caught:
        web.get("https://x/")
    assert caught.value.code == "source_insecure" and web.session.calls == 1


def test_saved_copy_is_reused_then_marked_old_when_the_source_is_down(quick):
    web = source((200, b"[1]"), requests.ConnectionError("down"))
    assert not web.get("https://x/", max_age=60).stale
    assert web.get("https://x/", max_age=60).data == [1] and web.session.calls == 1
    age_saved_copies(3)
    old = web.get("https://x/", max_age=60)
    assert old.data == [1] and old.stale


def test_no_copy_and_no_source_is_an_error(quick):
    with pytest.raises(SourceError):
        source(requests.ConnectionError("down")).get("https://x/")


def test_damaged_copy_is_downloaded_again(quick):
    web = source((200, b"[1]"), (200, b"[2]"))
    web.get("https://x/")
    for path in paths.cache_dir().glob("*.gz"):
        path.write_bytes(b"not gzip")
    assert web.get("https://x/").data == [2]


def test_web_page_instead_of_data_is_an_error_and_not_saved(quick):
    web = source((200, b"<html>"))
    with pytest.raises(SourceError) as caught:
        web.get("https://x/")
    assert caught.value.code == "source_unreadable" and not list(paths.cache_dir().glob("*.gz"))


def test_truncated_copy(quick):
    web = source((200, b"[1]"), (200, b"[2]"))
    web.get("https://x/")
    for path in paths.cache_dir().glob("*.gz"):
        path.write_bytes(gzip.compress(json.dumps([1]).encode())[:-9])
    assert web.get("https://x/").data == [2]


# Reports ------------------------------------------------------------------------------

REPORT = b"""<html><body><ix:header>hidden 1,234</ix:header><p>Item 1. Business</p><p>Item 1A. Risk Factors</p><p>Item 7. MD&amp;A</p>
<div>Item 1.&nbsp;Business</div><p>We make soap &amp; sell it in 40 countries.</p><script>var x=1</script>
<div>ITEM 1A \xe2\x80\x93 Risk Factors</div><p>Palm oil may become dearer.</p><div>Item 7. Discussion</div><p>Sales rose 4%.</p></body></html>"""


def test_report_is_split_by_item(quick, monkeypatch):
    monkeypatch.setattr(sec, "_documents", source((200, REPORT)))
    parts = sec.filing_sections("https://www.sec.gov/x.htm")
    assert "soap & sell it in 40 countries" in parts["1"] and "Palm oil" in parts["1A"] and "Sales rose 4%" in parts["7"]
    assert "hidden" not in str(parts) and "var x" not in str(parts)


def test_report_without_items_is_an_error(quick, monkeypatch):
    monkeypatch.setattr(sec, "_documents", source((200, b"<p>Page moved</p>")))
    with pytest.raises(SourceError):
        sec.filing_sections("https://www.sec.gov/x.htm")


def test_reports_need_a_contact_and_say_so():
    sec.set_contact(None)
    with pytest.raises(SourceError) as caught:
        sec.documents()
    assert caught.value.code == "sec_contact_needed"


def test_contact_goes_only_to_the_report_site():
    sec.set_contact("person@example.org")
    try:
        assert "person@example.org" in sec.documents().session.headers["User-Agent"]
        for other in (sec.source(), yahoo.source(), fred.source()):
            assert "example.org" not in str(other.session.headers)
    finally:
        sec.set_contact(None)


def listed(accession, period="2026-06-30", cik=1):
    return {"cik": cik, "filings": {"recent": {"form": ["10-Q"], "accessionNumber": [accession], "filingDate": ["2026-08-01"],
                                               "reportDate": [period], "primaryDocument": ["d.htm"]}}}


class Pages:
    """A stand-in for the SEC with one answer for each address."""

    def __init__(self, **pages):
        self.pages = pages

    def get(self, url, **_):
        for part, data in self.pages.items():
            if part in url:
                return net.Reply(data, datetime.now(timezone.utc))
        raise NotFound("source_no_record", url)


def test_joint_report_filed_under_the_subsidiary_is_found(monkeypatch):
    own = two_years()
    other = filing({"Assets": [balance("2026-06-30", 700.0, "2026-08-01", "10-Q", "j-1"),
                               balance("2026-06-30", 1.0, "2026-08-01", "10-Q", "z-9")]})
    pages = Pages(submissions=listed("j-1"), frames={"data": [{"cik": 2, "accn": "j-1"}]}, CIK0000000002=other)
    monkeypatch.setattr(sec, "source", lambda: pages)
    raw, missing = sec.with_joint_reports(own, 1)
    assert missing is None
    values = [r["val"] for r in raw["facts"]["us-gaap"]["Assets"]["units"]["USD"]]
    assert 700.0 in values and 1.0 not in values


def test_report_found_nowhere_is_named(monkeypatch):
    monkeypatch.setattr(sec, "source", lambda: Pages(submissions=listed("j-1")))
    raw, missing = sec.with_joint_reports(two_years(), 1)
    assert missing.accession == "j-1"


# Mistakes found by comparing 60 companies with a second source --------------------------------

def last(raw, sic=2000):
    return sec.build(raw, "T", date(2026, 6, 1), sic).years[-1]


def test_full_year_in_a_quarterly_report_does_not_replace_the_annual_one():
    raw = two_years()  # First Community Bankshares did this in 2026.
    raw["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"].append(
        flow("2024-01-01", "2024-12-31", 4.0, "2026-05-08", "10-Q", "q-1"))
    assert last(raw).get("net_income") == 20


def test_dividend_of_preferred_shares_is_not_the_owners_profit():
    s, e, f = YEARS[1]
    raw = two_years(NetIncomeLossAvailableToCommonStockholdersBasic=[flow(s, e, 17.0, f)],
                    PreferredStockValue=[balance(e, 50.0, f)])
    year = last(raw)
    assert year.get("net_income") == 17 and year.get("equity") == 200 and year.get("common_equity") == 150
    assert "common_income" not in year.lines


def test_part_owned_by_others_is_left_out():
    s, e, f = YEARS[1]
    whole = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
    raw = two_years(MinorityInterest=[balance(e, 30.0, f)], **{whole: [balance(e, 230.0, f)]})
    del raw["facts"]["us-gaap"]["StockholdersEquity"]
    assert last(raw).get("equity") == 200


def test_wrongly_labelled_negative_equity():
    s, e, f = YEARS[1]  # National Fuel Gas, 2024.
    whole = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
    raw = two_years(StockholdersEquity=[balance(e, -15.0, f)], **{whole: [balance(e, 230.0, f)]})
    assert last(raw).get("equity") == 230


def test_bank_income_has_two_parts():
    s, e, f = YEARS[1]
    raw = two_years(Deposits=[balance(e, 400.0, f)], InterestIncomeExpenseNet=[flow(s, e, 332.0, f)],
                    NoninterestIncome=[flow(s, e, 18.0, f)])
    assert last(raw, 6022).get("revenue") == 350


def test_software_counts_as_investment_once():
    parts = {"PaymentsToAcquirePropertyPlantAndEquipment": 30.0, "PaymentsToAcquireSoftware": 12.0}
    raw = two_years(**{t: [flow(s, e, v, f) for s, e, f in YEARS] for t, v in parts.items()})
    data = sec.build(raw, "T", date(2025, 6, 1), 7370)
    assert [p.get("capex") for p in data.years] == [42, 42] and data.latest.get("capex") == 42


def test_gross_profit_is_only_worked_out_where_costs_are_one_line():
    s, e, f = YEARS[1]
    raw = two_years(CostOfGoodsAndServicesSold=[flow(s, e, 120.0, f)])
    assert last(raw, 2000).get("gross_profit") == 80
    assert last(raw, 6324).get("gross_profit") is None and last(raw, 1311).get("gross_profit") is None


def test_interest_filed_with_a_minus():
    s, e, f = YEARS[1]
    assert last(two_years(InterestExpense=[flow(s, e, -7.0, f)])).get("interest_expense") == 7


def test_total_of_divisions_is_not_operating_profit():
    s, e, f = YEARS[1]  # DXC Technology.
    pretax = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
    tags = {"OperatingIncomeLoss": 60.0, pretax: 25.0, "InterestExpense": 5.0}
    raw = two_years(**{t: [flow(s, e, v, f)] for t, v in tags.items()})
    raw["facts"]["us-gaap"]["CostsAndExpenses"] = {"units": {"USD": [flow(s, e, 175.0, f)]}}
    assert last(raw).get("operating_income") == 30
    raw["facts"]["us-gaap"]["CostsAndExpenses"] = {"units": {"USD": [flow(s, e, 140.0, f)]}}
    assert last(raw).get("operating_income") == 60
