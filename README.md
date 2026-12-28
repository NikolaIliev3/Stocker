# Stocker

Stocker helps you judge US companies as long-term investments, over 3 months to a year or longer. It reads the
financial reports a company has to publish, works out what the business may be worth, and shows where today's price
stands against that. It runs on your own computer, in English or Bulgarian.

Stocker helps you think. It is not financial advice, and it can be wrong. On past dates its rating "Attractive" did
**not** beat simply holding a fund on the S&P 500. The numbers are on the Track record page and in
[docs/method.md](docs/method.md#test-on-past-dates).

## Start it on Windows

1. Install Python 3.11 or newer from [python.org](https://www.python.org/downloads/). Tick **Add python.exe to PATH**.
2. Put this folder where you want to keep it.
3. Double-click **Stocker.bat**. The first time it prepares itself, which takes a few minutes, and puts a Stocker
   shortcut on the desktop. After that, use the shortcut.

On first start Stocker copies what the previous version had saved in `.stocker` in your user folder: holdings and
followed companies. It makes a backup first and leaves the old files as they are.

On Linux or macOS: `python3 first_start.py`, then `env/bin/python Stocker.pyw`.

## What is in it

| Page | What it answers |
|---|---|
| Portfolio | What do I own, how has it done against the S&P 500 fund on the same dates, and what deserves a look? |
| Companies | Is this a good business, is it safe, are its profits real, is it growing, and is the price sensible? |
| Ideas | Which of about 2,900 companies pass the same checks and look cheap today? |
| Economy | What do interest rates, prices, jobs and credit look like, and which industries feel it most? |
| Track record | How did Stocker's ratings and Claude's views turn out after 3, 6 and 12 months? |

Every figure shows its source and date. When something is missing or old, the page says so.

## Claude

Claude can write a reading of a company (the case for it, the case against it, what would change the view), answer
questions about it, and check a holding after new results. Claude cannot change a rating. Stocker compares the figures
Claude quotes with its own and marks those that do not match.

Claude runs through [Claude Code](https://code.claude.com/docs/en/setup), Anthropic's own program, on your own Claude
subscription. There is no key and nothing extra to pay. It needs a paid plan such as Pro or Max, and it uses the same
allowance as your chats. Settings shows how to install it and sign in. Stocker never sees your password, refuses to run
through a paid key, and stops if Claude reports use beyond your plan. Everything else works without Claude.

## The test

Nobody can show on past years that Claude picks well, because it already knows how those years ended. So Stocker tests it
forward. Every three months Stocker and Claude each say which companies on your list should do better than the S&P 500
fund. What they said is saved with its date and cannot be changed, and Track record compares both with the fund after 3,
6 and 12 months. The rules were written before the first view: [docs/forward-test.md](docs/forward-test.md).

## Your data

What you enter stays in `.stocker` in your user folder. Stocker contacts these sites and no others:

| Site | For |
|---|---|
| sec.gov | Company reports |
| finance.yahoo.com | Prices, company search, news, next report dates |
| fred.stlouisfed.org | Interest rates and the economy |
| github.com | New versions of Stocker, only when you look for one |

When you ask Claude something, Stocker starts Claude Code, which contacts Anthropic and searches the web.

The SEC gives the full text of reports only to programs that state a contact email. You can enter one under Settings.
It is sent to sec.gov and nowhere else. Without it everything works except quotes from the reports.

## Disclaimer

Stocker is not financial advice. The stock market is not risk-free, no matter your strategy or your confidence. Stocker
is a passion project and should not be the basis for concrete decisions. Any financial decision you take is your own, and
the owner is not responsible for any losses. The creator is not qualified to give financial advice.

It is not known how the ratings would do in a long recession. After one, share prices can take years to recover, if they
ever do.

## For developers

```bash
pip install -r requirements.txt -r requirements-tests.txt
ruff check .
pytest                                  # STOCKER_BROWSER=/path/to/chrome also runs the tests in a browser
python -m stocker                       # start it
python tools/build_companies.py FOLDER  # rebuild the table of companies from the SEC's bulk files
```

How the analysis works is described in [docs/method.md](docs/method.md). The previous version, made for short-term
trading, stays in the history: [the last commit with it](https://github.com/NikolaIliev3/Stocker/tree/9dd8300dae1b58bebb53fe8828be4741de04a7a6).
