# The forward test: Stocker, Claude and the S&P 500

Written and committed on 28 December 2026, before the first view was given.

The [training](training.md) showed that past years can no longer prove a method. Claude cannot be tested on
the past at all, because it already knows how many companies turned out. This test therefore only counts what
is said before the result is known.

## The rules

1. **The list.** The test follows a list of large companies, 64 at the start. It can be changed between rounds. A
   round keeps the list it started with.
2. **Rounds.** A round can start at the earliest 91 days after the one before.
3. **Stocker's side.** The usual rating by fixed rules. Companies rated Attractive are Stocker's picks.
4. **Claude's side.** For each company Claude gives the chance, in percent, that its shares return more than an
   S&P 500 fund over the next 12 months, dividends included. From 55% up the company is one of Claude's picks. From
   45% down Claude expects it to fall behind. Anything between is undecided.
5. **What Claude sees.** The figures Stocker calculated, parts of the newest reports, and what it finds in at most two
   web searches. It is asked about one company at a time and is not shown Stocker's rating, Stocker's value range, or its own earlier views.
6. **Nothing is changed afterwards.** Each rating and view is saved with its date. The database refuses to change or
   delete one. Whatever is still missing 14 days after a round started stays missing.
7. **Prices.** Each side is measured from the first closing price after the day it spoke, because an earlier price could no
   longer be bought. Results are read after 3, 6 and 12 months, with dividends, against the fund SPY on the same
   dates. The same amount goes into every pick. 0.1% is taken off for each purchase and each sale of a pick.
8. **No picks.** A side that picks nothing in a round holds the fund, so its lead in that round is zero. A round counts
   for a side only when that side spoke about at least nine in ten of its companies.
9. **Shares that stop trading** count at their last price. Where no price can be found any more, the page says how many
   results are missing.
10. **A second yardstick.** The average of the whole list is shown too. The list was chosen from companies that are already
    large and successful, so a lead that the whole list shares says nothing about picking.

## When it counts

The 12-month result decides. The 3 and 6-month results are only shown. A side has passed when all of this is true:

- at least 12 rounds have a 12-month result, which takes about four years,
- its average lead over the fund is above zero, and so is its average lead over the whole list,
- it was ahead of the fund in at least two thirds of the rounds.

Until there are 12 such rounds the page says that it is too early to tell. Rounds overlap, so even a pass can be partly
luck. If the rules or Claude's instructions ever change, the change is written here with its date, and rounds before and
after it are not mixed.

Claude runs through Claude Code on the user's own subscription. The model that gave each view is saved with it. A newer model may take over between rounds.
