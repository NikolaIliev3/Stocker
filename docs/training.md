# Training a ranking against the S&P 500

Written and committed on 28 December 2026, before any of the results below existed. The rules in this first part
do not change afterwards. Results are added under them, whichever way they turn out.

## Why the rules come first

With enough tries, some formula always "beats" the years it was fitted to, and then fails with real money. So the
method is chosen on older years only, and tested once on newer years that had no part in the choice.

## Data

- Companies: for each date, the 1,000 largest by market value in Stocker's table, by the value on that day.
- Dates: 25 February, May, August and November, from May 2011. Only reports filed by each date are used.
- Outcome: return over the next 12 months with dividends, less 0.1% for the purchase and 0.1% for the sale, compared
  with the S&P 500 fund (SPY) over the same days.
- Inputs, each turned into a rank from 0 to 1 among the companies of that date: price against profit, free cash flow, book
  value, sales and operating profit; money returned to owners; return on capital and equity, gross profit to assets, margin
  and its steadiness, accruals, cash behind profit; growth of sales, profit, assets and shares; debt and interest cover;
  price trend over 12 and 6 months without the latest month, last month, distance from the year's high, swings, size.

## Two periods

- **Choosing:** dates from November 2014 to November 2019. For each date the method learns only from earlier dates whose
  12 months had already ended.
- **Sealed:** dates from November 2020 to November 2025. Looked at once, with the one method chosen. It learns the same way
  as time passes, and nothing else about it changes.

## Candidates

1. Fixed: equal parts of cheapness, quality, trend and few new shares. Nothing is fitted.
2. Straight-line model (ridge regression) on all inputs.
3. Small decision trees added together (gradient boosting) on all inputs.
4. The average of 2 and 3.

Each buys the 40 best companies, at most 10 from one sector, in equal amounts. The candidate with the best average lead
over the S&P 500 fund in the choosing period goes to the sealed test.

## Correction for missing companies

Prices of companies that went bankrupt or were bought are not available, which flatters every result. The average of all
1,000 companies in this data is compared with EQAL, a real fund that held about the 1,000 largest US companies in
equal amounts and did own the ones that failed. The difference is taken off the lead.

## Pass mark

In the sealed period, after costs and after that correction, the chosen method must

1. be ahead of the S&P 500 fund on average, and
2. be ahead on more than half of the dates.

If it passes, Stocker shows the ranking, with these results beside it. It is called proven only if the lead is also too large
to be luck: the lower end of a 90% range, from resampling whole years, must be above zero. If it does not pass, the ranking
does not go into Stocker, and this page says so.

## What was known beforehand

The result of Stocker's rating rules on the same years had been seen, date by date. Which kinds of input tend to matter is
known from published research that covers part of these years. Both make the sealed test a little easier than the future.
