# How Stocker judges a company

The rules are the same for every company and are all in `stocker/analysis/`. Claude has no part in them.

## Where the figures come from

US companies: the figures they file with the SEC, as published. The newest twelve months are added up from quarterly
reports, and balance-sheet figures are averaged over the year. Companies abroad: Yahoo Finance, marked as lower quality.

Companies label the same thing in different ways. In December 2026 about 2,300 figures of 60 companies were compared with
Yahoo, and the differences were looked into. Most were differences of definition. The mistakes found were corrected:

- A full year repeated in a quarterly report no longer replaces the annual report. Such copies are often mislabelled.
- Profit and equity are those of the ordinary shareholders, after preferred shares and other owners of subsidiaries.
- Software built or bought counts as investment, like buildings and machines.
- Gross profit is worked out only in industries that report all cost of sales in one line.
- A bank's revenue is interest income after interest paid, plus its other income.
- The total of a company's divisions is not taken for its operating profit.

The 2025 figures of Boeing, Rivian, JPMorgan Chase and Realty Income were also compared with their own published results,
and matched.

Known gaps: equipment that Caterpillar, Deere and similar makers buy to lease out is not in their free cash flow. Their
lending business makes debt and cash flow hard to compare, so Stocker says so and gives no cash flow estimate.

## The questions

| Question | Ordinary companies | Banks and insurers | Property trusts |
|---|---|---|---|
| Is it a good business? | Return on capital and on equity, gross profit to assets, operating margin and how steady it is | Return on equity and assets, steady profits | Funds from operations to assets and to revenue |
| Can it pay its debts? | Interest cover, debt to equity, current and quick ratio | Equity to assets, deposits | Debt to assets, interest cover |
| Are the profits real? | Cash behind profit, accruals, days to collect and to sell stock, new shares, goodwill | Not asked | Cash behind funds from operations, share paid out |
| Is it growing? | Sales, profit, operating cash flow | Book value and profit per share, new shares | Sales, new shares |
| Is the price sensible? | Place on the value range | The same | The same |

Each ratio is scored from 0 to 100, half against fixed marks and half against similar companies. The marks are the usual
textbook ones. For interest cover, under 1.5 is weak, 1.5 to 2.5 moderate and above 2.5 strong. When fewer than half of a
question's ratios are known, there is no score.

## The value range

Up to three views are combined. With fewer than two there is no range.

1. **Cash flows (half the weight).** Ten years of profit, less what growth costs, valued today. Sales growth starts from
   the company's own record pulled towards its industry, holds for three years, then slides to the long-run rate of at
   most 3%. It starts between -5% and 22%. New shares above 3% a year are taken off, because growth bought with shares
   does not enrich each share. A margin counts only as far as two different years have come close to it. Banks and
   insurers are valued from their return on equity, and property trusts from funds from operations less an eighth for upkeep.
2. **History (a quarter).** What buyers paid for this company's profit after each of its last ten annual reports.
3. **Industry (a quarter).** What buyers pay now for the profit of similar companies.

Owners ask for the 10-year US government bond rate plus 4.5 points times the share's sensitivity to the market, held
between 0.7 and 1.5, and half a point more when credit is tight. This is the only way the economy enters a valuation.

The range is never narrower than 12% on each side and widens when the views disagree. The **buy-below price** is 15% to 40%
under the middle, further for a wider range.

## The ratings

| Rating | When |
|---|---|
| Not enough data | The newest report is over 200 days old (460 abroad), figures are missing, there is no range, or the company makes losses |
| Avoid | A serious warning, or a business or debt score too low |
| Expensive | The price is above the range |
| Attractive | The price is under the buy-below price, and business (45), debts (40) and cash (40) all score enough |
| Fair | Everything between |

Serious warnings are: equity below zero with a loss, profit that does not cover interest, debt due soon that cash cannot
meet, two years of profit without cash, customers paying later while profit is not turning into cash, and less than a year
of cash left at a company that makes losses.

For shares you own, Stocker says **Reduce** when the case has broken since you bought, the price is above the range, or one
company is over a fifth of a portfolio of more than five. It says **Review** when a score fell by over 15 points or the
rating is unclear, **Add** when the company is attractive and under a tenth of the portfolio, and otherwise **Keep**.

## Test on past dates

`tools/past_test.py` rated companies on 28 dates from May 2012 to November 2025, using only reports already filed on each
date, and followed each for 12 months, to November 2026. It covers 2,567 companies and takes 0.1% off for each purchase and
sale. The rules were fixed before the test and were not changed after it.

**Companies rated Attractive did worse than the S&P 500 fund by 1.4 points a year on average, and better on 11 of 28 dates.**

| Rating | Average against the fund | Typical company | Lost over 30% in the year |
|---|---|---|---|
| Attractive | -1.1% | -3.4% | 8% |
| Fair | -1.9% | -3.8% | 7% |
| Expensive | -2.8% | -5.1% | 9% |
| Avoid | +1.9% | -7.7% | 17% |

What this says, and does not say:

- The ratings helped to avoid large losses. They did not find winners.
- The average for Avoid comes from a few shares that rose a great deal. The typical one did worst.
- The test was run twice. The first run gave -1.45 points. The reading mistakes above were then found by comparing figures
  with a second source, not from the result, and the second run gave -1.37.
- Companies that went bankrupt or were bought since are missing, because their prices are no longer available. This makes all
  past results look better than they were.
- The first figure gives every date the same weight, and the table counts every rating once.

Track record keeps the same measure for the ratings you see from now on.
