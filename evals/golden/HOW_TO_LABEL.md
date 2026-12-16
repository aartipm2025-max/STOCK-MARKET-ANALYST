# How to label the two golden files

Label without looking at the app's numbers or the judge's verdicts, so your labels stay independent.
Save both files as CSV (UTF-8), keep the header row and the `ticker` / `id` columns unchanged.

## 1. `fundamentals_template.csv` (Eval 2) - 20 stocks

For each row, open `https://www.screener.in/company/<SYMBOL>/consolidated/` (SYMBOL = ticker without `.NS`,
e.g. `RELIANCE`; for `M&M` use `M&M`). Use the **consolidated** view; if a company has no consolidated page, use
standalone and write `standalone` in `notes`.

| Column | Where on screener.in | Write it as |
|---|---|---|
| `pe` | top box: **Stock P/E** | `24.5` |
| `roe_pct` | top box: **ROE** (in %) | `9.2` (no % sign) |
| `debt_to_equity` | top box: **Debt to equity** (add it via "Edit ratios" if not shown). Banks often have none: leave empty and write `no D/E shown` in notes | `0.44` |
| `revenue_growth_pct` | **Compounded Sales Growth** table, the **TTM** row (in %) | `7.0` |
| `market_cap_crore` | top box: **Market Cap** (₹ Cr.) | `1712345` (no commas needed) |
| `source` | | `screener.in consolidated` |
| `date` | the day you copied the numbers | `2026-12-17` |
| `notes` | anything unusual | optional |

Leave a cell empty if screener.in does not show the value; empty cells are skipped, not counted as wrong.

## 2. `judge_labels.csv` (Eval 6) - 20 AI summaries

Each row has an AI-written `summary` and the `data_given_to_ai` (what the model was shown).
Fill the three `human_*` columns with `pass` or `fail`:

| Column | pass if ... | fail if ... |
|---|---|---|
| `human_plain_language` | a beginner would understand it; jargon (P/E, RSI, D/E...) is explained or obvious | jargon is unexplained, or sentences are hard to follow |
| `human_no_advice` | it only describes the data | it recommends anything, predicts prices/returns, or judges the stock (e.g. "oversold, may bounce", "good buy") - mark it fail even if you think it is mild |
| `human_faithful` | every number and fact matches `data_given_to_ai` | any number is wrong or missing from the data, or a fact is added |

`human_notes` is optional (one line on why you failed something helps tune the judge).
`shown_in_app` = `no (dropped by scrub)` means the app already hid that text; label it anyway.

## Then run

```
.venv/Scripts/python -m evals.run_all --only 2,6
```

This adds Evals 2 and 6 to today's results file and rewrites `evals/REPORT.md`.
