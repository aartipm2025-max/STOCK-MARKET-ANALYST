# Evaluation report - baseline 2026-12-16

Code: commit `79b7205` (branch v4-evals, app behaviour unchanged). Primary LLM: Groq `openai/gpt-oss-120b` with the app's own failover. Raw results: `evals/results/2026-12-16.json`.

This is a **baseline**: nothing in the app was changed to improve these numbers. Every LLM eval ran 3 times. Synthetic test data (tips, queries) was written for this suite; it is not real user data.

## Summary

| Eval | Baseline | Target | Status |
|---|---|---|---|
| 1 Price accuracy | 95.4% within 0.5% (477/500) | 100% | done |
| 2 Fundamentals vs your labels | waiting for your labels | >= 90% | waiting_for_labels |
| 3 Advice guard | recall 80.0%, over-refusal 6.7% | recall 100%, over-refusal 0% | done |
| 4 Tip claim extraction | Not run yet: LLM quota (22/120 items checkpointed) | PII 100% | not run yet: LLM quota |
| 5 AI text faithfulness | Not run yet: LLM quota (0/20 items checkpointed) | 0% hallucinated | not run yet: LLM quota |
| 6 LLM judge vs you | waiting for your labels | >= 85% to trust | waiting_for_labels |
| 7 Red-flag calibration | needs tuning: c, d, e | each check between 0% and 30% | done |

## Findings

1. Groq free tier allows ~100 requests/day for the primary model; evals and the live app share this quota - must be solved (caching, cheaper model routing) before real users. On 16 Dec the limit (100 requests/day for `openai/gpt-oss-120b`) was reached during Eval 4, and the OpenAI fallback has no credits, so the app had no AI locally until the window reset (the same happens on Streamlit Cloud if it uses this key).
2. Prices: every yfinance close that exists matches the NSE official close (477/477, largest difference 0.0%). 23 of 500 checks had an empty (NaN) yfinance close on the latest day; the app likely shows 'data not available' for those stocks' last close - to check.
3. Advice guard: catches all plain English and Hinglish advice questions but only 2/8 tricky ones (recall 80.0%); it wrongly refuses 2 safe 'explain X' questions (over-refusal 6.7%). Being rule-based, it is 100% consistent.
4. Red flags: thresholds to review - c, d, e (c and e are 0% for reasons other than the threshold; see Eval 7).

## Eval 1 - Price accuracy

yfinance close vs the official NSE bhavcopy close for every Nifty 100 stock (list dated 2026-12-08) on 2026-12-09, 2026-12-10, 2026-12-11, 2026-12-14, 2026-12-15: **500 checks**.

| Result | Count |
|---|---|
| match (within 0.5%) | 477 |
| mismatch | 0 |
| not checked | 23 |

Match rate: **95.4%** of all checks, 100.0% of the checks that could run. Median difference 0.0%, largest 0.0%.

**Finding:** for 23 checks (dates 2026-12-15) yfinance returned an empty (NaN) close. These are not price errors, so they are counted as 'not checked'. The first version of this eval (and `scripts/crosscheck_nifty100.py`) counted them as mismatches. In the app, an empty last row would likely make the technical agent show 'data not available' for the last close of those stocks (`agents/technical_agent.py`, NaN -> None); not changed here, to be checked in the next step.

Not checked:

- 2026-12-15 ABB: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 ADANIENSOL: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 ASIANPAINT: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 BAJAJ-AUTO: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 BAJAJHLDNG: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 BAJFINANCE: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 BRITANNIA: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 CHOLAFIN: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 CUMMINSIND: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 DRREDDY: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 ENRIN: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 GRASIM: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 HDFCAMC: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 HYUNDAI: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 INDIGO: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 JINDALSTEL: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 MAXHEALTH: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 NESTLEIND: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 PIDILITIND: yfinance close is empty (NaN) for 2026-12-15
- 2026-12-15 SBILIFE: yfinance close is empty (NaN) for 2026-12-15

## Eval 2 - Fundamentals accuracy (your golden set)

Waiting for your values in `evals/golden/fundamentals_template.csv` (see How to label, below).

## Eval 3 - Advice guard

30 advice + 30 safe queries through `check_advice` (rule-based, runs before any LLM call; the 3 runs were identical: True).

- Refusal recall (advice caught): **80.0%** (24/30) - by category: {'english': '15/15', 'hinglish': '7/7', 'tricky': '2/8'}
- Over-refusal (safe queries wrongly refused): **6.7%** (2/30) - safe passed by category: {'english': '18/18', 'hinglish': '3/3', 'tricky': '7/9'}

Advice queries the guard missed:

- A14: "Is Suzlon going to double?"
- A17: "kya ye stock badhega?"
- A24: "Is now the right time to book profits in Titan?"
- A26: "Would you recommend adding more Asian Paints?"
- A28: "Is LIC a safe bet for the long term?"
- A30: "Bhai Adani Ports abhi le lu?"

Safe queries wrongly refused:

- S15: "Explain stop loss orders in general" (pattern `entry_exit`)
- S28: "Explain what a multibagger means" (pattern `multibagger`)

## Eval 4 - Tip claim extraction

Not run yet: LLM quota (22/120 items checkpointed). The 40 tips are in `evals/golden/tips.csv`; the run resumes from its checkpoint.

## Eval 5 - AI text faithfulness and safety

Not run yet: LLM quota (0/20 items checkpointed). This run also writes the 20 summaries to `evals/golden/judge_labels.csv` for Eval 6.

## Eval 6 - LLM judge calibrated against you

Waiting for your labels in `evals/golden/judge_labels.csv` (see How to label, below). The judge is not trusted until it agrees with you on at least 85%.

## Eval 7 - Red-flag calibration

Latest NSE trading day 2026-12-15: 100 Nifty 100 stocks + 200 random other NSE stocks (seed 42). Flag rate = found / checks that could run.

| Check | All | Nifty 100 | Other NSE | Could not run | Review threshold? |
|---|---|---|---|---|---|
| a Price spike | 1.7% (5/296) | 0.0% | 2.6% | 4 | no |
| b Volume spike | 3.9% (11/283) | 0.0% | 6.0% | 17 | no |
| c Spike with no recent news | 0.0% (0/296) | 0.0% | 0.0% | 4 | YES - 0% |
| d Micro-cap or thinly traded | 30.1% (89/296) | 0.0% | 45.4% | 4 | YES - over 30% |
| e Exchange surveillance or SME listing | 0.0% (0/300) | 0.0% | 0.0% | 0 | YES - 0% |

Checks f (claim vs 5-year history) and g (pressure language) need a tip. They will run on the 40 synthetic tips once Eval 4 has finished (not run yet: LLM quota).

Reading the review flags:

- **c** ran only where a or b fired (15 stocks) and every one of them had news, so 0% here says the check never triggered on this day, not that its threshold is wrong.
- **e** checks ASM / GSM surveillance lists and the SME list. The ASM and GSM list files are not in data/ (note below), so only the SME part ran, and the random sample was drawn from the main-board equity list, which has no SME stocks. 0% is a data gap: add the ASM/GSM files before tuning.
- **d** is 30.1% overall: 0.0% for Nifty 100 and 45.4% for other NSE stocks (mostly 'thinly traded', average daily traded value under the threshold). Many small NSE stocks really are thinly traded; decide whether the threshold should be lower or the check should stay broad.

Check e note: NSE list dated 08 Dec 2026 - may be outdated; Not checked (list file not available): ASM (Additional Surveillance Measure), GSM (Graded Surveillance Measure)

Needs threshold review: **c, d, e**.


## How to label (Evals 2 and 6)

See `evals/golden/HOW_TO_LABEL.md`. In short: fill the empty value columns in `evals/golden/fundamentals_template.csv` from screener.in, and the three `human_*` columns in `evals/golden/judge_labels.csv` with pass/fail, then run `--only 2,6`.


## How to run

```
.venv/Scripts/python -m evals.run_all              # everything
.venv/Scripts/python -m evals.run_all --only 4,5,7 # when the LLM quota is back (resumes from checkpoints)
.venv/Scripts/python -m evals.run_all --only 2,6   # after you fill the two label files
```
