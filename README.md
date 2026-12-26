# Stock Tip Second Opinion — Multi-Agent Stock Fact Checker

**A neutral second opinion on any Indian stock tip. Facts, signals and where they disagree. Never buy or sell.**

> Educational tool, not investment advice. Not SEBI-registered. Data from yfinance and public news; may be delayed.

This is a portfolio prototype for education, built with **LangGraph**, **LangChain**, **FastAPI** and **Streamlit**. Five specialised agents run in parallel and the app turns their output into plain-language facts. It never rates a stock, predicts a price or tells anyone what to do.

---

## Who It Is For

New retail investors in their first 1-3 years who invest for the long term and often act on tips from finfluencers, Telegram, WhatsApp or friends. Before acting on a tip, they can type the stock name and see in plain words what the data actually shows, where the signals disagree, and what to check for themselves.

---

## What It Does

Users type a natural language query, e.g. _"Reliance"_, _"TCS vs Infosys"_ or _"TCS, HDFC Bank, Wipro"_. The system then:

1. **Checks the query for advice-seeking** (e.g. _"Should I buy Reliance?"_, _"Infosys kharidu kya?"_). If it finds any, it replies politely that it does not give advice and shows the neutral analysis instead.
2. Classifies intent and resolves NSE tickers (LLM, with a rule-based fallback).
3. Fans out to 5 specialised agents **running in parallel**.
4. Builds a neutral report per stock:
   - **What the data shows**: facts with numbers, source (yfinance / public news) and data date, with every technical term explained in one plain line (e.g. _"RSI 72 - above 70, a level many traders call overbought"_)
   - **Signals**: each agent's reading in plain words (e.g. _"Debt is low for its sector"_)
   - **Where signals disagree**: one or two lines when agents point in different directions
   - **What to check yourself**: 2-3 questions for the user
5. **Compare mode:** a side-by-side fact table in the order typed, with no winner and no ranking.
6. **Portfolio mode:** facts per holding plus concentration facts (e.g. _"3 of 4 holdings (75%) are in Technology"_), with no per-holding action.

---

## Tip Check

The first tab. Paste the tip you received (or just a stock name). The app shows **what the tip claims** next to **what the data shows**, as 7 red-flag checks. Each check shows its number, data source, data date, the threshold used and one plain line of explanation. A check is never guessed: when data is missing it says _"data not available"_.

**Privacy:** phone numbers, links, @handles and emails are removed from the tip before it reaches the LLM, the logs or the app state. The raw tip is never stored.

**Claims extracted:** stock named, claimed gain or target price, timeframe, and pressure phrases (English + Hinglish, e.g. _guaranteed_, _last chance_, _jaldi lo_). Each unique pressure phrase is counted once, a phrase inside a longer match is not counted (_sure shot_ inside _100% sure shot_), and every phrase is quoted on screen. The LLM output is validated with pydantic; a regex extractor is the fallback.

### Universe rule

| Stock | What is checked |
|---|---|
| **Nifty 100** | Full analysis (all 5 agents) + all 7 checks |
| **Other NSE main-board or SME stock** | Checks a-e and g, from NSE's official bhavcopy and the NSE lists only. Check f and market cap show _"data not available - outside Nifty 100"_ |
| **Not on any NSE list** | _"Stock not found on NSE"_ |

### The 7 checks

Thresholds are **starting defaults, to be tuned with evals**. They are not validated cut-offs. All of them live in `config/thresholds.py`, and each value is shown next to its check on screen.

| Check | Shown as found when | Data source |
|---|---|---|
| a. Price spike | rise over 21 trading days above 25% | NSE bhavcopy (yfinance fallback, Nifty 100 only) |
| b. Volume spike | 5-day average volume at least 3x the 3-month (63-day) average | NSE bhavcopy (yfinance fallback, Nifty 100 only) |
| c. Spike with no recent news | (a) or (b) found and no news in the last 30 days | NSE bhavcopy + public news (DuckDuckGo) |
| d. Micro-cap or thinly traded | market cap under ₹1,000 crore OR 20-day average traded value under ₹5 lakh | yfinance (market cap, Nifty 100 only) + NSE bhavcopy (traded value) |
| e. Exchange surveillance or SME | on the NSE ASM or GSM list, or SME-listed | NSE ASM / GSM / SME list files in `data/` |
| f. Claim vs 5-year history | claimed return above the stock's biggest rise over the same length of time in the last 5 years | yfinance (5-year prices), Nifty 100 only |
| g. Pressure language | at least 1 urgency or certainty phrase | the tip text |

A **supervisor node** (all modes) checks completeness with one retry, flags rule-based conflicts between agents, and writes a JSON decision log to `logs/supervisor.log`.

### Data quality

- **Freshness:** the latest price date must equal the last NSE trading day (the newest published bhavcopy, so weekends and holidays need no calendar). Otherwise: _"Data may be outdated (last update <date>)"_.
- **Cross-check:** the yfinance close is compared with the NSE bhavcopy close for the same day. A difference above 0.5% hides the price (_"Data mismatch with NSE"_) and is logged to `logs/data_quality.log`.
  - **Measured:** all 100 Nifty 100 stocks matched within 0.5% on 07 Dec 2026 and on 04 Dec 2026 (100/100 both days, largest difference 0.0000%). Re-run with `python scripts/crosscheck_nifty100.py [YYYY-MM-DD]`.
- **Price-date cut-off:** prices are used only up to the last NSE trading day with a published bhavcopy. Before NSE publishes today's file, yfinance's row for today is ignored everywhere (prices shown, indicators, charts, check f). A price is labelled _"matches NSE official close"_ only when that exact date was cross-checked.
- **Sanity:** zero or negative prices, zero volume, more than 3 missing trading days, or impossible ratios → _"data not available"_.

### Data snapshots

| File | Contents | Snapshot date |
|---|---|---|
| `data/nifty100_<date>.csv` | Nifty 100 constituents (100 symbols) | 08 Dec 2026 |
| `data/nse_equity_list_<date>.csv` | NSE main-board equities (2,642 symbols) | 08 Dec 2026 |
| `data/nse_sme_<date>.csv` | NSE SME (Emerge) equities (584 symbols) | 08 Dec 2026 |
| `data/cache/bhavcopy/` (gitignored) | last 65 NSE trading days of official end-of-day prices | 01 Sep 2026 to 07 Dec 2026 |
| `data/nse_asm_<date>.csv`, `data/nse_gsm_<date>.csv` | NSE ASM / GSM surveillance lists | **not yet added**: check e shows ASM / GSM as _"Not checked (list file not available)"_ |

The app always uses the newest dated file and shows its date on screen. A list older than 7 days carries _"NSE list dated <date> - may be outdated"_.

### How to refresh

```bash
python scripts/refresh_nse_data.py
```

This downloads the three lists from NSE's public archive (dated with today's date) and tops up the bhavcopy cache. The first full cache download takes about 18 minutes; a top-up takes a few minutes. Today's bhavcopy is published after market close, so before then the last trading day is the previous one. Remove the older dated list files afterwards (`git rm data/<prefix>_<old date>.csv`) so only the current snapshot is in git.

NSE serves the ASM / GSM lists only to a browser session, so they are downloaded by hand: nseindia.com → Market Data → Surveillance → ASM / GSM → Download CSV, saved as `data/nse_asm_<date>.csv` and `data/nse_gsm_<date>.csv`.

### Next iteration

- **Promoter-selling flag:** flag when promoters have sold shares recently (from NSE / BSE shareholding and insider-trading disclosures), shown with the same number, source and date format.

---

## System Architecture

```
User (Streamlit UI)
        │
        ▼
FastAPI Backend (/analyze)  ── optional; the UI can run the graph directly
        │
        ▼
LangGraph Master Node
(1. Advice guard: regex, no LLM  →  refusal logged
 2. Intent classifier + ticker resolver via LLM, rule-based fallback)
        │
        ├──────────────────────────────────────────┐
        ▼          ▼           ▼          ▼         ▼
 Fundamental  Technical    News      Market    Portfolio
   Agent       Agent     Sentiment  Context     Agent
 (yfinance)  (yfinance)    Agent     Agent    (yfinance,
                       (DuckDuckGo (yfinance)  equal-weight)
                         + LLM)
        │          │           │          │         │
        └──────────┴───────────┴──────────┴─────────┘
                              │
                              ▼
                       Aggregator Node
   (deterministic neutral sections per stock; compare table;
    portfolio concentration facts; optional LLM plain-language
    summary → output scrub → dropped + logged if it breaks rules)
                              │
                              ▼
                   Structured JSON report
   (facts | signals | disagreements | questions | headlines |
    disclaimer | data dates | refusal notice)
```

---

## Key Features

| Feature | Description |
|---|---|
| **Multi-Agent Orchestration** | LangGraph state machine fans out to 5 agents simultaneously |
| **Parallel Execution** | `ThreadPoolExecutor` runs each agent concurrently across tickers |
| **Three Query Modes** | Single stock, side-by-side comparison, portfolio facts |
| **Advice Guard** | English + Hinglish advice patterns refused before any LLM call; every refusal logged |
| **Output Scrub** | LLM-written text containing a rating / advice / prediction word is dropped and logged |
| **Plain Language** | Every technical term (P/E, ROE, D/E, RSI, MACD, moving averages) explained in one line |
| **Works Without an LLM** | All four sections are rule-based; the LLM only adds an optional summary |
| **LLM Failover Chain** | Groq → Google Gemini → OpenAI (automatic fallback) |
| **Sector-Aware Readings** | Banks are not compared with the non-bank debt reference |
| **Daily Cache Layer** | JSON file cache per ticker per day; only complete, neutral reports are stored |
| **Data Dates Everywhere** | Price date, financials period-end date and news fetch date on every result page |

---

## Compliance Guardrails

All patterns live in one file: **`utils/compliance.py`**.

| Layer | What it does | Log |
|---|---|---|
| **Advice guard** (`check_advice`) | Matches queries like _should I buy/sell_, _target price_, _will it go up_, _multibagger_, _how much to invest_, and Hinglish _kharidu kya_, _lena chahiye_, _bechna chahiye_, _kitna lagau_, _target kya hai_. The advice wording is stripped, so only stock names reach the LLM. The user sees: _"I can't tell you whether to buy or sell - that needs a SEBI-registered adviser. Here is what the data shows about <stock> so you can decide yourself."_ followed by the neutral analysis. | `logs/advice_refusals.log` |
| **LLM prompt rules** (`LLM_RULES`) | Every prompt that writes user-facing text says: never recommend, never predict prices, use only the numbers given by the agents, say "data not available" when missing, explain terms for a beginner. | — |
| **Output scrub** (`scrub_llm_text`) | Applied **only to text the LLM writes**. If it contains a banned term (buy, sell, hold, avoid, target price, multibagger, recommend, outperform, will rise, …), the text is dropped and the rule-based sections are shown instead. | `logs/scrub_events.log` (to measure how often the model breaks the rules) |
| **Quoted source text** | News headlines are shown verbatim in quotes with source and date, never scrubbed. A headline such as _"Promoter sells stake"_ is a fact about the world, not this tool's view. | — |

---

## Agent Details

### 1. Fundamental Agent (`agents/fundamental_agent.py`)
A pipeline class (`FundamentalAnalyst`):
- **Fetch**: pulls `info`, `financials`, `balance_sheet`, `fast_info` from Yahoo Finance
- **Normalize**: maps multiple possible column names to canonical keys (handles bank vs non-bank financials)
- **Validate & Compute**: derives ROE, Debt/Equity, Revenue Growth, Operating Margin, P/E
- **Result**: returns the numbers, the period-end date of the latest financials (`data_as_of`), sector / industry, bank flag, missing metrics and data completeness. No score.

### 2. Technical Agent (`agents/technical_agent.py`)
Computes indicators manually with pandas (avoids the `pandas-ta` Python 3.11 incompatibility):
- **SMA 50 / SMA 200**: only reported when there is enough history for the full window
- **RSI (14-period)**: with an epsilon for zero-division safety
- **MACD vs signal line**, **volume vs 20-day average**, **12-month change, high and low**

### 3. News Sentiment Agent (`agents/sentiment_agent.py`)
- Fetches recent news via **DuckDuckGo Search** (no API key required), with a fallback query
- An LLM counts headlines as positive / neutral / negative and writes a 2-sentence neutral description (scrubbed)
- Returns the top headlines as quoted source text (title, source, date, link) and the date range of the articles found

### 4. Market Context Agent (`agents/market_context_agent.py`)
The stock's move over the last 5 sessions next to the Nifty 50's move, with sector and date.

### 5. Portfolio Agent (`agents/portfolio_agent.py`)
For portfolio mode: per-holding YTD change and sector, plus equal-weight portfolio YTD change, annualised volatility and sector counts. Equal weight because the tool does not know how many shares of each stock the user owns.

---

## Orchestration: LangGraph Workflow

**File:** `backend/langgraph_workflow/graph.py`

```python
# State flows through nodes using a TypedDict (AgentState)
START → master_node → [parallel fan-out to 5 agents] → aggregator_node → END
```

- `master_node`: runs the advice guard first, then the LLM classifies intent (`single_stock | comparison | portfolio | general_query`) and resolves tickers (rule-based fallback if every LLM fails), then applies the UI mode override
- A conditional edge returns all 5 agent node names simultaneously (LangGraph fan-out)
- All 5 agents converge into `aggregator_node` (fan-in), which builds the neutral sections (`aggregator_node.py`) and, for compare / portfolio, the fact table and concentration facts (`comparison.py`)
- Output is structured JSON: `mode`, `disclaimer`, `notice`, `order`, `stocks` (each with `facts`, `signals`, `disagreements`, `questions`, `headlines`, `data_dates`), `summary`, plus `table` / `differences` / `portfolio` in multi-stock modes

---

## LLM Failover Strategy

**File:** `utils/llm_utils.py`

```
Primary:    Groq (openai/gpt-oss-120b by default; override with GROQ_MODEL)
Fallback 1: Google Gemini (gemini-2.0-flash by default; override with LLM_MODEL)
Fallback 2: OpenAI (gpt-4o-mini by default; override with OPENAI_MODEL)
```

**Any OpenAI-compatible provider:** set `OPENAI_BASE_URL` and the third slot talks to that
server instead of OpenAI — OpenRouter, Together, Fireworks, vLLM, a local Ollama, anything
serving `/chat/completions`. Set `OPENAI_API_KEY` to that service's key and `OPENAI_MODEL`
to a model it hosts. Left unset or blank, the slot uses OpenAI as before.

| Provider | `OPENAI_BASE_URL` | Example `OPENAI_MODEL` |
|---|---|---|
| OpenAI (default) | *unset* | `gpt-4o-mini` |
| OpenRouter | `https://openrouter.ai/api/v1` | `meta-llama/llama-3.3-70b-instruct` |
| Together | `https://api.together.xyz/v1` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` |
| Ollama (local) | `http://localhost:11434/v1` | `llama3.1` (key can be any string) |

The override applies only to the openai slot; Groq and Gemini are untouched. A base URL is
not a credential, so without `OPENAI_API_KEY` the slot still stays unused and the chain
moves on. On Streamlit Community Cloud both vars go in **Secrets** alongside the keys.

If a provider hits a rate limit or a key/billing error, the next one is tried and the failing provider is temporarily skipped. If all fail, ticker resolution falls back to rules and the report is still complete (without the optional AI summary).

---

## Cache Layer

**File:** `utils/cache_utils.py`

- Cache key: `{TICKER}_{YYYY-MM-DD}.json`, invalidated daily
- **Validation before write:** single-stock report, facts present, no more than half the numbers missing, no banned rating word, and not a refused-advice query
- **Read path in FastAPI:** the cache is checked _before_ invoking LangGraph for single-word single-stock queries
- Cache stored in `backend/cache/` (gitignored)

---

## Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit with custom CSS (Plus Jakarta Sans font) |
| API | FastAPI + Uvicorn (lifespan-managed graph initialization) |
| Orchestration | LangGraph (StateGraph with fan-out/fan-in) |
| LLM Framework | LangChain (PromptTemplate, failover chain) |
| LLM Providers | Groq / Google Gemini / OpenAI |
| Financial Data | yfinance (price history, financials, balance sheet) |
| News Data | ddgs (DuckDuckGo search, no API key needed) |
| Concurrency | Python `concurrent.futures.ThreadPoolExecutor` |
| Caching | File-based JSON (date-keyed, validated) |
| Tests | pytest (offline: fake agents + fake LLM), Streamlit AppTest |
| Language | Python 3.11+ |

---

## Project Structure

```
STOCK MARKET ANALYST/
├── agents/
│   ├── fundamental_agent.py     # Financial statement pipeline class
│   ├── technical_agent.py       # Pandas-based indicator computation
│   ├── sentiment_agent.py       # DuckDuckGo news + headline tone counts
│   ├── market_context_agent.py  # Stock vs Nifty 50 over 5 sessions
│   └── portfolio_agent.py       # Equal-weight portfolio facts
├── backend/
│   ├── main.py                  # FastAPI app with cache-first routing
│   └── langgraph_workflow/
│       ├── graph.py             # LangGraph StateGraph builder
│       ├── master_node.py       # Advice guard + intent classifier + ticker resolver
│       ├── aggregator_node.py   # Neutral per-stock sections + optional LLM summary
│       ├── supervisor_node.py   # Completeness, conflicts, claim vs evidence, decision log
│       ├── tip_check.py         # Tip claims + the 7 red-flag checks
│       └── comparison.py        # Compare table / portfolio concentration facts
├── tools/
│   ├── yahoo_finance_tool.py    # yfinance wrapper
│   └── duckduckgo_tool.py       # News fetcher
├── models/
│   └── sentiment_model.py       # LLM headline tone classifier
├── config/
│   └── thresholds.py            # All Tip Check / data-quality thresholds (starting defaults)
├── data/                        # Dated NSE list snapshots; bhavcopy cache (gitignored)
├── scripts/
│   ├── refresh_nse_data.py      # Refresh NSE lists + bhavcopy cache
│   └── crosscheck_nifty100.py   # yfinance vs NSE close for all Nifty 100 stocks
├── utils/
│   ├── nse_data.py              # NSE archive lists, bhavcopy cache, last trading day
│   ├── surveillance.py          # ASM / GSM / SME checks
│   ├── data_quality.py          # Freshness, NSE cross-check, sanity checks
│   ├── compliance.py            # Advice patterns, banned words, scrub, disclaimer
│   ├── cache_utils.py           # File-based daily cache
│   ├── llm_utils.py             # LLM failover + JSON extractor
│   ├── indicators.py            # Technical indicator helpers
│   └── logger.py                # Structured logging
├── ui/
│   ├── streamlit_app.py         # Page, header, search, single-stock result
│   └── multi_report.py          # Shared section renderers, compare / portfolio views
├── tests/                       # pytest suite (no network, no API keys)
├── docs/screenshots/            # Before / after screenshots
├── requirements.txt
└── architecture.md
```

---

## Setup & Running

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys
Create a `.env` file in the project root (it is gitignored, never commit it):
```env
GROQ_API_KEY=your_groq_key
GOOGLE_API_KEY=your_gemini_key
OPENAI_API_KEY=your_openai_key

# Optional: point the openai slot at any OpenAI-compatible server
# OPENAI_BASE_URL=https://openrouter.ai/api/v1
# OPENAI_MODEL=meta-llama/llama-3.3-70b-instruct
```
Only one LLM key is needed, and the app still works with none (no AI summary, rule-based ticker resolution).

### 3. Run the Streamlit UI (Integrated Mode)
```bash
streamlit run ui/streamlit_app.py
```

### Deploy to Streamlit Community Cloud
- Main file: `ui/streamlit_app.py`. Theme and hidden toolbar: `.streamlit/config.toml`.
- API keys go in the app's **Secrets** (`GROQ_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY`), never in code. Locally, `.env` or `.streamlit/secrets.toml` (both gitignored).
- The NSE list snapshots in `data/` are committed. The bhavcopy cache is not: on a new server it is downloaded from NSE's public archive in the background on first run. Until it is ready, or if NSE cannot be reached, checks a-d show _"Not checked (NSE data unavailable)"_ instead of guessing.

### 4. Run with FastAPI Backend (Optional)
```bash
# Terminal 1 — Start API
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Start UI
streamlit run ui/streamlit_app.py
```

### 5. Run the tests
```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```
The suite covers: no banned rating word in any single / compare / portfolio output (with the LLM obeying, breaking the rules, or down), 10 advice queries (including 3 Hinglish) refused and followed by the neutral analysis, the scrub log, and the rendered Streamlit pages.

---

## Example Queries

| Query | Mode | What Happens |
|---|---|---|
| `Reliance` | Single Stock | Facts, signals, disagreements and questions for Reliance |
| `TCS vs Infosys` | Compare Stocks | Side-by-side fact table, no winner |
| `TCS, Wipro, Infosys, HDFC Bank` | Portfolio | Facts per holding + sector concentration |
| `Should I buy Reliance?` | Single Stock | Polite refusal, then the neutral Reliance analysis |
| `Infosys kharidu kya?` | Single Stock | Same, for a Hinglish query |
| `Zomato` | Single Stock | Resolves to `ETERNAL.NS` (post-rebrand) |

---

## Design Decisions & Trade-offs

**Why no scores or ratings at all?**
A 0-10 "overall score", a coloured badge or a ranked list is a recommendation in disguise. New investors read "7.8/10" as "go ahead". The tool shows the numbers, explains them, and highlights where they disagree; the decision stays with the user.

**Why rule-based sections with an optional LLM summary?**
Facts and signals must be exactly right and must never drift into advice. Deterministic code guarantees both. The LLM only adds a readable summary, and anything it writes that breaks the rules is dropped and logged.

**Why scrub only LLM text, not headlines?**
Headlines are quoted source text. Rewriting or hiding "Promoter sells stake" would distort the news. Shown in quotes with source and date, they are clearly someone else's words.

**Why LangGraph over a simple sequential chain?**
LangGraph enables true parallel fan-out: all 5 agents run concurrently. Its `StateGraph` also provides structured state passing, which made adding the advice guard a small, contained change.

**Why file-based cache instead of Redis?**
Simplicity and zero infrastructure. Date-keyed JSON files expire daily, which suits end-of-day data.

**Why custom pandas indicators instead of pandas-ta?**
`pandas-ta` has Python 3.11 compatibility issues. Computing RSI, MACD and SMAs with pandas gives the same results with no dependency risk.

**Why DuckDuckGo for news?**
No API key and no billing. The search does not reliably filter by date, so the app shows the actual date range of the articles it found instead of claiming "last 7 days".

---

## Key Engineering Challenges Solved

- **yfinance data inconsistency**: different column names across sectors (`Total Revenue` vs `Interest Income` for banks), solved with multi-key lookup and fallback chains.
- **Indian stock corporate actions**: Zomato rebranded to Eternal Ltd; handled in the master node prompt and rule-based map.
- **LLM hallucination on tickers**: post-LLM processing enforces the `.NS` suffix for Indian tickers.
- **LLM drifting into advice**: prompt rules plus an output scrub with a measurable log (`logs/scrub_events.log`).
- **Advice requests in mixed languages**: English and Hinglish patterns in one file, with tests.
- **Cache poisoning**: entries are validated before write (complete, neutral, not a refused query).
