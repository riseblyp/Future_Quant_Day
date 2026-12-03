# Future Quant Day

An always-on, AI-driven **futures day-trading research assistant** for three CFD instruments
(MNQ / Nasdaq, CL / Crude, GC / Gold), running as a single asyncio process with a live
aiohttp web dashboard.

The interesting part of this codebase is not "an LLM picks trades." It is the split:
**the AI decides, and the code constrains.** Entry/exit judgement is delegated to a tiered
LLM layer; the things that lose real money — stop losses, daily drawdown, stale data,
repeated directional mistakes — are hard-coded limits the AI cannot argue its way past.
A second, entirely separate quantitative stack runs in shadow/paper mode alongside it and
never touches a position.

---

## ⚠️ Disclaimer — read this first

> **This is an educational and research project. It is not investment advice.**
>
> - Nothing here is a recommendation to buy or sell any instrument.
> - **Do not point this at a funded account.** It was built to explore data fusion,
>   LLM decision pipelines, and risk-limit design — not to be a production trading system.
> - Trading leveraged CFDs and futures can lose you more than your deposit.
> - There is no backtested track record in this repository, no performance claim, and
>   no warranty that any part of it works as described.
> - **The author accepts no responsibility for any financial loss** arising from use,
>   modification, or misuse of this code. You run it entirely at your own risk.
>
> If you use it at all, use it on paper, on a demo account, or as reading material.

---

## The dashboard

![dashboard](docs/screenshot.png)

*The dashboard server rendering **synthetic sample data**. Every price, position, PnL
figure, headline, trade and log line in this screenshot was invented purely to
illustrate the layout — it is **not** real trading activity, real market data, or any
record of live performance.*

---

## Table of contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
  - [Data fusion](#data-fusion)
  - [Tiered AI decision layer](#tiered-ai-decision-layer)
  - [Tools: how the model acts](#tools-how-the-model-acts)
  - [Task-based model routing](#task-based-model-routing)
  - [AI decides, code constrains](#ai-decides-code-constrains)
  - [Human-in-the-loop approval](#human-in-the-loop-approval)
  - [Observability](#observability)
  - [The parallel quant stack (shadow / paper only)](#the-parallel-quant-stack-shadow--paper-only)
  - [4-tier AI-compressed memory](#4-tier-ai-compressed-memory)
  - [Event bus](#event-bus)
  - [Alerting](#alerting)
  - [Dashboard](#dashboard)
- [Scheduler modes](#scheduler-modes)
- [Install](#install)
- [Configuration](#configuration)
- [Run](#run)
- [Docker](#docker)
- [Infrastructure as code](#infrastructure-as-code)
- [Tests](#tests)
- [Continuous integration](#continuous-integration)
- [Module layout](#module-layout)
- [Further reading](#further-reading)
- [What's not included](#whats-not-included)
- [License](#license)

---

## What it does

One long-lived `asyncio` process:

1. Continuously pulls market data from several free/public sources and fuses it into a
   single consistent bar series per instrument.
2. Computes indicators, volatility regime, cross-asset correlation, gamma exposure, an
   IV term structure, and a news/social sentiment read.
3. Runs a cheap-to-expensive cascade of LLM calls to decide whether to do anything at all
   (the honest answer is usually "no").
4. Enforces a set of hard, non-negotiable risk limits in plain Python around whatever the
   AI says.
5. Simulates positions, tracks P&L, writes hierarchical memory so the next session starts
   with context instead of amnesia.
6. Publishes everything to a browser dashboard and a Telegram channel in real time.

Roughly 21k lines of Python plus a ~3k-line vanilla-JS dashboard.

---

## Architecture

```
                 ┌──────────── data ────────────┐
   IG.com ticks/bars ─┐                          │
   Yahoo Finance hist ─┼─► bar_fusion ─► indicators ─► regime ─┐
   CBOE option chains ─┘        │                              │
   news / social feeds ─────────┴──► sentiment, reactions ─────┤
                                                               ▼
                                                   ┌───────────────────────┐
                                    memory (L0-L3) │  tiered AI decision   │
                                          ▲        │  T1 → T2 → T3         │
                                          │        └───────────┬───────────┘
                                          │                    │ proposed action
                                          │                    ▼
                                          │        ┌───────────────────────┐
                                          │        │ safeguards / bias_    │  ← hard limits
                                          │        │ guard / risk caps     │    (code, not AI)
                                          │        └───────────┬───────────┘
                                          │                    ▼
                                          │        ┌───────────────────────┐
                                          │        │ human approval gate   │  ← fail-closed
                                          │        └───────────┬───────────┘
                                          │                    ▼
                                          └──────────  position manager
                                                               │
   quant stack (OU / jumps / Kalman / p(TP) / Kelly) ─► shadow + paper verdicts (no live effect)
                                                               │
                                                    event_bus ─┴─► dashboard (WS) + Telegram
```

### Data fusion

`engine/data/`

- **IG.com real-time ticks and bars** (`ig_feed.py`). IG's public chart snapshot endpoint
  needs an `X-Security-Token` session header. The module captures one by driving a headless
  Chromium (Playwright) against a public IG market page and intercepting the request header,
  caching it to `token.txt` and refreshing on expiry. No account credentials are involved
  or stored in this repo.
- **Yahoo Finance history** (`yahoo_feed.py`) for long continuous bar history — needed for
  200-bar ATR percentiles, EMA warmup, and cross-asset series.
- **Splicing the two** (`bar_fusion.py`). Yahoo's intraday futures feed lags 10–20 minutes
  and drops bars, which makes streak/regime/indicator logic read a stale window as "now".
  IG gives only 30–60 recent bars. So the fuser overwrites the recent tail of the long
  Yahoo series with IG's real-time bars and parallel-shifts the older bars by the level
  offset to keep the series continuous. If IG data is missing or looks wrong it returns
  `None` and the caller falls back to the previous behaviour.
- **CBOE delayed option quotes** (`cboe_feed.py`) — free, no login, 15-minute delayed,
  with precomputed IV and greeks including 0DTE. NQ/CL/GC are covered through proxy ETFs
  (QQQ / USO / GLD). Two lightweight extracts are kept: an **ATM IV term structure from
  0DTE to 30DTE**, and **gamma exposure** (`engine/analysis/gex.py`) — zero-gamma level,
  gamma wall, net GEX. Positioning data ages slowly, so the 15-minute delay matters much
  less than it would for a directional feed.
- News, social, and a finance lexicon (`news_feed.py`, `social_feed.py`,
  `finance_lexicon.py`, `news_learning.py`, `news_reaction.py`) — headline ingestion,
  event detection, and measurement of how the market actually reacted to each event type.
- Bar archiving (`bar_archive.py`) for offline study.

### Tiered AI decision layer

`engine/ai/` — `decision.py` (the cascade and the Gemini client), `tools.py` (the tools the
model acts through), `routing.py` (which model does which job).

There are no fixed entry rules. The AI makes the call. What the code controls is *how much*
it is allowed to think, under a daily budget of roughly **1.25M input tokens**:

| Tier | When | Budget | Context |
|---|---|---|---|
| **Tier 1** — standard | every cycle (~40% fire rate) | ~600 tok | OHLC, correlated assets, news summary |
| **Tier 2** — elevated | opportunity detected | ~2,000 tok | full candles, raw headlines, memory |
| **Tier 3** — critical | actual entry/exit decision | ~3,500 tok | memory + scenario plan |
| Hourly narrative | 1×/hour | ~1,500 tok | market story check |
| Daily review | 1×/day | ~5,000 tok | session post-mortem, feeds the memory compressor |

A prefilter (`engine/analysis/prefilter.py`) and a dynamic scan interval keep Tier 1 from
firing on quiet tape.

### Tools: how the model acts

`engine/ai/tools.py`

The model does not answer by typing JSON that a prompt asked for. It uses **function
calling**: every result is delivered through a declared tool, and it can pull extra data
through others. `TieredAI._tool_exchange` runs the loop.

| Tool | Kind | What it does |
|---|---|---|
| `get_recent_candles` | read | recent 1m / 5m OHLCV bars for the asset under analysis |
| `get_news_headlines` | read | recent headlines with sentiment and age |
| `get_position_state` | read | flat, or side / entry / stops / target |
| `recall_similar_events` | read | long-term memory: how past events of this type played out |
| `recall_validated_patterns` | read | long-term memory: lessons promoted by past reviews |
| `submit_scan_decision` | submit | tier-1 result (screening only — never places a trade) |
| `submit_trade_decision` | submit | tier-2 decision: action, confidence, target in R, invalidation |
| `submit_exit_decision` | submit | hold / exit for a profitable position |
| `submit_news_sentiments` | submit | one label per headline |
| `submit_narrative_update`, `submit_daily_review` | submit | hourly narrative, end-of-day journal |
| `submit_daily_plan`, `submit_plan_review` | submit | the plan that gates the day, and its mid-day check |
| `submit_daily_memory_summary`, `…_weekly_…`, `…_monthly_…` | submit | memory compression |

Each tool follows the same contract:

- **Name** — `verb_noun`; `get_*` reads, `recall_*` searches memory, `submit_*` ends the turn.
- **Docstring** — what it does, when to use it, when *not* to, and what comes back.
- **Schema** — arguments are pydantic models: typed, bounded (`confidence` 0–100, `tp_r`
  0.5–3.0, enums for actions) and described. The JSON Schema is sent to the provider as the
  function declaration *and* enforced locally before the engine trusts a field. Unknown
  arguments are rejected.
- **Guided error recovery** — a bad call is neither dropped nor fatal. The model gets a
  structured function response and another turn:

  ```json
  {"status": "error", "error_type": "validation_error", "tool": "submit_trade_decision",
   "problems": [{"field": "action", "problem": "Input should be 'LONG', 'SHORT', 'EXIT' or 'WAIT'",
                 "received": "BUY"},
                {"field": "confidence", "problem": "Input should be less than or equal to 100",
                 "received": 140}],
   "how_to_fix": "Call `submit_trade_decision` again with every listed field corrected. …",
   "expected_schema": { "…": "…" }, "retries_left": 1}
  ```

  Unknown tools get the list of available ones; a failing data tool tells the model to stop
  retrying it and decide with what it has. The loop is bounded: a retry budget for invalid
  calls, a turn cap, and on the last turn only the `submit_*` tool is offered. If no valid
  submission arrives, the next model in the route is tried, then a safe default (`WAIT` /
  `HOLD`) is returned — the trading loop never sees an exception.

### Task-based model routing

`engine/ai/routing.py`

Work is matched to the model that suits it, rather than one primary model with a spare.
The other model is always the fallback for that task.

| Task | Preferred | Why |
|---|---|---|
| `tier1_scan` | fast | every scan, every asset; only screens, anything actionable escalates |
| `exit_check` | fast | time-critical binary call on an open position |
| `news_classification` | fast | bulk three-way labelling |
| `plan_review` | fast | short status check of an existing plan |
| `tier2_analysis` | deep | the decision that commits risk — quality over latency |
| `narrative` | deep | low frequency, feeds every later prompt |
| `daily_plan` | deep | built once, gates every entry that day |
| `daily_review`, `memory_compression` | deep | written into long-term memory; mistakes persist |

Defaults are `gemini-3.1-flash-lite` (fast) and `gemini-3.5-flash` (deep). Override with
`AI_MODEL_FAST` / `AI_MODEL_DEEP`, or pin a chain for one task with
`AI_ROUTE_TIER2_ANALYSIS=modelA,modelB`.

### AI decides, code constrains

This is the design point worth stealing.

An LLM is good at reading context and bad at being disciplined. So none of the loss-limiting
behaviour is delegated to it. `engine/safeguards.py` implements nine mechanisms that run
*after* the AI has spoken and can only ever say "no":

1. **Daily drawdown circuit breaker** — cumulative P&L past the configured daily limit stops
   all trading for the day. Not a suggestion to the model; a hard return.
2. **Portfolio risk** — two positions in the same direction on correlated assets are refused.
3. **Gap protection** — price beyond the hard stop closes immediately, regardless of opinion.
4. **Data staleness guard** — 60s+ of stale data blocks new entries, 120s+ forces an exit.
   A confident decision on dead data is the most expensive kind.
5. **AI quality monitor** — a losing streak raises the confidence threshold the AI must clear.
6. Hourly system health report, 7. futures rollover warning, 8. crash-safe persistence
   (state is written to disk *before* the action executes), 9. remote status summary.

Plus hard stop-loss / take-profit touches, a per-trade risk cap that shrinks as the daily
budget is consumed (so a single trade cannot punch through the daily limit in one go), a
per-day trade and stop-out count, cooldowns after stops and targets, and a hard
no-new-entries / force-exit time.

`engine/analysis/bias_guard.py` handles the failure mode that pure limits miss: the model
repeating the *same* wrong idea. It aggregates a rolling window of trades per
(asset, direction) and, when the win rate and P&L of that specific bucket degrade, raises the
required confidence in graded steps (MILD / HIGH / SEVERE — the top step is effectively a
block) and injects an explicit uppercase warning into the prompt. Three recent wins in that
direction clear the penalty.

### Human-in-the-loop approval

`engine/approval.py`

No position is opened on the model's say-so alone — or on a mechanical rule's. After the AI
decision has cleared every hard limit, and immediately before the position is opened, the
engine asks a person and waits:

```
AI decision → hard risk limits → ApprovalGate.request() → open position
```

The request goes to Telegram with **Approve / Reject buttons** (and `/approve <id>`,
`/reject <id>`, `/pending` commands), showing side, price, stop distance, target, confidence
and the model's reason. Only the configured chat id can answer.

The gate is strict and **fails closed**:

| Situation | Result |
|---|---|
| explicit approval | entry proceeds |
| explicit rejection | blocked |
| no answer within `HITL_APPROVAL_TIMEOUT_SEC` (default 120s) | blocked |
| Telegram not configured, or the request could not be delivered | blocked |
| same symbol + side declined in the last `HITL_APPROVAL_COOLDOWN_SEC` (default 600s) | blocked without asking again |

All three entry paths are gated — the AI tier-2 entry, the mechanical fallback used when the
AI is down, and the rule-based reversal strategy. **Exits are deliberately not gated**:
closing reduces risk, and a stop-loss must never wait for a person. Every request and its
outcome is appended to `memory_store/approvals.jsonl` and traced.

`HITL_APPROVAL_REQUIRED=false` switches the gate off (entries are then audited as
`DISABLED`). That is for back-tests and unattended paper runs, not for normal operation.

### Observability

`engine/observability/`

**Structured JSON logs** (`logging_setup.py`, python-json-logger). One object per line, with
stable fields; existing `logger.info(...)` calls are untouched.

```json
{"timestamp": "2026-08-22T13:30:05.123Z", "level": "INFO", "logger": "AI", "service": "future-quant-day",
 "message": "ai_call", "event": "ai_call", "task": "tier2_analysis", "model": "gemini-3.5-flash",
 "outcome": "ok", "action": "LONG", "confidence": 72.4, "latency_ms": 1840.2,
 "tool_calls": ["get_recent_candles", "submit_trade_decision"], "validation_errors": 0,
 "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736", "span_id": "00f067aa0ba902b7"}
```

**Distributed tracing** (`tracing.py`, OpenTelemetry). One trace per unit of work:

```
engine.analyze                  asset.symbol
 ├─ ai.call                     ai.task, ai.model, ai.outcome, ai.latency_ms
 │   └─ ai.tool                 tool.name, tool.outcome   (one per tool call)
 └─ approval.request            approval.status, approval.decided_by, approval.latency_sec
```

Spans go to any OTLP endpoint (`OTEL_EXPORTER_OTLP_ENDPOINT` — Jaeger, Tempo, Cloud Trace via
the Collector), or to `logs/traces.jsonl` when none is configured. Every log line carries the
active `trace_id`, so logs and traces join.

**Intent vs. outcome.** The trace id of a decision is stored with its `ShadowTracker`
verdict. When the market outcome is scored 30 minutes later, the `decision_outcome` log event
and the `shadow_trades.jsonl` row carry that same id — what the model intended, and what
actually happened, are one lookup apart.

**Secret and PII redaction** (`redaction.py`). Applied to every log record (through a
`LogRecord` factory, so the dashboard log stream is covered too), every span attribute, and
every prompt before it is sent to the LLM:

- exact values of the secrets loaded from the environment (API key, bot token, chat id, …);
- credential shapes: Google API keys, Telegram bot tokens, bearer tokens, private keys,
  `password=` / `token:` style pairs;
- personal data: e-mail addresses and international phone numbers.

Prices, volumes, timestamps and token counters are left alone — the test-suite pins both
directions.

### The parallel quant stack (shadow / paper only)

`engine/quant/` — **this never touches live positions.** It runs beside the AI path, logs its
own verdicts to its own files, and in "paper" phase uses a completely isolated
`PositionManager` writing to a separate state file. It has no path to the live position
manager. It also has no dependency on the LLM, so it keeps producing verdicts if the AI
provider is down.

| Module | What it is |
|---|---|
| `ou_model.py` | Ornstein–Uhlenbeck mean reversion — fitted offline, live loads the artifact and computes z / half-life |
| `jumps.py` | Barndorff-Nielsen–Shephard **bipower variation**: splits realized variance into diffusive and jump components. Diffusive overextension mean-reverts (fadeable); jump overextension is information (not fadeable) |
| `volatility.py` | volatility forecast driving SL/TP distance and expected move over the hold |
| `relval.py` | **Kalman dynamic-β relative value** — time-varying hedge ratio via a random-walk state, with mean reversion fitted on the *level residual* (not the innovation), plus a four-channel regime-breakdown gate |
| `prob_model.py` | calibrated logistic **p(TP before SL)**; fit strictly offline, live is load+predict only |
| `labeler.py` | triple-barrier labelling with same-bar SL priority and round-trip cost deducted |
| `costs.py` | per-asset round-trip cost (commission + half-spread + impact), scaled by volatility state |
| `sizing.py` | **fractional Kelly** with an uncertainty haircut on the win probability |
| `features.py` | microstructure features |
| `edge_engine.py` | orchestrator producing a single `EdgeDecision` |

Cost realism is treated as a first-class concern: on CL, one-minute bars cost roughly a
quarter of an R per round trip, which makes that timeframe effectively untradeable — the
kind of thing a backtest that ignores costs will happily "prove" profitable.

`engine/analysis/shadow_tracker.py` does the equivalent job for the AI: it records every
Tier 2 judgement (including all the `WAIT`s) and re-scores it against realized movement 30
minutes later, classifying into CORRECT_WAIT / MISSED_LONG / MISSED_SHORT / GOOD_ENTRY /
WRONG_ENTRY / NEUTRAL_ENTRY. The 24h aggregate is fed back into the prompt so the model gets
feedback on the 99% of decisions that never became trades.

### 4-tier AI-compressed memory

`engine/memory/` — `store.py`, `compressor.py`, `context.py`.

| Level | Horizon | Content |
|---|---|---|
| **L0** Working | today, in-memory | session trades, price levels, news reactions being measured |
| **L1** Short-term | 7 days, on disk | AI-written daily summary (~200 tok) |
| **L2** Medium-term | 4 weeks | AI-written weekly summary (~150 tok) |
| **L3** Long-term | permanent | monthly summary (~100 tok) + verified pattern library |

Compression is semantic, not chronological: the AI decides what mattered and drops the rest.
Retrieval is tag-based — the current situation auto-generates tags (`war`, `cpi`, `fomc`,
`corr_nq_tnx`, …) and only the memories that share tags are injected. `context.py` assembles
the per-tier prompt context under a strict token budget. There is also an event-reaction
database recording how every asset moved at each event type, so "what happened last time CPI
surprised during a risk-off narrative" is a lookup rather than a hallucination.

### Event bus

`engine/event_bus.py` — a small in-process async pub/sub over a bounded ring buffer.
Design constraints: publishing is non-blocking fire-and-forget so engine logic is never
slowed or broken by a subscriber, memory is bounded with a slow-subscriber drop policy, and
`publish_threadsafe` makes it callable from sync worker threads. The dashboard is purely a
subscriber — unplugging it changes nothing about how the engine behaves.

### Alerting

`engine/alerts/telegram.py` — HTML-formatted messages, automatic splitting of long ones,
plain-text retry on parse failure, and a long-polling command listener that only accepts
messages from the configured chat id.

Two categories of alert:

- **AI-integrated**: entries, exits with P&L, hourly system status, circuit-breaker trips.
- **Fully AI-decoupled, informational only** — these never touch the trading path and are
  never injected into any prompt:
  - `streak_alert.py` — 8+ consecutive same-direction 5m candles, with a rule-based
    continuation/mean-reversion read from regime + GEX. Idempotent per closed bar, with a
    fire-once / silence / broken-notice / re-arm policy.
  - `squeeze_alert.py` — Bollinger squeeze release where a strong directional bar follows
    prior whipsaw; the alert calls the *fade*, since that release is usually a head-fake.
  - `vol_regime_alert.py` — per-asset volatility regime from `^VXN` / `^OVX` / `^GVZ` causal
    rolling quantiles, with SPX VIX term structure (VIX1D vs VIX) as a secondary read.
    Explicitly not a trade signal: SPX VIX does not represent Nasdaq/Crude/Gold volatility.

### Dashboard

`dashboard/` — aiohttp server, vanilla JS front end, no build step, no external CDN.

| Route | Purpose |
|---|---|
| `GET /` | dashboard page |
| `GET /api/snapshot` | full current state + recent event history |
| `GET /api/events?since=<seq>` | replay events since a sequence number |
| `WS /ws` | live event stream (JSON-line messages) |
| `/static/*` | assets |

Binds to `DASHBOARD_HOST` (default `127.0.0.1`) on `DASHBOARD_PORT` (default **8765**).

---

## Scheduler modes

`run.py` picks one of five operating modes each cycle from the market calendar in
`market_schedule.py` (NYSE / CME / options sessions, holidays, early closes, DST), and the
scan interval is then set dynamically by `dynamic_scan_interval`.

| Mode | Name | Trigger | Behaviour |
|---|---|---|---|
| **A** | `ACTIVE` | NYSE core session open | full analysis loop, trading enabled |
| **B** | `EXTENDED` | premarket / after hours | full loop, wider gates |
| **C** | `OVERNIGHT` | CME open, equities closed | reduced cadence |
| **D** | `WEEKEND` | weekend, holiday, or CME closed | news watch only, no analysis |
| **E** | `NEWS_SURGE` | 3+ breaking headlines | overrides everything else, tightest cadence |

Mode E outranks the calendar: a burst of breaking news pulls the system into high-frequency
scanning even on a weekend.

---

## Install

Requires **Python 3.10+** (developed and run on 3.14).

```bash
git clone <your-fork-url> Future_Quant_Day
cd Future_Quant_Day

python -m venv .venv
# Windows:  .venv\Scripts\activate
# POSIX:    source .venv/bin/activate

pip install -r requirements.txt

# one-time, only needed for the IG session-token refresh
python -m playwright install chromium
```

Dependencies:

| Package | Needed for |
|---|---|
| `aiohttp` | dashboard server + async HTTP |
| `pandas`, `numpy` | bar frames, indicators, quant stack |
| `scipy` | GEX (Black-Scholes gamma), OU/logistic fitting, Kalman gate quantiles |
| `pytz` | ET / KST session clocks |
| `requests` | CBOE, news, social feeds |
| `yfinance` | Yahoo history leg of the bar fusion |
| `pydantic` | tool argument schemas and validation (`engine/ai/tools.py`) |
| `python-json-logger` | structured JSON logs |
| `opentelemetry-api`, `-sdk`, `-exporter-otlp-proto-http` | tracing and OTLP export |
| `google-genai` | the AI decision layer (`from google import genai`) |
| `python-telegram-bot` | Telegram alerts and the approval channel |
| `playwright` | headless Chromium that captures the IG session token |
| `pytest` | tests |

`google-genai`, `python-telegram-bot` and `playwright` are optional in the sense that the
code catches `ImportError` and degrades gracefully — but the corresponding feature is simply
inert without them. Without Telegram there is no approval channel, so with the default
`HITL_APPROVAL_REQUIRED=true` no entry is ever taken.

## Configuration

All secrets come from the environment. `engine/config.py` loads `<repo root>/.env` at import
time with a small dependency-free parser; **real OS environment variables always take
precedence** over `.env`. Nothing is hard-coded.

```bash
cp .env.example .env    # Windows: copy .env.example .env
```

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | yes | — | AI decision layer. Without it the AI tiers log a warning and stay idle. |
| `TELEGRAM_TOKEN` | no | — | BotFather token. Empty disables Telegram. |
| `TELEGRAM_CHAT_ID` | no | — | Chat that receives alerts and may issue commands. |
| `DASHBOARD_HOST` | no | `127.0.0.1` | Dashboard bind address. |
| `DASHBOARD_PORT` | no | `8765` | Dashboard port. |
| `HITL_APPROVAL_REQUIRED` | no | `true` | Require human approval before every entry. |
| `HITL_APPROVAL_TIMEOUT_SEC` | no | `120` | How long to wait for an answer before rejecting. |
| `HITL_APPROVAL_COOLDOWN_SEC` | no | `600` | Do not re-ask a declined symbol+side for this long. |
| `AI_MODEL_FAST` / `AI_MODEL_DEEP` | no | see routing | Replace the fast / deep model. |
| `AI_ROUTE_<TASK>` | no | — | Explicit model chain for one task, comma-separated. |
| `LOG_FORMAT` / `LOG_LEVEL` | no | `json` / `INFO` | `json` or `text`; root log level. |
| `OTEL_TRACES_EXPORTER` | no | auto | `otlp`, `file`, `console` or `none`. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | no | — | OTLP/HTTP endpoint; setting it selects `otlp`. |
| `OTEL_TRACES_FILE` | no | `logs/traces.jsonl` | Span file used by the `file` exporter. |

`.env` and `token.txt` are both in `.gitignore`. Keep them there.

Instrument specs, session boundaries, risk limits, AI tier thresholds, and the quant
shadow/paper flags all live in `engine/config.py` as plain dataclass fields.

## Run

```bash
python run.py
```

Then open <http://127.0.0.1:8765/>.

On Windows there are double-click launchers (they use whatever `python` is first on `PATH`):

| Script | What it does |
|---|---|
| `Launch Dashboard.bat` | dependency preflight, kills a stale engine on the port, starts the engine in a visible console, waits for the port, opens the browser |
| `launch.bat` | same, but starts the engine under the auto-restart wrapper |
| `_run_loop.bat` | the auto-restart wrapper — restarts 30s after any non-clean exit, bails out after 20 restarts |
| `Stop Dashboard.bat` | closes the engine console window |

`check_alive.py` is a small external liveness probe: it checks the heartbeat file's mtime,
so a supervisor can tell a hung process from a healthy one.

## Docker

```bash
cp .env.example .env            # fill in your keys
docker compose up --build       # engine + OpenTelemetry Collector
```

- `Dockerfile` — `python:3.12-slim`, dependencies and Playwright's Chromium installed at build
  time, runs as an unprivileged user (uid 10001), `HEALTHCHECK` on the engine heartbeat.
- `.dockerignore` keeps `.env`, `token.txt` and all trading state out of every image layer;
  credentials are supplied at run time.
- `docker-compose.yml` publishes the dashboard on loopback only (it has no authentication),
  keeps `memory_store/` and `logs/` in named volumes, and sends traces to the bundled
  collector (`infra/otel-collector.yaml`). Position state files in the project root live in
  the container's writable layer and are lost when the container is recreated.

## Infrastructure as code

`infra/terraform/` provisions the whole deployment on Google Cloud:

| Resource | Purpose |
|---|---|
| VPC + subnet, Cloud Router + NAT | private network; outbound only |
| firewall rule | SSH from Identity-Aware Proxy only — no other ingress |
| service account + IAM | least privilege: logs, metrics, traces, its own secrets, image pull |
| Secret Manager secrets | `GEMINI_API_KEY`, `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID` |
| Artifact Registry | the engine image |
| Compute Engine VM | Shielded VM, OS Login, **no public IP**, runs the container |

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars     # set project_id
terraform init && terraform apply
# then give each secret a value (never through Terraform, so never in state):
printf '%s' "$GEMINI_API_KEY" | gcloud secrets versions add fqd-gemini-api-key --data-file=-
```

At boot the VM reads the secrets from Secret Manager into a root-only tmpfs file and starts
the container with it. The dashboard is reached through an IAP tunnel
(`terraform output dashboard_tunnel_command`).

## Tests

```bash
python -m pytest tests/ -q
```

Around 370 unit tests covering the quant stack (cost reproduction, triple-barrier labelling,
volatility estimators, OU recovery, Kelly, calibration, multiple-testing correction), bar
fusion and archiving, the risk caps and entry-timing gates, plan gating, crash resilience,
reversal logic, CBOE model-free IV, news sentiment, and each of the decoupled alerts — plus
the agent layer: tool declarations and schemas, the function-calling loop with guided error
recovery against a scripted model, model routing, the approval gate (including a check that
every entry path goes through it), JSON logging, tracing and redaction. They use synthetic
data and hit no network.

`tests/shadow_replay.py` is an offline replay script, not a unit test: it re-runs the recorded
AI verdicts in `shadow_trades.jsonl` through the confidence-hurdle formula to estimate how a
change to that formula would have altered which decisions passed.

Three tests skip in this repository: they exercise the statistical harness that lives in the
excluded `research/` tree (see below).

## Continuous integration

`.github/workflows/ci.yml` runs on every push to `main` and every pull request:

| Job | What it checks |
|---|---|
| Unit tests | byte-compiles the tree and runs the full test-suite on Python 3.12 |
| Secret scan | gitleaks over the full history |
| Docker image build | builds the image, checks it runs as non-root and imports the engine, validates the compose file |
| Terraform validate | `terraform init -backend=false` + `terraform validate` |

## Module layout

| Path | Lines | What lives there |
|---|---|---|
| `run.py` | ~600 | process entry point, 5-mode scheduler, main loop, dashboard bootstrap |
| `market_schedule.py` | ~250 | NYSE / CME / options calendar, holidays, early closes, ET↔KST |
| `check_alive.py` | ~50 | external heartbeat liveness probe |
| `engine/config.py` | | secrets from env, instrument specs, all thresholds |
| `engine/core.py` | ~2,900 | the analysis cycle — orchestrates data, AI, safeguards, positions |
| `engine/safeguards.py` | | the nine hard limits |
| `engine/event_bus.py` | | in-process pub/sub ring buffer |
| `engine/ai/` | | tiered decision cascade + Gemini client, tool layer (function calling), task-based model routing |
| `engine/approval.py` | | human-in-the-loop approval gate (fail-closed) |
| `engine/observability/` | | JSON logging, OpenTelemetry tracing, secret/PII redaction |
| `engine/alerts/` | | Telegram transport, command listener, approval prompts |
| `engine/analysis/` | | indicators, regime, GEX, prefilter, bias guard, shadow tracker, news reaction, rumor detection, the three decoupled alerts |
| `engine/data/` | | IG, Yahoo, CBOE, news, social feeds; bar fusion; bar archive |
| `engine/memory/` | | L0–L3 store, AI compressor, prompt context builder |
| `engine/quant/` | | the shadow/paper quant stack (see table above) |
| `engine/strategy/` | | daily plan, position manager, signal engine, reversal strategy |
| `dashboard/` | | aiohttp server, shared state, log bridge, static front end |
| `tests/` | | ~370 pytest/unittest tests + a shadow replay harness |
| `Dockerfile`, `docker-compose.yml` | | container image and local stack (engine + OTel Collector) |
| `infra/terraform/` | | Google Cloud deployment as code |
| `.github/workflows/ci.yml` | | tests, secret scan, image build, Terraform validate |

## Further reading

The technical design notes that shipped with the project are kept in the repo (Korean):

| Document | Contents |
|---|---|
| `STRATEGY.md` | full system specification — sessions, entries, exits, safeguards, memory, prompt structure, token budget |
| `ALARM_METHODOLOGY.md` | the methodology for validating an alert before shipping it: define the problem as a loss event, baseline, feature discrimination, grid, robustness across assets, then implement. Includes a worked case study |
| `MODEL_RESEARCH.md` | research log of candidate models — including the ones that were **rejected**, and why. More useful than the ones that survived |
| `DATA_INVENTORY.md` | what data is stored where, retention caps, and per-asset round-trip cost in R |
| `VOLATILITY_PLAN.md` | the volatility work streams and their conclusions |

## What's not included

This repository starts **cold**, on purpose:

- **No trading state.** No `.env`, no `token.txt`, no `position_state*.json`, no
  `trade_history*.json`, no indicator history CSV.
- **No memory store.** `memory_store/` is not in the repo. L0–L3 rebuild themselves from
  scratch, which means the first sessions run without historical context.
- **No exploratory backtests.** The `scratch_*.py` one-off studies and the `research/` tree
  (~45 exploratory scripts: backtests, probes, diagnostics, model fitting) are excluded to
  keep the repository readable. Several docstrings and comments still reference them by name
  — those references are historical and point at files that are not published here. This is
  also why three tests in `tests/test_quant.py` skip: they import `research/harness.py`, the
  data-snooping guard (deflated Sharpe, bootstrap, Benjamini-Hochberg FDR, walk-forward).
- **No offline-fitted model artifacts.** `ou_model` and `prob_model` are load-and-predict at
  runtime; without artifacts they fall back to on-the-fly OLS and rule-based EV respectively.
- **No personal work logs or screenshots.**

## License

This repository ships **source only**. The author's own code is MIT — see [`LICENSE`](LICENSE).
Every dependency below is installed by *you* from PyPI, so nothing third-party is redistributed
here and none of the copyleft conditions are triggered by cloning, reading, or running this repo.
The table is therefore mostly informational; the two subsections after it say where obligations
actually attach.

The one thing that genuinely constrains this project is not a software licence at all — it is the
**terms of use of the data sources and the broker**. That is the last subsection, and it is the one
worth reading.

### Running from source (what almost everyone does)

Nothing to comply with. Keep the copyright notices if you lift code out of a dependency into your
own project, and that is the whole of it. `pip` installs each licence file alongside its package.

The front end is self-contained: `dashboard/static/vendor/` holds the one third-party JavaScript
module, and no webfont or CDN is fetched at page load, so the dashboard runs air-gapped.

### Dependency licences

| Dependency | License (SPDX) | What it obliges you to do |
|---|---|---|
| `python-telegram-bot` | `LGPL-3.0-only` | The only copyleft component in the stack. Fine to import and run. If you **redistribute** it — bundled in a PyInstaller/py2exe binary, a Docker image, an installer — you must ship the LGPL text, say you used it, and leave the user able to swap in their own build of the library. |
| `playwright` (Python) | `Apache-2.0` | Keep the licence and `NOTICE`; state your changes if you modify and redistribute. The Chromium binary it downloads is **not** shipped by this repo and is separately licensed: Chromium itself is `BSD-3-Clause`, and its build bundles a large third-party licence set that includes LGPL components (ffmpeg among them). If you ever redistribute the browser, read Chromium's own `LICENSE`/`about:credits`. |
| `aiohttp` | `Apache-2.0` (vendors llhttp, `MIT`) | Attribution + `NOTICE`; state changes on modified redistribution. |
| `requests`, `yfinance`, `google-genai`, `google-auth`, `multitasking`, `sentencepiece` (transitive) | `Apache-2.0` | Same: keep the licence and `NOTICE`, state changes. Includes an express patent grant. |
| `@chenglou/pretext` 0.0.8 — front-end text layout, **vendored** at `dashboard/static/vendor/pretext.bundle.mjs` | `MIT` | Attribution. This is the one third-party file actually redistributed by this repo, so its licence text ships alongside it in `vendor/pretext.LICENSE`, with provenance and a SHA-256 in `vendor/README.md`. |
| Inter / JetBrains Mono | `OFL-1.1` | Nothing — **no webfont is fetched or shipped.** These names lead the CSS font stacks in `dashboard/static/style.css` so they are used if you happen to have them installed; otherwise it falls back to the platform UI and monospace faces. If you later self-host and modify them, the modified fonts stay OFL and may not be sold on their own. |
| NumPy, pandas, SciPy, pytz, pytest, httpx, lxml, beautifulsoup4, curl_cffi, peewee, websockets, greenlet, pyee, pydantic, protobuf, platformdirs and the rest of the transitive tree | `BSD-3-Clause` / `MIT` (NumPy's wheel also bundles `0BSD`, `Zlib`, `CC0-1.0` material) | Attribution only — keep the copyright notices in anything you redistribute. |

### If you build and redistribute a binary

None of this applies to running from source. It applies the moment you hand someone a *combined*
artifact — a PyInstaller executable, a container image, an installer — with the libraries inside.

**`python-telegram-bot` is the only copyleft component in the stack** (`LGPL-3.0-only`). Importing
it into your MIT-licensed process does not make your code LGPL. But shipping it inside a bundle
means you owe the recipient the LGPL text, notice that the work uses it, and a practical way to
replace the library with their own build. If clean redistribution matters more to you than Telegram
alerts, the import in `engine/alerts/telegram.py` is optional and the feature goes inert without it.

**Playwright's browser is not shipped by this repo and should not be bundled casually.** The Python
package is Apache-2.0, but the browser it downloads on first use is a separate matter: on x64 it
fetches Google's **Chrome for Testing**, which is Google-branded and bundles the Widevine CDM — not
open source, and not redistributable without a separate agreement with Google. Only linux-arm64 gets
Playwright's own plain Chromium (`BSD-3-Clause`, with a large bundled third-party set including LGPL
components). Whether Chrome for Testing is exempt from the consumer Chrome terms is **unverified**.

**On Linux, NumPy/SciPy wheels bundle OpenBLAS**, which pulls in `libgfortran`
(`GPL-3.0-or-later` **WITH** `GCC-exception-3.1` — the exception is precisely what keeps it from
reaching your code) and `libquadmath` (`LGPL-2.1`). Notice obligations only.

**No AGPL or MPL component was found in this dependency set** as audited, and the only GPL-family
code is the `libgfortran` runtime noted above, which carries the GCC runtime-library exception. That
is worth stating explicitly because this project *is* a network service: `dashboard/server.py` serves
an aiohttp HTTP + WebSocket dashboard on port 8765. If any dependency were AGPL, exposing that port
to other users would oblige you to offer them the complete corresponding source. None is, so serving
the dashboard carries no source-disclosure obligation. Re-check if you add dependencies.

**Apache-2.0 is not just attribution.** It also requires you to carry any `NOTICE` file and to mark
files you changed, and it terminates your patent grant if you sue a contributor over patents in the
work. In practice: keep the licence files that `pip` installs.

### Data sources and broker terms — read this one

**These are stricter than any software licence here, and they bind you even when you only run from
source.**
`yfinance` is Apache-2.0 code, but it reads Yahoo Finance's undocumented endpoints, and yfinance's
own README states plainly that it is not affiliated with or endorsed by Yahoo, that it is intended
for research and education, and that "the Yahoo! finance API is intended for personal use only" —
Yahoo's terms do not grant you the right to redistribute the data you pull. CBOE data comes from
`cdn.cboe.com` under CBOE's own terms. `engine/data/news_feed.py` and `social_feed.py` read RSS and
undocumented JSON endpoints from Google News, StockTwits, CNN, finviz, SEC EDGAR, apewisdom and a
dozen news publishers; the headlines are copyrighted by their publishers and each endpoint has its
own acceptable-use policy. The Google Gemini calls run under Google's API terms and the Gemini
prohibited-use policy; the Telegram calls run under Telegram's Bot API terms. And
`engine/data/ig_feed.py` drives a headless Chromium through an IG Markets login to lift a session
token — automating a broker account through its web UI rather than its documented API is very
plausibly a breach of that broker's terms, and is the one item here most likely to get an account
closed. Read IG's agreement before pointing this at any account, demo included.

Nothing here is legal advice.
