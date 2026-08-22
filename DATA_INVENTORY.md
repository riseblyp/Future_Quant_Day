# Accumulated Data Inventory

> **The answer to "I want to build a strategy — what data have we actually accumulated so far?"**
> The status table below is auto-generated. To refresh it: `python research/data_inventory.py --md`
> For just the numbers: `python research/data_inventory.py`

---

## 1. Data that can validate a strategy right now

| Data | What it supports | Status |
|---|---|---|
| **IG 5m bars** (MNQ/CL/GC) | 3 months, 60 sessions. The **primary validation sample** for 5m strategies | Sufficient |
| **IG 1m bars** (MNQ/CL/GC) | 17 days, 14 sessions. Enough to explore microstructure, but **not enough to decide** | Accumulating |
| **Cross-asset 5m bars** (DXY·^TNX·^VIX·^VXN·^GVZ·^OVX·QQQ·GLD·USO) | Correlation-breakdown, relative value (Kalman) and VRP research | 2 months |
| **CBOE options** (IV term, GEX, gamma month) | Options-positioning-based regime. Proxy ETFs for MNQ/CL/GC | 1.5 months |
| **VIX term structure** (1D/9D/30D/3M/VVIX) | Volatility regime and term-structure slope | 1.5 months |
| **Reversal verdict log**, 37k entries | Carries **the full reason** for both firing and not firing — the raw material for gate tuning | 3 months |
| **AI shadow**, 100k entries | The AI's call vs the move that actually followed. For auditing the AI layer | 3.5 months |

## 2. What cannot be decided yet

- **1m-bar strategies**: only 14 sessions. By power calculation, detecting avg_r +0.10 on MNQ requires **700 trades ≈ 129 sessions (6 months)**; +0.20 requires 32 sessions (1.5 months). Precedent: `research/study_pullback_resume_0807.py` (a pullback → consolidation → resumption strategy was significant on 17 days of 1m bars but flipped sign over 3 months of 5m bars → rejected). **Re-decision target: 60 sessions (~3 months), around 2026-11**
- **Quantitative edge / relative value**: 86 verdict-log entries each. Waiting on sample size.

---

## 3. Traps you must know about

### ① IG 1m bars are a 17-day rolling window — neglect them and they are gone for good
IG `1/MINUTE` returns at most **20,000 bars (about 17 days)** per request. Ask for more and you get an empty response.
`_bar_archive_loop` in `run.py` automatically accumulates only whatever is missing, every 30 minutes (during market hours, including the first tick after a restart),
but **if the bot stays off for more than 17 days, that stretch is unrecoverable.**
Check with: `python research/build_1m_archive.py --status` (warns when the gap exceeds 14 days)

### ② NQ and GC always report Volume 0
The IG epics are `IX.D.SUNNAS/SUNGOLD` (weekend perpetuals), so the volume field is empty.
**Volume-based signals are CL-only.** Because the `bar_fusion` splice overwrites the recent segment's Yahoo volume with 0,
live `rvol_1m` is also always 1.0 (the neutral fallback) on MNQ/GC.

### ③ IG SUN* epics quote on Saturdays as well
CME is closed, yet bars still appear. Feed them into a backtest and you end up **trading a window in which trading is impossible.**
Always pass the data through a market-open filter — `cme_open_mask()` in `research/study_pullback_resume_0807.py`
(Sun 18:00 ET to Fri 17:00 ET, excluding the daily 17:00–18:00 maintenance break).

### ④ xasset_5m is sourced from Yahoo = not real time
It lags 10–20 minutes intraday. It is **for correlation and relative-value research**, and must not be used to judge execution timing.
Use `ig_bars_*` when you need real time.

### ⑤ The sample is the number of sessions, not the number of bars
20,000 one-minute bars look like "an enormous sample", but for a strategy built on **variables that are fixed once per
session** — such as the intraday direction or the regime — there are only 14 independent samples. Slicing bars finer does not create more samples.

### ⑥ Some histories are truncated silently (rolling cap)
| File | Cap | Location |
|---|---|---|
| `trade_history.json` | 500 entries | `engine/core.py:2004` |
| `trade_history_reversal.json` | 1,000 entries | `engine/core.py:2042` |
| `trade_history_edge.json` | 1,000 entries | `engine/core.py:2326` |
| `trading_indicators_history.csv` | 10,000 rows (≈11 days) | `run.py:54` |

If you need long-horizon analysis, **take a separate snapshot before the truncation happens**. The bar archives and the JSONL logs are
append-only, so they are never truncated.

### ⑦ Costs differ by up to 6× across assets and timeframes
Round-trip cost converted to R (`engine/quant/costs.py`, measured 2026-08-07):

| Asset | ATR₁ₘ | ATR₅ₘ | Round trip | 1m bars @sl1.5 | 5m bars @sl1.5 |
|---|---|---|---|---|---|
| MNQ | 11.74 | 27.57 | $1.50 | 0.043R | 0.018R |
| GC | 1.553 | 4.539 | $2.50 | 0.107R | 0.037R |
| CL | 0.079 | 0.188 | $3.00 | **0.252R** | 0.106R |

**CL on 1m bars gives up a quarter of an R in costs per entry — effectively not executable.** When you design a new strategy,
start by computing the cost.

---

## 4. Validation must always go through the harness

`research/harness.py` — it has data-snooping guards built in.
```python
from research import harness
harness.evaluate(df, symbol, signal_fn, grid)   # DSR + bootstrap + BH FDR + walk-forward
```
- Labelling uses the triple barrier in `engine/quant/labeler.py` (same-bar SL takes priority, round-trip cost deducted)
- Pass criteria: n≥20, PF≥1.3, top-5 contribution <60%, **DSR≥0.95**, bootstrap p<0.05, positive on a majority of walk-forward folds
- When picking the best cell of a grid, **enforce a minimum sample size**. Otherwise you select an n=7 fluke.
- Testing a hypothesis directly (comparing the group that passes the condition against the group that does not) is stronger than a grid search, because it carries no selection bias.
- Full methodology: `ALARM_METHODOLOGY.md`

**Careful with control-group interpretation**: "doing the opposite is negative" is **not** independent evidence.
If the original signal is +net, the opposite is automatically −gross−cost and is therefore necessarily negative.

---

## 5. Current status (auto-generated)

<!-- AUTO:START -->
_This section is a placeholder that is auto-generated by scanning the local `memory_store/`.
The public repository contains no real trading or price history, so it is empty.
Run the engine for a while and then run the inventory script, and a table will be populated below._

| Store | Symbol | Rows | Range | Gap since last | Source |
|---|---|---|---|---|---|
| _(generated after a local run)_ | | | | | |
<!-- AUTO:END -->
