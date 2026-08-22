# Future Quant Day Trading Engine v3.1 — Full Strategy Document

## 1. System Philosophy

**"No fixed rules. The AI makes every trade decision. Only the safety limits are enforced in code."**

The previous system (v1) generated signals from fixed technical-indicator rules such as Bollinger Bands + MFI, and the AI only issued PASS/BLOCK. That approach was vulnerable to trading against the market, and it could not account for news, macro, or shifts in correlation.

In v3.1 the AI synthesizes price structure, news, correlated assets, social sentiment, and past memory to make the trade decision itself. The code enforces only the hard safety limits that the AI cannot override.

---

## 2. Operating Modes (5-Mode Dynamic Operation)

| Mode | Condition | Scan interval | News | Trading |
|------|------|-----------|------|------|
| **A** Active | Regular session 9:30-16:00 ET | 10-45s | 30s | Allowed |
| **B** Extended | Pre-market (4:00-9:30) / after-hours (16:00-20:00) | 30-60s | 60s | Allowed |
| **C** Overnight | Overnight CME (20:00-4:00) | 60-120s | 120s | High hurdle |
| **D** Weekend | Fri 17:00 - Sun 18:00 | 10 min | 10 min | Not allowed, breaking-news alerts only |
| **E** News Surge | 3+ breaking stories within 5 min | 10s | 15s | Immediate T2 analysis |

### Dynamic Scan Interval Calculation

```
interval = base(time_of_day) × position(0.5/1.0) × news(0.4-1.0) × vix(0.7-1.3)
range: 8s ~ 300s
```

- base: 15s right after the open, 20s in the morning, 45s at lunch, 90s overnight
- position: ×0.5 when a position is open (twice as fast)
- news: ×0.4 for 3+ breaking stories, ×0.6 for 1, ×1.0 for none
- vix: ×0.7 when VIX>30, ×1.3 when VIX<13

---

## 3. Data Collection

### 3.1 Price Data

| Source | Data | Latency | Purpose |
|------|--------|------|------|
| **IG.com** | NQ=F, CL=F real-time mid price | <1s | Current price (primary) |
| **Yahoo WebSocket** | QQQ, USO, NQ=F, CL=F, DXY, TNX, Gold, VIX real-time | <5s | Secondary + correlated assets |
| **Yahoo Download** | 5 days of 5m/1m, 1 month of daily bars | 15-30 min | Basis for indicator calculation |

**IG-Yahoo fusion**: Compute the difference (offset) between the IG price and the Yahoo price, then shift the Yahoo historical chart in parallel to the IG price level. If IG drops out, the last offset is retained.

### 3.2 News Sources (by speed)

| Tier | Source | Latency | Cache |
|------|------|------|------|
| **A+** | ForexLive RSS, ZeroHedge RSS | 1-3 min | 30s |
| **A** | Finnhub API (demo/free), SEC EDGAR 8-K | 1-5 min | 30s |
| **B** | ApeWisdom (WSB trending) | 3-5 min | 90s |
| **B** | StockTwits per-symbol sentiment | Real-time | 90s |
| **C** | MarketWatch, CNBC, Google News RSS | 5-15 min | 30s |

Breaking-news detection: news less than 5 minutes old from a Tier A+ source → tagged `is_breaking=True`

### 3.3 Economic Calendar

- Source: Forex Factory (nfs.faireconomy.media/ff_calendar_thisweek.json)
- Cache: 30 minutes
- Fields included: name, time, impact (HIGH/MEDIUM/LOW), forecast, actual, previous
- **Surprise calculation**: once the actual arrives, `surprise = actual - forecast` is computed automatically
- ±5 min before / 3 min after a release → event blackout (no trading)
- Immediately after a release → pass `JUST_RELEASED:CPI(act:3.4% vs fcst:3.3% =SURPRISE:+0.1)` to the AI

### 3.4 Sentiment

| Metric | Source | Purpose |
|------|------|------|
| Fear & Greed Index | CNN production.dataviz.cnn.io | Contrarian weighting at extremes (20↓/80↑) |
| VIX | Yahoo Finance (^VIX) | Regime classification + SL/TP scaling |
| VIX health | VIX cross-checked against realized volatility (ATR) | Reduce trust when VIX is lying |

---

## 4. Indicator Calculation (engine/analysis/indicators.py)

### 4.1 Technical Indicators

| Indicator | Parameters | Timeframe | Purpose |
|------|----------|------------|------|
| EMA | 5, 8, 13, 21, 55 | 5m | Trend structure (EMA stack) |
| ADX | period=14 | 5m | Trend strength |
| +DI / -DI | period=14 | 5m | Trend direction |
| Bollinger Bands | length=20, std=2.0 | 5m | Overbought/oversold bands |
| MFI | period=14 | 5m | Money flow |
| RSI | period=14 | 5m | Momentum |
| ATR | period=14 | 5m, 1m, daily | Volatility |
| VWAP | session-anchored | 5m | Value baseline |
| Relative volume | lookback=20 | 5m, 1m | Trading activity |

### 4.2 Price Structure Analysis

- **Wick analysis**: upper/lower wick ratio of a candle (>50% + >0.5 ATR → rejection)
- **EMA stack**: EMA5>EMA13>EMA21 = bullish, reversed = bearish
- **VWAP divergence**: distance between current price and VWAP, measured in ATR units
- **Crash/Soar detection**: ETF 15-minute drift of ±0.35%, or a move of 2 ATR or more against the futures' 15-minute high/low

### 4.3 Volatility Multiplier (vol_multiplier)

```
daily ATR(14) / current price = daily_vol_pct
vol_multiplier = daily_vol_pct / base_vol_pct  (range: 0.6 ~ 2.0)
base_vol_pct: MNQ=0.015, CL=0.020
```

→ Applied to SL/TP, the MFI threshold, and the ADX threshold so they widen automatically in high-volatility markets.

---

## 5. Correlation Tracking (engine/memory/store.py)

### 5.1 Real-time Correlation Coefficients

Every 5 minutes, compute return correlations across 6 assets over the last 2 hours (24 five-minute bars):

```
assets: NQ, CL, DXY, TNX(10Y Treasury yield), Gold, VIX
pairs: NQ_DXY, NQ_TNX, NQ_Gold, NQ_VIX, CL_DXY, Gold_DXY, etc. — 15 pairs
```

### 5.2 Textbook Expectation vs Actual

| Pair | Expected | Meaning |
|----|--------|------|
| NQ_DXY | -0.4 | Dollar strength → Nasdaq weakness |
| NQ_TNX | -0.5 | Rising yields → Nasdaq weakness |
| NQ_VIX | -0.8 | Rising fear → Nasdaq weakness |
| Gold_DXY | -0.5 | Dollar strength → gold weakness |
| CL_DXY | -0.3 | Dollar strength → crude weakness |

### 5.3 Anomaly Tags

- **FLIP**: opposite of the expected direction + absolute value of 0.2 or more (e.g. NQ_TNX +0.3 = Nasdaq rises even as yields rise)
- **SHIFT**: a swing of 0.3 or more versus the previous measurement (the correlation structure is changing)

Format passed to the AI: `NQ_TNX:+0.15(SHIFT|FLIP) NQ_VIX:+0.24(FLIP)`

---

## 6. Regime Classification (engine/analysis/regime.py)

### 6.1 Seven Regimes

| Regime | Condition | Trading |
|------|------|------|
| POS_GEX_RANGE | Options GEX>0 + near zero gamma + ADX≤20 | Counter-trend |
| NEG_GEX_TREND | Options GEX<0 + ADX≥18 | Trend following |
| TECH_TREND | No GEX + high ADX | Trend following |
| TECH_RANGE | No GEX + low ADX | Counter-trend |
| NEWS_DRIVEN | Within ±5 min of a high-impact event | **No trading** |
| HIGH_VOL_CAUTION | VIX>35 | Trend following (high hurdle) |
| NO_EDGE | None of the above applies | **No trading** |

### 6.2 Crash/Soar Override

Even when ADX is low (it lags), if price is crashing or spiking → force NO_EDGE to TECH_TREND.
ADX only rises *after* a trend has begun, so it is low in the early stage of a crash.

### 6.3 Dynamic Modifiers by VIX Regime

| VIX environment | Confidence multiplier | SL multiplier | TP multiplier | Minimum confidence |
|----------|-------------|---------|---------|-------------|
| CALM (<15) | ×1.1 | ×0.9 | ×1.2 | 60% |
| NORMAL (15-22) | ×1.0 | ×1.0 | ×1.0 | 65% |
| ELEVATED (22-35) | ×0.85 | ×1.3 | ×0.8 | 75% |
| EXTREME (>35) | ×0.70 | ×1.6 | ×0.6 | 85% |

When VIX spikes 8%+ on the day: additionally confidence ×0.85, SL ×1.2, minimum confidence 80%

### 6.4 VIX Health Adjustment

VIX trust is derived from the ratio of VIX to realized volatility (ATR/price):
- Ratio 0.5~2.0 → trust=1.0 (normal)
- Ratio 0.3~3.0 → trust=0.6 (SUSPECT)
- Otherwise → trust=0.3 (BROKEN)

When trust is low, the VIX modifier is blended toward the default (1.0):
`modifier = default + (modifier - default) × trust`

### 6.5 News/Social Override

- Strong bearish news (3+) + ELEVATED VIX + bearish social → force a SHORT bias
- Strong bullish news (3+) + CALM VIX + bullish social → lower the minimum confidence for LONG
- News and social directions disagree (institutional vs retail divergence) → raise the minimum confidence to 80%

---

## 7. News Reaction Asymmetry Tracking (engine/analysis/news_reaction.py)

**Core principle: don't judge the news, judge the market's reaction to it.**

### 7.1 Measurement Method

1. Record the current price when the news lands
2. Measure the price change 5 minutes later
3. Analyze whether the news sentiment (BULLISH/BEARISH) matches the price direction
4. Accumulate the last 10 reactions to classify the market mode

### 7.2 Market Reaction Modes (5)

| Mode | Condition | What it tells the AI |
|------|------|------------------|
| **IGNORE_BAD** | 60%+ of bearish news gets no reaction | Bad news is being ignored. Hold back on shorts, longs favored |
| **IGNORE_GOOD** | 60%+ of bullish news gets no reaction | Good news is being ignored. Hold back on longs, shorts favored |
| **AMPLIFY_BAD** | Bearish news drops price 0.3%+ on average | Fragile market. Be careful going long |
| **AMPLIFY_GOOD** | Bullish news lifts price 0.3%+ on average | FOMO market. Momentum longs favored |
| **BALANCED** | Normal reaction | The news can be taken at face value |

---

## 8. AI Decision System (engine/ai/decision.py)

### 8.1 Models

- Primary: `gemini-3.1-flash-lite`
- Fallback: `gemini-3.5-flash` (automatic switch on 503/429 errors)
- Unified token usage counting (input/output/calls/fallback_calls)

### 8.2 AI SYSTEM ROLE (full text)

```
You are an elite futures day trader. No fixed rules — you read price action,
news flow, correlations, and market context to make decisions.
You protect capital above all. You only trade when you see a clear edge.

CRITICAL RULES:
1. NARRATIVE FILTER: Check the currently dominant theme via [narrative].
   AI news only matters when narrative='AI_demand_worry'.
2. BELLWETHER CHECK: Only NVDA,AAPL,MSFT,GOOGL,AMZN,META,TSLA move NQ.
   Small-cap news is irrelevant to NQ.
3. SURPRISE MATTERS: For economic data, only the actual-forecast gap matters.
   But it can be discounted depending on the narrative (during a war, CPI is oil's fault).
4. CORRELATION CONTEXT: A FLIP means the old rule is broken. Adjust.
5. NEWS REACTION MODE: [news_reaction] matters more than the news itself.
   IGNORE_BAD = bad news is being ignored, do not short.
   AMPLIFY_BAD = fragile market, be careful going long.
```

### 8.3 Tier 1: Standard Scan (~600 tokens)

Called every cycle (when the prefilter passes). What the AI receives:
- Price + indicators (ADX, MFI, RSI, EMA stack, VWAP divergence, BB position, RVol)
- Current prices of correlated assets (DXY, TNX, Gold, VIX)
- 8 five-minute bars + 6 one-minute bars (compressed form)
- 3 news items + bias + F&G + VIX + next event
- Narrative + attention focus + session summary + correlations + news reaction mode

AI response: `{action: WAIT/LONG/SHORT/EXIT, confidence: 0-100, reason, escalate: bool}`

### 8.4 Tier 2: Elevated Analysis (~2000 tokens)

When T1 returns escalate=true or confidence≥80. Additional information:
- 12 five-minute bars + 10 one-minute bars (with OHLC numbers)
- 6 news items + detailed social sentiment
- Daily summaries for the last 3 days (L1 memory)
- Similar past reactions (memory DB lookup)
- Macro state (geopolitical phase, rate outlook, theme)
- L3 validated patterns
- Own trading statistics (win rate by hour / by setup)
- Key price levels

AI response: `{action, confidence, reason, tp_r: 1.0-2.5, invalidation}`

### 8.5 Exit Check (~400 tokens)

Called once when the position reaches max_r ≥ 1.0:
- Current R multiple, peak R multiple
- One-minute bar summary + news + session summary

AI response: `{action: HOLD/EXIT, reason}`

### 8.6 Hourly Narrative Check (~1500 tokens)

Every hour. The AI judges "has the market theme changed?":

AI response: `{narrative, attention, changed: bool}`

### 8.7 Daily Review (~5000 tokens)

Once after the close. The AI reviews the day:

AI response: `{narrative, attention, lessons, self_review, macro_update, patterns_discovered}`

---

## 9. Prefilter (engine/analysis/prefilter.py)

A purely rule-based filter that decides whether the AI needs to be called:

| Tier | Condition | AI call |
|------|------|---------|
| 3 (Critical) | Event imminent / position near TP or SL / sharp move against the position | Full analysis |
| 2 (Elevated) | Price moved 0.7ATR+ / breaking news / PREP state / position up 1R+ | Detailed analysis |
| 1 (Standard) | Price moved 0.15ATR+ / 60s elapsed / routine position check | Basic scan |
| 0 (Skip) | No movement at all | No call |

---

## 10. Position Management (engine/strategy/position.py)

### 10.1 SL/TP Calculation

```
vol_mult = indicators.vol_multiplier (0.6~2.0)
sl_scale = regime.sl_multiplier (0.9~1.6, VIX-based)

final_sl = max(min_sl_ticks × vol_mult × sl_scale × tick_size,
               min(1.5 × ATR_1m × vol_mult × sl_scale,
                   max_sl_ticks × vol_mult × sl_scale × tick_size))

hard_sl = max(final_sl × 1.35, final_sl + tick_size × 10)
tp = entry ± (final_sl × target_r × regime.tp_multiplier)
```

SL ranges by instrument:
- MNQ: 40-100 ticks (10-25 points), tick=0.25, value=$0.50
- CL: 15-40 ticks ($0.15-$0.40), tick=0.01, value=$1.00

### 10.2 Trailing Stop

| Condition | Action |
|------|------|
| max_r ≥ 0.8R | Raise SL to entry price + 2 ticks (breakeven) |
| max_r ≥ 1.2R | Raise SL to entry price + 0.5R (lock in profit) |
| max_r ≥ 1.0R + AI decides EXIT | Exit immediately |
| AI decides HOLD | Extend TP by 0.3R |

### 10.3 Exit Priority (checked from the top down)

1. **Gap protection**: price opens beyond the hard SL → exit immediately
2. **Data staleness**: data 120s+ stale → emergency exit
3. **EOD**: 15:55 ET → forced exit
4. **TP touch**: one-minute bar high/low touches the target → exit at the target price
5. **Hard SL**: one-minute bar wick touches the hard stop → exit at the hard stop price
6. **Soft SL**: one-minute bar close breaks the soft stop → exit at the current price
7. **Crash/Soar**: ETF crash/spike detected → exit at the current price
8. **Time stop**: held 18 minutes or more with less than 0.25R → exit at the current price

### 10.4 Persistence

Stored in position_state.json. Automatically restored when the program restarts.
Written to disk immediately when a position is opened or closed (crash-safe).

---

## 11. Safeguards (engine/safeguards.py)

| # | Safeguard | Threshold | Action |
|---|---------|--------|------|
| 1 | **Circuit Breaker** | Cumulative daily P&L ≤ -$200 | Stop all trading for the day |
| 2 | **Portfolio Risk** | Both instruments in the same direction + correlation > 0.3 | Block entry |
| 3 | **Gap Protection** | Price beyond the hard SL | Exit immediately |
| 4 | **Data Staleness** | 60s+ stale → no entries, 120s+ → emergency exit | |
| 5 | **AI Quality** | 4 losses out of the last 5 trades → raise confidence by +15% | |
| 6 | **Health Reporter** | Telegram status report every hour | |
| 7 | **Rollover** | Warning 2 days before quarterly expiry | |
| 8 | **Crash-safe** | On position changes, save first and execute after | |
| 9 | **VIX Health** | VIX / realized volatility ratio > 3.0 → trust=0.3 | VIX influence reduced by 70% |

Additional risk limits:
- Maximum 5 trades per day
- Maximum 3 stop losses per day
- 20-minute cooldown after a stop loss
- 5-minute cooldown after a take profit
- No new entries after 15:45 ET
- AI response failure → no trading

---

## 12. Memory System (engine/memory/)

### 12.1 Four-Layer Structure

```
L0: Working Memory (current day, in-memory)
    session trade log + current price levels + news reactions being measured
    → compressed into L1 by the AI at the close

L1: Short-term (last 7 days, file)
    AI-compressed daily summary (~200 tokens)
    contains: key events, market reaction, correlation changes, P&L, lessons
    → compressed into L2 by the AI every Sunday

L2: Medium-term (last 4 weeks, file)
    AI-compressed weekly summary (~150 tokens)
    contains: weekly themes, correlation trends, best/worst patterns
    → compressed into L3 by the AI at the end of each month

L3: Long-term (permanent, file)
    monthly summary (~100 tokens) + validated pattern library
    contains: event reaction patterns, own trading statistics, structural lessons
```

### 12.2 Narrative + Attention Focus

- `narrative/current.txt`: "the currently dominant market theme" (e.g. "War + tariffs. CL overreacting to Iran news")
- `narrative/attention.txt`: "what to watch right now" (e.g. "Iranian foreign minister's remarks, CPI tomorrow")
- `narrative/macro.json`: macro state (geopolitical phase, rate outlook, theme, sell-the-news regime, OPEX week)

Checked and refreshed by the AI every hour. Included in every AI decision prompt.

### 12.3 Event Reaction DB

`reactions/{event_type}.json` — a record of how the entire asset universe reacted to each event:

```json
{
  "date": "2025-04-15",
  "event": "CPI", "actual": "3.4%", "forecast": "3.3%", "surprise": "+0.1%",
  "narrative": "war+tariff",
  "moves": {
    "NQ": {"5m": -0.3, "30m": +0.1},
    "CL": {"5m": +1.2, "30m": +0.8},
    "DXY": {"5m": +0.2}, "TNX": {"5m": "+3bp"}, "Gold": {"5m": -0.3}
  },
  "correlation_at_event": {"NQ_DXY": -0.45, "NQ_TNX": -0.72},
  "tags": ["cpi", "war", "corr_nq_tnx"],
  "lesson": "During a war, discount CPI as an oil-price effect. Ignore the first 5 minutes; the move after 30 minutes is the real one."
}
```

Similar-situation lookup: match the current tags (auto_tags) against the tags on past records → rank by relevance using the number of overlapping tags.

### 12.4 Own Trading Statistics

`self_stats/latest.json` — recalculated daily:
- Overall win rate
- Win rate by hour (best/worst hour)
- Win rate + P&L by setup
- Passed to the AI in the form "self_stats: total:<n> WR:<pct> best_hour:<hh>(<pct>) worst_hour:<hh>(<pct>)"

### 12.5 Tag-Based Retrieval

Tags generated automatically from the current situation:
- Macro: war, tariff, inflation, rate_cut, recession, earnings
- Events: cpi, fomc, nfp, gdp, ppi, pce
- Correlation: corr_nq_tnx, corr_gold_dxy

Search past memory (reaction DB, pattern library) by tag → pass only the relevant memories to the AI.

---

## 13. AI Prompt Context Structure

### Included in the Tier 1 prompt (~170 tokens)

```
[narrative] War + tariffs theme. CL overreacting to Iran news.
[watch] Iranian foreign minister, CPI tomorrow, NQ_TNX FLIP
[session] today:<n>t <W>W/<L>L <cum R> | last:TREND_LONG@<price> pnl:<R>
[correlation] NQ_DXY:-0.45 NQ_TNX:+0.15(SHIFT|FLIP) Gold_DXY:-0.35
[news_reaction] IGNORE_BAD(90%) — the market is ignoring bad news
```

### Added in Tier 2 (~200 tokens)

```
[recent_days] D-1: CPI surprise → initial drop, then rebound. D-2: geopolitical news → CL spike.
[similar_past] <past date>: CPI+war surprise:+0.2 NQ:-0.8/+0.1 lesson:ignore_initial
[macro] geo:war rates:hold theme:war sell_news:false opex:false
[patterns] [war,cpi] During a war, ignore the initial CPI reaction and judge after 30 minutes
[self_stats] total:<n> WR:<pct> best_hour:<hh>(<pct>) worst_hour:<hh>(<pct>)
[key_levels] day_high:19350.0 day_low:19180.0 vwap:19265.0
```

---

## 14. Startup Sequence

1. **Restore files**: position_state.json, narrative, macro, correlation
2. **Load data**: 5 days of Yahoo 5m/1m/daily + correlated assets
3. **Startup Briefing**: ask the AI "what happened while I was down?" → refresh the narrative
4. **Compute correlations**: using the last 2 hours of data
5. **Start the normal loop**: for the first 2-3 cycles there is no news reaction data, so stay on the sidelines first

---

## 15. P&L Tracking

### Virtual Position P&L

```
pts = (exit_price - entry_price) × direction
pnl_usd = (pts / tick_size) × tick_value
```

- `this_trade_pnl` computed for every trade
- Daily cumulative `cum_pnl` maintained (reset to 0 each day)
- Permanently recorded in `trade_history.json` (500 entries retained)
- Scorecard included in the AI prompt within the session

### Telegram Alerts

On entry: show the entry price, TP, SL, and tick count
On exit: show this trade's P&L plus the cumulative P&L for the day
Hourly: system status report (position, P&L, data health, AI usage)

---

## 16. Token Budget

```
Daily budget: ~1.25M input tokens

T1 (standard):   ~1200 calls × 600 tok = 720K
T2 (elevated):   ~200 calls × 2000 tok = 400K
T3 (critical):   ~30 calls × 3500 tok  = 105K
Hourly narrative: ~13 calls × 1500 tok = 20K
Daily review:     ~1 call × 5000 tok   = 5K
Total: ~1.25M tokens/day

Models: gemini-3.1-flash-lite (primary)
        gemini-3.5-flash (fallback)
Estimated cost: ~$4/month
```

---

## 17. File Structure

```
Future_Quant_Day/
├── run.py                          ← entry point (5-Mode loop)
├── position_state.json             ← position persistence file
├── trade_history.json              ← permanent trade log
├── trading_indicators_history.csv  ← indicator CSV log
├── token.txt                       ← IG.com token
├── market_schedule.py              ← US market calendar (NYSE/CME)
│
├── engine/
│   ├── config.py                   ← all settings + parameters
│   ├── core.py                     ← core orchestrator
│   ├── safeguards.py               ← safeguard collection
│   │
│   ├── data/
│   │   ├── ig_feed.py              ← IG.com real-time prices
│   │   ├── yahoo_feed.py           ← Yahoo history + WebSocket
│   │   ├── news_feed.py            ← news (ForexLive/Finnhub/SEC/RSS)
│   │   └── social_feed.py          ← social (StockTwits/ApeWisdom/Finviz)
│   │
│   ├── analysis/
│   │   ├── indicators.py           ← technical indicator calculation
│   │   ├── regime.py               ← regime classification (incl. VIX health)
│   │   ├── gex.py                  ← options GEX / zero gamma
│   │   ├── prefilter.py            ← AI call tier decision
│   │   └── news_reaction.py        ← news reaction asymmetry tracking
│   │
│   ├── strategy/
│   │   ├── signal_engine.py        ← exit logic (mechanical)
│   │   └── position.py             ← position management + persistence
│   │
│   ├── ai/
│   │   └── decision.py             ← tiered AI decisions + model fallback
│   │
│   ├── alerts/
│   │   └── telegram.py             ← Telegram alerts
│   │
│   └── memory/
│       ├── store.py                ← 4-layer memory store
│       ├── compressor.py           ← AI-based memory compression
│       └── context.py              ← AI prompt context builder
│
└── memory_store/                   ← memory file directory
    ├── narrative/                  ← narrative + attention focus + macro
    ├── correlation/                ← current correlations + history
    ├── reactions/                  ← event reaction DB
    ├── L1_daily/                   ← daily summaries (7 days)
    ├── L2_weekly/                  ← weekly summaries (4 weeks)
    ├── L3_permanent/               ← monthly summaries + patterns (permanent)
    └── self_stats/                 ← own trading statistics
```
