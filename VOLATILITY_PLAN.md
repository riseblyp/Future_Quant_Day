# Volatility-Aware Strategy Overhaul Roadmap

> Purpose: reflect same-day and recent volatility **identically in the AI and in every technical-indicator alert (streak, dominance, squeeze)**.
> Principle: the volatility state is computed in one place (`VolState`) and referenced by everything else. All four streams follow the 8 steps of [`ALARM_METHODOLOGY.md`](ALARM_METHODOLOGY.md): **validate against data, then implement**.
> Started 2026-06-10. Related: [[project_friday_crash_miss_0605]] [[project_squeeze_fade_0602]] [[project_streak_adx_gate_0601]].

## Current state (before the overhaul) — how volatility is reflected today
- ATR (5m/1m/daily): SL/TP sizing and prefilter normalization ✅ adaptive
- VIX: scan interval (×0.7–1.3) and regime warning (>50)
- vwap_dev, VolUsed%, DayPos: passed **to the AI prompt only**
- **Gaps**: ① required_confidence is fixed (0.70) ② regime is ADX-only (realized volatility ignored) ③ no "high volatility relative to recent sessions" regime exists ④ **alerts barely reflect volatility at all** ⑤ mean reversion has no over-extension or trend-speed guard

---

## Stream 0 — Common foundation `VolState` (computed once, referenced by everything)
A single per-asset volatility-context object:
| Field | Definition |
|---|---|
| `atr_pct` | Percentile of the current ATR over the last N trading days (volatility regime) |
| `realized_vol` | Stdev of recent bar returns |
| `vwap_dev` | ATR deviation from the mean (VWAP/EMA21) (over-extension) |
| `mean_slope` | Slope of the mean in ATR/bar (trend speed) |
| `vol_used%` / `day_pos%` | Same-day range consumed / position within the range |
→ Injected into the regime, the AI prompt and the streak/dominance/squeeze alerts alike. (Volume is untrusted → use the price-based means EMA21/SMA20.)

## Stream 1 — Mean-reversion over-extension gate ★done (2026-06-10)
- Problem: the "mean-reversion SHORT but price keeps rising" loss.
- **Backtest result (scratch_meanrev_study, NQ/CL/GC, ~5000 events):**
  - **The trend-speed (mean-slope) hypothesis is rejected** (correlation with rev is 0.00). Whether the mean is being dragged along is irrelevant.
  - Baseline (fade every over-extension) = a coin flip (50.5%, EV ~0).
  - **The real signal = extreme over-extension |dev|≥2.5 ATR (EMA21): +EV on all three assets** (NQ 57%/+0.12, CL 60%/+0.29, GC 54%/+0.10). The middle band (1.5–2.5) is a coin flip or negative. SMA20 does not work (EMA21 is superior).
  - In other words, the losses were not caused by "the mean being dragged along" but by **"betting on mean reversion before price had stretched far enough"**.
- **Implementation**: a `_MR_MIN_DEV_ATR=2.5` gate in `streak_alert.decide_bet` — if the deviation from EMA21 is <2.5 ATR, return NEUTRAL (stand aside) instead of mean reversion. Applied to the three RANGE mean-reversion branches (ZG pinning excluded). The alert rationale now reports the over-extension in ATR units (`X.X ATR`), emitted as a Korean literal in the alert text. Tests updated.
- mean-slope was not adopted (rejected). Because the EV is modest (±0.1–0.3 ATR), live observation is still needed.

## Stream 2 — Mean-anchor comparison ★done (2026-06-10) — hypothesis inverted
- User's insight: an EMA on minute bars is time-based and therefore lagging → would a slower, fixed anchor be better?
- **Backtest (scratch_anchor_study, fading high volatility |dev|≥2.5):** exactly the opposite.
  - **The less lag, the better (monotonic): EMA9 +1.07 > EMA13 +0.59 > EMA21 +0.39 > EMA34 +0.32.**
  - **The session-anchored mean and the prior close are the worst (+0.08/+0.05).** A fixed anchor is a trend proxy (it does not revert).
  - Reversion on 5m bars is not reversion to a slow daily anchor but a **short-term snapback toward the recent price**.
  - The robust optimum is **EMA13** (n=106, +0.51 to +0.64 across the three assets). EMA9 scores highest but n=39 and GC coverage is insufficient.
- **Implementation**: the mean-reversion dev reference in `decide_bet` changed from **EMA21 → EMA13** (falls back to ema21 when ema13 is unavailable). The alert now displays EMA13.

## Stream 3 — Volatility-adaptive analysis level ★done (2026-06-10)
- **Backtest (scratch_volregime_study, NQ/CL/GC):** a **strong interaction** between volatility regime and direction (robust on NQ and CL):
  - CONT (trend following): LOW 54%/+0.37 → HIGH 46%/−0.22 (positive only in low volatility)
  - FADE (counter-trend): LOW 49%/−0.42 → HIGH 63%/+0.41 (positive only in high volatility)
  - i.e. low volatility = trending market, high volatility = mean-reverting market. Hypothesis supported (adopted).
- **Implementation**: added `indicators.atr_pct` (percentile of the current ATR over the previous 200 bars) = the core field of VolState (Stream 0).
  `decide_bet`: high volatility (≥0.66) → downgrade trend following out of STRONG; mean reversion requires high volatility (≥0.6) AND |dev|≥2.5.
  `VolRegime:HIGH/MID/LOW` exposed to the AI via `format_indicators`. → Both the alerts and the AI now reflect volatility.
- Hard-coding a dynamic required_confidence is deferred (insufficient validation) — instead the regime is exposed to the AI so it can adjust on its own.

## Stream 4 — SL/TP + entry suitability ("stopped out the moment I enter") ★done (2026-06-10)
- **Backtest (scratch_entry_mae_study, NQ/CL/GC, 4549 entries):**
  - **MAE is constant in ATR units** (LOW 1.50 / HIGH 1.37 / rapid expansion 1.49) → **an ATR-based SL is already volatility-adaptive. Scaling the SL during rapid expansion is unnecessary (hypothesis rejected).**
  - At SL×2 the stop sits at 1.3× the median MAE of 1.5 → **37% noise stop-outs within 1h and ~10% immediate (3-bar) stop-outs.** At ×2.5 those halve.
  - **MFE/MAE ≈ 1.0 in every regime** → the trend-following entry itself is a coin flip (no edge).
  - **The SL/TP grid EV is ≈0 across the board (−0.03 to +0.03)** → tuning SL/TP cannot rescue a coin-flip entry.
- **Conclusion: the "instant exit" is caused not by the SL but by entering where there is no edge.** Entry selection (validated signals such as extreme over-extension, high ADX or a squeeze) is the answer. That said, even an edge entry needs its SL above the noise (≈2.5 ATR).
- **Implementation**: the mechanical fallback SL set to `_FALLBACK_SL_ATR=2.5` (the 75th percentile of noise) — so that an edge entry is not killed instantly by noise. (Changing the SL on the AI entry path is deferred pending further validation.) Entry suitability is already satisfied by the existing edge gating (AI + high-conviction fallback).

---

## Sequencing & progress
| Order | Stream | Status |
|---|---|---|
| 0 | VolState foundation | ✅ `atr_pct` (regime) turned into an indicator + mr_dev. mean_slope rejected |
| 1 | Mean-reversion gate | ✅ |dev|≥2.5 + high volatility AND (refined by Stream 3) |
| 4 | SL/TP and entry suitability | ✅ SL/TP ineffective (entry selection is the answer), fallback SL 2.5 ATR |
| 3 | Adaptive analysis level | ✅ **done** — trend/reversion favoured per regime, VolRegime exposed to the AI |
| 2 | Mean anchor | ✅ **done** — EMA13 is superior (less lag is better), EMA21→EMA13 |

**All five streams complete (2026-06-10).** The overarching lesson: SL/TP, slope and fixed anchors are marginal or ineffective; **entry-signal selection × volatility regime** is nearly everything. Every threshold is extracted as a constant and calibrated live. 143 tests.

Each stream: backtest (`scratch_*.py`) → fix the thresholds → implement → test → memory. Volatility is applied identically on the AI side and the alert side. Thresholds are extracted as constants and calibrated live.

## Data notes
NQ and CL ~3 weeks / GC short (provisional). Volume untrusted (price-based). `atr_pct` uses the daily-bar ATR history. MAE is derived from bar OHLC (shadow_trades only carries forward data).
