# New Model Equation Research Agenda

> Premise (2026-06-22): OU/GARCH/Yang-Zhang/Black-Scholes were each, when they appeared, "a new way of measuring the market
> that beat it," and each was an edge **until it became known**. In liquid assets on fast time scales, *famous signals* get
> crowded and arbitraged away (our harness confirmed NQ trend-following = no edge). The edge therefore comes from **(a) a model
> that newly formalizes a structural inefficiency + (b) your own structural advantage (patience, no benchmark)**. The equation
> is the 'ruler'; the edge is 'where you aim it'. **Every candidate is only a hypothesis until the harness (OOS, costs, DSR,
> block bootstrap) validates it.** We believe it not because it is famous but *because it passed my own tests on my own assets*.

Status: ✅ validation started (this session) · 🔬 proposed (not implemented) · data requirements noted.

---

## Next-generation hypotheses (2026-06-23) — designed around the filters learned from five model rejections

### ★ Data-axis expansion — CBOE option IV/greeks successfully secured (2026-06-23, probe_data_sources)
The consistent conclusion of six model rejections = "little further edge is available from bar data; a new data axis is needed." Survey findings:
- **CBOE delayed_quotes JSON API = secured** (free, **no login, UA header only**, 15-minute delay). Endpoints:
  `cdn.cboe.com/api/global/delayed_quotes/options/{QQQ|USO|GLD}.json`, `/_SPX.json`, `/quotes/_VIX.json`.
  **Supplies IV + full greeks (delta/gamma/vega/theta/rho) + OI + bid/ask, pre-computed** (paid databento does not).
  **0DTE included** (same-day expiries confirmed for QQQ/GLD). QQQ→MNQ, USO→CL, GLD→GC, SPX→NQ correlation proxies.
- **Models revived**: ④ VRP (rejection reason = 30-day IV too sparse → **horizon mismatch resolved with 0DTE/short-dated IV**), GEX/gamma pin
  (currently broken by a hard-coded T=0.1 → reimplement with actual IV/gamma/OI), **the true version of the H1 magnet** = the gamma wall (**measured dealer
  positioning** instead of the 'assumed levels' the placebo killed → essentially distinct from a placebo). Why the 15-minute delay is acceptable: positioning
  changes slowly and is therefore robust to delay (unlike directional prediction).
- **Still unavailable**: NQ/CL/GC futures L2 order book and tick data = paid (CME/databento). The only free L2/tick is Binance crypto
  (✅ working: 20-level book + buy/sell-tagged ticks) — but the asset is unrelated (BTC↔NQ weakly correlated, 24/7), so it serves only as a methodology PoC.
- Yahoo options direct REST = 401 (crumb); reachable only through the yfinance library.
- **Infrastructure completed (2026-06-23)**: `engine/data/cboe_feed.py` (CBOEFeed: fetch + cache + backoff, extract_iv_term/
  extract_gex), core `cboe_archive_check()` + run.py wiring (5-minute loop, ts dedup) → `memory_store/cboe_iv_gex.jsonl`
  accumulates per-asset IV term (0–30DTE) + GEX (total/ZG/gamma wall/0DTE) time series. `CBOE_ARCHIVE_ENABLED=True`. 260 tests.
  Verification: real-data extraction, storage and dedup OK on 3 assets (QQQ iv0=0.235, USO iv0=0.588, GLD iv0=0.223). Next: once the series
  has accumulated, **retry short-horizon VRP** (0DTE IV vs realized, ultracode) → **reimplement GEX / gamma wall** (refine the dealer sign model, ultracode).
  Caution: the current GEX sign is a naive call+/put− approximation, so ZG can sit far from spot — the raw data is stored, so it can be recomputed once the sign model is replaced.

### GEX PoC (synthetic historical GEX, BS gamma recomputed) — promising for volatility forecasting, rejected for direction (2026-06-23, poc_gex_regime)
Method: hold the CBOE QQQ chain fixed and recompute BS gamma against historical 5-minute spot → a synthetic GEX series (OI/IV frozen at current values =
methodology PoC). Results: **short-gamma regime → higher volatility over the next 1h (0.00145 vs 0.00098, +48%) = supported**, beats the shuffled
placebo (the regime is real), GEX⊥trailing-volatility correlation −0.36 (partially independent = not a pure repackaging). **Directional (trend/reversion) forecasting = rejected**
(the autocorrelation difference is negligible). **Sign-model defect found**: with naive call+/put−, absolute GEX is nearly always negative (2315/12) → absolute regimes are meaningless,
and the signal appears only when routed through relative regimes (rolling median). **Conclusion: GEX is promising as an auxiliary conditioner on the volatility regime (not a directional edge,
the same axis as VRP). Two prerequisites: (1) refine the sign model (SqueezeMetrics-style dealer positioning); (2) accumulate live GEX (removing the approximation).**
Next: once cboe_iv_gex.jsonl has accumulated, ultracode (including the sign model) + retry VRP with 0DTE IV. The increment over atr_pct is the real test.

### ★★ Data axis, round 2 — CBOE index quotes are real-time (12 seconds)! (2026-06-23, probe_data_sources2)
**Key point: CBOE delayed_quotes/options is delayed 15 minutes, but /quotes/ (indices) is real-time (~12 s).**
- `cdn.cboe.com/api/global/delayed_quotes/quotes/_VIX1D.json` (+_VIX9D/_VIX/_VIX3M/_VVIX): free, no login,
  **real-time**. **VIX1D = the 1-day expected volatility of SPX 0DTE options = the market-aggregate version of the "real-time 0DTE IV" the user wanted.**
  The VIX term structure (1D/9D/30D/3M) is a **leading volatility term-structure axis** orthogonal to atr_pct (which is trailing) (contango/backwardation = a leading
  stress indicator), and VVIX = vol-of-vol (tail risk). → **VRP revived in real time** (VIX1D vs realized; horizon-matched and real-time).
- **Implementation**: cboe_feed.fetch_vol_term() → VolTerm (slope_1d_30d, etc.); core.cboe_archive_check archives the real-time term structure to memory_store/
  cboe_volterm.jsonl. Verification: VIX1D 12.42 / VIX 20.1 / slope −7.74 (contango). 260 tests.
- **Binance (non-US, geo OK)**: funding/OI/long-short/taker all working (3.3 s). A leading indicator of risk appetite (BTC↔risk assets).
- Yahoo carries only ^VIX itself at a 15-minute delay; ^VIX1D/9D/3M are yesterday's close (unused). CBOE dominates.
- **Confirmed still unavailable for free**: futures tick data, actual volume, L2 (CME OAuth/databento are paid). Crypto only (asset-agnostic PoC use).
- User directive (2026-06-23): the country a source operates from is irrelevant, obtainability is what matters → non-US sources (Binance etc.) and crypto options
  (Deribit real-time IV/greeks) may be actively considered. That said, the strongest direct links to NQ/CL/GC are CBOE options and the VIX term structure.

### Five filters learned from the rejections (a new hypothesis must pass them)
1. **Five-minute directional prediction on liquid macro assets is efficient** — lead-lag and VRP both died here. → The edge lies where markets are *less liquid or
   subject to non-informational pressure*.
2. **Horizon matching of the data** — trading on a 5-minute clock off 30-day IV (VRP) is a mismatch. The signal horizon must match the trading horizon (5–30 minutes).
3. **No repackaging of existing features** — the θ of regime-switching OU was a repackaging of jump/vol, so its increment was 0. It must be a **new information axis**.
4. **Contemporaneously-reflected information is untradeable** — it must survive at lag ≥ 1 (the wall lead-lag could not clear).
5. **A structural answer to "why isn't this arbitraged away?"** — the essence of the CL fade that survived = *non-informational overreaction*. A new hypothesis must first
   answer "why does this inefficiency persist?" (constrained participants, limits to arbitrage, behavioral bias, forced flow).

### Core insight — shift the source of edge from "prediction" to "non-informational pressure"
Efficient markets arbitrage away *informational* trading. But **non-informational (forced, mechanical, behavioral) trading leaves pressure in prices and
persists because of the limits to arbitrage**. Just as Black-Scholes was the new perspective of "replication," our new perspective is
**measuring "who is pushing the price without information."** Every candidate below sits on this axis.

### Candidate H1 — Price-level magnets/barriers — derivation, validation and PoC complete → **rejected (not deployed)** (2026-06-23, wf_8b845820)
Hypothesis: stop clusters sit at the prior day's H/L, round numbers and the overnight range → magnet/breakout behavior. Adversarial review: 4 critical + 1 major (not empirical
refutations but prescriptions against **building a false edge**): vol_at_level = a repackaging of volatility (pseudo-vol = bar range), PDH/PDL/ONH/ONL not implemented
(day_high is an intraday trailing value = lookahead leakage), revert_freq = a repackaging of the reversion label, same-bar entry leakage. The key prescription =
a **placebo-level test** (if the clusters are real, only PDH/round levels should be +EV and a random grid should be 0).
**PoC (backtest_levels, corrections applied: causally-fixed PDH/PDL/ROUND + rejection-wick fade + placebo + costs deducted)**:
**all 6 cohorts (3 real + 3 placebo) are negative after costs** — MNQ real −0.086 vs placebo −0.046 (the real one is worse),
CL −0.024 vs −0.052 (real > placebo, but both negative), GC −0.114 vs −0.068. boot_p 0.65–0.99, all insignificant.
The OU-orthogonal cohort (|dev13|<2) is negative as well. **Conclusion: the rejection-wick level fade cannot clear costs and is indistinguishable from the placebo = a repackaging of
volatility/OU. There is nothing special about level identity. Not deployed; module not built.** Retry when L2 order-book data (real cluster observation) becomes available.

### Candidate H2 — Expiry, rollover and rebalancing forced flow (constrained flow) ★ top priority
- **Structural inefficiency**: quarterly futures expiry, month-end rebalancing, option OPEX and index reconstitution generate **non-informational forced trades** that
  press on price. They create *directional pressure* at *predictable times*, and because they are obligations rather than information they are not arbitraged away.
- **Formulation**: conditional drift around an event calendar (roll D-2, third-Friday OPEX, last N days of the month): E[r | event_window, t_to_event].
  GEX (gamma pinning) belongs here too — but BS gamma must be reimplemented *properly* (actual DTE, IV term) to measure pin strength in OPEX week.
- **Data**: bars + calendar (rollover infrastructure already exists). GEX needs the existing module repaired.
- **Rejection risk**: the event sample is small (quarterly/monthly cadence) → several years of accumulation required. Causality is clear (timing is fixed in advance).

### Candidate H3 — Session-boundary microstructure (opening auction, closing MOC, session handoff) ★ strong candidate
- **Structural inefficiency**: structural patterns in the first 30 minutes (price discovery incomplete), the last 30 minutes (MOC imbalance) and at session transitions
  (Asia→London→NY, where liquidity and participant composition shift abruptly). Prices formed in thin overnight liquidity are repriced at the cash open (gap fade/continuation).
- **Formulation**: conditional on session buckets, overnight range / gap size × post-open drift. The *directional* version of the intraday volatility seasonality we already have.
- **Data**: bars + session timestamps (already held). **Caution**: memory's liquidity_grab verdict was *broad session arc = 0* → re-test only the *local* gap/boundary
  effects (not the broad arc).
- **Rejection risk**: part of the session arc has already been rejected. Must be confined to local gap/auction effects.

### Candidate H4 — Cross-asset volatility spillover (volatility, not direction) 🔬
- **Structural inefficiency**: return lead-lag has been arbitraged away (rejected), but **volatility is more persistent and more predictable**. A jump or volatility
  spike in one asset foreshadows *subsequent volatility* in another (fear contagion). Volatility arbitrage is less crowded than return arbitrage.
- **Formulation**: cross-asset volatility Granger causality / jump_t in one asset → RV_{t+1..h} in another. The output is not direction but a **volatility-regime
  forecast** → used to *condition* fade/trend strategies (what VRP was trying to do, but through internal volatility spillover instead of external IV).
- **Data**: xasset_5m (accumulating). Unlike returns, volatility is more likely to retain information at lag ≥ 1.
- **Rejection risk**: not a directional edge (conditioning only). Volatility spillover may also be fast in liquid assets.

### Candidate H5 — Realized-volatility term-structure mean reversion (internal VRP proxy) 🔬
- **Structural inefficiency**: VRP died because external IV is too sparse. Instead, measure volatility mean reversion directly from the **short/long ratio of our own
  realized volatility** (no external data needed, horizon matched). If short-window RV ≫ long-window RV, volatility is expected to fall → conditions favor fading.
- **Formulation**: VR(t)=RV_short(w1)/RV_long(w2), mean-reverting. The *ratio/predictive* version of atr_pct (repackaging risk must be tested).
- **Data**: bars only (already held). Horizon matched ✓.
- **Rejection risk**: it may be a repackaging of atr_pct (the lesson from regime OU) → a 4-arm incremental test is mandatory.

---
### Priority (probability of passing the rejection filters × data availability)
**H1 (level magnets) and H2 (forced flow)** = new information axis + structural persistence + bar data sufficient → top ultracode candidates.
H3 (session boundaries) is a strong candidate, but part of the session arc has already been rejected. H4 and H5 are *conditioning* aids (not directional edges) and carry repackaging risk.
Common to all: adopt only after harness validation (OOS, costs, DSR, BH, block bootstrap). If data is scarce, run a yfinance PoC → full validation once it accumulates.

---

## Status board (implemented, validated, live + ultracode queue) — single reference

### Implemented and wired live
| Model | Equation (validation confirmed) | How it is applied | Backtest |
|---|---|---|---|
| **② Jump decomposition** | RV=Σr², BV=(π/2)Σ\|r_t\|\|r_{t-1}\|, J=(RV−BV)/RV | jump_ratio and max_bar_share as prob_model **features** (sign learned from data) | study_jump: jumpy fade +0.233/PF2.74 vs diffusive −0.198 (hypothesis reversed) |
| **① Relative value KRV** | 2 components: slow Kalman (β_t,α_t; q_α=0, Joseph) + level-residual OU/AR(1). z=(s−μ_s)/σ_s. Gates A (state-increment χ²) + B (frozen channel) + C (reversion breakdown). CUSUM removed | `engine/quant/relval.py`. **Live Phase A shadow wiring** (RELVAL_SHADOW_ENABLED, Gold-DXY, xasset_5m, 0 trades, relval_verdicts.jsonl) | backtest_relval (triple barrier, costs): TP2.0/SL2.5 PF1.41 / 63% win / boot_p 0.070 (unconfirmed, thin) |
| **OU fade + vol** | OU half-life and expected reversion + Yang-Zhang/EWMA/GARCH | edge_engine → EDGE_SHADOW/PAPER live | sanity_fade: CL dominant edge reproduced, NQ rejected |

### ④ Intraday VRP — derivation, validation and backtest complete → **parked (not deployed live)** (2026-06-23, wf_e1ef1599)
`VRP_var=IV²−E[RV²]`, with IV de-annualized per bar; the residual after orthogonalizing against ATRpct conditions fade/trend (additive, not a gate).
Adversarial review found 5/5 defects (critical: 5-minute leakage, IV session mask, E[RV] code mismatch, confounding). **Backtest
(backtest_vrp, 4 arms, session mask and other corrections applied)**: ^VXN/^OVX/^GVZ are valid only during RTH (15–26% of IV bars) → the fade ∩
valid IV ∩ high VRP arms c/d have **n≈0**, so no test is possible. Arm b (ATR-only) is significant for CL at PF1.95 / boot_p 0.040. **Conclusion: 30-day
IV is far too sparse to condition an intraday fade (the 30-day↔5-minute mismatch shows up in practice). VRP not deployed live — module not built.**
Lesson: had we forward-filled overnight IV without the session mask and the 5-minute shift, we would have manufactured a fake high-VRP false edge → the adversarial review blocked it.
Retry condition: when short-dated IV (9D/0DTE-type) data can be sourced.

### ⑤ Regime-switching OU — derivation, validation and backtest complete → **rejected (not deployed)** (2026-06-23, wf_118e3476)
`dX=θ(s_t)(μ−X)dt+σdW, θ(s_t)=softplus(w0+w·features)`; small θ = grind = fade OFF (the formal version of the grind gate).
Adversarial review found 5/5 defects (critical: θ is unidentifiable within the volatility channel, small-sample contradictions, **the core premise is empirically refuted**). The reviewer
ran study_grind_gate directly: "grind = −EV" was driven by MNQ, but MNQ is already excluded by the asset gate, and **all 10 profitable CL
fades occurred on steep slopes, at +0.30/PF14** (what θ wants to switch off is the only profitable cohort). All 5 θ features are already
prob_model features = repackaging, and the fade sample of CL 10 + GC 6 = 16 trades automatically fails the design's own rule (30 per feature).
**Stage 1 backtest (backtest_grind_stage1, a learning-free half-life gate)**: CL baseline +3.00R → every HL_max value lowers
total R (HL4 +0.95, HL8 +2.22) = the gate excludes **profitable fades**, not losses. CL half-life has a median of 3.5 bars
(already fast reversion) → "grind fades" simply do not exist in the current sample = there is no problem to fix. **Conclusion: the grind gate is not deployed
in either its learned or its simple form. MNQ catching a falling knife is already handled by the asset gate.** Retry once more CL fade samples accumulate.

### ③ Lead-lag network — derivation, validation and PoC complete → **rejected (not deployed)** (2026-06-23, wf_57ed3709)
Time-varying asymmetric cross-correlation (Λ_k=ρ^{A→B}−ρ^{B→A}) + entry on the lagger following the gap. The adversarial review returned **5/5 all critical** (the strongest
rejection). The empirical PoC (60d 5m, n≈1920) refuted it during the derivation stage itself: **VIX→NQ has a contemporaneous ρ₀=−0.766, yet from lag 1 bar onward it collapses
to +0.04** (all lags ≥ 1 have |ρ|≤0.06), predictive R² (lag 1) ≤ 0.0024 vs the 0.014 required (10× short), directional hit rate 52% < the 56% required,
and Λ_k converges to 0 with an oscillating sign. **For 5-minute liquid macro pairs, lead-lag is fully arbitraged away** — all the information is in the contemporaneous bar
(untradeable). The review additionally caught the labeler's same-bar fill (close[i]) leakage trap (moot, as there is no edge). **Module not built.**
Retry conditions: illiquid or attention-fragmented pairs, or futures pairs with identical real-time properties (NQ/CL/GC among themselves) + accumulated live xasset data.

### ultracode validation queue — empty (all 5 models derived and validated)

### Lessons (this session, ultracode wf_ee2a385e)
The 5/5 adversarial review caught a **fatal internal contradiction** in the original KRV design (the innovation-whiteness gate ⊥ the |z| fade). Redesigned around 2
components. Synthetic validation also proved that the spec's CUSUM gate false-alarms on 30% of normal data → removed on the principle that **empirics beat spec**.
"Famous equations are tools; the value is in the derivation plus adversarial review" genuinely filtered out plausible-looking wrong answers.

---

## 1. Cross-asset relative value / correlation breakdown ✅
**Structural inefficiency**: a pair that has drifted away from its normal (cointegrated) relationship reverts. Most people use *static* correlation,
but the edge is in distinguishing whether the divergence is **a temporary overshoot (reverting) or a regime change (persistent)**. Because it is high-dimensional
(pairs × regimes), full arbitrage takes large capital, so crumbs remain — and you can sit idle until a divergence arrives.

**Equations (standard)**: residual spread, mean-reversion z-score
```
s_t = log P_g(t) − (β_t·log P_d(t) + α_t)          # g=Gold, d=DXY, β_t=rolling OLS hedge ratio
z_t = (s_t − mean_W s) / std_W s                    # |z|≥2 → rich/cheap
```
**PoC results (study_relval, DXY-Gold 60d/5m, n>1000)**: z>+2 leads to −0.031%/t−2.87, z<−2 to +0.019%/
t+2.00 — robust, but **t is overstated by window overlap**. The co-rising anomaly (the user's hypothesis) leads to −0.153% with 72% down (n18).
**Kalman extension ✅ implemented and validated (engine/quant/relval.py, derived and adversarially reviewed via ultracode workflow wf_ee2a385e)**:
The adversarial review caught a **fatal internal contradiction** in the original design — "innovation-whiteness gate + |z| fade" are incompatible
(if the filter is right the innovations are white, so there is nothing to fade; the edge lives in the autocorrelation of the residual **level**). The corrected **2-component** design:
(1) slow Kalman state tracking (β_t, α_t; q_alpha=0 for identifiability), (2) explicit OU/AR(1) mean reversion of the level residual (reusing ou_model).
z=(s−μ_s)/σ_s (level std, NOT √F_t). The regime-breakdown gate = state-increment χ² (A) + frozen-channel mean shift (B) +
reversion-speed collapse (C). **CUSUM (D) was removed empirically** (the level residual has autocorrelation phi~0.9 → even healthy reversion produces sign persistence →
30% false alarms on normal data; the reviewer's prediction was borne out, empirics beat spec). Thresholds are frozen on a pre-separated holdout (zero leakage).
**Validation (study_relval_kalman, synthetic + OOS)**: [1] Q=0 == OLS (2e-6) [2] normal-data false alarms 39% → **0%** [3] slow drift
**detected by Gate A (the original innovation gate fired 0 times)** [4] spike trades preserved [5] DXY-Gold OOS causal split, 95 entries, +0.049%/t1.15.
**Data**: DXY/TNX/VIX 5m archive (run.py, memory_store/xasset_5m); full harness validation (DSR, block bootstrap) once accumulated.

## 2. Jump-diffusion decomposition (bipower variation) ✅
**Structural inefficiency**: a 5m return = continuous diffusion (noise) + jumps (news/flow). Standard volatility lumps the two together and
cannot separate them. Whether a fade lives or dies is decided here.
**Equations**:
```
RV = Σ r_t²,   BV = (π/2)Σ|r_t||r_{t-1}|,   J = max(0,(RV−BV)/RV),   σ_cont = √(BV/n)
```
**Validation reversal (study_jump)**: the "fade diffusion / avoid jumps" hypothesis was **rejected**. The opposite holds — **overextension of a jumpy (overreaction
spike) move is a +EV fade** (pooled +0.233/PF2.74), while diffusive moves (slow grind = trend) are −EV (−0.198).
Economic reading: a one-shot spike = stop run / overreaction → snapback; a slow grind = a genuine trend → catching a falling knife.
**Implementation**: the sign-assuming gate was scrapped; `jump_ratio` and `max_bar_share` become prob_model features (sign learned from data).
**Data**: existing bars only. Complete.

## 3. Information-flow lead-lag network 🔬
**Structural inefficiency**: NQ (equities), CL (oil), GC (real rates) and DXY (dollar) do not update simultaneously. Which one leads
changes by regime (risk-off = DXY/Gold lead, growth shock = NQ leads). A move already reflected in the leader but not yet in the
lagger = temporary predictability.
**Equations**: estimate the leader→lagger direction via time-varying cross-correlation / transfer entropy, then forecast with the impulse response
```
ρ_k(t) = corr(r_lead(t−k..t), r_lag(t..t+k))  vs ρ_0;  |ρ_k|≫|ρ_0| & significant → follow the lagger
```
**Data**: once xasset_5m has accumulated. OOS validation of predictive power by lag via the harness.

## 4. Intraday variance risk premium (VRP) 🔬
**Structural inefficiency**: the gap between implied (option) and realized volatility is well known at the daily scale, but the **per-asset intraday**
version (^VXN/NQ, ^OVX/CL, ^GVZ/GC — already in config) is less explored. Condition trend-vs-fade on a **leading (implied)** signal
rather than on trailing ATR.
**Equations**:
```
VRP_t = IV(vol_ticker) − E[RV]_t(GARCH/YZ forecast)
High VRP → volatility expected to fall → favor mean reversion;  Low/negative VRP → volatility expansion → favor trend/breakout
```
**Data**: ^VXN/^OVX/^GVZ 5m archive (added to run.py). Validate once accumulated.

## 5. Regime-switching OU (state-dependent reversion speed) 🔬
**Structural inefficiency**: the mean-reversion speed θ is not a constant but **a function of the market state** (jumps, volatility, multi-day position).
Feed the context features we built (md_rpos, jump_ratio, atr_pct) directly into θ → a generalization of OU.
**Equations**:
```
dX = θ(s_t)·(μ − X)dt + σ(s_t)dW,   θ(s_t)=softplus(w·features_t)
```
Fade only when θ is large (fast reversion expected). A natural extension of the current OU (constant θ). prob_model is effectively a discrete
approximation of this conditional version — it is being learned through the features.
**Data**: existing bars + context features. An explicit fit becomes possible once prob_model has enough samples.

---

## Validation discipline (common to all candidates)
1. labeler triple barrier + **cost deduction** (costs).
2. harness walk-forward + **deflated Sharpe + stationary bootstrap + BH** (correcting for selection bias and autocorrelation).
3. Forward-return measurements have **t values inflated by window overlap** → correction by block bootstrap is mandatory.
4. If it survives, roll out in isolation shadow→paper→primary (the reversal pattern). If it dies, it was either arbitraged away or never there.
5. Small samples → a gate of ≥30 labels per feature. **Sample size and shrinkage** over sophistication.

## Priority
Near term: ① relative value (robust PoC, data accumulating) → ④ VRP (data accumulating, strong theory) →
② jump features (complete, folded into prob_model) → ⑤ regime OU (approximated by prob_model) → ③ lead-lag (needs data).
