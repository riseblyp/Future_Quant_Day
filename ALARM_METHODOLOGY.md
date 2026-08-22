# Statistics- and Indicator-Based Alert Design Methodology (Playbook)

> The standard procedure to follow when building a new alert (informational signals of the streak/dominance/reversal family) or revising an existing rule.
> Core philosophy: **Never set a threshold by gut feel. Validate against stored real data and let the data speak.**
>
> This document was established during the 2026-06-01 streak ADX/DI gate work (case study in §8 below).
> Related: [`STRATEGY.md`](STRATEGY.md) (the system as a whole), `engine/analysis/streak_alert.py` (reference implementation).

---

## 0. When to use this methodology

- When adding a new informational alert (Telegram notification)
- When an existing alert has **actually caused a loss** or its reliability is in doubt
- When "what betting direction does this signal imply" has to be fixed as a rule (the non-AI path)

> ⚠️ This path is exclusively for **informational alerts that do not interfere with automated trading**. Live trading decisions are made by the AI pipeline ([`STRATEGY.md`](STRATEGY.md) §1). An alert only gives the trader "one well-grounded line".

---

## 1. The five principles

1. **No gut feel (data over intuition).** Thresholds and direction are decided by backtest. Intuition is a *hypothesis*, not a conclusion.
   - In the 0601 work the intuition "over-extension (VWAP deviation) = reversal" turned out to be **wrong in the data** (corr +0.20, opposite sign). Not adopted.
2. **No lookahead.** Only values observable at the firing bar `i` may be used as features. Future bars are used solely to compute the forward outcome and are never mixed into the features.
3. **Always compare against a baseline.** The question is not "what is this rule's EV" but "**how much better is it than doing nothing / than the old rule / than doing the opposite**".
4. **Distrust small n.** n<30, a single asset, or a short window makes a result *provisional*. A 90% win rate on n=4 is not trusted. State the limitation in the code comments and in memory.
5. **Think per asset.** NQ, CL and GC move differently. A rule that works on one asset can be inverted on another (0601: the fade was +EV on NQ only, −EV on CL). Split by asset before applying anything globally.

---

## 2. Data inventory (what lives where)

| Data | Path | Contents | Caveats |
|---|---|---|---|
| 5m OHLC bars | `memory_store/ig_bars_5m/{NQ,CL,GC}_F_5m.csv` | `ts,Open,High,Low,Close,Volume` | **Many rows have Volume=0** → VWAP/MFI/volume indicators are unreliable |
| Shadow trades | `memory_store/shadow_trades.jsonl` | Post-hoc verification of AI calls (price_after, verdict_type) | For the AI pipeline; separate from rule-based alerts |
| Reversal verdicts | `memory_store/reversal_verdicts.jsonl` | Firing log of the reversal alert | For tracking per-alert firing history |
| Indicator history | `trading_indicators_history.csv` | Per-bar adx/mfi/vix/regime, etc. | Already-computed indicators can be reused |
| Streak state | `memory_store/streak_state.json` | Persistence of the alert state machine | idempotent key |

### Data risk checklist (must be verified before any analysis)
- [ ] **Volume reliability**: check `(df.Volume==0).mean()`. If it is high, exclude volume-derived indicators.
- [ ] **Data window**: how many days is it? GC was only added on 2026-05-28, so its history is short. A short window risks overfitting to a single regime.
- [ ] **Missing data / outliers**: drop zero-price rows with `df[df.Open>0]`. Check for gaps and spikes.
- [ ] **Timezone**: ts is UTC (`+00:00`). Add +9h to convert to KST.

---

## 3. Standard workflow (8 steps)

### Step 0 — Frame the problem as a loss or an event
State "what went wrong" as a concrete event. Example: *"16 down bars out of 20 + high ADX → SHORT → stopped out on the bounce"*.
→ Convert it into a testable **hypothesis**: *"chasing the dominant direction after dominance has no edge"*.

### Step 1 — Define the event reproducibly (identically to production)
The event-detection logic in the backtest **must be semantically identical to the live alert code**. If it differs, the validation is meaningless.
- production: `detect_dominance()` (window=20, ratio=0.80, net direction must agree)
- backtest: reproduce the same condition with a bar loop
- **Mitigate duplication (autocorrelation)**: a rolling window keeps firing on consecutive bars → counting the same trend N times distorts the statistics.
  - dominance: apply a **cooldown (e.g. 10 bars)** since the previous event
  - streak_8: "only the bar where the consecutive count *first reaches 8*" (once per run) = matches the production firing policy

### Step 2 — Label the forward outcome (without lookahead)
Measure the outcome **K bars** after the firing bar `i`. The unit is **normalized by ATR** (so results are comparable across assets and volatility levels).
```python
sgn = +1 if direction=="BULL" else -1     # dominant direction
fwd = sgn * (c[i+K] - c[i]) / atr[i]       # + = continuation, - = reversal
```
- Check several values of K (3/6/10 bars) to gauge horizon sensitivity. The conclusion must be stable across horizons to be trusted.
- Label: `continuation = fwd>0`. Or apply a threshold (>0.5 ATR) to keep only "significant continuation/reversal".

### Step 3 — Candidate features (observable, future-blind)
Only values that are known at firing time. **Sign-aligned** to the dominant direction (+ means "favours continuation").
| Feature | Meaning | Computation |
|---|---|---|
| `adx` | Trend strength | DMI ADX |
| `di_spread` | Directional conviction | `sgn*(plus_di - minus_di)` |
| `ext` | Deviation from the mean (over-extension) | `sgn*(close-mean20)/atr` |
| `rsi_extreme` | Overbought/oversold | `(50-rsi)*sgn` |
| `body_decay` | Momentum decay | body of the last 3 bars / body of the prior 5 bars |
| `counter_wick` | Counter-pressure | wick ratio on the side opposite to the dominant direction |

> In an environment where Volume is unreliable, use price-based features only. Exclude VWAP/MFI/rvol.

### Step 4 — Measure discriminative power (which feature actually separates?)
Whether each feature really separates the outcome:
1. **Correlation**: `corr(feature, fwd)` — sign and magnitude
2. **Quantile win rate**: continuation win rate and mean for the top third vs the bottom third of the feature (this shows monotonicity without assuming linearity)
3. **Group separation**: the EV gap between the high and low groups

→ Adopt into the rule only the features with large correlation/separation. **Discard** those that are small or whose sign contradicts the intuition.
(0601: adx +0.44 and di_spread +0.37 adopted / ext +0.20, wrong sign, noisy → discarded)

### Step 5 — Design the gate/rule + backtest
Build a **conviction grade** or a gate from the adopted features, then measure the strategy EV.
- Sweep the thresholds over a grid: e.g. `adx ∈ {18,25,30,35,40} × di ∈ {0,5,10,15}`
- Tabulate the **continuation win rate / fade win rate / overall expectancy (ATR)** for every combination.
- **Always compare**: always chase / always stand aside / always fade / the gate.
```
Gate: STRONG→chase (large target) / MODERATE→weak chase (small target) / WEAK→stand aside or fade
```

### Step 6 — Robustness checks (mandatory before deployment)
- [ ] **Sample size**: record n for every branch. Mark branches with n<10 as "provisional".
- [ ] **Autocorrelation**: was the cooldown / once-per-run policy applied?
- [ ] **Per asset**: NQ, CL and GC individually plus the aggregate. **If any single asset has the opposite sign, do not apply it globally** → make it a per-asset setting.
- [ ] **Horizon stability**: is the conclusion consistent at K=3/6/10?
- [ ] **Transaction costs**: is the ATR-unit EV still positive after subtracting ticks and slippage? (A small edge gets eaten by costs.)
- [ ] **Multiple comparisons**: trying many features and thresholds will produce winners by chance. Beware of post-hoc justification.

### Step 7 — Land it in code (modifiable and safe)
- **Extract thresholds as module constants** (`_ADX_CONT_STRONG = 35.0`, etc.). No magic numbers.
- **One function per gate** (`_trend_cont()`). Every branch goes through it → consistency and a single point of change.
- **Per-asset behaviour via a symbol argument** (`decide_bet(..., symbol)`, `_FADE_ON_WEAK_SYMBOLS`).
- **Bake the empirical fact into the rationale string**: "chasing has no statistical edge (historical win rate 42%)" — the trader sees the reason right in the message.
- State the **data source, sample and date** in the code comments.

### Step 8 — Tests + a recalibration path
- [ ] Add **unit tests** for each gate grade (STRONG/MODERATE/WEAK) and for the per-asset branches.
- [ ] **Update the existing tests** that enshrined the old behaviour to the new behaviour (the old behaviour was the bug).
- [ ] Confirm the whole suite passes: `python -m pytest tests/ -q`.
- [ ] **Leave the recalibration script behind** (`scratch_study_all.py`). Spell out the path in a comment: "re-run once more data has accumulated → refresh the thresholds from the table".
- [ ] **Record it in memory**: the empirical evidence, the limitations and the toggle location, in `memory/project_*.md`.

---

## 4. Alert message standard

Follow the existing convention (`format_*_message` in streak_alert.py):
- Title: `📊 [SYMBOL] EventName — key figures`
- Context: price / ATR / Regime(ADX) / GEX / ZG
- Bet: `icon Bet: direction (label)` + **a one-line rationale** + `🎯 Target (method)`
- Re-fire policy + the mandatory footer reading *"Informational alert, not wired into
  automated trading."* (emitted as a Korean literal in `streak_alert.py`, since the
  Telegram channel is Korean-facing)
- Put the **conviction grade and the statistical fact** into the rationale string so that the confidence level is transparent.

---

## 5. Reproduction template (script skeleton)

Create it as `scratch_*.py` (at the repo root — the `memory_store/...` paths are relative, so run it from the root) and keep it after reaching a conclusion, for later recalibration.

```python
"""Empirical study: <continuation vs reversal> after <event> — which real-time indicator separates them."""
import numpy as np, pandas as pd
WINDOW, RATIO, ATR_P, K = 20, 0.80, 14, 6
ASSETS = ["NQ", "CL", "GC"]

def load(sym):
    df = pd.read_csv(f"memory_store/ig_bars_5m/{sym}_F_5m.csv")
    df = df[df["Open"] > 0].reset_index(drop=True)
    return (df[x].values for x in ["Open","High","Low","Close"])

def indicators(o,h,l,c):   # ATR + DMI(plus_di/minus_di/adx), OHLC only throughout
    ...                    # must match the formulas in streak_alert.py / indicators.py
    return atr, pdi, mdi, adx

def collect(sym, kind):    # event detection (identical to production) + cooldown + forward label
    ...                    # rows: dict(adx, di, fwd, ...)
    return pd.DataFrame(rows)

# 1) baseline (chase) win rate/EV  2) feature corr/quantiles  3) gate grid sweep  4) per-asset + aggregate
```

The finished versions: `scratch_study_all.py` (multi-asset × event), `scratch_dominance_study2.py` (NQ gate in detail).

---

## 6. Common pitfalls (failure modes)

| Pitfall | Symptom | Defence |
|---|---|---|
| **Lookahead bias** | Unrealistically high accuracy | Features only up to the firing bar. Forward data is for the outcome only |
| **Overfitting small n** | 100% win rate on n=4 | Record n, mark it "provisional", cross-check per asset |
| **Autocorrelation** | Sample inflated by duplicate counts across a rolling window | cooldown / once per run |
| **Blind faith in Volume** | Trusting VWAP when IG bars carry Volume=0 | Price-based indicators only |
| **Generalizing from one asset** | Applying an NQ-validated rule globally | Split per asset, exclude assets with the opposite sign |
| **Multiple-comparison winner** | The best of 100 thresholds is just chance | Pre-register the hypothesis, prefer simple, theory-consistent rules |
| **Ignoring transaction costs** | ATR EV is positive but live trading is negative | Judge only after subtracting ticks and slippage |

---

## 7. Quick checklist (copy-paste while working)

```
[ ] Step0  problem → testable hypothesis
[ ] Step1  event definition = production logic (+ cooldown / once per run)
[ ] Step2  forward label ATR-normalized, multiple K (3/6/10)
[ ] Step3  features future-blind, sign-aligned, volume-derived excluded
[ ] Step4  corr + quantile win rate → discard weak / wrong-sign features
[ ] Step5  gate grid sweep, compared against baselines (chase / stand aside / fade)
[ ] Step6  robustness: n / autocorrelation / per asset / horizon / costs / multiple comparisons
[ ] Step7  constants extracted + gate function + symbol argument + rationale baked in
[ ] Step8  tests (grades, per asset) + full pytest + recalibration script + memory
```

---

## 8. Case study: the streak ADX/DI gate (2026-06-01)

**Problem (Step 0):** on "16 down bars out of 20 + ADX 42.8 + no GEX", the `TREND→continuation` rule instructed SHORT → immediately stopped out on the bounce.

**Validation (Steps 1-5):** dominance events reproduced over three weeks of NQ 5m bars (10-bar cooldown) → forward 6-bar outcome measured in ATR.
- Baseline: chasing gives a **41.9% win rate and −0.40 ATR EV (a loser)**. On average this signal meant *exhaustion*.
- Feature power: `adx` (+0.44) and `di_spread` (+0.37) adopted. `ext` (over-extension) and `rsi` had the wrong sign or were noise → discarded.
- Grid: continuation only has an edge at ADX≥35 (56–64%). Even at the same high ADX, a weak di_spread gives 50% (a coin flip) → **this was exactly the user's case**.

**Robustness (Step 6):** NQ/CL/GC × dominance/streak8. streak8 loses less than dominance (a genuine 8-bar run is healthier). **The fade is +EV on NQ only and the opposite on CL** → forbidden globally.

**Implementation (Steps 7-8):** the `_trend_cont()` gate (STRONG/MODERATE/WEAK), thresholds extracted as constants, `decide_bet(symbol)` + `_FADE_ON_WEAK_SYMBOLS={"MNQ","NQ"}` (per-asset fade). 94 tests passing. Recalibration: `scratch_study_all.py`. Memory: `project_streak_adx_gate_0601.md`.

**Lesson:** the intuition (over-extension = reversal) was wrong; the data said the real discriminator is "is directional conviction (ADX/DI) still alive?". And a conclusion drawn from one asset must not be applied globally.
