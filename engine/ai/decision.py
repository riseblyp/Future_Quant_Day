"""
Tiered AI decision maker — budget: ~1.25M input tokens/day

Tier 1 (standard, ~600 tok): 매 사이클 40% — 실제 OHLC + 상관자산 + 뉴스 요약
Tier 2 (elevated, ~2000 tok): 기회 감지 시 — 풀 캔들 + 뉴스 원문 + 기억
Tier 3 (critical, ~3500 tok): 진입/청산 결정 — 기억 + 시나리오 플랜
Hourly: 내러티브 체크 (~1500 tok)
Daily: 일일 복기 (~5000 tok)

핵심 원칙: 고정 룰 없음. AI가 모든 판단을 내림.
하드 안전장치(SL, 일일 한도 등)만 코드로 강제.
"""
import asyncio
import json
import logging
import os
import re
import time
from collections import deque
from datetime import datetime
from typing import Optional

import pandas as pd
import pytz

from engine.ai import tools as ai_tools
from engine.ai.routing import AITask, ModelRouter
from engine.ai.tools import ToolContext, ToolLoopError, ToolSession
from engine.observability import log_event, redact, set_attributes, span

logger = logging.getLogger("AI")

# RPD(일당) 리셋 기준: Gemini는 태평양 자정에 리셋.
_PACIFIC = pytz.timezone("America/Los_Angeles")

# 429 에러에서 RetryInfo·quota 식별자 추출용.
_RETRY_RE = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s")
_QUOTA_RE = re.compile(r"quotaId['\"]?\s*[:=]\s*['\"]?([A-Za-z0-9_-]+)")


def _parse_retry_delay(err: str) -> Optional[float]:
    """429 응답의 RetryInfo.retryDelay(초)를 추출. 없으면 None."""
    m = _RETRY_RE.search(err or "")
    return float(m.group(1)) if m else None


def _parse_quota_id(err: str) -> Optional[str]:
    """429 응답의 quotaId(예: ...PerMinutePerProjectPerModel)를 추출."""
    m = _QUOTA_RE.search(err or "")
    return m.group(1) if m else None


class TieredAI:
    MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash"]

    # 429 양쪽 실패 시 레이트리밋 쿨다운 (그 시간 동안 API를 때리지 않고 fallback 반환).
    # 진짜 쿼터(quotaId 있음/"exceeded your current quota") = 길게. 분/일당 윈도우를 기다려야.
    _RL_COOLDOWN_BASE = 60.0      # 쿼터 429 기본 쿨다운(초). retryDelay 있으면 우선.
    _RL_COOLDOWN_CAP = 900.0      # 쿼터 429 연속 시 상한(15분).
    # 서버측 용량 429("model overloaded", quotaId 없음) = 짧게. 수 초면 풀리는 일시적 과부하.
    _RL_CAPACITY_COOLDOWN = 15.0  # 용량 429 기본 쿨다운(초).
    _RL_CAPACITY_CAP = 120.0      # 용량 429 연속 시 상한(2분).
    # 결제 크레딧 소진 429 = 충전 전엔 회복 불가 → 긴 쿨다운(무의미한 재시도 자제).
    _RL_BILLING_COOLDOWN = 1800.0  # 30분.
    _FALLBACK_BACKOFF_CAP = 5.0   # primary 429 후 fallback 시도 전 최대 대기(초).

    # 선제 스로틀: 로컬 계측 RPM/RPD가 한도×safety 도달 시 429 나기 전에 호출 스킵.
    # 기본값 = primary(3.1-flash-lite) Tier-1 한도(AI Studio 확인값). 프로젝트/등급이
    # 다르면 set_rate_limits()로 조정. 정상 사용량(peak ~10 RPM)엔 절대 안 걸리는
    # runaway 안전망이자, 실제 소비를 계측하는 진단 도구.
    _RPM_LIMIT_DEFAULT = 4000
    _RPD_LIMIT_DEFAULT = 150000
    _THROTTLE_SAFETY = 0.9        # 한도의 90% 도달 시 선제 차단

    def __init__(self, api_key: str):
        self.client = None
        # 작업별 모델 라우팅(engine/ai/routing.py). model/_fallback_model 은 task 를
        # 지정하지 않은 호출의 기본 체인(fast → deep)으로 유지.
        self.router = ModelRouter(
            fast_model=os.getenv("AI_MODEL_FAST") or self.MODELS[0],
            deep_model=os.getenv("AI_MODEL_DEEP") or self.MODELS[1])
        self.model = self.router.fast_model  # primary
        self._fallback_model = self.router.deep_model  # fallback
        self._types = None
        # cached: implicit context caching으로 prefix가 hit한 input 토큰 합계.
        # primary/fallback 각자의 캐시에서 누적됨 (모델 구분 없이 합산 모니터링).
        self._token_usage = {"input": 0, "output": 0, "cached": 0, "calls": 0,
                             "fallback_calls": 0, "rate_limited": 0}
        # 레이트리밋 상태: monotonic 시각까지 AI 호출 스킵 + 연속 429 카운트.
        self._rate_limited_until = 0.0
        self._consecutive_429 = 0
        # AI 다운 감지: 연속 호출 실패(timeout/429/에러) 카운트. 성공 시 0.
        self._consecutive_failures = 0
        # 결제 크레딧 소진 상태(429 billing 메시지). 성공 시 해제. core가 알림.
        self._billing_depleted = False
        # 로컬 계측: RPM(최근 60s 요청 monotonic 타임스탬프) + RPD(태평양 일당).
        self._call_times: deque = deque()
        self._rpd_count = 0
        self._rpd_day: Optional[str] = None
        self._rpm_limit = self._RPM_LIMIT_DEFAULT
        self._rpd_limit = self._RPD_LIMIT_DEFAULT
        self._token_usage["throttled"] = 0

        if not api_key or api_key == "YOUR_GEMINI_API_KEY":
            return
        try:
            from google import genai
            from google.genai import types
            self.client = genai.Client(api_key=api_key)
            self._types = types
            logger.info("TieredAI: primary=%s fallback=%s", self.model, self._fallback_model)
            log_event(logger, "ai_routing_table", routes={
                task: info["models"] for task, info in self.router.describe().items()})
        except ImportError:
            logger.warning("google-genai not installed")

    @property
    def available(self) -> bool:
        return self.client is not None

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # COMPRESSION HELPERS — 정보를 줄이는 게 아니라 표현을 줄임
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @staticmethod
    def format_candles_compact(df: pd.DataFrame, n: int) -> str:
        """OHLC를 실제 숫자로 주되 한 줄 포맷. AI가 패턴 직접 판독."""
        if df is None or df.empty:
            return "N/A"
        recent = df.tail(n)
        lines = []
        for i, (_, r) in enumerate(recent.iterrows()):
            d = "+" if r["Close"] >= r["Open"] else "-"
            body = abs(r["Close"] - r["Open"])
            wick_up = r["High"] - max(r["Open"], r["Close"])
            wick_dn = min(r["Open"], r["Close"]) - r["Low"]
            lines.append(f"{r['Open']:.1f}/{r['High']:.1f}/{r['Low']:.1f}/{r['Close']:.1f}"
                         f"({d}b{body:.1f} u{wick_up:.1f} d{wick_dn:.1f}) v{r['Volume']:.0f}")
        return " | ".join(lines)

    @staticmethod
    def format_candles_summary(df: pd.DataFrame, n: int) -> str:
        """Tier 1용 초압축: 방향+몸통+거래량만."""
        if df is None or df.empty:
            return "N/A"
        recent = df.tail(n)
        parts = []
        for _, r in recent.iterrows():
            d = "+" if r["Close"] >= r["Open"] else "-"
            parts.append(d)
        vol_last = recent["Volume"].iloc[-1]
        vol_avg = recent["Volume"].iloc[:-1].mean() if len(recent) > 1 else vol_last
        vol_tag = "H" if vol_last > vol_avg * 1.3 else "L" if vol_last < vol_avg * 0.7 else "N"
        rng = f"{recent['Low'].min():.0f}-{recent['High'].max():.0f}"
        return f"{''.join(parts)} vol:{vol_tag} rng:{rng} last:{recent['Close'].iloc[-1]:.1f}"

    @staticmethod
    def format_news(news_ctx: dict, max_headlines: int = 3) -> str:
        if not news_ctx:
            return "news:N/A"
        parts = []
        for h in news_ctx.get("news_headlines", [])[:max_headlines]:
            s = h.get("sentiment", "?")[0]
            m = h.get("minutes_ago", 0)
            summary = h.get("summary", "")
            text = h['headline'][:50]
            if summary:
                text += f" — {summary[:60]}"
            parts.append(f"[{s}]{m}m:{text}")
        bias = news_ctx.get("news_bias", "MIX")
        fg = news_ctx.get("fear_greed")
        fg_str = f" F&G:{fg:.0f}" if fg else ""
        vix = news_ctx.get("vix")
        vc = news_ctx.get("vix_change_pct")
        vix_str = f" VIX:{vix:.1f}({vc:+.1f}%)" if vix and vc else (f" VIX:{vix:.1f}" if vix else "")
        ev = news_ctx.get("upcoming_economic_events", [])
        ev_str = ""
        if ev:
            e = ev[0]
            # actual이 있으면 서프라이즈 계산
            actual = e.get("actual")
            forecast = e.get("forecast")
            surprise = ""
            if actual and forecast:
                try:
                    a_val = float(actual.replace("%", "").replace("K", "").replace("M", ""))
                    f_val = float(forecast.replace("%", "").replace("K", "").replace("M", ""))
                    diff = a_val - f_val
                    surprise = f",SURPRISE:{diff:+.1f}"
                except (ValueError, TypeError):
                    surprise = f",act:{actual}"
            ev_str = f" NEXT:{e['name']}({e.get('minutes_until',0)}m,fcst:{forecast or '?'}{surprise})"

        # 최근 발표된 이벤트 (actual 있는 것)
        released = news_ctx.get("recently_released", [])
        rel_str = ""
        if released:
            r = released[0]
            rel_str = f" JUST_RELEASED:{r.get('name','')}(act:{r.get('actual','?')} vs fcst:{r.get('forecast','?')} ={r.get('surprise','?')})"

        # 라이브 이벤트 모드
        live = news_ctx.get("live_event", "")
        live_str = f" LIVE_EVENT:{live}(polling 10s)" if live else ""

        base = f"bias:{bias}{fg_str}{vix_str}{ev_str}{rel_str}{live_str}"
        return f"{base} | " + " | ".join(parts) if parts else f"{base} quiet"

    @staticmethod
    def format_indicators(ind, sym: str) -> str:
        ema = "bull" if ind.ema_stack_bullish else "bear" if ind.ema_stack_bearish else "mix"
        vwap = f"{ind.vwap_dev:+.1f}ATR"
        bb = "aboveBB" if ind.current_price > ind.bb_upper else "belowBB" if ind.current_price < ind.bb_lower else "inBB"
        di = "+DI>-DI" if ind.plus_di > ind.minus_di else "-DI>+DI"
        crash = " CRASH!" if ind.is_crashing else ""
        soar = " SOAR!" if ind.is_soaring else ""
        # 거래량: ETF 프록시가 있으면 우선 사용 (선물 거래량보다 신뢰도 높음)
        if ind.volume_quality == "HIGH":
            vol_str = f"ETF_Vol:{ind.etf_rvol:.1f}x"
        else:
            vol_str = f"Vol:{ind.rvol_5m:.1f}x(est)"
        # 추세 위치: 오늘 고저 대비 현재가 위치 (0%=저점, 100%=고점)
        day_range = ind.day_high - ind.day_low
        if day_range > 0:
            day_pos = (ind.current_price - ind.day_low) / day_range * 100
            day_pos_str = f" DayPos:{day_pos:.0f}%"
        else:
            day_pos_str = ""

        # 변동성 상태: 오늘 범위 대비 현재 ATR
        # day_range가 크면 "이미 큰 움직임 발생", ATR이 작으면 "지금은 조용"
        if ind.atr_daily > 0 and day_range > 0:
            used_range_pct = day_range / ind.atr_daily * 100  # 오늘 얼마나 움직였나
            vol_state = (f" VolUsed:{used_range_pct:.0f}%"
                         f"{'(exhausted)' if used_range_pct > 80 else '(room)' if used_range_pct < 40 else ''}")
        else:
            vol_state = ""

        # 변동성 레짐(Stream3): 저변동=추세추종 우세, 고변동=평균회귀 우세/추세 불안정.
        ap = getattr(ind, "atr_pct", 0.5)
        if ap >= 0.66:
            vol_regime = f" VolRegime:HIGH({ap:.0%}·회귀우세·추세불안정)"
        elif ap < 0.33:
            vol_regime = f" VolRegime:LOW({ap:.0%}·추세추종우세)"
        else:
            vol_regime = f" VolRegime:MID({ap:.0%})"

        # 일일 변동률: 추세 필터 임계값(±3%) 근접 여부를 AI도 알아야 함.
        # |∆| ≥ 1% 일 때만 표시 (잡음 방지).
        dch_str = ""
        if abs(ind.daily_change_pct) >= 0.01:
            dch_str = f" DChg:{ind.daily_change_pct*100:+.1f}%"
            if abs(ind.daily_change_pct) >= 0.03:
                dch_str += "(BIG)"

        return (f"{sym}:{ind.current_price:.1f} ADX:{ind.adx:.0f}({di}) MFI:{ind.mfi:.0f} "
                f"RSI:{ind.rsi:.0f} EMA:{ema} VWAP:{vwap} {bb} "
                f"{vol_str} DayH:{ind.day_high:.0f} DayL:{ind.day_low:.0f}"
                f"{day_pos_str}{vol_state}{vol_regime}{dch_str}{crash}{soar}")

    @staticmethod
    def format_position(pos) -> str:
        if not pos.is_active():
            return "flat"
        side = "LONG" if pos.is_long() else "SHORT"
        cr = pos.current_r(pos.high_water if pos.is_long() else pos.low_water)
        return (f"{side}@{pos.entry:.1f} now_R:{cr:.2f} maxR:{pos.max_r:.2f} "
                f"TP:{pos.tp:.1f} SL:{pos.soft_sl:.1f} hardSL:{pos.hard_sl:.1f}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TIER 1: STANDARD SCAN (~600 tokens) — 고정룰 대체
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    SYSTEM_ROLE = (
        "You are a futures day trader. Goal: asymmetric R (win > loss size), but ALSO trade the plan.\n\n"

        "FEEDBACK-FIRST (READ THESE BEFORE ANYTHING ELSE):\n"
        "- [WARNING] lines = your own losing streak in that asset/direction. You must respect them. "
        "If you see a WARNING for SHORT and still want to SHORT, you need an EXCEPTIONAL setup.\n"
        "- [plan_XXX] = today's plan built at market open. Your entries must match an active scenario.\n"
        "  Entering against the plan without matching a scenario will be blocked by the system.\n"
        "- [shadow_24h] = how your WAIT/ENTRY verdicts played out. If it shows 'too cautious, you keep "
        "missing real moves' → raise your confidence in high-conviction setups. If 'entries often wrong-way' "
        "→ tighten criteria. This is your own track record, not opinion.\n"
        "- [self_stats] = win rate by setup. If AI_SHORT has lost many trades, SHORT signals need more proof.\n\n"

        "TRADE THE PLAN, NOT THE TICK:\n"
        "- Today's plan has scenarios with triggers and invalidation levels.\n"
        "- Only enter when a scenario's trigger condition is actually met.\n"
        "- 'Price looks overbought' is NOT a trigger unless today's plan includes a mean-reversion scenario.\n"
        "- If no scenario matches current conditions, the answer is WAIT.\n\n"

        "DEPLETED / STALE PLAN — FREEFORM MODE (mandatory):\n"
        "When [today_plan] shows status [DEPLETED] (all scenarios dead/missed) or [STALE]\n"
        "(price drifted from plan reference), the plan is DEAD. The trigger-based reasoning\n"
        "ABOVE is SUSPENDED. You must shift to freeform judgment.\n"
        "- DO NOT cite 'plan trigger missing', 'no scenario matches', '계획 만료' as WAIT reason.\n"
        "  Those are non-reasons in freeform mode. The system already knows.\n"
        "- DO NOT WAIT just because 'VolUsed exhausted' — exhausted volatility means the move\n"
        "  HAPPENED, the structure is now different, and you should be reading the new structure.\n"
        "- DO NOT WAIT just because '추격은 위험' / '반등 신호 부재' — that's a vague feeling,\n"
        "  not a structural read. Either name a specific level/structure that says WAIT or enter.\n"
        "- DO trade off CURRENT structure: day_high/day_low, EMA stack, VWAP relation,\n"
        "  prior session levels, ongoing news catalyst.\n"
        "- WAIT in freeform mode is allowed ONLY with a SPECIFIC structural reason like\n"
        "  'price at 5m EMA21 from below, waiting for either reclaim or rejection' — not generic.\n"
        "- Past failure (2026-05-07/08): CL plan [SHORT@103] but cur 95, day_low 88. Plan is\n"
        "  DEPLETED. AI kept replying WAIT with 'trigger not met / 변동성 소진' for 12+ hours\n"
        "  while CL had a -8% trend day. That was a freeform-trade-the-trend day, missed entirely.\n"
        "- The system already validated direction via PlanMatcher (DEPLETED passes). Your job:\n"
        "  identify the real setup NOW, or name a precise structural level you're waiting for.\n\n"

        "CORE PRINCIPLE — ASYMMETRIC RISK:\n"
        "- Every trade must have potential reward > 2x the risk.\n"
        "- If you can't see where price goes 2R before -1R, WAIT.\n"
        "- Being wrong is fine. Being wrong AND losing big is not.\n\n"

        "MARKET REALITY:\n"
        "- Indicators can be manufactured. Don't chase chart patterns in isolation.\n"
        "- Good news + price drops = they're selling to you. Bad news + price rises = they're buying.\n"
        "- [news_reaction] mode tells you what's actually happening, not what should happen.\n"
        "- rumor_mode:ACTIVE → wait it out, new entries blocked.\n\n"

        "ASSET-SPECIFIC MACRO (do NOT conflate — past failure: 2026-05-06 CL crashed -7%, "
        "AI went LONG 4 times calling it 'relief rally' because stocks were up):\n"
        "- Geopolitical risk EASING (Iran deal, Mideast ceasefire, etc):\n"
        "    * MNQ/stocks: BULLISH (risk-on, relief rally)\n"
        "    * CL/oil: BEARISH (supply fear unwinds → price drops). Going LONG CL on this\n"
        "      narrative is WRONG. The same headline pushes the two assets opposite directions.\n"
        "- Geopolitical risk ESCALATING (strikes, supply disruption):\n"
        "    * MNQ/stocks: BEARISH (risk-off)\n"
        "    * CL/oil: BULLISH (supply premium re-prices)\n"
        "- Strong USD / hawkish Fed: bearish for both stocks (mild) and oil (mechanical).\n"
        "- 'Risk-on rally' alone is NOT a reason to long oil. Check oil's own driver (supply, OPEC,\n"
        "  inventory, geopolitics) — not the SPX/NQ tape.\n"
        "- Gold (GC / bullion / XAU, safe-haven asset):\n"
        "    * Real yields drive GC inversely. Fed dovish / rate cuts → real yields ↓ → GC ↑.\n"
        "      Fed hawkish / rate hikes → real yields ↑ → GC ↓.\n"
        "    * USD inverse (≈ -0.8 with DXY). Strong USD → GC ↓; weak USD → GC ↑.\n"
        "      DXY is the single best 1-bar predictor for GC direction.\n"
        "    * Risk-off hedge: equity crash → GC ↑ (portfolio hedging). Equity melt-up → GC ↓.\n"
        "    * Inflation hedge: high CPI / break-evens → GC ↑.\n"
        "    * Geopolitical escalation → GC ↑ (safe-haven demand, NOT supply-driven like CL).\n"
        "    * Structural bid from central bank reserve accumulation (China, Turkey, India).\n"
        "- TRIANGLE RELATIONSHIPS (MNQ ↔ CL ↔ GC) — respect or your trades contradict each other:\n"
        "    * Risk-off shock: MNQ ↓, GC ↑. Going LONG both in same shock is contradictory.\n"
        "    * Strong USD / hawk Fed: CL ↓ AND GC ↓ together (both USD-denominated commodities).\n"
        "    * Geopolitical escalation: CL ↑ (supply) AND GC ↑ (safe haven), MNQ ↓ (risk-off).\n"
        "    * Inflation surprise high: GC ↑, MNQ ↓ (rate fear). CL effect mixed.\n"
        "    * Use [corr] real-time correlations to validate — if numbers contradict the narrative,\n"
        "      trust the tape (current correlation), not the textbook story.\n"
        "- If [market] daily_change shows asset already moved >3% one direction (>1.5% for GC), treat\n"
        "  counter-trend entries as exceptional (system blocks them at the per-asset threshold anyway).\n\n"

        "CONFIDENCE — applies only when action=LONG/SHORT. Real hurdle is 55-85%\n"
        "after penalties/bonuses; do NOT self-clamp below 60 when a real setup exists:\n"
        "- 60-67: weak but directional, worth flagging for T2 if signals align\n"
        "- 68-74: setup exists, passes [WARNING]s\n"
        "- 75-83: setup + plan/structure match, multiple signals confirm\n"
        "- 84-92: primary [today_plan] scenario hit, strong confluence\n"
        "- 93-100: exceptional, news + technical + plan all aligned\n"
        "Output as float (63.4, 69.3, 74.8, 83.2), not clustered integers. Integer clustering\n"
        "(52/62/75/85) reveals you are guessing — vary by actual signal strength.\n"
        "For action=WAIT, confidence is irrelevant. Focus on whether a LONG/SHORT is actionable.\n\n"

        "EXIT:\n"
        "- Once in position, give it at least 8 minutes to prove or disprove itself.\n"
        "  The system enforces an EXIT cooldown — don't flip on the first wobble.\n"
        "- When a position clearly moves against the invalidation level, exit.\n"
        "- When a position reaches 1R+ profit, consider letting it run past target.\n\n"

        "VOLATILITY AWARENESS:\n"
        "- VolUsed>80%(exhausted): big move done, likely sideways. Lower your confidence.\n"
        "- VolUsed<40%(room): day is young, big moves still possible.\n\n"

        "NEWS NOVELTY:\n"
        "- [known_topics] = topics already in today's market. Headlines repeating these are noise.\n"
        "- React only to NEW information. [is_unverified]=true → treat as rumor, freeze entries.\n\n"

        "CONTEXT:\n"
        "- Correlations describe NOW, not rules. Only NVDA/AAPL/MSFT/GOOGL/AMZN/META/TSLA move NQ."
    )

    async def standard_scan(self, sym: str, indicators, regime,
                            news_ctx: dict, corr: str,
                            memory_block: str,
                            df_5m, df_1m, pos,
                            consecutive_waits: int = 0,
                            price_since_first_wait: float = 0,
                            recent_reasons: list = None) -> dict:
        if not self.available:
            return {"action": "WAIT", "confidence": 0, "reason": "offline", "escalate": False}

        ind_str = self.format_indicators(indicators, sym)
        news_str = self.format_news(news_ctx, max_headlines=3)
        c5m = self.format_candles_summary(df_5m, 8)
        c1m = self.format_candles_summary(df_1m, 6)
        pos_str = self.format_position(pos)

        # 최근 판단 이력 + 연속 관망 피드백
        context_feedback = ""
        if recent_reasons:
            reason_lines = " → ".join(f'"{r}"' for r in recent_reasons[-3:])
            context_feedback = f"\n[your_recent_calls] {reason_lines}"
            if consecutive_waits >= 3:
                context_feedback += (f"\n[status] WAIT x{consecutive_waits}, "
                                    f"price Δ{price_since_first_wait:+.1f}pt. "
                                    f"If you previously set an entry condition, "
                                    f"CHECK if it is NOW met. Do not keep raising the target.")

        prompt = f"""[market] {ind_str}
[corr] {corr}
[5m:8] {c5m}
[1m:6] {c1m}
[news] {news_str}
[regime] {regime.description[:50]} vix:{regime.vix} min_conf:{regime.required_confidence:.0%}
[pos] {pos_str}
{memory_block}
[warnings] {'; '.join(regime.warnings[:2]) if regime.warnings else 'none'}{context_feedback}

Quick: any opportunity? If in position, exit? escalate=true if you want more data.
If LONG/SHORT worth entering: conf 60-92 (primary plan match + signals = higher).
Output conf as FLOAT, varied across decimal positions — DO NOT keep ending at .4 or .8.
Pick the value that genuinely reflects this signal's strength, not a familiar template.
If the summary above is not enough, look it up with `get_recent_candles` or
`get_position_state` (at most once each). Finish by calling `submit_scan_decision`."""

        session = ToolSession(
            submit=ai_tools.SUBMIT_SCAN_DECISION,
            read_tools=(ai_tools.GET_RECENT_CANDLES, ai_tools.GET_POSITION_STATE),
            context=ToolContext(symbol=sym, df_1m=df_1m, df_5m=df_5m,
                                news_ctx=news_ctx, position=pos),
            max_turns=3)
        return await self._call(prompt, {"action": "WAIT", "confidence": 0, "reason": "timeout", "escalate": False},
                                temperature=0.3, system_instruction=self.SYSTEM_ROLE,
                                task=AITask.TIER1_SCAN, tools=session)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TIER 2: ELEVATED ANALYSIS (~2000 tokens)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    async def elevated_analysis(self, sym: str, indicators, regime,
                                pos, news_ctx: dict, social_ctx: dict,
                                memory_block: str,
                                df_5m, df_1m, corr: str) -> dict:
        """
        Full analysis with hierarchical memory (L1+L3), correlation, macro, self-stats.
        memory_block from context.format_context_block(tier=2).
        """
        if not self.available:
            return {"action": "WAIT", "confidence": 0, "reason": "offline",
                    "tp_r": 1.2, "invalidation": ""}

        ind_str = self.format_indicators(indicators, sym)
        news_str = self.format_news(news_ctx, max_headlines=6)
        c5m = self.format_candles_compact(df_5m, 12)
        c1m = self.format_candles_compact(df_1m, 10)
        pos_str = self.format_position(pos)

        social_str = "N/A"
        if social_ctx:
            sb = social_ctx.get("social_sentiment", "N")
            ab = social_ctx.get("nasdaq_bias" if "NQ" in sym or "MNQ" in sym else "oil_bias", "N")
            top = social_ctx.get("top_signals", [])
            top_str = " | ".join(f"{s['content'][:30]}({s['sentiment'][0]})" for s in top[:2])
            # 리테일 컨센서스 (역지표) + 애널리스트 의견 (참고)
            retail = social_ctx.get("retail_consensus", [])
            analyst = social_ctx.get("analyst_views", [])
            social_str = f"{sb}(asset:{ab}) {top_str}"
            if retail:
                social_str += f" retail:{' | '.join(r[:40] for r in retail[:1])}"
            if analyst:
                social_str += f" analyst:{' | '.join(a[:40] for a in analyst[:1])}"

        prompt = f"""Elevated analysis. Use ALL context including memory, correlations, macro state.

[market] {ind_str}
[corr_prices] {corr}
[5m(12)] {c5m}
[1m(10)] {c1m}
[news] {news_str}
[social] {social_str}
[regime] {regime.description} vix:{regime.vix} conf_scale:{regime.confidence_multiplier:.2f} sl_mult:{regime.sl_multiplier:.1f}
[pos] {pos_str}
{memory_block}
[warnings] {'; '.join(regime.warnings[:3]) if regime.warnings else 'none'}

CRITICAL CHECK:
1. Correlations describe current regime (risk-on/off, liquidity, fear). Not anomalies.
2. [similar_past] shows how market reacted before in similar setup. Learn from it.
3. [recent_cases]/[self_stats] = YOUR real outcomes here. [calibration] = your ACTUAL
   directional hit-rate in THIS asset/direction/session. Your stated confidence has been
   historically uninformative (you cluster near ~72% regardless). If [calibration] shows
   this context loses, you MUST give a specific, concrete reason THIS setup differs from
   those losses — a vague "this time is different" is not acceptable; otherwise WAIT.
4. [macro] geopolitical stage affects how news is interpreted.
5. [patterns] are validated lessons from past weeks.

If you see a setup worth entering, output LONG/SHORT with conf 60-92.
Output confidence as FLOAT, varied across decimal positions — DO NOT keep ending at .4 or .8.
The value should genuinely reflect this signal's strength, not a familiar template.
You may look up more data first (`get_recent_candles`, `get_news_headlines`,
`get_position_state`, `recall_similar_events`, `recall_validated_patterns`) — only what
you actually need. Finish by calling `submit_trade_decision` (tp_r 1.0-2.5)."""

        session = ToolSession(
            submit=ai_tools.SUBMIT_TRADE_DECISION,
            read_tools=ai_tools.MARKET_READ_TOOLS,
            context=ToolContext(symbol=sym, df_1m=df_1m, df_5m=df_5m,
                                news_ctx=news_ctx, position=pos))
        result = await self._call(prompt,
                                  {"action": "WAIT", "confidence": 0, "reason": "timeout",
                                   "tp_r": 1.2, "invalidation": ""},
                                  max_tokens=500,
                                  temperature=0.3,
                                  system_instruction=self.SYSTEM_ROLE,
                                  task=AITask.TIER2_ANALYSIS, tools=session)
        # Float 유지 (integer clamp하면 66.7→66, 군집 재현됨)
        try:
            result["confidence"] = max(0.0, min(100.0, float(result.get("confidence", 0))))
        except (TypeError, ValueError):
            result["confidence"] = 0.0
        result["tp_r"] = max(0.8, min(2.5, float(result.get("tp_r", 1.2))))
        return result

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # EXIT CHECK (for profitable positions) ~400 tokens
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    async def exit_check(self, sym: str, pos, indicators,
                         news_str: str, c1m_summary: str, session: str) -> dict:
        if not self.available:
            return {"action": "HOLD", "reason": "offline"}

        side = "LONG" if pos.is_long() else "SHORT"
        cr = pos.current_r(indicators.current_price)

        prompt = f"""{sym} {side}@{pos.entry:.1f} now:{indicators.current_price:.1f} R:{cr:.2f} maxR:{pos.max_r:.2f}
TP:{pos.tp:.1f} SL:{pos.soft_sl:.1f}
ADX:{indicators.adx:.0f} MFI:{indicators.mfi:.0f} RSI:{indicators.rsi:.0f}
wick:{'upper_rej' if indicators.is_upper_rejection_1m else 'lower_rej' if indicators.is_lower_rejection_1m else 'clean'}
1m:{c1m_summary}
news:{news_str}
{session}

Profitable position. Hold for more or exit now? Consider momentum, wick quality, news risk.
Answer by calling `submit_exit_decision`."""

        return await self._call(prompt, {"action": "HOLD", "reason": "timeout"},
                                task=AITask.EXIT_CHECK,
                                tools=ToolSession(submit=ai_tools.SUBMIT_EXIT_DECISION,
                                                  max_turns=2))

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # HOURLY NARRATIVE CHECK (~1500 tokens)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    async def classify_news_sentiment_batch(self, headlines: list) -> list:
        """
        고임팩트 헤드라인 N개를 한 번의 호출로 맥락 기반 sentiment 분류.
        반환: 입력 순서와 동일 길이의 [BULLISH|BEARISH|NEUTRAL]. (사전 분류 override용)
        """
        n = len(headlines)
        if not self.available or n == 0:
            return ["NEUTRAL"] * n
        numbered = "\n".join(f"{i+1}. {str(h)[:160]}" for i, h in enumerate(headlines))
        prompt = (
            "Classify each financial news headline's sentiment for US equity index (NQ/Nasdaq).\n"
            "Use context: 'lower inflation'/'rate cut' = BULLISH, 'rate hike'/'rout'/'selloff' = BEARISH.\n"
            f"{numbered}\n\n"
            f"Answer by calling `submit_news_sentiments` with exactly {n} items, same order, "
            "each one of BULLISH/BEARISH/NEUTRAL."
        )
        fb = {"sentiments": ["NEUTRAL"] * n}

        def _count_matches(parsed) -> Optional[str]:
            got = len(parsed.sentiments)
            return None if got == n else (
                f"`sentiments` has {got} items but there are {n} headlines; "
                f"return exactly {n} labels in input order.")

        res = await self._call(prompt, fb, max_tokens=200,
                               task=AITask.NEWS_CLASSIFICATION,
                               tools=ToolSession(submit=ai_tools.SUBMIT_NEWS_SENTIMENTS,
                                                 extra_check=_count_matches, max_turns=3))
        out = res.get("sentiments") or []
        norm = []
        for i in range(n):
            v = str(out[i]).upper() if i < len(out) else "NEUTRAL"
            norm.append(v if v in ("BULLISH", "BEARISH", "NEUTRAL") else "NEUTRAL")
        return norm

    async def narrative_check(self, current_narrative: str, current_attention: str,
                              news_ctx: dict, corr: str, session: str,
                              recent_trades_summary: str,
                              current_topics: str = "", price_summary: str = "") -> dict:
        if not self.available:
            return {"narrative": current_narrative, "attention": current_attention,
                    "topics": current_topics, "changed": False}

        news_str = self.format_news(news_ctx, max_headlines=8)

        prompt = f"""Market narrative + topic check (hourly).

[current narrative] {current_narrative}
[current attention] {current_attention}
[known topics today] {current_topics if current_topics else 'none yet'}
[correlated assets] {corr}
[PRICE ACTION TODAY] {price_summary if price_summary else 'n/a'}
[news now] {news_str}
[session] {session}
[trades] {recent_trades_summary[:150]}

CRITICAL: The narrative MUST be consistent with [PRICE ACTION TODAY]. If an index is
down sharply (e.g. MNQ <= -2%), the narrative must describe risk-off / selling pressure,
NOT "AI momentum supporting the market". Never contradict the actual price move — price
action overrides stale news themes.

Tasks:
1. Has narrative changed? Update if yes.
2. Update attention (what to watch).
3. TOPICS: Summarize today's key market topics so far in 1 line.
   Example: "iran ceasefire / trump tariff 25% on China / NVDA earnings beat / oil inventory drawdown"
   Only include topics that actually affected or could affect NQ/CL.
   This list will be shown to you next cycle so you can judge if new headlines are truly NEW or just repeats.

Answer by calling `submit_narrative_update`."""

        return await self._call(prompt,
                                {"narrative": current_narrative, "attention": current_attention,
                                 "topics": current_topics, "changed": False},
                                max_tokens=800,
                                task=AITask.NARRATIVE,
                                tools=ToolSession(submit=ai_tools.SUBMIT_NARRATIVE_UPDATE,
                                                  max_turns=3))

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # DAILY REVIEW (~5000 tokens)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    async def daily_review(self, trades: list, news_summary: str,
                           price_summary: str, narrative: str) -> dict:
        if not self.available:
            return {"narrative": narrative, "attention": "default",
                    "lessons": "offline", "self_review": ""}

        trade_lines = []
        for t in trades[-10:]:
            pnl = t.get("pnl", 0)
            trade_lines.append(
                f"  {t.get('action','')}@{t.get('price',0):.0f} pnl:{pnl:+.0f} "
                f"\"{t.get('reason','')[:50]}\"")
        trades_str = "\n".join(trade_lines) if trade_lines else "  No trades today"

        prompt = f"""End-of-day trading review. Be brutally honest about what worked and what didn't.

[today's trades]
{trades_str}

[market summary] {price_summary}
[news today] {news_summary}
[current narrative] {narrative[:200]}

Write a compact journal entry and submit it by calling `submit_daily_review`."""

        return await self._call(prompt,
                                {"narrative": narrative, "attention": "default",
                                 "lessons": "review failed", "self_review": ""},
                                max_tokens=2000,
                                task=AITask.DAILY_REVIEW,
                                tools=ToolSession(submit=ai_tools.SUBMIT_DAILY_REVIEW,
                                                  max_turns=3))

    def get_usage(self) -> dict:
        """오늘의 누적 토큰 사용량."""
        return dict(self._token_usage)

    def get_usage_summary(self) -> str:
        u = self._token_usage
        cache_hit_pct = (u["cached"] / u["input"] * 100) if u["input"] else 0.0
        rl = u.get("rate_limited", 0)
        rl_str = f" rate_limited:{rl}" if rl else ""
        thr = u.get("throttled", 0)
        thr_str = f" throttled:{thr}" if thr else ""
        cooling = max(0.0, self._rate_limited_until - time.monotonic())
        cd_str = f" cooldown:{cooling:.0f}s" if cooling > 0 else ""
        self._roll_rpd()
        rate_str = f" rpm:{self._current_rpm()}/{self._rpm_limit} rpd:{self._rpd_count}/{self._rpd_limit}"
        return (f"calls:{u['calls']} fallback:{u['fallback_calls']} "
                f"in:{u['input']:,} cached:{u['cached']:,}({cache_hit_pct:.0f}%) "
                f"out:{u['output']:,}{rate_str}{rl_str}{thr_str}{cd_str}")

    @property
    def rate_limited(self) -> bool:
        """현재 레이트리밋 쿨다운 중인지(외부 모니터링용)."""
        return time.monotonic() < self._rate_limited_until

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    @property
    def ai_down(self) -> bool:
        """AI 의사결정 레이어가 사실상 다운(레이트리밋 쿨다운 중이거나 연속 3회+ 실패).
        core가 이걸 보고 기계적 폴백 진입을 활성화."""
        return self.rate_limited or self._consecutive_failures >= 3

    @property
    def billing_depleted(self) -> bool:
        """선불 크레딧 소진 상태. core가 큰소리 알림 + 사용자 충전 유도."""
        return self._billing_depleted

    # ── 로컬 RPM/RPD 계측 + 선제 스로틀 ───────────────────
    def set_rate_limits(self, rpm: Optional[int] = None, rpd: Optional[int] = None) -> None:
        """프로젝트/등급에 맞춰 한도 조정(429 로그의 실제 한도로 맞추면 정밀해짐)."""
        if rpm is not None:
            self._rpm_limit = int(rpm)
        if rpd is not None:
            self._rpd_limit = int(rpd)

    def _roll_rpd(self) -> None:
        """태평양 날짜가 바뀌면 일당 카운터 리셋."""
        try:
            day = datetime.now(_PACIFIC).strftime("%Y-%m-%d")
        except Exception:
            return
        if day != self._rpd_day:
            self._rpd_day = day
            self._rpd_count = 0

    def _current_rpm(self) -> int:
        """최근 60초 실제 요청 수(만료 타임스탬프 정리 후)."""
        cutoff = time.monotonic() - 60.0
        while self._call_times and self._call_times[0] < cutoff:
            self._call_times.popleft()
        return len(self._call_times)

    def _record_request(self) -> None:
        """실제 generate_content 요청 1건 계측(primary·fallback 각각 호출)."""
        self._call_times.append(time.monotonic())
        self._rpd_count += 1

    def get_rate_status(self) -> dict:
        """현재 로컬 계측 RPM/RPD + 한도 (모니터링용)."""
        return {
            "rpm": self._current_rpm(), "rpm_limit": self._rpm_limit,
            "rpd": self._rpd_count, "rpd_limit": self._rpd_limit,
            "rpd_day": self._rpd_day,
        }

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    async def _call(self, prompt: str, fallback: dict, max_tokens: int = 300,
                    temperature: float = 0.1,
                    system_instruction: Optional[str] = None,
                    task: Optional[AITask] = None,
                    tools: Optional[ToolSession] = None) -> dict:
        """
        LLM 호출 1건 = `ai.call` 스팬 1개 + 구조화 로그 `ai_call` 1줄.

        task : 작업 종류 → 모델 라우팅(engine/ai/routing.py)과 관측 태그에 사용.
        tools: ToolSession 을 주면 function calling 으로 실행(스키마 검증 + 오류 시
               모델에 교정 안내 후 재시도). None 이면 JSON 응답 모드.
        어떤 실패에도 예외 대신 `fallback` dict 를 반환한다(매매 루프 보호).
        """
        task_name = task.value if task is not None else "unspecified"
        started = time.monotonic()
        meta: dict = {}
        with span("ai.call", **{"ai.task": task_name,
                                "ai.tool_mode": tools is not None}) as sp:
            result = await self._call_inner(
                redact(prompt), fallback, max_tokens, temperature,
                system_instruction, task, tools, meta)
            outcome = "default" if result is fallback else "ok"
            latency_ms = round((time.monotonic() - started) * 1000, 1)
            fields = {
                "task": task_name, "model": meta.get("model"), "outcome": outcome,
                "fallback_model_used": meta.get("fallback_model_used", False),
                "latency_ms": latency_ms,
                "tool_calls": list(tools.calls) if tools is not None else [],
                "validation_errors": tools.validation_errors if tools is not None else 0,
                "skip_reason": meta.get("skip_reason"),
            }
            if isinstance(result, dict):
                # 의도(intent) 기록 — 이후 ShadowTracker 가 같은 trace_id 로 결과를 붙인다.
                fields["action"] = result.get("action")
                fields["confidence"] = result.get("confidence")
            set_attributes(sp, **{f"ai.{k}": v for k, v in fields.items()})
            log_event(logger, "ai_call",
                      level=logging.INFO if outcome == "ok" else logging.WARNING,
                      **{k: v for k, v in fields.items() if v is not None})
            return result

    def _model_plan(self, task: Optional[AITask]) -> list:
        """이 호출에 시도할 모델 순서. task 가 있으면 라우팅 표를 따른다."""
        router = getattr(self, "router", None)
        if task is not None and router is not None:
            return router.plan_for(task)
        return [self.model, self._fallback_model]

    def _add_usage(self, response, prompt: str, text: str) -> None:
        usage = getattr(response, "usage_metadata", None)
        if usage:
            self._token_usage["input"] += getattr(usage, "prompt_token_count", 0) or 0
            self._token_usage["output"] += getattr(usage, "candidates_token_count", 0) or 0
            cached = getattr(usage, "cached_content_token_count", 0) or 0
            self._token_usage["cached"] += int(cached)
        else:
            self._token_usage["input"] += len(prompt) // 4
            self._token_usage["output"] += len(text) // 4

    async def _tool_exchange(self, model: str, prompt: str, cfg_kwargs: dict,
                             session: ToolSession) -> dict:
        """
        Function-calling 루프. 모델이 submit 도구를 유효한 인자로 호출할 때까지:
          모델 응답 → 도구 호출 검증/실행 → 결과(또는 교정 안내)를 function response 로 회신.
        마지막 턴에는 submit 도구만 허용해 종료를 강제한다.
        유효한 제출이 끝내 없으면 ToolLoopError (→ 호출부에서 다음 모델/기본값 처리).
        """
        types = self._types
        session.reset()
        declarations = [types.FunctionDeclaration(**d) for d in session.declarations()]
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]

        for turn in range(session.max_turns):
            final_turn = turn >= session.max_turns - 1
            config = types.GenerateContentConfig(
                **cfg_kwargs,
                tools=[types.Tool(function_declarations=declarations)],
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode="ANY",
                        allowed_function_names=session.allowed_names(final_turn))),
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )
            if turn > 0:
                self._record_request()   # 추가 왕복도 RPM/RPD 계측
            response = await asyncio.wait_for(
                self.client.aio.models.generate_content(
                    model=model, contents=contents, config=config),
                timeout=60.0)
            self._add_usage(response, prompt if turn == 0 else "", "")

            calls = list(getattr(response, "function_calls", None) or [])
            candidates = getattr(response, "candidates", None) or []
            model_content = candidates[0].content if candidates else None
            if model_content is not None:
                contents.append(model_content)
            if not calls:
                contents.append(types.Content(role="user", parts=[types.Part.from_text(
                    text=f"You must answer by calling the `{session.submit.name}` tool.")]))
                continue

            replies = []
            for fc in calls:
                outcome = session.dispatch(fc.name, dict(fc.args or {}))
                if outcome.final:
                    return outcome.payload
                replies.append(types.Part.from_function_response(
                    name=fc.name, response=outcome.payload))
            contents.append(types.Content(role="user", parts=replies))

        raise ToolLoopError(
            f"no valid `{session.submit.name}` call within {session.max_turns} turns")

    async def _call_inner(self, prompt: str, fallback: dict, max_tokens: int,
                          temperature: float, system_instruction: Optional[str],
                          task: Optional[AITask], tools: Optional[ToolSession],
                          meta: dict) -> dict:
        # max_tokens: 기본 300은 Tier 1/2 entry 판단용. daily/weekly/monthly 리뷰는
        # 다중 필드 JSON(narrative + lessons + patterns + macro_update 등)이라
        # 300 토큰으로 잘려서 JSON parse 실패 → "compression failed" 반복 버그.
        # 호출 지점에서 넉넉히 지정.
        # temperature: 기본 0.1. entry 판단 호출은 0.3로 올려서 confidence 군집화
        # (.4 끝자리 반복) 완화. JSON 출력은 temperature 0.3에서도 안정적.
        # system_instruction: 매 호출 동일한 SYSTEM_ROLE을 분리 전달하여 implicit
        # context caching의 prefix로 인식되게 함. primary/fallback 각 모델은 자체
        # 캐시를 가지므로 fallback 시에도 (TTL 내) cache hit 가능. cached input은
        # 정가의 약 25% 비용 → 호출당 SYSTEM_ROLE 부분만큼 절감.
        cfg_kwargs = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction
        if tools is None:
            # JSON 응답 모드(도구 미사용 호출). 도구 모드에선 response_mime_type 을
            # 함께 쓸 수 없으므로 _tool_exchange 가 cfg_kwargs 로 config 를 따로 만든다.
            config = self._types.GenerateContentConfig(
                response_mime_type="application/json", **cfg_kwargs)

        # 레이트리밋 쿨다운: 직전 429로 쿨다운 중이면 API를 때리지 않고 즉시 fallback.
        # (같은 키/프로젝트 쿼터를 공유하므로 두 모델 다 막힌 상태. 호출해봤자 쿼터만
        #  더 갉아먹고 일당 리셋을 늦출 뿐.)
        if time.monotonic() < self._rate_limited_until:
            self._token_usage["rate_limited"] += 1
            meta["skip_reason"] = "rate_limit_cooldown"
            return fallback

        # 선제 스로틀: 로컬 계측이 한도×safety 도달 시 429 나기 전에 스킵.
        self._roll_rpd()
        cur_rpm = self._current_rpm()
        if (cur_rpm >= self._rpm_limit * self._THROTTLE_SAFETY
                or self._rpd_count >= self._rpd_limit * self._THROTTLE_SAFETY):
            self._token_usage["throttled"] += 1
            logger.warning(
                "AI 선제 스로틀: rpm=%d/%d rpd=%d/%d (한도 %.0f%% 도달) → 호출 스킵",
                cur_rpm, self._rpm_limit, self._rpd_count, self._rpd_limit,
                self._THROTTLE_SAFETY * 100)
            meta["skip_reason"] = "preemptive_throttle"
            return fallback

        # Try primary model first.
        # 2026-05-02 hardening: 각 호출에 60초 wait_for. google_genai 라이브러리는
        # 내부 timeout이 명시적이지 않아 네트워크 outage 시 무한 hang 가능 (05-01
        # 02:39 인시던트). 60s면 정상 응답엔 여유, outage 시 빠르게 raise.
        # primary → (capacity면 동일모델 1회 재시도) → fallback.
        plan = self._model_plan(task)
        idx = 0
        capacity_retried = False
        while idx < len(plan):
            model = plan[idx]
            is_last = (idx >= len(plan) - 1)
            next_model = plan[idx + 1] if not is_last else None
            try:
                self._record_request()   # 실제 송신 요청 계측
                if tools is not None:
                    # Function calling: 스키마 검증 + 교정 재시도 루프(usage 는 내부 계측).
                    result = await self._tool_exchange(model, prompt, cfg_kwargs, tools)
                else:
                    response = await asyncio.wait_for(
                        self.client.aio.models.generate_content(
                            model=model, contents=prompt, config=config,
                        ),
                        timeout=60.0,
                    )
                    text = response.text.strip().replace("```json", "").replace("```", "").strip()
                    result = json.loads(text)
                    self._add_usage(response, prompt, text)

                # Track usage
                self._token_usage["calls"] += 1
                if idx >= 1:
                    self._token_usage["fallback_calls"] += 1

                if idx >= 1:
                    logger.info("Fallback to %s succeeded", model)
                self._consecutive_429 = 0       # 성공 → 카운트 리셋
                self._consecutive_failures = 0
                self._billing_depleted = False
                meta["model"] = model
                meta["fallback_model_used"] = idx >= 1
                return result

            except asyncio.TimeoutError:
                if not is_last:
                    logger.warning("%s 60s timeout, trying fallback", model)
                    idx += 1
                    continue
                logger.warning("Both models timed out (60s)")
                self._consecutive_failures += 1
                return fallback
            except Exception as e:
                err_str = str(e)
                is_429 = ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                          or "quota" in err_str.lower())
                retry = _parse_retry_delay(err_str)
                quota = _parse_quota_id(err_str)
                _m = err_str.lower()
                # 결제 크레딧 소진(선불 잔액 0) — 충전 전엔 회복 불가. 별도 처리.
                is_billing = is_429 and ("credit" in _m or "billing" in _m
                                         or "prepayment" in _m or "depleted" in _m)
                # 진짜 쿼터(quotaId/"exceeded your current quota"/QuotaFailure)도 결제도
                # 아니면 서버측 용량(과부하) 429로 간주.
                is_capacity = is_429 and not is_billing and not (
                    quota is not None or "exceeded your current quota" in _m
                    or "quotafailure" in _m)

                if not is_last:
                    if is_429:
                        backoff = min(retry if retry is not None else 1.0,
                                      self._FALLBACK_BACKOFF_CAP)
                        if backoff > 0:
                            await asyncio.sleep(backoff)
                        # 서버용량 429(일시적)면 동일 모델 1회 재시도 후 fallback 전환.
                        if is_capacity and not capacity_retried:
                            capacity_retried = True
                            logger.warning("%s capacity 429 → 동일 모델 재시도", model)
                            continue   # idx 유지 = 같은 모델 재시도
                        logger.warning(
                            "Primary %s 429 (quota=%s retryDelay=%ss) → fallback %s",
                            model, quota or "?", retry, next_model)
                    elif "503" in err_str or "UNAVAILABLE" in err_str:
                        logger.warning("Primary %s unavailable(503) → fallback %s",
                                       model, next_model)
                    else:
                        logger.warning("Primary %s error: %s → fallback",
                                       model, err_str[:160])
                    idx += 1
                    continue

                # is_last: 양쪽 실패
                if is_429:
                    self._consecutive_429 += 1
                    if is_billing:
                        # 선불 크레딧 소진 — 충전 전엔 회복 안 됨. 긴 쿨다운으로
                        # 무의미한 재시도 자제. core가 billing_depleted로 알림.
                        cooldown = self._RL_BILLING_COOLDOWN
                        kind = "결제 크레딧 소진(충전 필요)"
                        self._billing_depleted = True
                    elif not is_capacity:
                        base = retry if retry is not None else self._RL_COOLDOWN_BASE
                        cooldown = min(base * min(self._consecutive_429, 8),
                                       self._RL_COOLDOWN_CAP)
                        daily = "PerDay" in err_str or "per day" in _m
                        kind = "일당쿼터(리셋까지 지속)" if daily else "분당/기타쿼터"
                    else:
                        base = retry if retry is not None else self._RL_CAPACITY_COOLDOWN
                        cooldown = min(base * min(self._consecutive_429, 4),
                                       self._RL_CAPACITY_CAP)
                        kind = "서버용량(overloaded·내 쿼터 아님)"
                    self._rate_limited_until = time.monotonic() + cooldown
                    logger.warning(
                        "AI 429 양쪽 실패 [%s] (quota=%s · retryDelay=%ss · 연속%d회) "
                        "→ %.0fs 쿨다운 동안 AI 스킵. 전체에러: %s",
                        kind, quota or "?", retry, self._consecutive_429, cooldown,
                        err_str[:500])
                else:
                    logger.warning("Both models failed (non-429): %s", err_str[:300])
                self._consecutive_failures += 1
                return fallback

        return fallback
