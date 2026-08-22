"""
Pre-filter: decides WHICH TIER of AI to call.

고정 룰을 대체하는 핵심 변경: Tier 0(완전 스킵)은 정말 아무 움직임 없을 때만.
대부분의 사이클은 최소 Tier 1(표준 스캔)으로 AI를 부름.

Tier 0 = SKIP: 가격 변동 0, 뉴스 없음, 포지션 없음, 레짐 변화 없음
Tier 1 = STANDARD: AI가 대시보드를 보고 기회 탐색 (~600 tokens)
Tier 2 = ELEVATED: 기회 감지 or AI가 escalate 요청 (~2000 tokens)
Tier 3 = CRITICAL: 포지션 위기 or 이벤트 직전 (~3500 tokens)
"""
import logging
from dataclasses import dataclass

from engine.analysis.indicators import IndicatorSnapshot
from engine.analysis.regime import RegimeState, RegimeType
from engine.config import CONFIG
from engine.strategy.position import Position

logger = logging.getLogger("PreFilter")

# AI 호출 rate floor(초): 직전 AI 호출 후 이 시간 미만이면 비크리티컬 스캔은 스킵.
# 2026-06-05 폭락 중 매 틱 price_move>0.5 → Tier2 연발 → 429/쿼터 폭주 + AI 다운의
# 한 원인. 이벤트/포지션 위기(Tier3)는 floor 위에서 이미 반환되어 예외.
# 5분봉 기준이므로 30s floor여도 봉당 수 회 평가 가능 — 반응성 손실 미미.
_MIN_AI_GAP_SEC = 30.0


@dataclass
class FilterResult:
    tier: int
    reason: str
    trigger: str = ""


def prefilter(
    indicators: IndicatorSnapshot,
    regime: RegimeState,
    pos: Position,
    last_ai_price: float,
    last_ai_time: float,
    has_new_news: bool,
    event_imminent: bool,
    now_ts: float,
    plan_depleted: bool = False,
) -> FilterResult:

    cur = indicators.current_price
    atr = indicators.atr_5m if indicators.atr_5m > 0 else 1.0

    # ── TIER 3: CRITICAL ──────────────────────────────────
    if event_imminent:
        return FilterResult(3, "High-impact event imminent", "event")

    if pos.is_active():
        if pos.state == "IN_LONG":
            dist_tp = (pos.tp - cur) / atr
            dist_sl = (cur - pos.soft_sl) / atr
        else:
            dist_tp = (cur - pos.tp) / atr
            dist_sl = (pos.soft_sl - cur) / atr

        if dist_tp < 0.3 or dist_sl < 0.3:
            return FilterResult(3, "Position near TP/SL", "pos_critical")

        if (pos.is_long() and indicators.is_crashing) or \
           (not pos.is_long() and indicators.is_soaring):
            return FilterResult(3, "Adverse move in position", "pos_danger")

        if pos.max_r >= 1.0 and not pos.llm_exit_checked:
            return FilterResult(2, f"Position at {pos.max_r:.1f}R", "pos_profit")

    # ── AI 호출 RATE FLOOR ────────────────────────────────
    # 위 Tier3(이벤트/포지션 위기)는 이미 반환됨. 그 외 비크리티컬 스캔은
    # 직전 AI 호출 후 최소 간격을 두어 변동성 급증 시 호출 폭주를 막는다.
    if last_ai_time > 0 and (now_ts - last_ai_time) < _MIN_AI_GAP_SEC:
        return FilterResult(0, f"AI rate floor (<{_MIN_AI_GAP_SEC:.0f}s)", "rate_floor")

    # ── TIER 2: ELEVATED ──────────────────────────────────
    price_move = abs(cur - last_ai_price) / atr if last_ai_price > 0 else 0

    # 0.7 → 0.5: 의미있는 움직임(0.5 ATR)은 T2로. 과거 shadow 데이터에서 놓친 대부분의
    # 기회가 0.5~1.0 ATR 구간이었음.
    if price_move > 0.5:
        return FilterResult(2, f"Price moved {price_move:.1f}ATR", "big_move")

    if has_new_news:
        return FilterResult(2, "New high-impact news", "news_break")

    if pos.is_prep():
        return FilterResult(2, "PREP confirmation check", "prep")

    # ── TIER 1: STANDARD ──────────────────────────────────
    if price_move > 0.3:
        return FilterResult(1, "Price moved, scanning", "price_tick")

    if pos.is_active() and (now_ts - last_ai_time) > 90:
        return FilterResult(1, "Position routine check", "pos_routine")

    # 주기적 스캔. 플랜 완전 고갈 + 포지션 없음이면 300초, 그 외 120초.
    periodic_interval = 300 if (plan_depleted and not pos.is_active()) else 120
    if (now_ts - last_ai_time) > periodic_interval:
        return FilterResult(1, "Periodic scan", "periodic")

    # ── TIER 0: TRUE SKIP ─────────────────────────────────
    return FilterResult(0, "No movement")
