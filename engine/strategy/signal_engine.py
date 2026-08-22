"""
Signal engine — 하드코딩 판단 제거.

코드가 하는 것: 기계적 청산(TP/SL 터치)만 처리
AI가 하는 것: 진입/청산 판단 전부

기존의 generate_signal() 함수는 삭제.
진입은 100% AI (core.py에서 TieredAI 호출).
"""
from typing import Optional, Tuple

from engine.analysis.indicators import IndicatorSnapshot
from engine.analysis.regime import RegimeState
from engine.config import CONFIG, AssetSpec
from engine.strategy.position import Position


def evaluate_exit(
    asset: AssetSpec,
    pos: Position,
    indicators: IndicatorSnapshot,
    regime: RegimeState,
    now_et,
    force_exit_time,
) -> Optional[Tuple[str, str, float]]:
    """
    기계적 청산만 처리. AI 판단이 아닌 "물리적 사실":
      - TP 가격에 도달했다 (1분봉 고가/저가가 터치)
      - Hard SL에 도달했다 (절대 방어선)
      - Soft SL을 이탈했다 (트레일링 스탑)
      - 장이 마감된다 (시간 사실)
      - 너무 오래 보유했는데 수익이 없다

    crash/soar, wick rejection 등 "해석이 필요한 청산"은
    AI가 standard_scan에서 EXIT을 결정.
    """
    if not pos.is_active():
        return None

    cur = indicators.current_price
    h1m = indicators.high_1m
    l1m = indicators.low_1m

    # 장 마감 강제 청산 — US 종가 창(15:55-17:00 ET)에서만 발동.
    # 이전 버그: 20:21 ET에 진입한 포지션이 time(20,21) >= time(15,55)로 즉시 EOD.
    # MNQ/CL은 23/5 선물이라 overnight 세션 진입은 정상이어야 함.
    from datetime import time as _dtime
    if now_et:
        nt = now_et.time()
        if force_exit_time <= nt < _dtime(17, 0):
            action = "EXIT_LONG_EOD" if pos.is_long() else "EXIT_SHORT_EOD"
            return action, "End of day forced exit", cur

    # 보유 시간
    bars_held = 0
    et = pos.get_entry_time()
    if et:
        bars_held = max(int((now_et - et).total_seconds() / 60), 0)

    if pos.state == "IN_LONG":
        if h1m >= pos.tp:
            return "EXIT_LONG_TP", "Target reached", pos.tp
        if l1m <= pos.hard_sl:
            return "EXIT_LONG_SL", "Hard stop hit", pos.hard_sl
        if cur <= pos.soft_sl:
            return "EXIT_LONG_LOCK", "Trailing stop breach", cur
        if bars_held >= CONFIG.TIME_STOP_BARS and pos.current_r(cur) < CONFIG.TIME_STOP_MIN_R:
            return "EXIT_LONG_TIME", "Time stop", cur

    elif pos.state == "IN_SHORT":
        if l1m <= pos.tp:
            return "EXIT_SHORT_TP", "Target reached", pos.tp
        if h1m >= pos.hard_sl:
            return "EXIT_SHORT_SL", "Hard stop hit", pos.hard_sl
        if cur >= pos.soft_sl:
            return "EXIT_SHORT_LOCK", "Trailing stop breach", cur
        if bars_held >= CONFIG.TIME_STOP_BARS and pos.current_r(cur) < CONFIG.TIME_STOP_MIN_R:
            return "EXIT_SHORT_TIME", "Time stop", cur

    return None
