"""
자산별 거래비용/슬리피지 모델.

왜: 5분 선물 엣지는 얇고 **비용 지배적**이다. harness 백테스트, labeler 라벨, sizing
모든 EV가 비용을 차감해야 "백테스트상 +지만 실거래 -" 함정을 피한다. 비용을 한 곳에서
정의해 전부가 참조한다(VolState 패턴과 동일 철학).

비용 구성(왕복, 1계약):
  commission_rt   : 왕복 수수료(USD). IG CFD는 수수료 없음이 많아 0 가능, 선물은 양다리 합.
  half_spread_ticks: 호가 절반(틱). 진입·청산에서 각 1회씩 스프레드를 가로지름 → 왕복 2×half.
  impact_ticks    : 시장 임팩트(틱, 왕복). 마이크로 1계약은 작음. 변동성 버스트에서 확대 가능.

근거 상수: scratch_fade_strategy_backtest.py의 왕복 $비용(NQ 1.5 / CL 3.0 / GC 2.5)을
스프레드·수수료로 분해해 재현한다. 라이브 IG bid/ask가 있으면 half_spread_ticks를 실측으로
교체(observe_spread)할 수 있도록 설계.

단위 변환:
  $/point = tick_value / tick_size   (MNQ 2.0, CL 100.0, GC 10.0 — config와 일치)
  왕복비용(USD) = commission_rt + (2*half_spread_ticks + impact_ticks) * tick_value
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from engine.config import ASSETS


@dataclass(frozen=True)
class CostSpec:
    """자산별 비용 파라미터(1계약 기준)."""
    commission_rt: float       # 왕복 수수료 USD
    half_spread_ticks: float   # 호가 절반(틱), 편도
    impact_ticks: float        # 왕복 시장임팩트(틱)


# scratch_fade_strategy_backtest 왕복비용($)을 분해 재현:
#   MNQ: half_spread 0.5틱×$0.50×2 = $0.50 + impact 1틱×$0.50=$0.50 + 수수료 $0.50 = $1.50 ✓
#   CL : half_spread 1틱×$1.00×2  = $2.00 + impact 1틱×$1.00=$1.00 + 수수료 $0.00 = $3.00 ✓
#   GC : half_spread 1틱×$1.00×2  = $2.00 + impact 0.5틱×$1.00=$0.50 + 수수료 $0.00 = $2.50 ✓
_COSTS: Dict[str, CostSpec] = {
    "MNQ": CostSpec(commission_rt=0.50, half_spread_ticks=0.5, impact_ticks=1.0),
    "CL":  CostSpec(commission_rt=0.00, half_spread_ticks=1.0, impact_ticks=1.0),
    "GC":  CostSpec(commission_rt=0.00, half_spread_ticks=1.0, impact_ticks=0.5),
}

# 변동성 버스트 시 스프레드/임팩트 확대 배수 상한(vol_ratio로 스케일).
_VOL_IMPACT_MAX = 2.5


def _spec(symbol: str) -> CostSpec:
    if symbol not in _COSTS:
        raise KeyError(f"costs: 미정의 자산 {symbol!r} (정의: {list(_COSTS)})")
    return _COSTS[symbol]


def dollars_per_point(symbol: str) -> float:
    a = ASSETS[symbol]
    return a.tick_value / a.tick_size


def round_trip_usd(symbol: str, size: int = 1, vol_ratio: float = 1.0) -> float:
    """왕복 거래비용(USD). vol_ratio>1이면 스프레드·임팩트를 비례 확대(상한 _VOL_IMPACT_MAX)."""
    a = ASSETS[symbol]
    c = _spec(symbol)
    scale = max(1.0, min(vol_ratio, _VOL_IMPACT_MAX))
    spread_ticks = 2.0 * c.half_spread_ticks * scale
    impact_ticks = c.impact_ticks * scale
    variable = (spread_ticks + impact_ticks) * a.tick_value
    return (c.commission_rt + variable) * size


def round_trip_points(symbol: str, vol_ratio: float = 1.0) -> float:
    """왕복 거래비용을 가격 포인트 단위로(1계약). EV(R) 계산에서 진입가 대비 직접 차감용."""
    dpp = dollars_per_point(symbol)
    if dpp <= 0:
        return 0.0
    return round_trip_usd(symbol, size=1, vol_ratio=vol_ratio) / dpp


def cost_in_r(symbol: str, sl_points: float, vol_ratio: float = 1.0) -> float:
    """왕복비용을 R단위로. R = sl_points(1R 리스크) 대비 비용 비중.
    EV(R) = p*tp_r - (1-p)*1.0 - cost_in_r 형태로 쓰여 엣지가 비용을 넘는지 판별."""
    if sl_points <= 0:
        return 0.0
    return round_trip_points(symbol, vol_ratio=vol_ratio) / sl_points


# ---------------------------------------------------------------------------
# 라이브 스프레드 실측 교체(선택). IG bid/ask가 있으면 half_spread_ticks를 갱신.
# frozen dataclass라 모듈 레벨 오버라이드 맵으로 관리(원본 상수는 폴백으로 보존).
# ---------------------------------------------------------------------------
_observed_half_spread: Dict[str, float] = {}


def observe_spread(symbol: str, bid: float, ask: float) -> None:
    """IG bid/ask로 half_spread_ticks 실측 갱신(EWMA 평활)."""
    a = ASSETS.get(symbol)
    if a is None or bid <= 0 or ask <= 0 or ask < bid:
        return
    half_ticks = ((ask - bid) / 2.0) / a.tick_size
    prev = _observed_half_spread.get(symbol)
    _observed_half_spread[symbol] = half_ticks if prev is None else 0.7 * prev + 0.3 * half_ticks


def effective_half_spread_ticks(symbol: str) -> float:
    """실측값이 있으면 그것, 없으면 기본 상수."""
    return _observed_half_spread.get(symbol, _spec(symbol).half_spread_ticks)
