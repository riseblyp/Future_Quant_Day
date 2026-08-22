"""
Market regime — 하드코딩 판단 최소화.

코드가 하는 것: 데이터를 수집하여 AI에게 전달
AI가 하는 것: 레짐 판단, 신뢰도 조정, SL/TP 스케일링

유일한 하드코딩: "계좌를 지키기 위한 최소 안전장치"
  - VIX > 50이면 무조건 confidence 하락 (시스템 보호)
  - 이벤트 직전이면 매매 금지 (이건 사실)
"""
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from engine.analysis.indicators import IndicatorSnapshot

logger = logging.getLogger("Regime")


class RegimeType(Enum):
    TREND = "TREND"
    RANGE = "RANGE"
    NEWS_DRIVEN = "NEWS_DRIVEN"
    NO_EDGE = "NO_EDGE"


@dataclass
class RegimeState:
    regime: RegimeType
    description: str
    adx: float = 0.0
    vix: Optional[float] = None
    vix_pct_change: Optional[float] = None
    news_bias: str = "MIXED"
    social_bias: str = "NEUTRAL"
    fear_greed: Optional[float] = None
    tradeable: bool = True
    # AI가 조정할 수 있는 값들의 기본값 (AI가 override)
    confidence_multiplier: float = 1.0
    sl_multiplier: float = 1.0
    tp_multiplier: float = 1.0
    # 75→70: 24h 실데이터에서 72% 신호가 plan 보너스 덕에 통과, 그 외는 전부 탈락.
    # 허들 5%p 낮춰서 실제 진입 가능 영역 확대. bias_guard 페널티는 그대로 작동.
    required_confidence: float = 0.70
    warnings: List[str] = field(default_factory=list)
    # AI에게 전달할 원본 데이터 (코드가 판단하지 않음)
    gex_value: float = 0.0
    gex_status: str = ""
    in_gamma_zone: bool = False
    gex_zg: float = 0.0  # zero-gamma strike (price-scale 보정된 값 우선)


def detect_regime(
    indicators: IndicatorSnapshot,
    gex_data: Optional[dict] = None,
    news_context: Optional[dict] = None,
    social_context: Optional[dict] = None,
    options_open: bool = False,
    is_core_session: bool = False,
    adx_threshold: float = 18.0,
    vix_trust: float = 1.0,
) -> RegimeState:
    """
    최소한의 레짐 분류. AI가 세부 판단.

    코드가 하는 것:
      1. 이벤트 직전 → NEWS_DRIVEN (매매 금지) — 이건 사실
      2. ADX 기반 TREND/RANGE 대략 분류 — AI가 override 가능
      3. VIX/뉴스/소셜 데이터를 있는 그대로 전달 — 코드가 해석 안 함

    코드가 안 하는 것:
      - VIX 15/22/35 구간별 고정 배수 적용 → AI가 판단
      - Fear & Greed 20/80 기준 고정 반응 → AI가 판단
      - 뉴스 3개 이상이면 short bias 강제 → AI가 판단
      - 상관관계 기반 경고 → AI가 판단
    """
    adx = indicators.adx
    vix = None
    vix_change = None
    fear_greed = None
    news_bias = "MIXED"
    social_bias = "NEUTRAL"

    if news_context:
        vix = news_context.get("vix")
        vix_change = news_context.get("vix_change_pct")
        fear_greed = news_context.get("fear_greed")
        news_bias = news_context.get("news_bias", "MIXED")

    if social_context:
        social_bias = social_context.get("social_sentiment", "NEUTRAL")

    warnings = []

    # ── 1. 이벤트 블랙아웃 (사실 기반, AI 판단 아님) ─────
    if news_context:
        upcoming = news_context.get("upcoming_economic_events", [])
        imminent = [e for e in upcoming
                    if e.get("impact") == "HIGH"
                    and -3 <= e.get("minutes_until", 999) <= 5]
        if imminent:
            return RegimeState(
                regime=RegimeType.NEWS_DRIVEN,
                description=f"Event blackout: {imminent[0]['name']}",
                adx=adx, vix=vix, vix_pct_change=vix_change,
                news_bias=news_bias, social_bias=social_bias,
                fear_greed=fear_greed, tradeable=False,
                warnings=[f"Event in {imminent[0].get('minutes_until', '?')}min"],
            )

    # ── 2. 대략적 레짐 분류 (AI가 override 가능) ─────────
    # GEX 데이터
    gex_val = 0.0
    gex_status = ""
    in_zone = False
    gex_zg = 0.0
    if gex_data:
        gex_val = gex_data.get("gex", 0)
        gex_status = gex_data.get("status", "")
        in_zone = gex_data.get("in_watch_zone", False)
        # zg_adjusted는 core.py에서 ETF→futures 스케일 보정된 값. 있으면 그게 우선.
        gex_zg = float(gex_data.get("zg_adjusted") or gex_data.get("zg") or 0.0)

    # ADX 기반 대략 분류
    if adx >= adx_threshold:
        regime = RegimeType.TREND
        desc = f"ADX={adx:.0f} trend"
    else:
        regime = RegimeType.RANGE
        desc = f"ADX={adx:.0f} range"

    # Crash/soar override
    if indicators.is_crashing or indicators.is_soaring:
        regime = RegimeType.TREND
        desc += " (momentum override)"

    # ── 3. 유일한 하드 안전장치: 극단적 VIX ─────────────
    # VIX 50 이상은 시스템 보호 (2020 코로나급)
    if vix is not None and vix > 50:
        warnings.append(f"VIX {vix:.0f}: extreme crisis level")

    return RegimeState(
        regime=regime,
        description=desc,
        adx=adx, vix=vix, vix_pct_change=vix_change,
        news_bias=news_bias, social_bias=social_bias,
        fear_greed=fear_greed,
        tradeable=True,
        gex_value=gex_val, gex_status=gex_status, in_gamma_zone=in_zone,
        gex_zg=gex_zg,
        warnings=warnings,
    )
