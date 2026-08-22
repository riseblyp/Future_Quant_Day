"""
피처 조립 + 봉기반 미시구조 프록시.

정직한 한계(중요): 진짜 미시구조(order-flow imbalance, 호가 큐, tick)는 L2/tick 데이터가
있어야 한다. 봉 전용 + 선물 거래량 불신 환경에서 아래 프록시는 모두 **열화된 근사**다.
→ prob_model의 **약한 보조 피처**로만 쓰고, 단독 신호로 쓰지 않는다.

프록시:
  roll_spread   : Roll(1984) 유효스프레드 = 2√(−cov(Δp_t, Δp_{t−1})). bid-ask bounce 추정.
  amihud        : Amihud(2002) 비유동성 = mean(|ret| / 거래대금). 가격충격/단위거래.
  kyle_lambda   : Kyle λ = 부호거래량→수익률 회귀 기울기(가격충격 계수). 부호는 tick rule.
  vpin          : 거래량버킷 주문불균형 근사(Lee-Ready/tick rule로 매수/매도 분해).

피처벡터: 지표(indicators)·OU·변동성 + 미시구조 프록시를 정렬된 이름·값으로 조립.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 봉기반 미시구조 프록시
# ---------------------------------------------------------------------------
def roll_spread(close: np.ndarray, window: int = 60) -> float:
    """Roll 유효스프레드 추정. cov(Δp_t, Δp_{t-1})<0일 때만 정의(양이면 0)."""
    c = np.asarray(close, float)[-(window + 2):]
    dp = np.diff(c)
    if dp.size < 3:
        return 0.0
    cov = np.cov(dp[1:], dp[:-1])[0, 1]
    return float(2.0 * np.sqrt(-cov)) if cov < 0 else 0.0


def amihud_illiquidity(close: np.ndarray, volume: np.ndarray, window: int = 60) -> float:
    """Amihud 비유동성. |수익률| / 거래대금의 평균(×1e6 스케일). 거래량 불신 시 상대값만 유효."""
    c = np.asarray(close, float)[-(window + 1):]
    v = np.asarray(volume, float)[-(window):]
    if c.size < 3 or v.size < 2:
        return 0.0
    ret = np.abs(np.diff(c) / c[:-1])
    dollar_vol = v[-ret.size:] * c[-ret.size:]
    dollar_vol = np.where(dollar_vol <= 0, np.nan, dollar_vol)
    val = np.nanmean(ret / dollar_vol)
    return float(val * 1e6) if np.isfinite(val) else 0.0


def _tick_sign(close: np.ndarray) -> np.ndarray:
    """tick rule 부호: 상승=+1, 하락=−1, 동일=직전 부호."""
    dp = np.diff(close)
    sign = np.sign(dp)
    for i in range(1, sign.size):
        if sign[i] == 0:
            sign[i] = sign[i - 1]
    if sign.size and sign[0] == 0:
        sign[0] = 1.0
    return sign


def kyle_lambda(close: np.ndarray, volume: np.ndarray, window: int = 60) -> float:
    """Kyle λ: 수익률 = λ·(부호거래량) 회귀 기울기. 가격충격 계수(클수록 비유동)."""
    c = np.asarray(close, float)[-(window + 1):]
    v = np.asarray(volume, float)[-(window):]
    if c.size < 5:
        return 0.0
    ret = np.diff(c) / c[:-1]
    sign = _tick_sign(c)
    n = min(ret.size, v.size, sign.size)
    if n < 5:
        return 0.0
    signed_vol = (sign[-n:] * v[-n:]).reshape(-1, 1)
    y = ret[-n:]
    if np.allclose(signed_vol, 0):
        return 0.0
    X = np.column_stack([np.ones(n), signed_vol])
    try:
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        return float(abs(coef[1]) * 1e6)
    except Exception:
        return 0.0


def vpin(close: np.ndarray, volume: np.ndarray, buckets: int = 20) -> float:
    """VPIN 근사: tick rule로 매수/매도 거래량 분해 후 |매수−매도|/총 평균(최근 buckets봉)."""
    c = np.asarray(close, float)
    v = np.asarray(volume, float)
    n = min(c.size - 1, v.size)
    if n < buckets:
        return 0.0
    sign = _tick_sign(c)[-n:]
    vol = v[-n:]
    buy = np.where(sign > 0, vol, 0.0)
    sell = np.where(sign < 0, vol, 0.0)
    sub_buy, sub_sell, sub_vol = buy[-buckets:], sell[-buckets:], vol[-buckets:]
    tot = sub_vol.sum()
    return float(np.abs(sub_buy - sub_sell).sum() / tot) if tot > 0 else 0.0


def multiday_context(df: pd.DataFrame, n: int = 600) -> Dict[str, float]:
    """다중일(≈2-3일) 맥락 — "근처 이외의 것". study_context.py 검증:
    국소 페이드 엣지는 다중일 범위 '극단'에서 강함(특히 NQ는 baseline 동전 → +엣지).
      md_rpos      : 최근 n봉 범위 내 현재가 위치(0=다중일저점,1=고점). 페이드 안전도 게이트.
      md_vol_ratio : 최근 1일 실현변동성 / 다중일 실현변동성(변동성 팽창/수축 레짐).
    신호가 아니라 prob_model의 '조건' 피처. 봉전용에서 견고(가격 기반)."""
    c = df["Close"].to_numpy(float)
    if c.size < max(60, n // 2):
        return {"md_rpos": 0.5, "md_vol_ratio": 1.0}
    win = c[-n:]
    hi, lo = float(win.max()), float(win.min())
    rpos = (float(c[-1]) - lo) / (hi - lo) if hi > lo else 0.5
    r = np.diff(np.log(win))
    r = r[np.isfinite(r)]
    if r.size < 30:
        return {"md_rpos": float(rpos), "md_vol_ratio": 1.0}
    day = 288  # 5m 봉/일(24h 선물)
    short = r[-day:] if r.size > day else r
    sd_all = r.std()
    ratio = float(short.std() / sd_all) if sd_all > 0 else 1.0
    return {"md_rpos": float(rpos), "md_vol_ratio": ratio}


def microstructure(df: pd.DataFrame, window: int = 60) -> Dict[str, float]:
    """봉기반 미시구조 프록시 묶음. df는 indicators.compute_all의 pseudo-volume 보정 후 권장."""
    close = df["Close"].to_numpy(float)
    vol = df["Volume"].to_numpy(float) if "Volume" in df else np.ones(len(df))
    return {
        "roll_spread": roll_spread(close, window),
        "amihud": amihud_illiquidity(close, vol, window),
        "kyle_lambda": kyle_lambda(close, vol, window),
        "vpin": vpin(close, vol),
    }


# ---------------------------------------------------------------------------
# 피처벡터 조립 — prob_model 입력
# ---------------------------------------------------------------------------
# 안정적 순서(아티팩트 호환). 새 피처는 끝에만 추가.
FEATURE_NAMES: List[str] = [
    "dev13_atr",       # (price-EMA13)/ATR 편차
    "sess_mean_dev",   # (price-sess_mean)/ATR
    "atr_pct",         # 변동성 레짐 백분위
    "vol_ratio",       # 현 ATR/중앙값(버스트)
    "adx",             # 추세강도
    "di_spread",       # +DI − −DI
    "rsi",
    "mfi",
    "ema13_slope_atr", # 추세 구조 기울기
    "mom_15m_atr",     # 직전 15분 모멘텀
    "ou_z",            # OU 정상분포 z-score
    "ou_exp_move",     # OU 기대 회귀이동(R 근사)
    "md_rpos",         # 다중일 범위 위치(0=저점,1=고점) — "근처 이외" 맥락(study_context 검증)
    "md_vol_ratio",    # 1일/다중일 실현변동성 비(변동성 레짐 팽창/수축)
    "jump_ratio",      # bipower 점프비중 — 점프성 과확장이 페이드 +EV(study_jump, 부호 데이터학습)
    "max_bar_share",   # 단일봉 집중도(점프 프록시)
]
# 미시구조 프록시(roll/amihud/kyle/vpin)는 봉전용 열화 + 검증증거 없음 → 기본 벡터에서 제외.
# 함수(microstructure)는 보존: 향후 tick/L2 확보 시 또는 harness가 가치 입증하면 재편입.


def assemble(ind, ou_z: float = 0.0, ou_exp_move: float = 0.0,
             multiday: Optional[Dict[str, float]] = None,
             jump: Optional[Dict[str, float]] = None,
             micro: Optional[Dict[str, float]] = None) -> Tuple[List[str], np.ndarray]:
    """IndicatorSnapshot + OU + 다중일맥락 + 점프분해 → (이름,값) 피처벡터. prob_model 입력.
    micro는 back-compat로 받되 기본 벡터엔 미포함(증거 없음·봉열화)."""
    multiday = multiday or {}
    jump = jump or {}
    di_spread = float(getattr(ind, "plus_di", 0.0) - getattr(ind, "minus_di", 0.0))
    values = {
        "dev13_atr": _safe((ind.current_price - ind.ema13) / ind.atr_5m if ind.atr_5m else 0.0),
        "sess_mean_dev": _safe(getattr(ind, "sess_mean_dev", 0.0)),
        "atr_pct": _safe(getattr(ind, "atr_pct", 0.5)),
        "vol_ratio": _safe(getattr(ind, "vol_ratio", 1.0)),
        "adx": _safe(ind.adx),
        "di_spread": di_spread,
        "rsi": _safe(ind.rsi),
        "mfi": _safe(ind.mfi),
        "ema13_slope_atr": _safe(getattr(ind, "ema13_slope_atr", 0.0)),
        "mom_15m_atr": _safe(getattr(ind, "mom_15m_atr", 0.0)),
        "ou_z": _safe(ou_z),
        "ou_exp_move": _safe(ou_exp_move),
        "md_rpos": _safe(multiday.get("md_rpos", 0.5)),
        "md_vol_ratio": _safe(multiday.get("md_vol_ratio", 1.0)),
        "jump_ratio": _safe(jump.get("jump_ratio", 0.0)),
        "max_bar_share": _safe(jump.get("max_bar_share", 0.0)),
    }
    vec = np.array([values[name] for name in FEATURE_NAMES], float)
    return FEATURE_NAMES, vec


def _safe(x: float) -> float:
    try:
        x = float(x)
        return x if np.isfinite(x) else 0.0
    except (TypeError, ValueError):
        return 0.0
