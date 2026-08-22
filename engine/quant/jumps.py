"""
점프-확산 분해 (Barndorff-Nielsen & Shephard bipower variation).

새 가설(왜 새 모델인가): 5분 수익률 = 연속 확산(noise) + 점프(news/flow 리프라이싱)의 혼합.
표준 ATR/OU/GARCH는 변동성을 하나의 양으로 뭉뚱그려, "과확장"이 노이즈인지 뉴스 점프인지
구분 못 한다. 그러나 **페이드의 생사가 여기서 갈린다**:
  - 확산성 과확장 = 평균회귀(되돌아옴) → 페이드 유효.
  - 점프성 과확장 = 정보 리프라이싱(추세 지속) → 페이드 = 칼받기.
이 분해는 OU 페이드를 '뉴스 점프'에서 끄는 정량 게이트/피처가 된다(라이브 미시구조 무관, 봉만).

측정(무수치):
  RV(realized variance)   = Σ r_t²                      (점프 포함 총변동)
  BV(bipower variation)   = (π/2)·Σ |r_t|·|r_{t-1}|     (점프에 강건 = 연속분만)
  JumpRatio J             = max(0, (RV − BV)/RV)         (변동의 점프 비중, 0~1)
  continuous_vol          = √(BV / n)                    (점프-강건 변동성 = OU/SL에 더 적합)
  max_bar_share           = max|r| / Σ|r|                (단일봉 집중도 = 점프 프록시)

이론적 근거: BV는 인접 두 봉의 절대수익 곱 평균 → 한 봉이 점프해도 이웃이 작으면 곱이 작아
점프 기여가 희석됨. RV는 점프를 제곱으로 증폭. 따라서 RV−BV ≈ 점프 성분(Δσ²).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

_PI_OVER_2 = math.pi / 2.0


def _logrets(close: np.ndarray) -> np.ndarray:
    c = np.asarray(close, float)
    r = np.diff(np.log(c))
    return r[np.isfinite(r)]


def realized_variance(returns: np.ndarray) -> float:
    r = np.asarray(returns, float)
    return float(np.sum(r * r))


def bipower_variation(returns: np.ndarray) -> float:
    r = np.abs(np.asarray(returns, float))
    if r.size < 2:
        return 0.0
    return float(_PI_OVER_2 * np.sum(r[1:] * r[:-1]))


@dataclass
class JumpState:
    rv: float
    bv: float
    jump_ratio: float        # (RV−BV)/RV, 0~1 — 변동의 점프 비중
    continuous_vol: float    # √(BV/n) 점프-강건 봉당 변동성
    max_bar_share: float     # 단일봉 집중도(점프 프록시)
    n: int


def analyze(df: pd.DataFrame, window: int = 12) -> JumpState:
    """최근 window봉(기본 1시간)의 점프-확산 분해. 과확장을 '유발한' 최근 구간을 봄."""
    close = df["Close"].to_numpy(float)[-(window + 1):]
    r = _logrets(close)
    n = r.size
    if n < 3:
        return JumpState(0.0, 0.0, 0.0, 0.0, 0.0, n)
    rv = realized_variance(r)
    bv = bipower_variation(r)
    jr = max(0.0, (rv - bv) / rv) if rv > 0 else 0.0
    cont_vol = math.sqrt(bv / n) if bv > 0 else 0.0
    abs_r = np.abs(r)
    share = float(abs_r.max() / abs_r.sum()) if abs_r.sum() > 0 else 0.0
    return JumpState(float(rv), float(bv), float(jr), float(cont_vol), share, n)


# 주의(2026-06-22 study_jump): "확산성 페이드, 점프 회피" 가설은 **데이터로 기각**됐다.
# 정반대 — 점프성(과잉반응 스파이크) 과확장이 페이드에서 +EV(풀링 +0.233/PF2.74), 확산성
# (느린 그라인드=추세)은 −EV(−0.198/PF0.56). 표본 작음(n15 vs 18) → 부호 가정한 하드 게이트는
# 위험. 따라서 의견 있는 is_diffusive 게이트는 **폐기**하고, analyze()의 jump_ratio/max_bar_share를
# prob_model 피처로 노출해 **부호를 데이터가 학습**하게 한다(features.assemble).
