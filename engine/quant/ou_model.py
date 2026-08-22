"""
Ornstein-Uhlenbeck 평균회귀 모델.

왜: 코드가 재현 가능하다고 확인한 유일한 엣지는 "극단 과확장 페이드"인데, 그 트리거는
하드코딩 상수(|dev|≥2.5 ATR, EMA13)다. 이 휴리스틱을 **적합된 확률과정**으로 대체한다.
OU는 평균회귀의 표준 연속시간 모형:
    dX = theta·(mu − X)·dt + sigma·dW
이산화하면 AR(1):  X_{t+1} = a + b·X_t + eps,  b = e^(−theta·dt).
여기서:
    mu        = 평형(장기평균)          = a/(1−b)
    theta     = 회귀속도                = −ln(b)/dt
    half_life = 편차가 절반으로 줄 시간  = ln(2)/theta   (봉 단위)
    sigma     = 순간변동성

이로써 "지금 편차에서 기대되는 회귀 이동량"과 "그게 노이즈를 넘는가"를 **EV로 정량화**해,
하드코딩 임계 대신 EV 랭킹으로 페이드 진입을 고른다.

적합 대상 X: price − sess_mean (백테스트상 +EV 앵커) 또는 (price−EMA13)/ATR 편차.
자산×세션별로 오프라인 적합(research/fit_ou.py) → artifacts에 저장, 라이브가 로드.
numpy만 사용(OLS 폐형해).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

# 반감기 상한(봉). 랜덤워크(단위근)는 OLS 유한표본 편향으로 b가 1보다 살짝 작게 나와
# (b≈0.999) 형식상 0<b<1이 되지만 반감기가 수백 봉 → 사실상 회귀 안 함. 이 상한으로
# "거래 가능한 시간 안에 실제로 회귀하는" 계열만 채택(실측 페이드 반감기 ~4봉).
_MAX_HALF_LIFE = 200.0


@dataclass
class OUParams:
    mu: float           # 평형
    theta: float        # 회귀속도(per bar)
    sigma: float        # 순간변동성(series 단위/√bar)
    b: float            # AR(1) 계수 e^(−theta)
    half_life: float    # 반감기(봉)
    n: int              # 적합 표본수
    r2: float           # AR(1) 적합 설명력(회귀 강도 진단)

    def is_mean_reverting(self, max_half_life: float = _MAX_HALF_LIFE) -> bool:
        # 0<b<1 + theta>0 + 반감기가 상한 이내(단위근/추세 배제).
        return (0.0 < self.b < 1.0 and self.theta > 0
                and math.isfinite(self.half_life) and self.half_life <= max_half_life)


def fit_ou(series: np.ndarray, dt: float = 1.0) -> Optional[OUParams]:
    """편차 시계열에 OU(=AR(1)) OLS 적합. dt는 봉당 시간(기본 1봉)."""
    x = np.asarray(series, float)
    x = x[np.isfinite(x)]
    if x.size < 30:
        return None
    x0 = x[:-1]
    x1 = x[1:]
    # OLS: x1 = a + b*x0
    X = np.column_stack([np.ones_like(x0), x0])
    try:
        coef, *_ = np.linalg.lstsq(X, x1, rcond=None)
    except Exception:
        return None
    a, b = float(coef[0]), float(coef[1])
    resid = x1 - (a + b * x0)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((x1 - x1.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    if b <= 0 or b >= 1:
        # 회귀 안 함(추세/단위근). 파라미터는 반환하되 is_mean_reverting=False로 거름.
        theta = -math.log(b) / dt if 0 < b < 1 else 0.0
        mu = a / (1 - b) if b != 1 else float("nan")
        hl = math.log(2) / theta if theta > 0 else float("inf")
        sig = float(np.std(resid, ddof=1)) / math.sqrt(dt)
        return OUParams(mu, theta, sig, b, hl, x.size, r2)

    theta = -math.log(b) / dt
    mu = a / (1 - b)
    half_life = math.log(2) / theta
    # OU 정상 sigma: resid var = sigma^2*(1-b^2)/(2 theta) → sigma 역산
    var_resid = float(np.var(resid, ddof=1))
    denom = (1 - b ** 2)
    sigma = math.sqrt(max(var_resid * 2 * theta / denom, 0.0)) if denom > 0 else float("nan")
    return OUParams(mu, theta, sigma, b, half_life, x.size, r2)


def expected_reversion(p: OUParams, x_now: float, horizon_bars: int) -> float:
    """horizon_bars 후 기대 편차로의 이동량(평균 쪽으로, series 단위, 부호有).
    E[X_{t+h}] = mu + (x_now−mu)·b^h → 회귀이동 = x_now − E = (x_now−mu)·(1−b^h)."""
    if not p.is_mean_reverting():
        return 0.0
    bh = p.b ** max(horizon_bars, 1)
    return (x_now - p.mu) * (1.0 - bh)


def reversion_z(p: OUParams, x_now: float) -> float:
    """현재 편차의 정상분포 z-score. 정상 stdev = sigma/√(2 theta).
    |z|가 클수록 극단 과확장(페이드 후보). 하드코딩 2.5ATR을 대체하는 적합기반 척도."""
    if not p.is_mean_reverting() or p.theta <= 0 or not math.isfinite(p.sigma):
        return 0.0
    stat_sd = p.sigma / math.sqrt(2 * p.theta)
    if stat_sd <= 0:
        return 0.0
    return (x_now - p.mu) / stat_sd


@dataclass
class OUSignal:
    direction: int          # +1 LONG(아래로 과확장→반등), −1 SHORT(위로 과확장→하락), 0 없음
    z: float                # 정상분포 z-score
    expected_move: float    # horizon 기대 회귀이동(series 단위, 절댓값)
    half_life: float
    horizon_bars: int


def signal(p: Optional[OUParams], x_now: float, horizon_bars: int = 5,
           z_enter: float = 2.0) -> OUSignal:
    """현재 편차로부터 페이드 신호. z_enter는 적합기반 진입 임계(정상분포 z).
    하드코딩 ATR 임계 대신 fit된 분포에서 |z|≥z_enter일 때만 페이드."""
    if p is None or not p.is_mean_reverting():
        return OUSignal(0, 0.0, 0.0, float("inf"), horizon_bars)
    z = reversion_z(p, x_now)
    if abs(z) < z_enter:
        return OUSignal(0, z, 0.0, p.half_life, horizon_bars)
    direction = -1 if z > 0 else 1   # 평균 위면 SHORT(하락 기대), 아래면 LONG
    move = abs(expected_reversion(p, x_now, horizon_bars))
    return OUSignal(direction, z, move, p.half_life, horizon_bars)


def deviation_series(df: pd.DataFrame, anchor: str = "ema13", atr_units: bool = True,
                     ema_span: int = 13, atr_period: int = 14) -> np.ndarray:
    """편차 시계열 생성. anchor='ema13'|'sess_mean_proxy'(누적평균). atr_units면 ATR로 정규화.
    OU 적합 입력. 라이브 indicators.sess_mean_dev/ dev13과 동일 정의를 오프라인에서 재현."""
    c = df["Close"].astype(float)
    if anchor == "ema13":
        mean = c.ewm(span=ema_span, adjust=False).mean()
    else:  # 누적 등가중 평균(세션 무시한 전체 — 오프라인 근사)
        mean = c.expanding().mean()
    dev = c - mean
    if atr_units:
        h, l = df["High"].astype(float), df["Low"].astype(float)
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.ewm(span=atr_period, adjust=False).mean()
        dev = dev / atr.replace(0, np.nan)
    return dev.to_numpy(float)
