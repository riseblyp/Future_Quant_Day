"""
실현변동성 추정 + 예측.

왜: 현재 엔진의 변동성은 ATR 하나뿐이고 SL/TP는 고정 ATR 배수다. ATR은 절대 가격범위의
평활값일 뿐 수익률 분포의 변동성 추정량이 아니다. OHLC를 더 효율적으로 쓰는 추정량
(Garman-Klass, Yang-Zhang)과 시변(time-varying) 예측(EWMA/GARCH), 그리고 일중 변동성
계절성(개장·지표시각 고변동, 점심 저변동)을 도입해 SL/TP·사이징에 공급한다.

봉 전용 한계: tick/L2 없음 → 모두 OHLC 기반 추정량. 23h 선물의 세션갭은 Yang-Zhang이
overnight 항으로 흡수한다(Garman-Klass는 갭 무시 → 과소추정 위험).

단위: 모든 sigma는 **로그수익률 표준편차(봉당)**. 가격 포인트 변환은 sigma*price.
GARCH(1,1)은 라이브에서 매 사이클 적합 금지 — 야간 오프라인 적합 후 계수만 로드(arch 의존 회피, scipy.optimize 사용).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

try:  # scipy는 환경에 존재(확인됨). 없으면 GARCH만 비활성.
    from scipy.optimize import minimize
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False

_LN2 = math.log(2.0)


# ---------------------------------------------------------------------------
# 1) OHLC 기반 per-window 변동성 추정량
# ---------------------------------------------------------------------------
def garman_klass(df: pd.DataFrame, window: int = 60) -> float:
    """Garman-Klass 봉당 변동성(로그수익률 stdev). 최근 window봉. 세션갭 미반영."""
    if df is None or len(df) < 5:
        return float("nan")
    sub = df.iloc[-window:]
    o, h, l, c = (np.log(sub["Open"].to_numpy(float)), np.log(sub["High"].to_numpy(float)),
                  np.log(sub["Low"].to_numpy(float)), np.log(sub["Close"].to_numpy(float)))
    hl = h - l
    co = c - o
    var = 0.5 * hl ** 2 - (2 * _LN2 - 1) * co ** 2
    var = var[np.isfinite(var)]
    if var.size == 0:
        return float("nan")
    return float(np.sqrt(max(var.mean(), 0.0)))


def yang_zhang(df: pd.DataFrame, window: int = 60) -> float:
    """Yang-Zhang 봉당 변동성(로그수익률 stdev). 세션갭(overnight) 반영 → 23h 선물에 적합.
    sigma^2 = sigma_o^2 + k*sigma_c^2 + (1-k)*sigma_rs^2."""
    if df is None or len(df) < 6:
        return float("nan")
    sub = df.iloc[-(window + 1):]
    o = np.log(sub["Open"].to_numpy(float))
    h = np.log(sub["High"].to_numpy(float))
    l = np.log(sub["Low"].to_numpy(float))
    c = np.log(sub["Close"].to_numpy(float))
    if len(c) < 3:
        return float("nan")
    # overnight: O_t vs C_{t-1}
    on = o[1:] - c[:-1]
    # open-to-close
    oc = c[1:] - o[1:]
    # Rogers-Satchell per bar
    rs = (h[1:] - c[1:]) * (h[1:] - o[1:]) + (l[1:] - c[1:]) * (l[1:] - o[1:])
    mask = np.isfinite(on) & np.isfinite(oc) & np.isfinite(rs)
    on, oc, rs = on[mask], oc[mask], rs[mask]
    n = on.size
    if n < 3:
        return float("nan")
    var_o = on.var(ddof=1)
    var_c = oc.var(ddof=1)
    var_rs = rs.mean()
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    var = var_o + k * var_c + (1 - k) * var_rs
    return float(np.sqrt(max(var, 0.0)))


def close_to_close(df: pd.DataFrame, window: int = 60) -> float:
    """단순 종가-종가 로그수익률 stdev(봉당). 비교 baseline."""
    if df is None or len(df) < 5:
        return float("nan")
    r = np.diff(np.log(df["Close"].iloc[-(window + 1):].to_numpy(float)))
    r = r[np.isfinite(r)]
    return float(r.std(ddof=1)) if r.size >= 2 else float("nan")


# ---------------------------------------------------------------------------
# 2) EWMA 시변 예측 (라이브)
# ---------------------------------------------------------------------------
def ewma_sigma(df: pd.DataFrame, lam: float = 0.94, window: int = 300) -> float:
    """EWMA 다음봉 변동성 예측(로그수익률 stdev). RiskMetrics식. 라이브용(가볍고 안정)."""
    if df is None or len(df) < 10:
        return float("nan")
    r = np.diff(np.log(df["Close"].iloc[-(window + 1):].to_numpy(float)))
    r = r[np.isfinite(r)]
    if r.size < 5:
        return float("nan")
    var = float(np.var(r[: min(20, r.size)]))  # 초기값: 앞 구간 분산
    for x in r:
        var = lam * var + (1 - lam) * x * x
    return float(np.sqrt(max(var, 0.0)))


# ---------------------------------------------------------------------------
# 3) 일중 변동성 계절성 (ET 30분 버킷)
# ---------------------------------------------------------------------------
def intraday_seasonality(df: pd.DataFrame, tz: str = "US/Eastern") -> Dict[int, float]:
    """ET 30분 버킷별 변동성 배수(평균=1.0). bucket = ET시간*2 + (분>=30).
    개장·지표시각은 >1, 점심·야간은 <1. 오프라인 적합 후 artifacts에 저장해 라이브가 로드."""
    if df is None or len(df) < 50 or not isinstance(df.index, pd.DatetimeIndex):
        return {}
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    et = idx.tz_convert(tz)
    r = np.abs(np.diff(np.log(df["Close"].to_numpy(float))))
    buckets = (et.hour * 2 + (et.minute >= 30).astype(int)).to_numpy()[1:]
    r_ok = np.isfinite(r)
    r, buckets = r[r_ok], buckets[r_ok]
    if r.size < 20:
        return {}
    overall = r.mean()
    if overall <= 0:
        return {}
    out: Dict[int, float] = {}
    for b in np.unique(buckets):
        m = r[buckets == b].mean()
        out[int(b)] = float(m / overall)
    return out


def seasonal_multiplier(table: Dict[int, float], ts: pd.Timestamp, tz: str = "US/Eastern") -> float:
    """주어진 시각의 계절성 배수. 테이블에 없으면 1.0."""
    if not table or ts is None:
        return 1.0
    t = ts.tz_localize("UTC") if ts.tzinfo is None else ts
    et = t.tz_convert(tz)
    return float(table.get(et.hour * 2 + (1 if et.minute >= 30 else 0), 1.0))


# ---------------------------------------------------------------------------
# 4) GARCH(1,1) — 오프라인 적합(scipy MLE), 라이브는 계수 로드 후 1스텝 예측
# ---------------------------------------------------------------------------
@dataclass
class GarchParams:
    omega: float
    alpha: float
    beta: float
    uncond_var: float  # omega/(1-alpha-beta)

    def persistence(self) -> float:
        return self.alpha + self.beta


def fit_garch(returns: np.ndarray) -> Optional[GarchParams]:
    """GARCH(1,1) MLE 적합(정규가정). 오프라인 전용. scipy 없으면 None.

    강건화: ① 수익률을 단위분산으로 리스케일(작은 5m 수익률의 수치 스케일 문제 제거),
    ② **분산타게팅**으로 omega를 소거 — 무조건분산을 표본분산에 고정하고 (alpha,beta)만
    경계최적화(L-BFGS-B). Nelder-Mead가 alpha→1/beta→0 코너해로 퇴화하던 문제 해결."""
    if not _HAS_SCIPY:
        return None
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    if r.size < 100:
        return None
    r = r - r.mean()
    var_target = float(r.var())
    if var_target <= 0:
        return None
    scale = math.sqrt(var_target)          # 단위분산으로 정규화
    z = r / scale                          # var(z) ≈ 1 → 분산타게팅 target=1

    def neg_ll(theta):
        alpha, beta = theta
        if alpha < 0 or beta < 0 or alpha + beta >= 0.999:
            return 1e12
        omega = 1.0 - alpha - beta         # 분산타게팅(target var=1)
        var = 1.0
        ll = 0.0
        for x in z:
            var = omega + alpha * x * x + beta * var
            if var <= 1e-12:
                return 1e12
            ll += math.log(var) + x * x / var
        return 0.5 * ll

    # 5m 인트라데이는 지속성(alpha+beta)이 1에 가까운 게 정상 → 상한 0.9985로 두고
    # success 여부와 무관히 최저 NLL 해를 채택(L-BFGS-B는 경계서 success=False 흔함).
    best = None
    for x0 in ((0.08, 0.90), (0.05, 0.94), (0.15, 0.80), (0.30, 0.60)):
        try:
            res = minimize(neg_ll, np.array(x0), method="L-BFGS-B",
                           bounds=[(1e-6, 0.6), (1e-6, 0.9985)],
                           options={"maxiter": 500})
        except Exception:
            continue
        if np.isfinite(res.fun) and res.fun < 1e11 and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        return None
    alpha, beta = float(best.x[0]), float(best.x[1])
    persist = min(alpha + beta, 0.9985)    # 무조건분산 폭주 방지 클램프
    omega = (1.0 - persist) * var_target   # 스케일 복원
    return GarchParams(float(omega), alpha, beta, float(var_target))


def garch_forecast(p: GarchParams, last_var: float, last_return: float) -> float:
    """1스텝 변동성 예측(로그수익률 stdev)."""
    var = p.omega + p.alpha * last_return * last_return + p.beta * last_var
    return float(np.sqrt(max(var, 0.0)))


# ---------------------------------------------------------------------------
# 5) 라이브 통합 — 다음봉/보유기간 기대이동(가격 포인트)
# ---------------------------------------------------------------------------
@dataclass
class VolForecast:
    sigma_bar: float        # 다음봉 로그수익률 stdev (예측)
    sigma_yz: float         # Yang-Zhang 추정(세션갭 반영)
    sigma_gk: float         # Garman-Klass 추정
    price: float
    seasonal: float = 1.0   # 적용된 계절성 배수

    def bar_points(self) -> float:
        """다음봉 기대이동(1 sigma, 가격 포인트)."""
        return self.sigma_bar * self.price

    def horizon_points(self, bars: int) -> float:
        """bars봉 보유 시 기대이동(√t 스케일, 가격 포인트)."""
        return self.sigma_bar * self.price * math.sqrt(max(bars, 1))


def forecast(df_5m: pd.DataFrame, seasonality: Optional[Dict[int, float]] = None,
             lam: float = 0.94) -> VolForecast:
    """라이브 통합 변동성 예측. EWMA를 주 예측으로, YZ/GK를 교차검증·폴백으로,
    계절성 배수를 곱해 시각별 기대이동을 보정. SL/TP·sizing이 이 객체를 소비."""
    price = float(df_5m["Close"].iloc[-1]) if df_5m is not None and len(df_5m) else 0.0
    sig_ewma = ewma_sigma(df_5m, lam=lam)
    sig_yz = yang_zhang(df_5m)
    sig_gk = garman_klass(df_5m)
    # 주 예측: EWMA(시변). 결측 시 YZ→GK→close-to-close 폴백.
    sigma = sig_ewma
    for fallback in (sig_yz, sig_gk, close_to_close(df_5m)):
        if not (np.isfinite(sigma) and sigma > 0):
            sigma = fallback
    if not (np.isfinite(sigma) and sigma > 0):
        sigma = 0.0
    seas = 1.0
    if seasonality and df_5m is not None and len(df_5m):
        seas = seasonal_multiplier(seasonality, df_5m.index[-1])
        sigma *= seas
    return VolForecast(sigma_bar=float(sigma), sigma_yz=float(sig_yz),
                       sigma_gk=float(sig_gk), price=price, seasonal=float(seas))
