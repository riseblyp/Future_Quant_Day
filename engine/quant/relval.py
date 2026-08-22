"""
Kalman 동적-β 상대가치 + 레짐붕괴 게이트 (KRV).

도출·적대적검증(ultracode 워크플로우 wf_ee2a385e-598, 7에이전트)으로 확정된 사양.
정적-β PoC(study_relval)의 자연 확장이되, 적대적 검증이 잡아낸 **치명적 내부모순**을 교정한
**2-컴포넌트 구조**다:

  ① 느린 Kalman 상태추적: 헤지계수 (β_t,α_t)를 random-walk로 시변 추정(α_t는 식별성 위해 고정).
  ② 레벨 잔차의 명시적 평균회귀: s_t = logP_y − (β̂_{t|t-1}logP_x + α̂_{t|t-1}) 에 OU/AR(1) 적합.

핵심 교정(원 도출 대비):
  - 거래 대상은 혁신(innovation)이 아니라 **레벨 잔차 s_t**. (혁신-백색성 가정은 "큰 |z|→평균회귀"와
    논리적으로 모순 — 필터가 옳으면 혁신은 백색이라 페이드할 게 없음. 엣지는 잔차 레벨 자기상관에 있음.)
  - z = (s−μ_s)/σ_s (레벨 표준편차), NOT s/√F_t.
  - 게이트: 혁신 CUSUM은 **느린 구조붕괴를 0회 탐지**(검증됨) → 상태증분 χ²(A)+동결채널(B)+
    회귀속도붕괴(C)+부호지속 CUSUM(D). 단발 χ² 항은 페이드 타깃을 막아 **제거**.
  - 식별성: q_alpha=0 고정, R은 사전 holdout 잔차분산에 고정, q_beta/R 1-D만 탐색(유효메모리=W).
  - 인과성: 임계는 사전 분리 holdout에 동결, 표준화는 trailing(causal)만, warmup burn-in.

라이브는 artifacts 로드 후 step/signal만(ou_model/costs 철학과 동일). EV/사이징은 KF가 아니라
경험적 z→적중확률 맵(prob_model). 수학 상세: MODEL_RESEARCH.md, 검증 trace: 워크플로우 output.
numpy + (chi2 quantile)scipy.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import numpy as np

from engine.quant import ou_model

try:
    from scipy.stats import chi2 as _chi2
    _CHI2_1_999 = float(_chi2.ppf(0.999, 1))   # 10.828
    def _chi2_ppf(p): return float(_chi2.ppf(p, 1))
except Exception:  # pragma: no cover
    _CHI2_1_999 = 10.828
    def _chi2_ppf(p): return 10.828 if p >= 0.999 else 6.635


# ── 상수(라이브 보정 대상, 분리) ── 검증 사양값
_Z_ENTER = 2.0          # |z|≥2 페이드 (N(0,1) 양측 ~95%)
_Z_EXIT = 0.5           # |z|<0.5 회귀 익절
_CUSUM_K = 0.5          # CUSUM 허용드리프트
_CUSUM_H = 5.0          # CUSUM 임계(양면 ARL≈465). 더 길게는 h≈5.6~6
_M_PERSIST = 3          # 부호지속 최소봉(Gate D)
_M_STATE = 60           # 상태증분 lookback(Gate A)
_P_STATE = 1e-3         # Gate A 오경보율 → chi2_{1,.999}=10.83
_W_SHIFT = 60           # 동결채널 평균창(Gate B)
_K_SHIFT = 2.5          # 동결채널 mean-shift 배수(Gate B)
_UNITROOT_MARGIN = 0.02  # Gate C: rho>1-δ
_W_OU = 120             # 레벨 잔차 OU 적합 trailing 창
_W_LIVEVAR = 120        # live var(ztil) 모니터 창
_LIVEVAR_LO, _LIVEVAR_HI = 0.8, 1.2


@dataclass
class RelValConfig:
    """동결 아티팩트(사전 holdout 적합). 라이브 로드 전용."""
    q_beta: float
    R: float
    c_hat: float = 1.0          # 경험적 NIS 스케일 → live var(ztil)≈1
    beta0: float = 0.0          # 동결채널 계수(마지막 정상레짐)
    alpha0: float = 0.0
    sd_nustat: float = 1.0      # 동결채널 잔차 sd
    cusum_h: float = _CUSUM_H
    p0: float = 1e4             # diffuse prior


@dataclass
class RelValSignal:
    direction: str              # "LONG" | "SHORT" | "FLAT" | "NO_TRADE"
    z: float
    s: float                    # 레벨 잔차
    beta: float
    half_life: float
    break_flag: bool
    break_reasons: List[str]
    live_var_ok: bool
    warmed_up: bool


def _joseph(P, K, H, R):
    """Joseph form 공분산 갱신(소Q/RLS 극한 안정성 필수) + 대칭화."""
    I = np.eye(2)
    A = I - K @ H
    P_new = A @ P @ A.T + (K * R) @ K.T
    return 0.5 * (P_new + P_new.T)


class KalmanRelVal:
    """2-컴포넌트 KRV 필터. step()으로 봉 주입, signal()로 진입판단."""

    def __init__(self, cfg: RelValConfig, beta_init: float = 0.0, alpha_init: float = 0.0):
        self.cfg = cfg
        self.x = np.array([beta_init, alpha_init], float)      # 상태 평균
        self.P = np.eye(2) * cfg.p0                            # diffuse
        self.Q = np.diag([cfg.q_beta, 0.0])                    # q_alpha=0 고정
        self.R = cfg.R
        self.n = 0
        # 이력(게이트용)
        self._s: Deque[float] = deque(maxlen=max(_W_OU, _W_LIVEVAR) + 5)
        self._beta: List[float] = []
        self._pbeta: List[float] = []
        self._nustat: Deque[float] = deque(maxlen=_W_SHIFT + 5)
        self._ztil: Deque[float] = deque(maxlen=_W_LIVEVAR + 5)
        # warmup: P가 정상상태 근처로 수렴할 때까지(diffuse면 F_t≫R라 ztil~N(0,1) 깨짐)
        self.t_warmup = max(_W_OU, _M_STATE, 30)

    def step(self, log_py: float, log_px: float) -> float:
        """한 봉 주입. 레벨 잔차 s_t(=사전 one-step-ahead 예측오차) 반환. 인과적."""
        # PREDICT (causal: F_{t-1}만)
        self.P = self.P + self.Q
        H = np.array([[log_px, 1.0]])                          # 1x2
        # 레벨 잔차 = 사전계수로 본 괴리 (update 전!)
        s_t = float(log_py - (self.x[0] * log_px + self.x[1]))
        F = float((H @ self.P @ H.T).item()) + self.R          # 스칼라 >0
        K = (self.P @ H.T) / F                                 # 2x1
        # UPDATE
        self.x = self.x + (K.flatten() * s_t)
        self.P = _joseph(self.P, K, H, self.R)
        # 동결채널 잔차(Gate B) — 사전계수 아님, 동결계수
        nu_stat = float(log_py - (self.cfg.beta0 * log_px + self.cfg.alpha0))
        # 기록
        self._s.append(s_t)
        self._beta.append(float(self.x[0]))
        self._pbeta.append(float(self.P[0, 0]))
        self._nustat.append(nu_stat)
        self.n += 1
        return s_t

    # ── 게이트 ──────────────────────────────────────────────
    def _gate_state(self) -> bool:
        """A: 상태증분 χ² — 느린 β 드리프트 탐지(혁신 게이트가 0회 놓치던 케이스)."""
        if len(self._beta) <= _M_STATE:
            return False
        db = self._beta[-1] - self._beta[-1 - _M_STATE]
        var = _M_STATE * self.cfg.q_beta + self._pbeta[-1] + self._pbeta[-1 - _M_STATE]
        if var <= 0:
            return False
        return (db * db / var) > _CHI2_1_999

    def _gate_shift(self) -> bool:
        """B: 동결채널 평균이동 — 구조적 mean-shift."""
        if len(self._nustat) < _W_SHIFT or self.cfg.sd_nustat <= 0:
            return False
        rm = float(np.mean(list(self._nustat)[-_W_SHIFT:]))
        return abs(rm) > _K_SHIFT * self.cfg.sd_nustat

    def _ou_on_residual(self) -> Optional[ou_model.OUParams]:
        # 현재 봉 **제외** 직전 창으로 적합 → 정상레짐 통계(mu_s,sigma_s) 산출. 그래야 단발
        # 스파이크가 자기 분산을 부풀려 자기 z를 죽이지 않고 정상 대비 큰 z로 거래됨([4]).
        prior = list(self._s)[:-1]
        if len(prior) < max(40, _W_OU // 2):
            return None
        return ou_model.fit_ou(np.array(prior[-_W_OU:]))

    def _gate_unitroot(self, ou: Optional[ou_model.OUParams]) -> bool:
        """C: 회귀속도 붕괴 — rho→1 / half_life 폭증 / 회귀성 상실."""
        if ou is None:
            return True
        return (ou.b > 1 - _UNITROOT_MARGIN) or (not ou.is_mean_reverting())

    # NOTE: 부호지속 CUSUM 게이트는 **제거**(study_relval_kalman 실증). 레벨 잔차가
    # 강한 자기상관(phi~0.9)이라 건강한 평균회귀도 같은부호로 여러 봉 지속 → CUSUM이
    # 정상 데이터에서 ~30% 오경보. 통계검증 검증자가 예언한 결함. 구조붕괴 탐지는 상태드리프트
    # (A)·동결채널 평균이동(B)·회귀속도붕괴(C)로 충분(felt [3] 통과는 A 단독). 실증>사양.

    def signal(self) -> RelValSignal:
        """현재 봉 진입판단. step() 직후 호출. trailing/causal만 사용."""
        warmed = self.n >= self.t_warmup
        s_t = self._s[-1] if self._s else 0.0
        beta = self._beta[-1] if self._beta else 0.0
        ou = self._ou_on_residual()
        if ou is None or not warmed:
            return RelValSignal("NO_TRADE", 0.0, s_t, beta, float("inf"),
                                True, ["warmup_or_no_ou"], False, warmed)
        mu_s, sigma_s = ou.mu, (ou.sigma / math.sqrt(2 * ou.theta) if ou.theta > 0 else 0.0)
        if sigma_s <= 0:
            sigma_s = float(np.std(list(self._s)[-_W_OU:], ddof=1)) or 1.0
        z = (s_t - mu_s) / sigma_s
        ztil = z / max(self.cfg.c_hat, 1e-9)
        # live var(ztil)는 **현재 봉 제외** 직전 trailing으로 — 영구 R-오설정만 감지하고
        # 단발 스파이크가 자기 자신을 차단하지 않게(검증 [4] 요구: 큰 일시괴리는 거래 보존).
        prior = list(self._ztil)[-_W_LIVEVAR:]
        live_var = float(np.var(prior, ddof=1)) if len(prior) > 10 else 1.0
        live_var_ok = _LIVEVAR_LO <= live_var <= _LIVEVAR_HI
        self._ztil.append(ztil)

        reasons = []
        if self._gate_state():
            reasons.append("state_drift")
        if self._gate_shift():
            reasons.append("mean_shift")
        if self._gate_unitroot(ou):
            reasons.append("unitroot")
        brk = len(reasons) > 0

        hl = ou.half_life
        if brk or not live_var_ok:
            return RelValSignal("NO_TRADE", z, s_t, beta, hl, brk,
                                reasons or ["live_var"], live_var_ok, warmed)
        if z > _Z_ENTER:
            return RelValSignal("SHORT", z, s_t, beta, hl, False, [], live_var_ok, warmed)
        if z < -_Z_ENTER:
            return RelValSignal("LONG", z, s_t, beta, hl, False, [], live_var_ok, warmed)
        return RelValSignal("FLAT", z, s_t, beta, hl, False, [], live_var_ok, warmed)


# ── 오프라인 적합 헬퍼 ──────────────────────────────────────
def batch_ols(log_py: np.ndarray, log_px: np.ndarray) -> Tuple[float, float]:
    """전표본 OLS (β,α). Q=0 환원 검증 + R 초기화 + 동결계수 시드용."""
    X = np.column_stack([log_px, np.ones_like(log_px)])
    coef, *_ = np.linalg.lstsq(X, log_py, rcond=None)
    return float(coef[0]), float(coef[1])


def fit_R(log_py: np.ndarray, log_px: np.ndarray) -> float:
    """R = 전표본 OLS 잔차분산(단기 관측잡음 초기값)."""
    b, a = batch_ols(log_py, log_px)
    resid = log_py - (b * log_px + a)
    return float(np.var(resid, ddof=2))


def latest_signal(log_py: np.ndarray, log_px: np.ndarray,
                  calib_frac: float = 0.5, min_bars: int = 400) -> Optional[RelValSignal]:
    """두 정렬된 로그가격 시계열에서 최신 봉 RelValSignal 산출(라이브 shadow용, stateless).
    앞 calib_frac으로 R·c_hat·동결계수 보정(인과: 평가봉 이전), 전체 구동 후 마지막 signal 반환.
    데이터 부족(min_bars 미만)이면 None. 재계산식이라 재시작에 강건(상태 영속 불필요)."""
    log_py = np.asarray(log_py, float)
    log_px = np.asarray(log_px, float)
    n = len(log_py)
    if n < min_bars:
        return None
    c = max(int(n * calib_frac), 200)
    b0, a0 = batch_ols(log_py[:c], log_px[:c])
    R = fit_R(log_py[:c], log_px[:c])
    cfg0 = RelValConfig(q_beta=R * 1e-3, R=R, beta0=b0, alpha0=a0)
    cfg = calibrate(log_py[:c], log_px[:c], cfg0, b0, a0)
    f = KalmanRelVal(cfg, beta_init=b0, alpha_init=a0)
    last = None
    for i in range(n):
        f.step(log_py[i], log_px[i])
        last = f.signal()
    return last


def calibrate(log_py: np.ndarray, log_px: np.ndarray, cfg: RelValConfig,
              beta_init: float, alpha_init: float) -> RelValConfig:
    """CALIB holdout에서 c_hat(경험적 NIS 스케일) + sd_nustat를 보정해 새 cfg 반환.
    c_hat = warmed 구간 z의 표준편차 → live ztil=z/c_hat의 분산≈1(스펙 요구).
    인과성: 이 보정은 사전 holdout에서만, OOS와 분리(harness가 분리 단언)."""
    f = KalmanRelVal(cfg, beta_init=beta_init, alpha_init=alpha_init)
    zs = []
    for i in range(len(log_py)):
        f.step(log_py[i], log_px[i])
        s = f.signal()
        if s.warmed_up and np.isfinite(s.z) and not s.break_flag:
            zs.append(s.z)
    c_hat = float(np.std(zs, ddof=1)) if len(zs) > 20 else 1.0
    nustat = log_py - (cfg.beta0 * log_px + cfg.alpha0)
    sd_nustat = float(np.std(nustat, ddof=1)) or 1.0
    return RelValConfig(q_beta=cfg.q_beta, R=cfg.R, c_hat=max(c_hat, 1e-9),
                        beta0=cfg.beta0, alpha0=cfg.alpha0, sd_nustat=sd_nustat,
                        cusum_h=cfg.cusum_h, p0=cfg.p0)
