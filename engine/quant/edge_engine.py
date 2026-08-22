"""
EdgeEngine — 정량 엣지모델 오케스트레이터.

봉 + 지표 + (선택)적합된 모델을 받아 단일 EdgeDecision을 낸다. **AI 의존 없음**(Gemini
다운에도 동작), **open_position 호출 없음**(Phase A shadow는 거래 0; Phase B/C에서만 격리
PositionManager에 연결).

판단 흐름:
  1) 변동성 예측(volatility.forecast) → SL/TP 거리, 보유기간 기대이동.
  2) OU 신호(ou_model) — 재현된 유일 엣지(극단 과확장 페이드)를 적합기반 z-score로 트리거.
     라이브는 적합된 OUParams 아티팩트를 주입받고, 없으면 현재 df로 즉석 OLS 적합(폴백).
  3) 확률: 학습된 prob_model 아티팩트가 있으면 보정 p(SL전 TP)를, 없으면 None →
     **규칙기반 EV(OU 기대이동)**로 폴백. (지금은 데이터 부족 → 규칙기반)
  4) EV(R) = 비용차감. 양(+)이고 방향이 서면 진입후보.
  5) 사이징: p가 있을 때만 Kelly. 규칙기반/shadow에서는 0계약(관측만).

핵심: 임계·파라미터는 상수 분리. config 플래그로 기본 비활성(라이브 무영향).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from engine.config import CONFIG
from engine.quant import costs, features, jumps, ou_model, sizing
from engine.quant import volatility as vol
from engine.quant.prob_model import ProbModel

# --- 상수(라이브 보정 대상, 분리 보관) ---
# 트리거: |dev13|=(price−EMA13)/ATR ≥ 2.3 **+ 캔들 턴확인**.
# (diag_two 2026-07-11: 진짜 엣지는 임계값이 아니라 "닫힌 봉의 되돌림 캔들" 확인이었음.
#  순수 dev 부호 진입(구 방식)은 CL PF1.18/GC PF1.13로 밋밋 — 특히 GC는 2.3까지 낮추면 PF0.98(손실).
#  턴확인(LONG:close>open, SHORT:close<open)을 넣으면 같은 2.5에서 CL PF2.84/GC PF5.89로 점프.
#  턴확인 있는 상태에서만 2.5→2.3 인하가 안전: 발화 약2배(CL 12→27, GC 10→20)에 PF 1.76/3.62 유지.)
_DEV_ENTER = 2.3
_OU_Z_ENTER = 2.0          # (deprecated, train_prob_model 호환용 보존 — 라이브 트리거엔 미사용)
_HORIZON_BARS = 10         # 보유기간(트리플배리어 max_hold와 정합)
_SL_VOL_MULT = 2.5         # SL = max(min, 이 배수 × horizon 변동성) — 노이즈(≈2.5ATR) 위
_TP_R_DEFAULT = 1.0        # 기본 손익비(R). 모델/OU EV로 조정 가능
_MIN_EV_R = 0.05           # 규칙기반 진입 최소 EV(R), 비용차감 후


@dataclass
class EdgeDecision:
    direction: str               # "LONG" | "SHORT" | "NONE"
    source: str                  # "prob_model" | "ou_rule" | "none"
    p_target: Optional[float]    # 보정확률(모델 있을 때만)
    ev_r: float                  # 비용차감 기대 R
    sl_points: float
    tp_points: float
    tp_r: float
    size_contracts: int          # shadow/규칙기반=0
    ou_z: float
    half_life: float
    vol_sigma_bar: float
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def actionable(self) -> bool:
        return self.direction != "NONE" and self.ev_r > 0


def evaluate(asset, df_5m: pd.DataFrame, df_1m: Optional[pd.DataFrame], df_daily, regime,
             ind, ou_params: Optional[ou_model.OUParams] = None,
             prob: Optional[ProbModel] = None,
             seasonality: Optional[Dict[int, float]] = None) -> EdgeDecision:
    """단일 자산 엣지 판정. asset=AssetSpec, regime=RegimeState(duck-typed: .tradeable)."""
    none = EdgeDecision("NONE", "none", None, 0.0, 0.0, 0.0, _TP_R_DEFAULT, 0,
                        0.0, float("inf"), 0.0)
    if df_5m is None or len(df_5m) < 60:
        return none
    # regime이 매매불가면 즉시 NONE(이벤트 블랙아웃 등). duck-typed.
    if regime is not None and getattr(regime, "tradeable", True) is False:
        none.diagnostics["blocked"] = "regime_not_tradeable"
        return none

    sym = asset.symbol
    price = float(df_5m["Close"].iloc[-1])

    # 1) 변동성 예측
    vf = vol.forecast(df_5m, seasonality=seasonality)
    sigma_bar = vf.sigma_bar
    horizon_pts = vf.horizon_points(_HORIZON_BARS)

    # 2) 트리거 — |dev13|≥_DEV_ENTER ATR + **되돌림 캔들 턴확인**, 둘 다 같은 *닫힌* 봉에서.
    # diag_two 2026-07-11: dev와 턴확인을 같은 닫힌 봉에서 봐야 백테와 정합(=검증된 엣지). 마지막
    # 봉은 forming일 수 있어 iloc[:-1]로 자름. (구 방식: live current_price로 dev → 순수 부호 진입
    # =칼받기, CL PF1.18/GC PF1.13. 닫힌봉 dev+턴확인 → CL PF2.84/GC PF5.89. ext_fade와 동일 관례.)
    closed = df_5m.iloc[:-1] if len(df_5m) >= 2 else df_5m
    if ou_params is None:
        dev_series = ou_model.deviation_series(closed, anchor="ema13", atr_units=True)
        ou_params = ou_model.fit_ou(dev_series)
    dev_ser = ou_model.deviation_series(closed, anchor="ema13", atr_units=True)
    dev_ser = dev_ser[np.isfinite(dev_ser)]
    dev_now = float(dev_ser[-1]) if dev_ser.size else 0.0
    if abs(dev_now) < _DEV_ENTER:
        none.vol_sigma_bar = sigma_bar
        none.diagnostics["reason"] = f"no_signal dev={dev_now:.2f}(<{_DEV_ENTER}ATR)"
        return none

    # 방향: dev 부호로만 결정(가격vsEMA13) — 아래 과확장(dev<0)→LONG 반등, 위(dev>0)→SHORT.
    direction = "LONG" if dev_now < 0 else "SHORT"
    # OU 신호는 EV(기대회귀)·half_life 계산용. z_enter=0으로 항상 산출(방향은 dev로 이미 결정).
    ou_sig = ou_model.signal(ou_params, dev_now, horizon_bars=_HORIZON_BARS, z_enter=0.0)

    # 턴확인: dev를 만든 그 닫힌 봉이 페이드 방향 되돌림 캔들인지 (LONG:close>open / SHORT:close<open).
    tb = closed.iloc[-1]
    tb_o, tb_c = float(tb["Open"]), float(tb["Close"])
    turn_ok = (tb_c > tb_o) if direction == "LONG" else (tb_c < tb_o)
    if not turn_ok:
        none.ou_z = ou_sig.z
        none.vol_sigma_bar = sigma_bar
        none.diagnostics = {"reason": f"no_turn_confirm dev={dev_now:.2f} dir={direction}"}
        return none

    # ── 자산 게이트: OU 페이드 엣지는 검증된 자산만 ──
    # study_edge_trend_gate(2026-06-23): MNQ 페이드 −EV(avg_r−0.13/PF0.71), CL +EV(+0.30/PF14).
    # 메모리 project_cl_extension_fade_0618: "CL 극단이격 페이드만 실재"(reversal도 CL전용).
    # → MNQ는 페이드 안 함(엣지 없음). 잠정 CL·GC만. config.EDGE_FADE_ASSETS로 조정.
    allowed = getattr(CONFIG, "EDGE_FADE_ASSETS", ("CL", "GC"))
    if sym not in allowed:
        none.ou_z = ou_sig.z
        none.vol_sigma_bar = sigma_bar
        none.diagnostics = {"reason": f"fade_disabled_for_{sym}(no edge)"}
        return none

    # ── crash/soar 칼받기 차단 ──
    # 사용자 관찰(강한 하락추세 중 LONG 페이드 반복손실) 교정: 급락 중 LONG / 급등 중 SHORT 금지.
    if ind is not None:
        if direction == "LONG" and getattr(ind, "is_crashing", False):
            none.ou_z = ou_sig.z; none.vol_sigma_bar = sigma_bar
            none.diagnostics = {"reason": "block_long_into_crash"}
            return none
        if direction == "SHORT" and getattr(ind, "is_soaring", False):
            none.ou_z = ou_sig.z; none.vol_sigma_bar = sigma_bar
            none.diagnostics = {"reason": "block_short_into_soar"}
            return none

    atr_5m = float(getattr(ind, "atr_5m", 0.0)) or vf.bar_points()

    # 3) SL/TP — 변동성 기반. SL은 노이즈(≈2.5ATR) 위로, vol horizon과 큰 쪽.
    sl_floor = asset.min_sl_ticks * asset.tick_size
    sl_points = max(sl_floor, max(_SL_VOL_MULT * atr_5m, 0.5 * horizon_pts))
    sl_points = min(sl_points, asset.max_sl_ticks * asset.tick_size * 2.0)

    # 4) 확률 + EV
    cost_r = costs.cost_in_r(sym, sl_points, vol_ratio=float(getattr(ind, "vol_ratio", 1.0)))
    if prob is not None:
        md = features.multiday_context(df_5m)
        js = jumps.analyze(df_5m)
        jdict = {"jump_ratio": js.jump_ratio, "max_bar_share": js.max_bar_share}
        _, fvec = features.assemble(ind, ou_z=ou_sig.z, ou_exp_move=ou_sig.expected_move,
                                    multiday=md, jump=jdict)
        p = prob.predict_proba(fvec)
        tp_r = _TP_R_DEFAULT
        ev_r = p * tp_r - (1 - p) * 1.0 - cost_r
        source = "prob_model"
        sz = sizing.size(p, tp_r, n_samples=prob.n_train)
        size_contracts = sz.contracts if ev_r > 0 else 0
        diag = {"p": round(p, 3), "cost_r": round(cost_r, 3), "kelly": sz.reason}
    else:
        # 규칙기반 폴백: OU 기대 회귀이동(R단위) − 비용. 확률 미보정 → 사이즈 0(shadow).
        exp_move_pts = ou_sig.expected_move * atr_5m   # dev는 ATR단위 → 포인트 환산
        tp_points_target = max(exp_move_pts, 0.0)
        tp_r = tp_points_target / sl_points if sl_points > 0 else 0.0
        p = None
        ev_r = tp_r - cost_r          # 기대이동을 그대로 EV 프록시로(보수적: 미달성확률 무시 안 함은 다음단계)
        source = "ou_rule"
        size_contracts = 0
        diag = {"exp_move_atr": round(ou_sig.expected_move, 2), "cost_r": round(cost_r, 3)}

    tp_points = tp_r * sl_points
    if ev_r < (_MIN_EV_R if source == "ou_rule" else 0.0):
        none.direction = "NONE"
        none.ou_z = ou_sig.z
        none.ev_r = ev_r
        none.vol_sigma_bar = sigma_bar
        none.diagnostics = {**diag, "reason": f"ev_below_min {ev_r:.3f}"}
        return none

    return EdgeDecision(
        direction=direction, source=source, p_target=p, ev_r=float(ev_r),
        sl_points=float(sl_points), tp_points=float(tp_points), tp_r=float(tp_r),
        size_contracts=int(size_contracts), ou_z=float(ou_sig.z),
        half_life=float(ou_sig.half_life), vol_sigma_bar=float(sigma_bar),
        diagnostics=diag,
    )
