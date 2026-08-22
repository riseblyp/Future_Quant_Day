"""
정보성 변동성 레짐 알림 — 자산별 변동성지수 중심(^VXN/^OVX/^GVZ) + SPX VIX 텀 보조.

★ 거래 신호가 아니다(엣지 미검증). 수동매매 시 '내 자산이 지금 어떤 변동성 레짐인가' 맥락용.

설계 이유(2026-06-24 check_today_vol): SPX VIX(=S&P500)는 사용자 자산(MNQ/CL/GC) 변동성을
대표 못함 — 나스닥 VXN 31·금 GVZ 31(+22%)인데 VIX 19라 SPX만 보면 '평온'으로 오판. 그래서:
  · 메인: 자산별 변동성지수(config vol_ticker ^VXN/^OVX/^GVZ)의 **인과 롤링 분위 레짐 전환** +
    단기 급등. 자산 변동성지수는 단일계열(텀구조 없음)이라 콘탱고/백워 대신 '수준 분위'로 판정.
  · 보조: SPX VIX 텀(VIX1D vs VIX) 콘탱고/백워데이션 = 시장 전체 위험. 0DTE 만기롤 노이즈 필터.
레짐 해석 맥락(VolRegime 백테 근거): 고변동=평균회귀장(페이드 우대), 저변동=추세장(추세 우대).
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

# 자산별 변동성지수 레짐(롤링 분위)
_VOL_LOOKBACK = 300       # 인과 롤링 분위 창(봉)
# 히스테리시스: 진입은 엄격(0.80/0.20), 해제는 느슨(0.62/0.38)해 경계 진동 흡수(스팸 방지)
_HIGH_PCTL = 0.80        # 분위 ≥ → 고변동 진입
_HIGH_EXIT = 0.62        # < → 고변동 해제
_LOW_PCTL = 0.20         # ≤ → 저변동 진입
_LOW_EXIT = 0.38         # > → 저변동 해제
_TRANS_COOLDOWN = 7200.0  # 자산별 레짐 전환 알림 쿨다운(2h)
_SPIKE_WIN = 6          # 단기 급등 측정(봉, ~30분)
_SPIKE_PCT = 0.12       # +12% → 변동성 급등
_SPIKE_COOLDOWN = 1800.0
# SPX VIX 텀(보조)
_BACKWARD_SLOPE = 1.0
_CONTANGO_SLOPE = -2.0
_VIX1D_SPIKE = 1.30      # VIX1D +30%
_VIX_CONFIRM = 0.05      # 동시에 VIX(30d)도 +5%↑여야 진짜(아니면 0DTE 롤 노이즈)
_NOTE = "<i>참고 시장맥락 · 거래신호 아님(엣지 미검증)</i>"

_LABEL = {"MNQ": "나스닥", "CL": "원유", "GC": "금"}


class VolRegimeAlerter:
    def __init__(self):
        # 자산별 (상태키 = (sym, kind), kind ∈ {"30D","0DTE"})
        self._asset_state: Dict[tuple, str] = {}
        self._asset_spike_ts: Dict[tuple, float] = {}
        self._asset_trans_ts: Dict[tuple, float] = {}
        self._asset_dte: Dict[str, int] = {}   # 0DTE 만기롤 추적
        # SPX 텀(보조)
        self._spx_state: Optional[str] = None
        self._prev_vix1d: Optional[float] = None
        self._prev_vix: Optional[float] = None
        self._spx_spike_ts: float = 0.0

    @staticmethod
    def _gap_line(anchor: Optional[dict]) -> str:
        """현재가 vs 평균(EMA13·세션평균) 갭 라인. 페이드 자리 판단 맥락.
        anchor={price, ema13, atr, sess_mean}. edge OU 페이드는 |price−EMA13|/ATR≥2.5에서 트리거."""
        if not anchor:
            return ""
        p = anchor.get("price")
        e = anchor.get("ema13")
        a = anchor.get("atr") or 0
        sm = anchor.get("sess_mean")
        if not p or not e or a <= 0:
            return ""
        line = f"📍 현재 {p:.2f} | EMA13 {e:.2f} (갭 {p-e:+.2f}, {(p-e)/a:+.1f}ATR)"
        if sm:
            line += f" | 세션평균 {sm:.2f} ({(p-sm)/a:+.1f}ATR)"
        return line + "\n"

    # ── 메인: 자산별 변동성지수 레짐 (30D 지수 또는 0DTE model-free IV) ──
    def update_asset_vol(self, sym: str, vol_series, kind: str = "30D",
                         dte: Optional[int] = None, anchor: Optional[dict] = None) -> List[str]:
        """자산 변동성 시계열 → 롤링분위 레짐 전환·급등 메시지.
        kind='30D'(^VXN/^OVX/^GVZ) | '0DTE'(우리 계산 model-free 단기 IV).
        0DTE는 절대수준 불안정(만기임박/핀리스크)이라 절대값 아닌 롤링분위로 판정 + 만기롤 급등 필터."""
        s = np.asarray([v for v in vol_series if v == v and v > 0], float)
        if s.size < 30:
            return []
        cur = float(s[-1])
        win = s[-_VOL_LOOKBACK:]
        pctl = float((win <= cur).mean())
        lbl = _LABEL.get(sym, sym)
        is0 = kind == "0DTE"
        tag = f"{sym} 0DTE" if is0 else sym
        desc = "단기변동성(0DTE)" if is0 else "변동성"
        unit = "0DTE IV" if is0 else "vol지수"
        skey = (sym, kind)
        msgs: List[str] = []
        gap = self._gap_line(anchor)   # 현재가 vs EMA13/세션평균 갭(페이드 자리 맥락)
        # 0DTE는 옵션데이터 15분지연+개장직후 stale이라 급변장 부정확 — 강한 경고
        note = (_NOTE + " ⚠️0DTE는 옵션 15분지연 — 급변장(폭락 등)엔 부정확·후행" if is0 else _NOTE)

        # 히스테리시스
        prev = self._asset_state.get(skey)
        if prev == "HIGH":
            regime = "HIGH" if pctl >= _HIGH_EXIT else ("LOW" if pctl <= _LOW_PCTL else "MID")
        elif prev == "LOW":
            regime = "LOW" if pctl <= _LOW_EXIT else ("HIGH" if pctl >= _HIGH_PCTL else "MID")
        else:
            regime = "HIGH" if pctl >= _HIGH_PCTL else ("LOW" if pctl <= _LOW_PCTL else "MID")

        now = time.time()
        cooled = now - self._asset_trans_ts.get(skey, 0) > _TRANS_COOLDOWN
        if prev is not None and regime != prev and regime in ("HIGH", "LOW") and cooled:
            self._asset_trans_ts[skey] = now
            if regime == "HIGH":
                env = "오늘 단기 변동성 고조" if is0 else "고변동 레짐"
                msgs.append(
                    f"📊 <b>[{tag}] {desc} 확대</b> ({lbl} {unit} {cur:.1f}, 분위 {pctl*100:.0f}%)\n"
                    f"{gap}{env}(되돌림이 잦은 환경, 백테 근거). ※이것만으론 진입 X — "
                    f"가격이 EMA13서 ±2.5ATR 벌어져 edge가 트리거할 때만 페이드 후보. {note}")
            elif regime == "LOW":
                env = "오늘 단기 변동성 진정" if is0 else "저변동 레짐"
                msgs.append(
                    f"📊 <b>[{tag}] {desc} 진정</b> ({lbl} {unit} {cur:.1f}, 분위 {pctl*100:.0f}%)\n"
                    f"{gap}{env}(추세 지속이 잦은 환경). ※이것만으론 진입 X — 추세장 성격, "
                    f"역추세 페이드 주의. {note}")

        # 단기 급등 — 0DTE는 만기롤(dte 변경) 시 급등 억제(점프 노이즈)
        roll_ok = True
        if is0:
            roll_ok = (dte is not None and self._asset_dte.get(sym) == dte)
            if dte is not None:
                self._asset_dte[sym] = dte
        if roll_ok and s.size > _SPIKE_WIN:
            base = float(s[-1 - _SPIKE_WIN])
            if base > 0 and cur / base - 1 >= _SPIKE_PCT and now - self._asset_spike_ts.get(skey, 0) > _SPIKE_COOLDOWN:
                self._asset_spike_ts[skey] = now
                msgs.append(
                    f"⚡ <b>[{tag}] {desc} 급등</b> {lbl} {base:.1f}→{cur:.1f} "
                    f"(+{(cur/base-1)*100:.0f}%, ~30분)\n{gap}단기 변동성 확대 — 이벤트 가능. "
                    f"방향·진입 신호 아님(변동성 크기 정보). {note}")

        self._asset_state[skey] = regime
        return msgs

    # ── 보조: SPX VIX 텀(콘탱고/백워데이션, 시장 전체) ───────────
    def update(self, vt) -> List[str]:
        """SPX VIX 텀(VolTerm). 콘탱고↔백워데이션 전환 + VIX1D 스파이크(만기롤 필터)."""
        msgs: List[str] = []
        slope = vt.vix1d - vt.vix
        state = ("BACKWARDATION" if slope > _BACKWARD_SLOPE
                 else "CONTANGO" if slope < _CONTANGO_SLOPE else "NEUTRAL")
        if self._spx_state and state != self._spx_state:
            if state == "BACKWARDATION":
                msgs.append(
                    f"📊 <b>SPX VIX 백워데이션</b> (VIX1D {vt.vix1d:.1f} &gt; VIX {vt.vix:.1f})\n"
                    f"시장 전체 단기 스트레스 진입. {_NOTE}")
            elif state == "CONTANGO" and self._spx_state == "BACKWARDATION":
                msgs.append(f"📊 <b>SPX VIX 콘탱고 복귀</b> (VIX1D {vt.vix1d:.1f} &lt; VIX {vt.vix:.1f}). {_NOTE}")

        # VIX1D 스파이크 — 단 0DTE 만기롤 노이즈 필터(VIX도 동반 상승해야 진짜)
        now = time.time()
        if (self._prev_vix1d and self._prev_vix
                and vt.vix1d >= self._prev_vix1d * _VIX1D_SPIKE
                and now - self._spx_spike_ts > _SPIKE_COOLDOWN):
            vix_chg = vt.vix / self._prev_vix - 1 if self._prev_vix > 0 else 0
            if vix_chg >= _VIX_CONFIRM:   # 텀 전체 상승 → 진짜 스트레스
                self._spx_spike_ts = now
                pct = (vt.vix1d / self._prev_vix1d - 1) * 100
                msgs.append(
                    f"⚡ <b>SPX VIX1D 스파이크</b> {self._prev_vix1d:.1f}→{vt.vix1d:.1f} (+{pct:.0f}%)\n"
                    f"시장 전체 0DTE 변동성 급등(VIX 동반↑ 확인). {_NOTE}")
            # else: VIX1D만 점프(VIX 정체) = 0DTE 만기롤 노이즈 → 억제

        self._spx_state = state
        self._prev_vix1d = vt.vix1d
        self._prev_vix = vt.vix
        return msgs
