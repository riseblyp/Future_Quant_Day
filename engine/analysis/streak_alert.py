"""
5분봉 8연속 동일 캔들(양봉/음봉) 모니터링 알림 — AI 파이프라인과 완전 분리.

목적
  - 직전 closed 5m 캔들 기준 같은 방향 8개 이상 연속이면 텔레그램 알림.
  - regime + GEX를 룰로 해석해 추세지속(continuation) 또는 평균회귀(mean-reversion)
    베팅 방향과 목표가를 메시지에 포함.
  - 자동 매매에는 절대 개입하지 않음. AI 프롬프트에도 주입하지 않음. 정보성 알림 only.

재알림 정책
  - 8 도달 시 1회 → 9·10·11... 침묵 → 방향 전환/doji로 streak 깨질 때 broken 1회 →
    이후 새 8연속 형성 시 재발화.
  - bar timestamp 기반 idempotent: 같은 closed bar에 대해 두 번 처리하지 않음.

bar 인덱싱 주의
  - engine.core.analyze() 내부에서 df_5m.iloc[-1]은 현재가로 mutate된 "현재 형성 중인 바".
  - 따라서 streak 카운트는 df_5m.iloc[-2]부터 역순으로 진행.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
import pytz

from engine.analysis.indicators import IndicatorSnapshot
from engine.analysis.regime import RegimeState, RegimeType

logger = logging.getLogger("StreakAlert")

_KST = pytz.timezone("Asia/Seoul")
_UTC = pytz.utc
_STREAK_THRESHOLD = 8

# ── 데이터 신선도(recency) 가드 (2026-06-17 오탐 진단) ──────────
# Yahoo 5분봉 피드는 종종 10~20분 지연/결손된다. 알람은 "df_5m.index[-1]이 곧
# 현재 형성 중인 봉"이라 가정하고 발화하는데, 피드가 지연되면 *이미 끝난 과거 상승
# 구간*을 현재처럼 알린다(예: 17:10~17:45 양봉8연속이 18:01에 발화 → 그 사이 17:50부터
# 하락 시작했는데도 "양봉 8연속" 알림). detect_streak 수학 자체는 옳으나, 신선도 검증이
# 없던 게 근본 원인. 형성 봉이 현재 슬롯보다 _MAX_BARS_BEHIND 슬롯 넘게 뒤처지면 억제.
_MAX_BARS_BEHIND = 1   # 0=현재슬롯, 1=직전슬롯(신규봉 미배달, 허용), ≥2=지연 → 억제

# Dominance 알람 — 20봉 윈도우 안에 양봉/음봉 비율 ≥80% + 윈도우 첫 봉 open 대비
# 마지막 봉 close가 같은 방향으로 net 상승/하락한 경우 발화.
# streak_8과 달리 매 5분마다 윈도우가 이동해 spam 위험 → 알람 사이 10봉(50분) cooldown.
# 방향 무관 cooldown (사용자 명시).
_DOMINANCE_WINDOW = 20
_DOMINANCE_RATIO = 0.80
_DOMINANCE_COOLDOWN_BARS = 10

# 추세 지속 ATR 배수
_CONT_TARGET_ATR_TREND = 1.5
_CONT_TARGET_ATR_WEAK = 1.0

# ── 추세지속 확신 게이트 (ADX·DI) ──────────────────────────
# 실증 근거(scratch_dominance_study, NQ 5m 3주·31 dominance 이벤트):
#   - dominant 방향 추격(=구 룰의 continuation)은 ADX≥18 전체에서 승률 41.9%·
#     기대값 -0.40 ATR로 적자. 손실은 ADX 18~30 "약한 dominance"(chop)에서 발생.
#   - ADX≥35에서만 지속 우위(승률 56~64%, 기대 +0.66 ATR). 같은 고ADX라도
#     DI 스프레드가 약하면(추세 방향 확신 부족) 승률 50%(동전).
# 따라서 ADX 레벨 + 방향성 DI 스프레드로 확신 등급을 매겨 추격 여부를 가른다.
_ADX_CONT_STRONG = 35.0   # 이상: 강한 추세 → 정상 continuation
_ADX_CONT_MIN = 28.0      # 이상~STRONG 미만: 약한 continuation(타겟 축소·익절 짧게)
_DI_CONT_STRONG = 30.0    # dominant 방향 (+DI - -DI) 스프레드 ≥ 이 값이라야 STRONG
# ADX 극단(아래 값↑): DI 격차가 부족해도 추세가 명백 → STRONG으로 인정.
# 근거: DI는 14기간 평활이라 후행 → 급락/급등 초기엔 ADX(세기)는 치솟아도
# -DI/+DI 격차가 아직 못 벌어짐. 2026-06-05 폭락(ADX 50.7)이 di_spread<30 때문에
# "약한 지속"으로 강등돼 폴백조차 약하게 잡힌 케이스 대응.
_ADX_CONT_EXTREME = 45.0

# 평균회귀 최소 과확장(EMA13에서 ATR 이격). 실증:
# - scratch_meanrev_study: 중간 과확장 페이드는 동전/−. |dev|≥2.5만 +EV. mean-slope 기각.
# - scratch_anchor_study(Stream2): 앵커 비교 — 지연 적을수록 우월(EMA9>13>21>34, 단조).
#   세션앵커드평균·전일종가는 최악(지연없는 고정앵커=추세프록시, 회귀 안 함).
#   → 5분봉 회귀는 '최근가로의 단기 스냅백'. EMA13이 견고 최적(3자산 +0.51~0.64, EMA21보다↑).
_MR_MIN_DEV_ATR = 2.5

# 변동성 레짐 조건화(Stream 3 실증, NQ/CL/GC):
# 저변동=추세추종 +EV/페이드 −EV, 고변동=페이드 +EV/추세추종 −EV. (저↔고 역전)
#   CONT: LOW 54%/+0.37, HIGH 46%/−0.22.  FADE(|dev|≥2.5): LOW 49%/−0.42, HIGH 63%/+0.41.
_VOL_HIGH = 0.66        # atr_pct ≥ → 고변동(추세추종 강등, 평균회귀 우세)
_MR_MIN_VOL_PCT = 0.60  # 평균회귀는 고변동에서만 +EV → atr_pct ≥ 이 값일 때만 발화

# WEAK(ADX<MIN 또는 DI가 dominant 반대) 구간 동작 — 자산별:
#   심볼이 집합에 있으면 역방향 페이드(평균회귀) 신호, 없으면 추격 보류(NEUTRAL).
#
# 2026-06-18 재검증으로 비움(전 자산 NEUTRAL):
#   - 기존 {MNQ,NQ}는 scratch_study_all(NQ WEAK 페이드 +0.6~1.5 ATR) 근거였으나,
#     streak≥8 & ADX<28 페이드 재백테스트에서 NQ n=14 −$108/PF0.74(음), CL n=7 −$99,
#     GC n=7 +$85 — 표본 모두 7~14로 무의미하고 NQ는 오히려 음전. 어느 자산도 robust +EV 아님.
#   - 세션 일관 원칙("저확신/횡보 페이드 금지")과도 부합 → 약추세엔 베팅 보류(NEUTRAL).
#   - ★주의: CL의 페이드 엣지는 이 'streak 약추세' 맥락이 아니라 '극단 EMA13 이격' 맥락에
#     있다(scratch_fade_strategy_backtest: CL EXT≥2.0 PF1.4~1.8). 그건 reversal의 별도
#     extension-fade 트리거로 구현됨 — 여기 집합엔 추가하지 않는다(맥락 다름).
#   - 더 큰 표본 쌓이면 재평가. 되돌리려면 {"MNQ","NQ"} 복원.
_FADE_ON_WEAK_SYMBOLS: set = set()


@dataclass
class StreakState:
    """Per-symbol persistent state."""
    # ── streak_8 (8연속 양/음봉) — broken까지 침묵 후 재발화 ──
    direction: Optional[str] = None      # "BULL" | "BEAR" | None (currently tracking)
    count: int = 0                        # last known count
    alerted: bool = False                 # 8-alert이 현재 streak에 대해 이미 발화됨
    last_processed_bar_ts: Optional[str] = None  # 마지막으로 처리한 closed bar의 ISO timestamp
    last_alert_kst: Optional[str] = None
    # ── dominance_20 (20봉 중 80%) — 10봉 cooldown 후 재발화 ──
    dom_direction: Optional[str] = None         # 마지막 dominance 알림의 방향
    dom_last_alert_bar_ts: Optional[str] = None # 마지막 dominance 알림이 발생한 closed bar의 ts
    dom_count_at_alert: int = 0                 # 마지막 알림 시 dominant 봉 수
    dom_last_alert_kst: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "StreakState":
        return cls(
            direction=d.get("direction"),
            count=int(d.get("count", 0)),
            alerted=bool(d.get("alerted", False)),
            last_processed_bar_ts=d.get("last_processed_bar_ts"),
            last_alert_kst=d.get("last_alert_kst"),
            dom_direction=d.get("dom_direction"),
            dom_last_alert_bar_ts=d.get("dom_last_alert_bar_ts"),
            dom_count_at_alert=int(d.get("dom_count_at_alert", 0)),
            dom_last_alert_kst=d.get("dom_last_alert_kst"),
        )


@dataclass
class StreakBetDecision:
    """룰 기반 베팅 판단."""
    bias: str               # "LONG" | "SHORT" | "NEUTRAL" | "SKIP"
    logic: str              # "continuation" | "mean_reversion" | "no_edge" | "skip"
    target: Optional[float]
    rationale: str          # 한국어 근거 한 줄
    target_method: str = "" # "ATR×1.5" / "ZG" / "VWAP" 등


def detect_streak(df_5m: pd.DataFrame, min_count: int = 1) -> Tuple[Optional[str], int]:
    """
    df_5m.iloc[-1] (현재 형성 중인 바)를 제외하고, df_5m.iloc[-2]부터 역순으로
    같은 방향(close>open=BULL, close<open=BEAR) 연속 카운트.

    close == open (doji) 또는 방향 전환 시 종료.
    바가 부족하면 (None, 0) 반환.
    """
    if df_5m is None or len(df_5m) < 2:
        return None, 0
    # iloc[:-1] = 마지막(형성 중) 바 제외 → 가장 최근 closed 바가 iloc[-1]
    closed = df_5m.iloc[:-1]
    if len(closed) == 0:
        return None, 0

    last = closed.iloc[-1]
    o, c = float(last["Open"]), float(last["Close"])
    if c > o:
        direction = "BULL"
    elif c < o:
        direction = "BEAR"
    else:
        return None, 0  # doji

    count = 1
    # 역순으로 직전 바들 확인
    for i in range(len(closed) - 2, -1, -1):
        row = closed.iloc[i]
        ro, rc = float(row["Open"]), float(row["Close"])
        if direction == "BULL" and rc > ro:
            count += 1
        elif direction == "BEAR" and rc < ro:
            count += 1
        else:
            break

    if count < min_count:
        return direction, count
    return direction, count


def _last_closed_bar_ts(df_5m: pd.DataFrame) -> Optional[str]:
    """가장 최근 closed 5m 바의 timestamp 문자열."""
    if df_5m is None or len(df_5m) < 2:
        return None
    try:
        return str(df_5m.index[-2])
    except Exception:
        return None


def is_data_stale(
    df_5m: pd.DataFrame,
    now_utc: Optional[datetime] = None,
    max_bars_behind: int = _MAX_BARS_BEHIND,
) -> bool:
    """형성 중인 봉(df_5m.index[-1])이 현재 5분 슬롯보다 너무 뒤처졌는지.

    True면 피드가 지연/결손되어 streak이 *과거 구간*을 가리키므로 알람을 억제해야 함.
    판단 불가(인덱스 비datetime 등) 시 False(기존 동작 유지 — 억제 안 함).
    """
    try:
        if df_5m is None or len(df_5m) < 2:
            return False
        if not isinstance(df_5m.index, pd.DatetimeIndex):
            return False  # 비datetime 인덱스 → 판단 불가
        forming = pd.Timestamp(df_5m.index[-1])
        if forming.tzinfo is None:
            forming = forming.tz_localize("UTC")
        else:
            forming = forming.tz_convert("UTC")
        now_ts = pd.Timestamp(now_utc if now_utc is not None else datetime.now(_UTC))
        if now_ts.tzinfo is None:
            now_ts = now_ts.tz_localize("UTC")
        else:
            now_ts = now_ts.tz_convert("UTC")
        now_floor = now_ts.floor("5min")
        slots_behind = round((now_floor - forming).total_seconds() / 300.0)
        return slots_behind > max_bars_behind
    except Exception:
        return False


def _bars_between(ts1: Optional[str], ts2: Optional[str]) -> int:
    """두 ISO bar timestamp 사이의 5분 봉 개수 (정수 추정).
    ts1, ts2가 같으면 0. ts1이 더 과거면 양수. 파싱 실패 시 0.
    """
    if not ts1 or not ts2:
        return 0
    try:
        t1 = pd.Timestamp(ts1)
        t2 = pd.Timestamp(ts2)
        diff = (t2 - t1).total_seconds()
        return max(0, int(round(diff / 300.0)))  # 5분=300초
    except Exception:
        return 0


def detect_dominance(
    df_5m: pd.DataFrame,
    window: int = _DOMINANCE_WINDOW,
    ratio: float = _DOMINANCE_RATIO,
) -> Tuple[Optional[str], int, int, Optional[float], Optional[float]]:
    """
    직전 window개 closed bar에서 한 방향 봉의 비율 ≥ ratio AND
    윈도우 첫 봉 open 대비 마지막 봉 close가 같은 방향으로 net 변동했을 때 발화.

    df_5m.iloc[-1]은 현재 형성 중인 바라 제외, df_5m.iloc[-2]가 윈도우 마지막 봉.
    doji(close==open)는 양/음 둘 다 카운트 제외.

    Returns:
        (direction, dominant_count, total, window_start_open, window_end_close)
        direction: "BULL" | "BEAR" | None
        dominant_count: 우세한 방향 봉 수 (직선 비교용)
        total: 윈도우 봉 수 (보통 window와 동일, 부족 시 0)
    """
    if df_5m is None or len(df_5m) < window + 1:
        return None, 0, 0, None, None
    closed = df_5m.iloc[:-1]
    if len(closed) < window:
        return None, 0, 0, None, None
    win = closed.iloc[-window:]
    bull = 0
    bear = 0
    for _, r in win.iterrows():
        o = float(r["Open"])
        c = float(r["Close"])
        if c > o:
            bull += 1
        elif c < o:
            bear += 1
    start_open = float(win.iloc[0]["Open"])
    end_close = float(win.iloc[-1]["Close"])

    # 임계: 비율 ≥ ratio. window=20, ratio=0.80 → 16개 이상.
    import math
    threshold = int(math.ceil(window * ratio))

    if bull >= threshold and end_close > start_open:
        return "BULL", bull, window, start_open, end_close
    if bear >= threshold and end_close < start_open:
        return "BEAR", bear, window, start_open, end_close
    return None, max(bull, bear), window, start_open, end_close


def decide_bet(
    direction: str,
    regime_state: RegimeState,
    snap: IndicatorSnapshot,
    last_close: float,
    symbol: Optional[str] = None,
) -> StreakBetDecision:
    """
    매트릭스 룰을 그대로 인코딩. AI 호출 없음.

    direction: "BULL" | "BEAR" — 8연속 발생 방향
    symbol: 자산 심볼. WEAK 추세 구간에서 페이드 허용 여부(_FADE_ON_WEAK_SYMBOLS) 판단용.
            None이면 페이드 비활성(보류).
    """
    if direction not in ("BULL", "BEAR"):
        return StreakBetDecision(
            bias="NEUTRAL", logic="no_edge", target=None,
            rationale="streak 방향 불명",
        )

    # 1) NEWS_DRIVEN — 베팅 판단 보류
    if regime_state.regime == RegimeType.NEWS_DRIVEN:
        return StreakBetDecision(
            bias="SKIP", logic="skip", target=None,
            rationale="이벤트 직전 — 베팅 판단 보류",
        )
    if regime_state.regime == RegimeType.NO_EDGE:
        return StreakBetDecision(
            bias="NEUTRAL", logic="no_edge", target=None,
            rationale="NO_EDGE 레짐 — 명확한 베팅 없음",
        )

    is_bull_streak = (direction == "BULL")
    atr = max(float(snap.atr_5m), 0.0)

    # ── 추세 확신 등급 (ADX·DI) — 추격/보류 게이트의 입력 ──
    adx_v = float(regime_state.adx or 0.0)
    _pdi = float(getattr(snap, "plus_di", 0.0) or 0.0)
    _mdi = float(getattr(snap, "minus_di", 0.0) or 0.0)
    # dominant 방향으로 부호 통일: +면 추세 방향 DI가 우위(건강), -면 DI가 반대
    di_spread = (1.0 if is_bull_streak else -1.0) * (_pdi - _mdi)
    if di_spread < 0:
        conviction = "WEAK"          # DI가 streak 방향과 반대 → 확신 없음(ADX 무관)
    elif adx_v >= _ADX_CONT_EXTREME:
        conviction = "STRONG"        # 극단 추세 → DI 격차 부족해도 STRONG(후행 보정)
    elif adx_v >= _ADX_CONT_STRONG and di_spread >= _DI_CONT_STRONG:
        conviction = "STRONG"
    elif adx_v >= _ADX_CONT_MIN:
        conviction = "MODERATE"
    else:
        conviction = "WEAK"

    gex_normal = (regime_state.gex_status or "").upper() in ("", "NORMAL")
    gex_pos = regime_state.gex_value > 0
    gex_neg = regime_state.gex_value < 0
    in_zone = bool(regime_state.in_gamma_zone)
    zg = float(regime_state.gex_zg or 0.0)

    # 평균회귀 과확장 게이트 입력: EMA13에서 현재가의 ATR 이격 (Stream1+2 실증).
    # EMA13(지연 적은 평균)이 EMA21보다 회귀 신호 우월. ema13 없으면 ema21 폴백.
    _mr_mean = float(getattr(snap, "ema13", 0.0) or getattr(snap, "ema21", 0.0) or 0.0)
    mr_dev = abs(last_close - _mr_mean) / atr if (_mr_mean > 0 and atr > 0) else 0.0
    # 변동성 레짐 (Stream 3): 0=저변동, 1=고변동.
    vol_pct = float(getattr(snap, "atr_pct", 0.5) or 0.5)

    # ── 추세지속 목표가 계산기 ─────────────────────────────
    def cont_target(mult: float) -> float:
        return last_close + (mult * atr if is_bull_streak else -mult * atr)

    # ── 평균회귀 후보 풀 ──────────────────────────────────
    def mean_candidates() -> List[Tuple[float, str]]:
        """(value, label) 리스트. gex zg는 GEX status NORMAL일 때만 포함."""
        cands: List[Tuple[float, str]] = []
        if snap.vwap and snap.vwap > 0:
            cands.append((float(snap.vwap), "VWAP"))
        if snap.ema21 and snap.ema21 > 0:
            cands.append((float(snap.ema21), "EMA21"))
        if snap.bb_mid and snap.bb_mid > 0:
            cands.append((float(snap.bb_mid), "BB_mid"))
        if gex_normal and zg > 0:
            cands.append((zg, "ZG"))
        return cands

    def mean_reversion_signal() -> Tuple[Optional[str], Optional[float], str]:
        """
        평균회귀 (bias, target, label).

        방향을 streak(EMA5/21 단기 모멘텀)이 아니라 **현재가 vs 기준평균(_mr_mean,
        과확장 게이트와 동일 앵커)** 으로 결정한다. 이래야 "SHORT인데 타겟이 진입가
        위"같은 모순이 구조적으로 안 생긴다(2026-06-11 진단).
          · 현재가 ≥ 기준평균 → 평균 위로 과확장 → SHORT(하락 회귀), 타겟=현재가 아래 가장 가까운 mean
          · 현재가 < 기준평균 → 평균 아래로 과확장 → LONG(상승 회귀), 타겟=현재가 위 가장 가까운 mean
        회귀 방향에 mean 후보가 없으면 기준평균(_mr_mean) 자체를 타겟으로(항상 회귀 방향에 위치).
        """
        cands = mean_candidates()
        if not cands or _mr_mean <= 0:
            return None, None, ""
        if last_close >= _mr_mean:
            below = [(v, lbl) for v, lbl in cands if v < last_close]
            if below:
                v, lbl = max(below, key=lambda x: x[0])
            else:
                v, lbl = _mr_mean, "EMA13"
            return "SHORT", v, lbl
        above = [(v, lbl) for v, lbl in cands if v > last_close]
        if above:
            v, lbl = min(above, key=lambda x: x[0])
        else:
            v, lbl = _mr_mean, "EMA13"
        return "LONG", v, lbl

    bet_long = "LONG" if is_bull_streak else "SHORT"   # continuation = streak 방향
    arrow = "지속↑" if is_bull_streak else "지속↓"

    # ── 추세지속 게이트: 확신 등급에 따라 추격/약화/보류 ──────
    # 모든 TREND continuation 분기는 직접 베팅을 만들지 않고 이 함수를 통과한다.
    def _trend_cont(base: str, strong_mult: float = _CONT_TARGET_ATR_TREND) -> StreakBetDecision:
        # 고변동 레짐에선 추세추종 −EV(Stream3) → STRONG을 MODERATE로 강등.
        conv = conviction
        if vol_pct >= _VOL_HIGH and conv == "STRONG":
            conv = "MODERATE"
            base = f"{base}·고변동(추세 불안정)"
        if conv == "STRONG":
            return StreakBetDecision(
                bias=bet_long, logic="continuation", target=cont_target(strong_mult),
                rationale=f"{base} + ADX {adx_v:.0f}·DI확신 → 추세 {arrow}",
                target_method=f"ATR×{strong_mult}",
            )
        if conv == "MODERATE":
            return StreakBetDecision(
                bias=bet_long, logic="continuation",
                target=cont_target(_CONT_TARGET_ATR_WEAK),
                rationale=f"{base}이나 추세확신 약함(ADX {adx_v:.0f}) → 약한 {arrow}·익절 짧게",
                target_method=f"ATR×{_CONT_TARGET_ATR_WEAK}",
            )
        # WEAK — 추격은 통계적 비우위(과거 dominance 추격 승률 42%)
        if symbol in _FADE_ON_WEAK_SYMBOLS:
            mrb, tgt, lbl = mean_reversion_signal()
            if mrb is not None:
                return StreakBetDecision(
                    bias=mrb, logic="mean_reversion", target=tgt,
                    rationale=f"{base}이나 ADX/DI 약함({adx_v:.0f}) → 추격 비우위, "
                              f"페이드 (현재가 {'평균↑' if mrb == 'SHORT' else '평균↓'}→{lbl})",
                    target_method=lbl,
                )
        return StreakBetDecision(
            bias="NEUTRAL", logic="no_edge", target=None,
            rationale=f"{base}이나 ADX/DI 약함({adx_v:.0f}) → 추격 통계적 비우위(과거 추격 승률 42%), 보류",
        )

    # ── 평균회귀 게이트: 극단 과확장(EMA21 ≥2.5ATR) + 고변동 레짐일 때만 ──
    # Stream1: 중간 과확장 페이드는 동전/−EV. Stream3: 페이드는 고변동에서만 +EV
    # (저변동 −0.42 / 고변동 +0.41). 둘 다 충족해야 발화.
    def _mr_or_neutral(base: str) -> StreakBetDecision:
        if vol_pct < _MR_MIN_VOL_PCT:
            return StreakBetDecision(
                bias="NEUTRAL", logic="no_edge", target=None,
                rationale=f"{base}이나 저~중변동(vol {vol_pct:.0%}) → 평균회귀 비우위"
                          f"(고변동에서만 +EV), 보류",
            )
        if mr_dev < _MR_MIN_DEV_ATR:
            return StreakBetDecision(
                bias="NEUTRAL", logic="no_edge", target=None,
                rationale=f"{base}이나 과확장 부족(EMA13 {mr_dev:.1f}<{_MR_MIN_DEV_ATR}ATR) "
                          f"→ 회귀 비우위, 보류",
            )
        mrb, tgt, lbl = mean_reversion_signal()
        if mrb is None:
            return StreakBetDecision(
                bias="NEUTRAL", logic="no_edge", target=None,
                rationale=f"{base} + 과확장이나 회귀 mean 후보 없음 → 보류",
            )
        return StreakBetDecision(
            bias=mrb, logic="mean_reversion", target=tgt,
            rationale=f"{base} + 극단 과확장({mr_dev:.1f}ATR)·고변동 → 평균회귀 ({lbl})",
            target_method=lbl,
        )

    # ── GEX 사용 불가 폴백: regime만으로 판단 ─────────────
    if not gex_normal:
        if regime_state.regime == RegimeType.TREND:
            return _trend_cont("TREND (GEX unavailable)")
        # RANGE → mean reversion (과확장 게이트)
        return _mr_or_neutral("RANGE (GEX unavailable)")

    # ── 정상 매트릭스 ─────────────────────────────────────
    if regime_state.regime == RegimeType.TREND:
        if gex_neg:
            return _trend_cont("TREND + 음감마(증폭)")
        if gex_pos and in_zone and zg > 0:
            # 핀닝: 가격이 ZG로 끌려감 → 방향은 가격 vs ZG로 결정(streak 아님).
            pin_bias = "SHORT" if last_close >= zg else "LONG"
            return StreakBetDecision(
                bias=pin_bias, logic="mean_reversion", target=zg,
                rationale="TREND + 양감마 ZG근처 → 핀닝 우세",
                target_method="ZG",
            )
        # TREND + 양감마 + far from ZG → 약한 continuation (게이트 통과)
        return _trend_cont("TREND + 양감마(원거리)", strong_mult=_CONT_TARGET_ATR_WEAK)

    # RANGE
    if regime_state.regime == RegimeType.RANGE:
        if gex_pos:
            return _mr_or_neutral("RANGE + 양감마(억제)")
        if gex_neg:
            if in_zone:
                # 변동성 확장 임박 → 약한 continuation
                tgt = cont_target(_CONT_TARGET_ATR_WEAK)
                return StreakBetDecision(
                    bias=bet_long, logic="continuation", target=tgt,
                    rationale=f"RANGE + 음감마 ZG근처 → 변동성 확장 가능 {arrow}",
                    target_method=f"ATR×{_CONT_TARGET_ATR_WEAK}",
                )
            # RANGE + 음감마 + far → 신호 충돌
            return StreakBetDecision(
                bias="NEUTRAL", logic="no_edge", target=None,
                rationale="RANGE + 음감마(원거리) → 신호 충돌",
            )
        # RANGE + GEX 무 → 회귀 우선 (과확장 게이트)
        return _mr_or_neutral("RANGE")

    # 그 외 (예방적 폴백)
    return StreakBetDecision(
        bias="NEUTRAL", logic="no_edge", target=None,
        rationale=f"분류 외 레짐({regime_state.regime.value})",
    )


def _fmt_price(v: Optional[float]) -> str:
    if v is None:
        return "—"
    abs_v = abs(v)
    if abs_v >= 1000:
        return f"{v:,.2f}"
    if abs_v >= 100:
        return f"{v:.2f}"
    return f"{v:.3f}"


def _fmt_gex(v: float) -> str:
    if v == 0:
        return "0"
    sign = "+" if v > 0 else "−"
    av = abs(v)
    if av >= 1e9:
        return f"{sign}{av/1e9:.2f}B"
    if av >= 1e6:
        return f"{sign}{av/1e6:.0f}M"
    return f"{sign}{av:.0f}"


def _bias_icon(bias: str, logic: str) -> str:
    if bias == "LONG":
        return "📈"
    if bias == "SHORT":
        return "📉"
    if bias == "SKIP":
        return "⏸️"
    return "⚪"


def format_streak_message(
    symbol: str,
    direction: str,
    count: int,
    regime_state: RegimeState,
    decision: StreakBetDecision,
    last_close: float,
    atr: float,
) -> str:
    """8연속 발화 시 텔레그램 메시지."""
    dir_kor = "양봉" if direction == "BULL" else "음봉"
    now_kst = datetime.now(_KST).strftime("%Y-%m-%d %H:%M KST")
    regime_name = regime_state.regime.value
    gex_str = _fmt_gex(float(regime_state.gex_value or 0.0))
    gex_status = regime_state.gex_status or "NORMAL"
    gex_note = ""
    if gex_status and gex_status.upper() not in ("", "NORMAL"):
        gex_note = f" [{gex_status}]"
    zg_str = _fmt_price(regime_state.gex_zg) if regime_state.gex_zg else "—"
    icon = _bias_icon(decision.bias, decision.logic)

    target_line = ""
    if decision.target is not None:
        tm = f" ({decision.target_method})" if decision.target_method else ""
        target_line = f"\n🎯 Target: {_fmt_price(decision.target)}{tm}"

    bet_label_map = {
        "continuation": "추세 지속",
        "mean_reversion": "평균 회귀",
        "no_edge": "베팅 없음",
        "skip": "베팅 보류",
    }
    bet_label = bet_label_map.get(decision.logic, decision.logic)

    msg = (
        f"🔔 <b>[{symbol}] 5분봉 STREAK</b> — {dir_kor} {count}연속\n"
        f"🕒 {now_kst}\n"
        f"가격: {_fmt_price(last_close)}  |  ATR(5m): {_fmt_price(atr)}\n"
        f"Regime: {regime_name} (ADX {regime_state.adx:.1f})\n"
        f"GEX: {gex_str}{gex_note}  |  ZG: {zg_str}  |  in_zone: {regime_state.in_gamma_zone}\n"
        f"\n{icon} <b>Bet: {decision.bias} ({bet_label})</b>\n"
        f"근거: {decision.rationale}"
        f"{target_line}\n"
        f"\nℹ️ 자동매매 미연동 정보 알림."
    )
    return msg


def format_broken_message(
    symbol: str,
    prev_direction: str,
    prev_count: int,
    last_close: float,
) -> str:
    """직전에 알림 발화했던 streak이 종료됐을 때."""
    dir_kor = "양봉" if prev_direction == "BULL" else "음봉"
    now_kst = datetime.now(_KST).strftime("%Y-%m-%d %H:%M KST")
    return (
        f"🔁 <b>[{symbol}] 5분봉 STREAK 종료</b> — 직전 {dir_kor} {prev_count}연속 종료\n"
        f"🕒 {now_kst}\n"
        f"가격: {_fmt_price(last_close)}\n"
        f"이제 추가 8연속 형성 시 재알림."
    )


def format_dominance_message(
    symbol: str,
    direction: str,
    count: int,
    total: int,
    start_price: float,
    end_price: float,
    regime_state: RegimeState,
    decision: StreakBetDecision,
    last_close: float,
    atr: float,
) -> str:
    """20봉 dominance 발화 시 텔레그램 메시지. 베팅 룰은 streak_8과 동일하게 decide_bet 사용."""
    dir_kor = "양봉" if direction == "BULL" else "음봉"
    now_kst = datetime.now(_KST).strftime("%Y-%m-%d %H:%M KST")
    pct = (count / total * 100) if total else 0.0
    net = end_price - start_price
    net_sign = "+" if net > 0 else ""
    regime_name = regime_state.regime.value
    gex_str = _fmt_gex(float(regime_state.gex_value or 0.0))
    gex_status = regime_state.gex_status or "NORMAL"
    gex_note = f" [{gex_status}]" if gex_status and gex_status.upper() not in ("", "NORMAL") else ""
    zg_str = _fmt_price(regime_state.gex_zg) if regime_state.gex_zg else "—"
    icon = _bias_icon(decision.bias, decision.logic)

    target_line = ""
    if decision.target is not None:
        tm = f" ({decision.target_method})" if decision.target_method else ""
        target_line = f"\n🎯 Target: {_fmt_price(decision.target)}{tm}"

    bet_label_map = {
        "continuation": "추세 지속",
        "mean_reversion": "평균 회귀",
        "no_edge": "베팅 없음",
        "skip": "베팅 보류",
    }
    bet_label = bet_label_map.get(decision.logic, decision.logic)

    msg = (
        f"📊 <b>[{symbol}] 5분봉 DOMINANCE</b> — 최근 {total}봉 중 {dir_kor} {count}개 ({pct:.0f}%)\n"
        f"🕒 {now_kst}\n"
        f"가격: {_fmt_price(last_close)}  |  {total}봉 net: {net_sign}{_fmt_price(abs(net))}"
        f" ({_fmt_price(start_price)} → {_fmt_price(end_price)})\n"
        f"ATR(5m): {_fmt_price(atr)}\n"
        f"Regime: {regime_name} (ADX {regime_state.adx:.1f})\n"
        f"GEX: {gex_str}{gex_note}  |  ZG: {zg_str}  |  in_zone: {regime_state.in_gamma_zone}\n"
        f"\n{icon} <b>Bet: {decision.bias} ({bet_label})</b>\n"
        f"근거: {decision.rationale}"
        f"{target_line}\n"
        f"\n⏳ 동일 조건 알림은 10봉(50분) 후 재발화.\n"
        f"ℹ️ 자동매매 미연동 정보 알림."
    )
    return msg


class StreakAlertManager:
    """
    멀티 자산 streak state 관리 + 알림 디스패치 결정.

    Engine에서:
        result = manager.update(symbol, df_5m, regime_state, snap)
        if result:
            await telegram.send(result["message"])
            bus.publish("streak_alert", result["payload"])
    """

    def __init__(
        self,
        state_path: str,
        asset_symbols: Optional[List[str]] = None,
        threshold: int = _STREAK_THRESHOLD,
    ):
        self.state_path = state_path
        self.threshold = threshold
        self._state: Dict[str, StreakState] = {}
        if asset_symbols:
            for s in asset_symbols:
                self._state[s] = StreakState()
        self._load()

    # ── persistence ───────────────────────────────────────
    def _load(self) -> None:
        if not os.path.exists(self.state_path):
            return
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                raw = json.load(f) or {}
            for sym, d in raw.items():
                self._state[sym] = StreakState.from_dict(d)
        except Exception as e:
            logger.warning("streak state load failed: %s", e)

    def _save(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
            payload = {sym: st.to_dict() for sym, st in self._state.items()}
            # atomic write
            fd, tmp = tempfile.mkstemp(
                prefix=".streak_state_",
                suffix=".tmp",
                dir=os.path.dirname(self.state_path),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
                os.replace(tmp, self.state_path)
            except Exception:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                raise
        except Exception as e:
            logger.warning("streak state save failed: %s", e)

    def _get(self, symbol: str) -> StreakState:
        if symbol not in self._state:
            self._state[symbol] = StreakState()
        return self._state[symbol]

    # ── main API ──────────────────────────────────────────
    def update(
        self,
        symbol: str,
        df_5m: pd.DataFrame,
        regime_state: RegimeState,
        snap: IndicatorSnapshot,
        now_utc: Optional[datetime] = None,
    ) -> Optional[dict]:
        """
        새 closed bar가 발생했을 때 1회 평가. 같은 바에 대해선 idempotent.

        평가 대상:
          1) streak_8 — 8연속 양/음봉. 깨질 때까지 침묵, broken 시 broken 알림, 그 후 재발화.
          2) dominance_20 — 직전 20봉 중 한 방향 봉 ≥80% + 윈도우 net 방향 일치.
             cooldown=10봉(50분). cooldown 지나면 조건 충족 시 재발화. 방향 무관.

        두 종류가 같은 closed bar에 발화하면 한 텔레그램 메시지에 묶어서 반환.
        반환: 알림 payload(dict) or None.
        """
        bar_ts = _last_closed_bar_ts(df_5m)
        if bar_ts is None:
            return None

        # ── 신선도 가드: 피드 지연 시 *과거 구간* 오탐 억제 (2026-06-17) ──
        # 상태(last_processed_bar_ts 등)는 건드리지 않고 조용히 스킵 → 데이터가
        # 따라잡히면 그때 새 bar_ts로 정상 평가된다.
        if is_data_stale(df_5m, now_utc):
            logger.info(
                "[%s] streak/dominance 알람 억제: 5m 데이터 지연 "
                "(형성봉 %s, now %s) — 과거 구간 오탐 방지",
                symbol, bar_ts,
                (now_utc or datetime.now(_UTC)).isoformat(timespec="seconds"),
            )
            return None

        st = self._get(symbol)
        if st.last_processed_bar_ts == bar_ts:
            return None  # 이미 이 closed bar로 처리함
        st.last_processed_bar_ts = bar_ts

        # 직전 closed bar의 close (마지막 형성 중 바 제외)
        try:
            last_close = float(df_5m.iloc[-2]["Close"])
        except Exception:
            last_close = float(snap.current_price or 0.0)

        # 두 종류 평가
        s_dir, s_count = detect_streak(df_5m)
        d_dir, d_count, d_total, d_start, d_end = detect_dominance(df_5m)

        # ── streak_8 상태 머신 (기존 정책 유지) ──────────────
        prev_alerted = st.alerted
        prev_direction = st.direction
        prev_count = st.count
        streak_events: List[dict] = []

        if prev_alerted and prev_direction:
            if s_dir == prev_direction and s_count >= 1:
                # 같은 방향 streak 지속 — 침묵, count만 갱신
                st.count = s_count
            else:
                # 깨졌음 → broken
                streak_events.append({
                    "kind": "streak_broken",
                    "direction": prev_direction,
                    "count": prev_count,
                })
                st.alerted = False
                st.direction = s_dir
                st.count = s_count
                # broken과 동시에 새 8연속이 형성된 매우 드문 케이스
                if s_dir in ("BULL", "BEAR") and s_count >= self.threshold:
                    streak_events.append({
                        "kind": "streak_8",
                        "direction": s_dir,
                        "count": s_count,
                    })
                    st.alerted = True
                    st.last_alert_kst = datetime.now(_KST).strftime("%Y-%m-%d %H:%M KST")
        else:
            st.direction = s_dir
            st.count = s_count
            if s_dir in ("BULL", "BEAR") and s_count >= self.threshold:
                streak_events.append({
                    "kind": "streak_8",
                    "direction": s_dir,
                    "count": s_count,
                })
                st.alerted = True
                st.last_alert_kst = datetime.now(_KST).strftime("%Y-%m-%d %H:%M KST")

        # ── dominance_20 — cooldown 기반 (방향 무관 50분 쿨다운) ──
        dom_event: Optional[dict] = None
        if d_dir in ("BULL", "BEAR"):
            bars_since = _bars_between(st.dom_last_alert_bar_ts, bar_ts)
            cooldown_ok = (st.dom_last_alert_bar_ts is None) or (
                bars_since >= _DOMINANCE_COOLDOWN_BARS
            )
            if cooldown_ok:
                dom_event = {
                    "kind": "dominance_20",
                    "direction": d_dir,
                    "count": d_count,
                    "total": d_total,
                    "start_price": d_start,
                    "end_price": d_end,
                }
                st.dom_direction = d_dir
                st.dom_count_at_alert = d_count
                st.dom_last_alert_bar_ts = bar_ts
                st.dom_last_alert_kst = datetime.now(_KST).strftime("%Y-%m-%d %H:%M KST")

        # state 저장
        self._save()

        all_events = streak_events + ([dom_event] if dom_event else [])
        if not all_events:
            return None

        # ── 메시지 + payload 통합 ────────────────────────────
        # 같은 방향이면 decide_bet 1회 캐싱 (BULL과 BEAR 동시 발생은 거의 없으나 안전 처리)
        decision_cache: Dict[str, StreakBetDecision] = {}

        def _dec(d: str) -> StreakBetDecision:
            if d not in decision_cache:
                decision_cache[d] = decide_bet(d, regime_state, snap, last_close, symbol)
            return decision_cache[d]

        msg_parts: List[str] = []
        payload_events: List[dict] = []
        atr_5m = float(snap.atr_5m)

        for ev in all_events:
            kind = ev["kind"]
            if kind == "streak_broken":
                msg_parts.append(format_broken_message(
                    symbol, ev["direction"], ev["count"], last_close,
                ))
                payload_events.append(ev)
            elif kind == "streak_8":
                dec = _dec(ev["direction"])
                msg_parts.append(format_streak_message(
                    symbol, ev["direction"], ev["count"], regime_state, dec,
                    last_close, atr_5m,
                ))
                payload_events.append({**ev, "decision": asdict(dec)})
            elif kind == "dominance_20":
                dec = _dec(ev["direction"])
                msg_parts.append(format_dominance_message(
                    symbol, ev["direction"], ev["count"], ev["total"],
                    ev["start_price"], ev["end_price"],
                    regime_state, dec, last_close, atr_5m,
                ))
                payload_events.append({**ev, "decision": asdict(dec)})

        combined_msg = "\n\n──────────\n\n".join(msg_parts)
        kinds = [e["kind"] for e in payload_events]
        top_kind = kinds[0] if len(kinds) == 1 else "+".join(sorted(set(kinds)))

        return {
            "kind": top_kind,
            "symbol": symbol,
            "events": payload_events,
            "bar_ts": bar_ts,
            "last_close": last_close,
            "atr_5m": atr_5m,
            "regime": regime_state.regime.value,
            "adx": regime_state.adx,
            "gex_value": regime_state.gex_value,
            "gex_status": regime_state.gex_status,
            "gex_zg": regime_state.gex_zg,
            "in_gamma_zone": regime_state.in_gamma_zone,
            "message": combined_msg,
        }
