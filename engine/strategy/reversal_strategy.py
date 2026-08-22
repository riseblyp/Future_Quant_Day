"""
Reversal scalp strategy — BB(20, 2.5σ) 5분봉 극단 돌파 후 회귀 캔들 패턴.

룰 (사용자 사양 그대로):

  ENTRY 신호 (직전 *닫힌* 5분봉 평가):
    LONG  : close > open
            AND (high - close)/(high - low) <= 0.30
            AND low < BB_lower(20, 2.5)
            AND close > BB_lower
    SHORT : close < open
            AND (close - low)/(high - low) <= 0.30
            AND high > BB_upper(20, 2.5)
            AND close < BB_upper

  TP distance:
    LONG  = max(high - close, (close - open) / 2)
    SHORT = max(close - low,  (open - close) / 2)

  SL (live, 5분봉 형성 중에도 BB 재계산):
    LONG  effective_sl = max(BB_lower_live, entry - sl_cap)
    SHORT effective_sl = min(BB_upper_live, entry + sl_cap)
    sl_cap = 트리거 봉의 반전 꼬리 길이
      LONG  = open - low      (아래 꼬리)
      SHORT = high - open     (위 꼬리)

  BE (break-even):
    max favorable excursion >= tp_distance × BE_ARM_RATIO 도달 시 armed
    armed 후 가격이 entry 회귀하면 본전 청산

본 전략은 마이크로구조 신호 — AI/trend filter/correlation/plan 게이트 모두 우회.
AI 전략과 PnL/포지션/알림 완전 분리.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("Reversal")

# ──────────────────────────────────────────────────────────
# 상수
# ──────────────────────────────────────────────────────────
BB_PERIOD = 20
BB_STD = 2.5
CLOSE_RATIO_THRESHOLD = 0.30  # 종가가 봉 길이의 ≤30% (반대편 극단 가까이)

# BE arm 임계 — TP까지 거리의 70% 도달 시 무장 (휩쏘 보호).
# 2026-05-11 상향 (0.45 → 0.70): 45%는 진입 직후 작은 흔들림에도 닿아서
# 17초/3분 만에 BE 청산되는 사례 발생. 70%면 거의 TP에 가까운 상태에서만 무장.
BE_ARM_RATIO = 0.70

# BE 청산 최소 보유 시간 — 진입 후 이 시간 안에는 BE 발동 안 함 (TP/SL은 정상).
# 즉시 휩쏘 청산 차단용. 2026-05-11 추가: MNQ 케이스 17초 만에 BE 청산 사고 방지.
MIN_HOLD_SEC_FOR_BE = 60

# 시그널 quality 필터 (자산별, 2026-05-13 추가).
# 21건 분석 결과 RR 0.04~0.16 극단치 / 9~18초 즉발 SL / sl_cap 27.1 거대 손실 등
# 약한 패턴 진입이 누적 손실 주범. 필터로 noise pattern 차단.
#   min_tp:  TP 거리 하한 (이보다 작으면 slippage가 win 깎아먹음)
#   min_sl:  SL cap 하한 (이보다 좁으면 진입 직후 노이즈로 즉발)
#   max_sl:  SL cap 상한 (이보다 넓으면 한 번 SL이 다른 win 전부 무력화)
#   min_rr:  RR (tp/sl) 하한
SIGNAL_FILTERS: Dict[str, Dict[str, float]] = {
    "MNQ": {"min_tp": 4.0,  "min_sl": 2.5,  "max_sl": 25.0, "min_rr": 0.30},
    "CL":  {"min_tp": 0.10, "min_sl": 0.05, "max_sl": 0.40, "min_rr": 0.30},
    # GC: tick_size=0.1, 5m ATR ~0.4-0.6 기준. TP 0.3=BB 폭 흡수, SL cap 1.0=fat tail 방어.
    "GC":  {"min_tp": 0.30, "min_sl": 0.10, "max_sl": 1.00, "min_rr": 0.30},
}

# ── 극단 EMA13 이격 페이드 (2026-06-18, scratch_fade_strategy_backtest 검증) ──
# 별도 엣지: BB 캔들패턴이 아니라 "EMA13에서 ATR 단위로 극단 이격 + 되돌림 시작 봉"을
# 트리거로 페이드. 현실 백테스트(비용·갭캡·비중첩·턴확인): CL EXT≥2.0 PF1.4~1.8/승58~71%.
# NQ(추세형)·GC는 음 → CL만. reversal 포지션·청산(갭캡) 인프라를 재사용.
EXT_FADE_SYMBOLS = {"CL"}
# 2026-07-11 diag_two: CL 이격페이드(턴확인 포함) 임계별 PF — 2.0:1.37, 2.3:1.76, 2.5:2.84.
# 2.0은 덜 극단이라 약함 → 빈도/품질 무릎인 2.3으로 상향. (edge_engine _DEV_ENTER과 정합)
EXT_FADE_MIN_DEV = 2.3      # |(close-EMA13)/ATR| 하한
EXT_FADE_TP_ATR = 1.5       # TP 거리 = ATR×이값
EXT_FADE_SL_ATR = 1.5       # SL cap 거리 = ATR×이값

# 재시작 회복 가드.
# 마지막 닫힌 봉이 이 시간보다 오래됐으면 stale 데이터로 판정하고 신호 안 냄.
# 5분봉 정상 주기 + 약간의 IG 지연 허용. CL 주말, IG fetch 실패, 장기 다운타임 후
# 재시작 등 모든 케이스에서 가짜 BB 계산 방지.
MAX_BAR_AGE_SEC = 15 * 60
# BB 윈도우 내 인접 봉 사이 갭이 이를 초과하면 데이터 hole로 판정 → skip.
# 정상 5분 + 약간의 IG 지연. CL Friday→Sunday 같은 50시간 갭이 들어와도 차단.
MAX_BAR_GAP_SEC = 7 * 60


# ──────────────────────────────────────────────────────────
# 데이터 클래스
# ──────────────────────────────────────────────────────────

@dataclass
class TriggerBar:
    """진입 트리거가 된 5분봉의 OHLC + 그 시점 BB."""
    ts: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    bb_upper: float
    bb_lower: float


@dataclass
class ReversalSignal:
    """진입 결정 + 청산 파라미터."""
    direction: str              # "LONG" | "SHORT"
    trigger_bar: TriggerBar
    tp_distance: float          # 가격 단위 (entry 대비)
    sl_cap_distance: float      # SL 거리 상한 (트리거 꼬리 길이)


@dataclass
class DetectVerdict:
    """매 detect() 호출 결과. 신호 fire 여부와 reject 사유까지 기록.
    분석/운영성 확보 — 사용자가 '왜 신호 안 떴나'를 사후 추적 가능."""
    fired: bool                 # True면 ReversalSignal도 함께 반환
    reason: str                 # short tag
    detail: str                 # 자세한 사유 (선택)
    bar_ts: Optional[str] = None       # 평가한 봉 (있으면)
    bar_age_sec: Optional[float] = None
    max_gap_sec: Optional[float] = None
    bb_upper: Optional[float] = None
    bb_lower: Optional[float] = None
    close_ratio: Optional[float] = None  # close 위치 비율 (검사 단계 도달했을 때)
    signal: Optional[ReversalSignal] = None


# ──────────────────────────────────────────────────────────
# BB 계산
# ──────────────────────────────────────────────────────────

def compute_bb(closes: pd.Series, period: int = BB_PERIOD,
               std: float = BB_STD) -> Tuple[float, float, float]:
    """주어진 close 시리즈 마지막 시점의 (upper, mid, lower)."""
    if len(closes) < period:
        return float("nan"), float("nan"), float("nan")
    window = closes.iloc[-period:].astype(float)
    mid = float(window.mean())
    sd = float(window.std(ddof=0))  # 모집단 표준편차 (TradingView/일반 차트 호환)
    return mid + std * sd, mid, mid - std * sd


def compute_bb_live(closed_closes: pd.Series, current_price: float,
                    period: int = BB_PERIOD,
                    std: float = BB_STD) -> Tuple[float, float, float]:
    """
    형성 중 봉의 BB. 확정 (period-1)봉 + 현재가를 마지막 close로 끼움.
    closed_closes: *닫힌* 5분봉 close 시리즈 (forming 봉 제외).
    """
    if len(closed_closes) < period - 1:
        return float("nan"), float("nan"), float("nan")
    needed = period - 1
    arr = list(closed_closes.iloc[-needed:].astype(float).values) + [float(current_price)]
    a = np.array(arr, dtype=float)
    mid = float(a.mean())
    sd = float(a.std(ddof=0))
    return mid + std * sd, mid, mid - std * sd


# ──────────────────────────────────────────────────────────
# 패턴 감지
# ──────────────────────────────────────────────────────────

class ReversalDetector:
    """직전 *닫힌* 5분봉이 reversal 패턴인지 검사. 같은 봉 중복 평가 차단."""

    def __init__(self):
        self._last_evaluated_ts: Dict[str, pd.Timestamp] = {}

    def detect(self, symbol: str, df_5m: pd.DataFrame) -> DetectVerdict:
        """
        df_5m: 5분봉 OHLC. 마지막 행은 forming 봉(아직 안 닫힘)일 수 있음.
                평가 대상은 iloc[-2] (마지막으로 닫힌 봉).

        Returns: DetectVerdict — fired=True면 .signal 에 ReversalSignal.
                 fired=False면 .reason 에 reject 사유 ('short_history', 'duplicate',
                 'stale_bar', 'gap_in_window', 'pattern_no_match', 'invalid_range' 등).
        """
        if df_5m is None or len(df_5m) < BB_PERIOD + 1:
            return DetectVerdict(False, "short_history",
                                 f"need {BB_PERIOD+1}+ bars, got {0 if df_5m is None else len(df_5m)}")

        # 마지막으로 *닫힌* 봉
        closed = df_5m.iloc[-2]
        bar_ts = df_5m.index[-2]
        bar_ts_iso = bar_ts.isoformat() if hasattr(bar_ts, "isoformat") else str(bar_ts)

        # 중복 평가 차단
        if self._last_evaluated_ts.get(symbol) == bar_ts:
            return DetectVerdict(False, "duplicate",
                                 f"already evaluated bar {bar_ts_iso}",
                                 bar_ts=bar_ts_iso)

        # 가드 2: 마지막 닫힌 봉이 너무 오래됨
        try:
            now_utc = pd.Timestamp.now(tz="UTC")
            age_sec = (now_utc - bar_ts).total_seconds()
            if age_sec > MAX_BAR_AGE_SEC:
                return DetectVerdict(False, "stale_bar",
                                     f"last bar {age_sec:.0f}s old (>{MAX_BAR_AGE_SEC}s)",
                                     bar_ts=bar_ts_iso, bar_age_sec=age_sec)
        except Exception as e:
            return DetectVerdict(False, "age_error", str(e), bar_ts=bar_ts_iso)

        # 가드 3: BB 윈도우 인접 봉 갭 검사
        bb_window = df_5m.iloc[-(BB_PERIOD + 1):-1]
        try:
            intervals = bb_window.index.to_series().diff().dropna()
            max_gap = intervals.max() if len(intervals) > 0 else pd.Timedelta(0)
            max_gap_s = max_gap.total_seconds()
            if max_gap_s > MAX_BAR_GAP_SEC:
                return DetectVerdict(False, "gap_in_window",
                                     f"max gap {max_gap_s:.0f}s (>{MAX_BAR_GAP_SEC}s)",
                                     bar_ts=bar_ts_iso, bar_age_sec=age_sec,
                                     max_gap_sec=max_gap_s)
        except Exception as e:
            return DetectVerdict(False, "gap_error", str(e), bar_ts=bar_ts_iso)

        o = float(closed["Open"])
        h = float(closed["High"])
        l = float(closed["Low"])
        c = float(closed["Close"])
        rng = h - l
        if rng <= 0:
            self._last_evaluated_ts[symbol] = bar_ts
            return DetectVerdict(False, "invalid_range",
                                 f"high {h}<= low {l}",
                                 bar_ts=bar_ts_iso, bar_age_sec=age_sec)

        closes_for_bb = df_5m["Close"].iloc[:-1]
        bb_u, _, bb_l = compute_bb(closes_for_bb)
        if not (np.isfinite(bb_u) and np.isfinite(bb_l)):
            self._last_evaluated_ts[symbol] = bar_ts
            return DetectVerdict(False, "bb_nan",
                                 "BB calc returned NaN",
                                 bar_ts=bar_ts_iso, bar_age_sec=age_sec)

        signal = None
        close_ratio_used = None
        match_reason = ""

        if c > o:
            close_pos_top = (h - c) / rng
            close_ratio_used = close_pos_top
            cond_close_ok = close_pos_top <= CLOSE_RATIO_THRESHOLD
            cond_low_break = l < bb_l
            cond_close_inside = c > bb_l
            if cond_close_ok and cond_low_break and cond_close_inside:
                tp_dist = max(h - c, (c - o) / 2.0)
                sl_cap = o - l
                if tp_dist > 0 and sl_cap > 0:
                    signal = ReversalSignal(
                        direction="LONG",
                        trigger_bar=TriggerBar(ts=bar_ts, open=o, high=h, low=l, close=c,
                                                bb_upper=bb_u, bb_lower=bb_l),
                        tp_distance=tp_dist, sl_cap_distance=sl_cap,
                    )
                else:
                    match_reason = f"degenerate dimensions: tp_dist={tp_dist}, sl_cap={sl_cap}"
            else:
                fails = []
                if not cond_close_ok: fails.append(f"close_pos_top={close_pos_top:.2f}>{CLOSE_RATIO_THRESHOLD}")
                if not cond_low_break: fails.append(f"low {l:.2f} not < BB_lower {bb_l:.2f}")
                if not cond_close_inside: fails.append(f"close {c:.2f} not > BB_lower {bb_l:.2f}")
                match_reason = "LONG miss: " + "; ".join(fails)
        elif c < o:
            close_pos_bot = (c - l) / rng
            close_ratio_used = close_pos_bot
            cond_close_ok = close_pos_bot <= CLOSE_RATIO_THRESHOLD
            cond_high_break = h > bb_u
            cond_close_inside = c < bb_u
            if cond_close_ok and cond_high_break and cond_close_inside:
                tp_dist = max(c - l, (o - c) / 2.0)
                sl_cap = h - o
                if tp_dist > 0 and sl_cap > 0:
                    signal = ReversalSignal(
                        direction="SHORT",
                        trigger_bar=TriggerBar(ts=bar_ts, open=o, high=h, low=l, close=c,
                                                bb_upper=bb_u, bb_lower=bb_l),
                        tp_distance=tp_dist, sl_cap_distance=sl_cap,
                    )
                else:
                    match_reason = f"degenerate dimensions: tp_dist={tp_dist}, sl_cap={sl_cap}"
            else:
                fails = []
                if not cond_close_ok: fails.append(f"close_pos_bot={close_pos_bot:.2f}>{CLOSE_RATIO_THRESHOLD}")
                if not cond_high_break: fails.append(f"high {h:.2f} not > BB_upper {bb_u:.2f}")
                if not cond_close_inside: fails.append(f"close {c:.2f} not < BB_upper {bb_u:.2f}")
                match_reason = "SHORT miss: " + "; ".join(fails)
        else:
            match_reason = "doji (open == close)"

        # 같은 봉 다신 평가 안 함
        self._last_evaluated_ts[symbol] = bar_ts

        if signal is not None:
            # 시그널 quality 필터 (자산별 tp/sl/RR 임계)
            filt = SIGNAL_FILTERS.get(symbol)
            if filt:
                fails = []
                if signal.tp_distance < filt["min_tp"]:
                    fails.append(f"tp_d={signal.tp_distance:.4f}<min{filt['min_tp']}")
                if signal.sl_cap_distance < filt["min_sl"]:
                    fails.append(f"sl_cap={signal.sl_cap_distance:.4f}<min{filt['min_sl']}")
                if signal.sl_cap_distance > filt["max_sl"]:
                    fails.append(f"sl_cap={signal.sl_cap_distance:.4f}>max{filt['max_sl']}")
                rr = (signal.tp_distance / signal.sl_cap_distance
                      if signal.sl_cap_distance > 0 else 0)
                if rr < filt["min_rr"]:
                    fails.append(f"RR={rr:.2f}<min{filt['min_rr']}")
                if fails:
                    return DetectVerdict(
                        False, "weak_pattern",
                        f"{signal.direction} filtered: " + "; ".join(fails),
                        bar_ts=bar_ts_iso, bar_age_sec=age_sec,
                        bb_upper=bb_u, bb_lower=bb_l,
                        close_ratio=close_ratio_used,
                    )

            return DetectVerdict(True, "signal",
                                 f"{signal.direction} tp={signal.tp_distance:.4f} sl_cap={signal.sl_cap_distance:.4f}",
                                 bar_ts=bar_ts_iso, bar_age_sec=age_sec,
                                 bb_upper=bb_u, bb_lower=bb_l,
                                 close_ratio=close_ratio_used, signal=signal)
        return DetectVerdict(False, "pattern_no_match", match_reason,
                             bar_ts=bar_ts_iso, bar_age_sec=age_sec,
                             bb_upper=bb_u, bb_lower=bb_l,
                             close_ratio=close_ratio_used)


# ──────────────────────────────────────────────────────────
# 청산 결정 (mechanical, AI 호출 없음)
# ──────────────────────────────────────────────────────────

def effective_sl_price(direction: str, entry: float,
                       bb_upper_live: float, bb_lower_live: float,
                       sl_cap_distance: float) -> float:
    """
    SL 가격. BB 라인을 SL 트리거로 쓰되 트리거 봉 꼬리 길이로 캡.
    LONG  → max(BB_lower, entry - cap)
    SHORT → min(BB_upper, entry + cap)
    """
    if direction == "LONG":
        return max(bb_lower_live, entry - sl_cap_distance)
    return min(bb_upper_live, entry + sl_cap_distance)


def detect_extension_fade(
    symbol: str,
    df_5m: pd.DataFrame,
    min_dev: float = EXT_FADE_MIN_DEV,
    tp_atr: float = EXT_FADE_TP_ATR,
    sl_atr: float = EXT_FADE_SL_ATR,
) -> Optional[ReversalSignal]:
    """극단 EMA13 이격 페이드 신호 (CL 전용 별도 트리거).

    마지막 *닫힌* 봉 기준:
      하향 과확장(dev≤-min_dev) + 되돌림 시작(종가>시가) → LONG
      상향 과확장(dev≥ min_dev) + 되돌림 시작(종가<시가) → SHORT
    TP/SL = ATR×배수(페이드는 빠른 스냅백 → 타이트). 신호 없으면 None.
    reversal 포지션/청산(갭캡) 인프라로 관리됨.
    """
    if symbol not in EXT_FADE_SYMBOLS:
        return None
    if df_5m is None or len(df_5m) < BB_PERIOD + 1:
        return None
    closed = df_5m.iloc[:-1]          # forming 봉 제외
    if len(closed) < 30:
        return None
    bar_ts = closed.index[-1]
    try:
        age = (pd.Timestamp.now(tz="UTC") - bar_ts).total_seconds()
        if age > MAX_BAR_AGE_SEC:
            return None
    except Exception:
        return None

    c = closed["Close"].astype(float)
    h = closed["High"].astype(float)
    l = closed["Low"].astype(float)
    ema13 = float(c.ewm(span=13, adjust=False).mean().iloc[-1])
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.ewm(span=14, adjust=False).mean().iloc[-1])
    if atr <= 0 or not np.isfinite(ema13):
        return None

    o = float(closed["Open"].iloc[-1]); hh = float(h.iloc[-1])
    ll = float(l.iloc[-1]); cc = float(c.iloc[-1])
    dev = (cc - ema13) / atr
    if dev <= -min_dev and cc > o:
        direction = "LONG"
    elif dev >= min_dev and cc < o:
        direction = "SHORT"
    else:
        return None

    bb_u, _, bb_l = compute_bb(c)
    return ReversalSignal(
        direction=direction,
        trigger_bar=TriggerBar(ts=bar_ts, open=o, high=hh, low=ll, close=cc,
                               bb_upper=bb_u, bb_lower=bb_l),
        tp_distance=tp_atr * atr,
        sl_cap_distance=sl_atr * atr,
    )


def htf_upside_stretched(
    df_30m: Optional[pd.DataFrame],
    dev_th: float = 0.5,
    pctb_th: float = 0.8,
) -> Tuple[Optional[bool], Optional[float], Optional[float]]:
    """30분봉 상방 과확장 여부 (2026-07-28, HTF 증강 필터).

    마지막 *닫힌* 30분봉 기준:
      dev  = (close - EMA13) / ATR14          (상방이격)
      pctB = (close - BB_lower) / (BB_upper - BB_lower), BB(20, 2.0)
    dev >= dev_th  또는  pctB >= pctb_th 이면 True (=5분봉 LONG 리버설 스킵).

    근거(htf_analyze 2026-07-28): 실거래 LIVE-LONG 셋에서 이 상태의 진입만 PF0.42로
    적자(나머지 PF>2). 30분봉이 이미 상단으로 뻗은 상태에서 5분 눌림을 LONG하면
    30분봉 되돌림에 맞음. 스킵 시 셋 PF 1.90→2.31, 월별 전부 PF>2.2.

    반환: (blocked, dev, pctB). 계산 불가(데이터 부족/NaN) → (None, ...) → 호출측 fail-open.
    """
    if df_30m is None or len(df_30m) < BB_PERIOD + 2:
        return None, None, None
    closed = df_30m.iloc[:-1]              # forming 봉 제외
    if len(closed) < BB_PERIOD + 1:
        return None, None, None
    c = closed["Close"].astype(float)
    h = closed["High"].astype(float)
    l = closed["Low"].astype(float)
    ema13 = float(c.ewm(span=13, adjust=False).mean().iloc[-1])
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.ewm(span=14, adjust=False).mean().iloc[-1])
    window = c.iloc[-BB_PERIOD:]
    mid = float(window.mean())
    sd = float(window.std(ddof=0))
    cc = float(c.iloc[-1])
    if not (np.isfinite(ema13) and np.isfinite(atr) and atr > 0
            and np.isfinite(mid) and np.isfinite(sd)):
        return None, None, None
    dev = (cc - ema13) / atr
    width = 4.0 * sd                       # (mid+2sd) - (mid-2sd)
    pctb = (cc - (mid - 2 * sd)) / width if width > 0 else 0.5
    blocked = (dev >= dev_th) or (pctb >= pctb_th)
    return blocked, dev, pctb


def capped_exit_price(exit_action: str, cur: float, sl_price: float) -> float:
    """SL 청산 체결가를 sl_price로 캡 (2026-06-17 진단).

    모니터 루프(5~10s) 사이에 가격이 sl_price 너머로 갭나면 cur가 sl_price보다
    훨씬 나빠 손실이 정의된 sl_cap을 초과한다(리버설 손실 −375의 거의 전부). SL은
    정의된 위험 한도(sl_price)로 체결한 것으로 캡 — 메인 전략의 hard_sl 갭 캡과 동일.
    TP/BE는 cur 그대로(TP는 cur가 트레이더에게 유리, BE는 본전 근처).
    ※실거래에선 sl_price에 resting stop을 걸어야 이 캡이 실체결과 일치한다.
    """
    if exit_action == "EXIT_REV_SL":
        return sl_price
    return cur


def decide_exit(direction: str, entry: float, tp_price: float,
                sl_price: float, current_price: float,
                max_favorable_excursion: float, tp_distance: float,
                be_armed: bool, age_sec: Optional[float] = None,
                min_hold_sec: float = MIN_HOLD_SEC_FOR_BE) -> Optional[str]:
    """
    종료 우선순위: TP > SL > BE
    Returns: 'EXIT_REV_TP' | 'EXIT_REV_SL' | 'EXIT_REV_BE' | None

    BE 보호: age_sec이 주어지고 min_hold_sec 미만이면 BE 청산 안 함 (휩쏘 방지).
    TP/SL은 보호 시간에 영향 없음 — 명확한 청산 조건이라 즉시 처리.
    age_sec=None이면 (legacy/test 호출) 보호 시간 무시.
    """
    if direction == "LONG":
        if current_price >= tp_price:
            return "EXIT_REV_TP"
        if current_price <= sl_price:
            return "EXIT_REV_SL"
        if be_armed and current_price <= entry:
            if age_sec is not None and age_sec < min_hold_sec:
                return None
            return "EXIT_REV_BE"
    else:  # SHORT
        if current_price <= tp_price:
            return "EXIT_REV_TP"
        if current_price >= sl_price:
            return "EXIT_REV_SL"
        if be_armed and current_price >= entry:
            if age_sec is not None and age_sec < min_hold_sec:
                return None
            return "EXIT_REV_BE"
    return None


def update_mfe_and_be(direction: str, entry: float, current_price: float,
                     prior_mfe: float, tp_distance: float,
                     prior_be_armed: bool) -> Tuple[float, bool]:
    """
    Max Favorable Excursion 갱신 + BE arm 검사.
    Returns: (new_mfe, new_be_armed)
    """
    if direction == "LONG":
        excursion = max(0.0, current_price - entry)
    else:
        excursion = max(0.0, entry - current_price)
    new_mfe = max(prior_mfe, excursion)
    new_be = prior_be_armed or (new_mfe >= tp_distance * BE_ARM_RATIO)
    return new_mfe, new_be
