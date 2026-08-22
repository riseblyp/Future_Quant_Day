"""
BB 스퀴즈(목) 해소 '강한 돌파 페이드' 알림 — AI 파이프라인과 완전 분리.

전략 (scratch_squeeze_study.py 실증, NQ·CL × 3주 5m):
  - 좁은 BB 스퀴즈(밴드폭 하위 10%)가 해소되는 봉에서, 사전 휩쏘(밴드 관통≥2)를
    거친 뒤 '강한 방향성 봉'(|몸통|≥0.8 ATR)이 나오면, 그 돌파는 대개 head-fake.
  - 해소봉 밴드돌파의 63%가 다음봉 즉시복귀. 강한 사전휩쏘 구간에선 추종 승률이
    NQ 22~25%까지 떨어지고, 반대로 '페이드'가 NQ 58~75% / CL 62~67% (+EV).
  - 따라서 강한 해소 포크의 '반대'로 베팅(페이드)한다. 진짜 추세는 포크 반대쪽.

자산: MNQ·NQ·CL만 (GC는 표본 부족으로 제외).
정보성 only — 자동매매 미연동, AI 프롬프트 주입 안 함.

bar 인덱싱: engine.core.analyze()에서 df_5m.iloc[-1]은 형성 중 바라
            해소봉(=가장 최근 closed bar)은 df_5m.iloc[-2].
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pytz

from engine.analysis.indicators import IndicatorSnapshot

logger = logging.getLogger("SqueezeAlert")
_KST = pytz.timezone("Asia/Seoul")

# ── 파라미터 (백테스트 채택값) ──────────────────────────────
_BB_N = 20
_BB_STD = 2.5
_BW_LOOKBACK = 100          # 밴드폭 백분위 기준 봉수
_SQUEEZE_Q = 0.10           # 밴드폭 하위 10% = 스퀴즈(목)
_WHIP_WINDOW = 4            # 사전 휩쏘 관측 봉수
_MIN_PIERCES = 2            # 윈도우 내 밴드 관통(어느쪽이든) ≥2 = 강한 사전휩쏘
_MIN_BODY_ATR = 0.8        # 해소봉 |몸통|/ATR ≥ → '강한 방향성 포크'
_FADE_TARGET_ATR = 1.0     # 페이드 목표 = 진입 ∓ ATR×배수
_HORIZON_BARS = 10         # 기대 보유 horizon (~50분, 정보성)
_COOLDOWN_BARS = 6         # 알림 간 cooldown(중복 이벤트 방지)

# 페이드 신호가 견고한 자산만(NQ·CL). GC 제외.
_SQUEEZE_ENABLED_SYMBOLS = {"MNQ", "NQ", "CL"}

# 최소 필요한 봉 수
_MIN_BARS = _BB_N + _BW_LOOKBACK + _WHIP_WINDOW + 2


@dataclass
class SqueezeState:
    """Per-symbol persistent state."""
    last_processed_bar_ts: Optional[str] = None
    last_alert_bar_ts: Optional[str] = None
    last_alert_kst: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SqueezeState":
        return cls(
            last_processed_bar_ts=d.get("last_processed_bar_ts"),
            last_alert_bar_ts=d.get("last_alert_bar_ts"),
            last_alert_kst=d.get("last_alert_kst"),
        )


@dataclass
class SqueezeEvent:
    """detect_squeeze_resolution 결과."""
    fired: bool
    reason: str                       # 발화/미발화 사유
    poke_dir: Optional[str] = None    # "UP" | "DOWN" — 해소봉 몸통 방향
    fade_bias: Optional[str] = None   # "LONG" | "SHORT" — 페이드 베팅(포크 반대)
    target: Optional[float] = None
    body_atr: float = 0.0             # 해소봉 |몸통|/ATR
    pierces: int = 0                  # 사전 휩쏘 관통 수
    bw_pct: float = 0.0               # 해소봉 밴드폭 백분위
    neck_bw_pct: float = 0.0          # 직전(목) 봉 밴드폭 백분위
    last_close: float = 0.0
    atr: float = 0.0


def _bb_bandwidth(closes: np.ndarray) -> tuple:
    """BB(20, 2.5σ) 상/하/중심 + 밴드폭 시계열. ddof=0."""
    s = pd.Series(closes)
    mid = s.rolling(_BB_N).mean().values
    sd = s.rolling(_BB_N).std(ddof=0).values
    upper = mid + _BB_STD * sd
    lower = mid - _BB_STD * sd
    with np.errstate(invalid="ignore", divide="ignore"):
        bw = (upper - lower) / mid
    return upper, lower, mid, bw


def _bw_percentile_at(bw: np.ndarray, idx: int) -> float:
    """idx 봉의 밴드폭이 직전 _BW_LOOKBACK봉 중 몇 분위인지(0~1)."""
    lo = idx - _BW_LOOKBACK
    if lo < 0:
        return float("nan")
    win = bw[lo:idx + 1]
    valid = win[np.isfinite(win)]
    if len(valid) < _BW_LOOKBACK * 0.8 or not np.isfinite(bw[idx]):
        return float("nan")
    return float((valid <= bw[idx]).mean())


def detect_squeeze_resolution(
    df_5m: pd.DataFrame,
    atr_5m: float,
) -> SqueezeEvent:
    """
    가장 최근 closed bar(df_5m.iloc[-2])를 '해소봉' 후보로 평가.

    조건(모두 충족 시 fired=True):
      1) 직전(목) 봉이 스퀴즈: bw_pct[neck] ≤ _SQUEEZE_Q
      2) 해소봉이 스퀴즈 이탈: bw_pct[res] > _SQUEEZE_Q (밴드폭 확장)
      3) 사전 휩쏘: 해소봉 직전 _WHIP_WINDOW봉에서 밴드 관통 ≥ _MIN_PIERCES
      4) 강한 포크: 해소봉 |몸통|/ATR ≥ _MIN_BODY_ATR

    fade_bias = 포크 반대 방향(UP 포크 → SHORT, DOWN 포크 → LONG).
    """
    if df_5m is None or len(df_5m) < _MIN_BARS:
        return SqueezeEvent(False, "bars_insufficient")
    if not (atr_5m and atr_5m > 0):
        return SqueezeEvent(False, "atr_invalid")

    closed = df_5m.iloc[:-1]                 # 형성 중 바 제외
    o = closed["Open"].values.astype(float)
    h = closed["High"].values.astype(float)
    l = closed["Low"].values.astype(float)
    c = closed["Close"].values.astype(float)
    n = len(c)
    res = n - 1                              # 해소봉 = 가장 최근 closed
    neck = res - 1                           # 목 = 직전 closed

    upper, lower, mid, bw = _bb_bandwidth(c)
    bw_pct_res = _bw_percentile_at(bw, res)
    bw_pct_neck = _bw_percentile_at(bw, neck)
    if not (np.isfinite(bw_pct_res) and np.isfinite(bw_pct_neck)):
        return SqueezeEvent(False, "bw_pct_nan")

    # 1·2) 스퀴즈 해소 전이
    if not (bw_pct_neck <= _SQUEEZE_Q and bw_pct_res > _SQUEEZE_Q):
        return SqueezeEvent(False, "no_resolution",
                            bw_pct=bw_pct_res, neck_bw_pct=bw_pct_neck)

    # 3) 사전 휩쏘 (해소봉 직전 W봉: [res-W, res-1])
    ws0 = res - _WHIP_WINDOW
    pierces = int(np.sum(
        (h[ws0:res] > upper[ws0:res]) | (l[ws0:res] < lower[ws0:res])
    ))
    if pierces < _MIN_PIERCES:
        return SqueezeEvent(False, "weak_whipsaw",
                            pierces=pierces, bw_pct=bw_pct_res, neck_bw_pct=bw_pct_neck)

    # 4) 강한 포크
    body_atr = (c[res] - o[res]) / atr_5m
    if abs(body_atr) < _MIN_BODY_ATR:
        return SqueezeEvent(False, "weak_body",
                            body_atr=body_atr, pierces=pierces,
                            bw_pct=bw_pct_res, neck_bw_pct=bw_pct_neck)

    poke_dir = "UP" if body_atr > 0 else "DOWN"
    fade_bias = "SHORT" if poke_dir == "UP" else "LONG"
    last_close = float(c[res])
    if fade_bias == "SHORT":
        target = last_close - _FADE_TARGET_ATR * atr_5m
    else:
        target = last_close + _FADE_TARGET_ATR * atr_5m

    return SqueezeEvent(
        True, "fired", poke_dir=poke_dir, fade_bias=fade_bias, target=target,
        body_atr=body_atr, pierces=pierces, bw_pct=bw_pct_res,
        neck_bw_pct=bw_pct_neck, last_close=last_close, atr=float(atr_5m),
    )


# ── 메시지 포맷 ───────────────────────────────────────────
def _fmt_price(v: Optional[float]) -> str:
    if v is None:
        return "—"
    av = abs(v)
    if av >= 1000:
        return f"{v:,.2f}"
    if av >= 100:
        return f"{v:.2f}"
    return f"{v:.3f}"


def _last_closed_bar_ts(df_5m: pd.DataFrame) -> Optional[str]:
    if df_5m is None or len(df_5m) < 2:
        return None
    try:
        return str(df_5m.index[-2])
    except Exception:
        return None


def _bars_between(ts1: Optional[str], ts2: Optional[str]) -> int:
    if not ts1 or not ts2:
        return 0
    try:
        diff = (pd.Timestamp(ts2) - pd.Timestamp(ts1)).total_seconds()
        return max(0, int(round(diff / 300.0)))
    except Exception:
        return 0


def format_squeeze_message(symbol: str, ev: SqueezeEvent) -> str:
    poke_kor = "상단 강돌파" if ev.poke_dir == "UP" else "하단 강돌파"
    icon = "📈" if ev.fade_bias == "LONG" else "📉"
    now_kst = datetime.now(_KST).strftime("%Y-%m-%d %H:%M KST")
    tgt = f"\n🎯 Target: {_fmt_price(ev.target)} (ATR×{_FADE_TARGET_ATR}, ~{_HORIZON_BARS}봉)" \
        if ev.target is not None else ""
    msg = (
        f"🫧 <b>[{symbol}] BB 스퀴즈 해소 — 강돌파 페이드</b>\n"
        f"🕒 {now_kst}\n"
        f"가격: {_fmt_price(ev.last_close)}  |  ATR(5m): {_fmt_price(ev.atr)}\n"
        f"목 밴드폭: 하위 {ev.neck_bw_pct*100:.0f}% → 해소 {ev.bw_pct*100:.0f}%  "
        f"|  사전 휩쏘: {ev.pierces}회\n"
        f"해소봉: {poke_kor} (몸통 {ev.body_atr:+.2f} ATR)\n"
        f"\n{icon} <b>Bet: {ev.fade_bias} (페이드)</b>\n"
        f"근거: 강한 사전휩쏘 후 강돌파는 head-fake 우세 → 포크 반대로 페이드 "
        f"(과거 NQ 58~75%·CL 62~67%)"
        f"{tgt}\n"
        f"\n⏳ 동일 조건 알림은 {_COOLDOWN_BARS}봉 후 재발화.\n"
        f"ℹ️ 자동매매 미연동 정보 알림."
    )
    return msg


class SqueezeAlertManager:
    """
    멀티 자산 BB 스퀴즈 페이드 알림 매니저. streak_alert와 동일 패턴.

    Engine에서:
        result = manager.update(symbol, df_5m, snap)
        if result:
            await telegram.send(result["message"])
            bus.publish("squeeze_alert", result["payload"])
    """

    def __init__(self, state_path: str, asset_symbols: Optional[List[str]] = None):
        self.state_path = state_path
        self._state: Dict[str, SqueezeState] = {}
        if asset_symbols:
            for s in asset_symbols:
                self._state[s] = SqueezeState()
        self._load()

    # ── persistence ───────────────────────────────────────
    def _load(self) -> None:
        if not os.path.exists(self.state_path):
            return
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                raw = json.load(f) or {}
            for sym, d in raw.items():
                self._state[sym] = SqueezeState.from_dict(d)
        except Exception as e:
            logger.warning("squeeze state load failed: %s", e)

    def _save(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
            payload = {sym: st.to_dict() for sym, st in self._state.items()}
            fd, tmp = tempfile.mkstemp(
                prefix=".squeeze_state_", suffix=".tmp",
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
            logger.warning("squeeze state save failed: %s", e)

    def _get(self, symbol: str) -> SqueezeState:
        if symbol not in self._state:
            self._state[symbol] = SqueezeState()
        return self._state[symbol]

    # ── main API ──────────────────────────────────────────
    def update(
        self,
        symbol: str,
        df_5m: pd.DataFrame,
        snap: IndicatorSnapshot,
    ) -> Optional[dict]:
        """
        새 closed bar 발생 시 1회 평가. 같은 바엔 idempotent.
        활성 자산(_SQUEEZE_ENABLED_SYMBOLS)만 발화. cooldown 적용.
        """
        if symbol not in _SQUEEZE_ENABLED_SYMBOLS:
            return None

        bar_ts = _last_closed_bar_ts(df_5m)
        if bar_ts is None:
            return None

        st = self._get(symbol)
        if st.last_processed_bar_ts == bar_ts:
            return None
        st.last_processed_bar_ts = bar_ts

        ev = detect_squeeze_resolution(df_5m, float(snap.atr_5m or 0.0))
        if not ev.fired:
            self._save()
            return None

        # cooldown
        bars_since = _bars_between(st.last_alert_bar_ts, bar_ts)
        if st.last_alert_bar_ts is not None and bars_since < _COOLDOWN_BARS:
            self._save()
            return None

        st.last_alert_bar_ts = bar_ts
        st.last_alert_kst = datetime.now(_KST).strftime("%Y-%m-%d %H:%M KST")
        self._save()

        message = format_squeeze_message(symbol, ev)
        return {
            "kind": "squeeze_fade",
            "symbol": symbol,
            "bar_ts": bar_ts,
            "fade_bias": ev.fade_bias,
            "poke_dir": ev.poke_dir,
            "target": ev.target,
            "body_atr": ev.body_atr,
            "pierces": ev.pierces,
            "bw_pct": ev.bw_pct,
            "neck_bw_pct": ev.neck_bw_pct,
            "last_close": ev.last_close,
            "atr_5m": ev.atr,
            "message": message,
        }
