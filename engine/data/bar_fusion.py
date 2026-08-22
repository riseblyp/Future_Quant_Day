"""
실시간 봉 우선 융합 — 사용자 지시(2026-06-17): 실시간 가격은 모든 알고리즘에서 IG가 기준.

배경
  Yahoo 인트라데이 선물 피드는 10~20분 지연/결손된다. streak·지표·레짐·시그널이 모두
  이 df_5m을 소비하므로, 지연된 *과거 구간*을 현재로 오인해 오탐/오판이 난다
  (2026-06-17 CL "양봉 8연속" 오탐). 한편 지표(200봉 ATR 백분위·EMA 워밍업 등)는 긴
  연속 히스토리가 필요한데 IG get_history_5m은 30~60봉만 준다.

해법
  긴 히스토리(Yahoo)의 *최근 구간만* IG 실시간 봉으로 덮어쓴다(splice). 오래된 봉은
  레벨차(offset)만큼 평행이동해 IG 레벨로 연속성을 맞춘다. IG 봉이 없거나 비정상이면
  None을 돌려 호출측이 기존 동작으로 안전 폴백하게 한다.
"""
import logging

import pandas as pd

logger = logging.getLogger("BarFusion")

_OHLC = ["Open", "High", "Low", "Close"]
_OHLCV = _OHLC + ["Volume"]


def _to_utc_floor(idx: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """UTC로 정규화 후 봉 그리드(freq)로 floor (Yahoo/IG 라벨 정렬)."""
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    return idx.floor(freq)


def _normalize(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    df = df.copy()
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df = df[_OHLCV]
    df.index = _to_utc_floor(df.index, freq)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def splice_realtime_bars(
    df_hist: pd.DataFrame,
    df_rt: pd.DataFrame,
    min_rt_bars: int = 3,
    max_offset_frac: float = 0.05,
    freq: str = "5min",
):
    """긴 히스토리(df_hist; 예: Yahoo)의 최근 구간을 실시간 봉(df_rt; 예: IG)으로 덮어쓴다.

    둘 다 UTC(또는 tz-naive UTC) DatetimeIndex의 OHLC(V) 프레임이어야 한다.
    freq = 봉 그리드 정렬 주기 ("5min"/"1min"). df_rt가 None/부적합/비정상 레벨이면
    None 반환 → 호출측 폴백.

    - df_rt의 가장 이른 봉 이전 df_hist 봉: (rt-hist) 겹침 구간 중앙값 offset만큼 평행이동.
    - df_rt 구간: 그대로 사용(실시간 진실). 겹치면 rt가 우선(keep last).
    """
    if df_rt is None or df_hist is None:
        return None
    if not isinstance(df_rt.index, pd.DatetimeIndex):
        return None
    if not isinstance(df_hist.index, pd.DatetimeIndex):
        return None
    if len(df_rt) < min_rt_bars or len(df_hist) < 1:
        return None
    if not all(c in df_rt.columns for c in _OHLC):
        return None
    if not all(c in df_hist.columns for c in _OHLC):
        return None

    try:
        rt = _normalize(df_rt, freq)
        hist = _normalize(df_hist, freq)
        if rt.empty or hist.empty:
            return None

        ig_start = rt.index.min()

        # 레벨 정렬 오프셋: 겹치는 봉들의 (rt.Close - hist.Close) 중앙값(이상치 강건).
        overlap = hist.index.intersection(rt.index)
        offset = 0.0
        if len(overlap) >= 1:
            offset = float((rt.loc[overlap, "Close"] - hist.loc[overlap, "Close"]).median())

        # 비정상 오프셋(피드 오류/엉뚱한 epic 등) → 폴백.
        ref_price = float(rt["Close"].iloc[-1])
        if ref_price > 0 and abs(offset) / ref_price > max_offset_frac:
            logger.warning("splice aborted: offset %.4f too large vs price %.4f",
                           offset, ref_price)
            return None

        older = hist[hist.index < ig_start]
        if not older.empty and offset != 0.0:
            older = older.copy()
            for c in _OHLC:
                older[c] = older[c] + offset

        combined = pd.concat([older, rt])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        return combined
    except Exception as e:
        logger.warning("splice_realtime_bars failed: %s", e)
        return None
