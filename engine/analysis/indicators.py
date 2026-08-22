"""
Technical indicator calculations - clean, tested, reusable functions.
All functions take pandas DataFrames and return computed values.
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class IndicatorSnapshot:
    """All computed indicators for a single point in time."""
    # EMAs
    ema5: float = 0.0
    ema8: float = 0.0
    ema13: float = 0.0
    ema21: float = 0.0
    ema55: float = 0.0

    # Trend strength
    adx: float = 0.0
    plus_di: float = 0.0
    minus_di: float = 0.0

    # Volatility
    atr_5m: float = 0.0
    atr_1m: float = 0.0
    atr_daily: float = 0.0
    atr_pct: float = 0.5   # 현재 5m ATR의 직전 N봉 백분위 (0=저변동, 1=고변동) — Stream3
    atr_5m_median: float = 0.0  # 5m ATR의 롤링 중앙값 (진입 변동성 게이트 기준)
    vol_ratio: float = 1.0      # atr_5m / atr_5m_median (1.0=평소, >1.5=버스트)
    # 직전 15분(3봉) 가격변화를 5m ATR 단위로. +면 상승, −면 하락. 진입 모멘텀 게이트용.
    mom_15m_atr: float = 0.0
    bb_upper: float = 0.0
    bb_lower: float = 0.0
    bb_mid: float = 0.0
    vol_multiplier: float = 1.0

    # Momentum
    mfi: float = 50.0
    rsi: float = 50.0

    # Anchored
    vwap: float = 0.0
    vwap_dev: float = 0.0  # deviation from VWAP in ATR units
    # 세션 앵커드 누적 종가평균 (volume-free; 세션갭>60분마다 리셋).
    # VWAP은 IG 거래량 불신·왜곡, EMA21은 가격을 너무 바짝 추종(이격 안 벌어짐)이라
    # '세션 평균에서 얼마나 과확장됐나' 판별엔 이 등가중 누적평균이 가장 유효
    # (2026-06-11 추격 손실 게이트 백테스트: 이 앵커만 +EV 재현, 상관 vwap 0.31).
    sess_mean: float = 0.0
    sess_mean_dev: float = 0.0  # (price - sess_mean) / atr_5m, 부호有(+면 평균위)

    # Price action
    current_price: float = 0.0
    high_1m: float = 0.0
    low_1m: float = 0.0
    prev_close_1m: float = 0.0

    # Wick analysis
    upper_wick_ratio_5m: float = 0.0
    lower_wick_ratio_5m: float = 0.0
    upper_wick_ratio_1m: float = 0.0
    lower_wick_ratio_1m: float = 0.0
    is_upper_rejection_5m: bool = False
    is_lower_rejection_5m: bool = False
    is_upper_rejection_1m: bool = False
    is_lower_rejection_1m: bool = False

    # Relative volume
    rvol_5m: float = 1.0
    rvol_1m: float = 1.0
    etf_rvol: float = 1.0       # ETF 프록시 상대거래량 (선물보다 신뢰도 높음)
    volume_quality: str = "LOW"  # HIGH=ETF실시간, MED=Yahoo선물, LOW=pseudo

    # Trend structure
    ema_stack_bullish: bool = False  # EMA5 > EMA13 > EMA21
    ema_stack_bearish: bool = False  # EMA5 < EMA13 < EMA21
    # EMA13의 직전 15분(3봉) 기울기 ÷ 5m ATR. 추세 구조 강도 (gate D 추세요구).
    ema13_slope_atr: float = 0.0
    price_above_vwap: bool = False
    ema_reclaim_up: bool = False
    ema_reclaim_down: bool = False

    # Drift
    drift_15m_pct: float = 0.0
    drift_5m_pct: float = 0.0
    is_crashing: bool = False
    is_soaring: bool = False
    crash_reasons: list = None
    soar_reasons: list = None

    # Daily levels
    day_high: float = 0.0
    day_low: float = 0.0
    day_open: float = 0.0
    prev_daily_close: float = 0.0   # 어제 종가 (일봉 기준)
    daily_change_pct: float = 0.0   # (현재가 - 어제종가) / 어제종가

    def __post_init__(self):
        if self.crash_reasons is None:
            self.crash_reasons = []
        if self.soar_reasons is None:
            self.soar_reasons = []


def compute_emas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for span in [5, 8, 13, 21, 55]:
        df[f"EMA{span}"] = df["Close"].ewm(span=span, adjust=False).mean()
    return df


def compute_adx(df: pd.DataFrame, period: int = 14) -> Tuple[float, float, float]:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)

    up_m = high.diff()
    dn_m = -low.diff()
    p_dm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=df.index)
    m_dm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=df.index)

    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    p_di = 100 * p_dm.ewm(alpha=1 / period, adjust=False).mean() / atr.replace(0, np.nan)
    m_di = 100 * m_dm.ewm(alpha=1 / period, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100 * (p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / period, adjust=False).mean().fillna(0.0)

    return float(adx.iloc[-1]), float(p_di.iloc[-1]), float(m_di.iloc[-1])


def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"] - df["Close"].shift(1)).abs()
    ], axis=1).max(axis=1)
    atr = tr.ewm(span=period, adjust=False).mean()
    val = float(atr.iloc[-1])
    return val if not pd.isna(val) and val > 0 else 0.0001


def compute_bollinger(df: pd.DataFrame, length: int = 20, std_mult: float = 2.0) -> Tuple[float, float, float]:
    ma = df["Close"].rolling(window=length).mean()
    std = df["Close"].rolling(window=length).std()
    upper = float((ma + std_mult * std).iloc[-1])
    lower = float((ma - std_mult * std).iloc[-1])
    mid = float(ma.iloc[-1])
    return upper, mid, lower


def compute_mfi(df: pd.DataFrame, period: int = 14) -> float:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    delta = tp.diff()
    rmf = tp * df["Volume"]
    pos_mf = rmf.where(delta > 0, 0.0).rolling(window=period, min_periods=1).sum()
    neg_mf = rmf.where(delta < 0, 0.0).rolling(window=period, min_periods=1).sum()
    ratio = pos_mf / neg_mf.replace(0, np.nan)
    mfi = (100 - (100 / (1 + ratio))).fillna(50)
    return float(mfi.iloc[-1])


def compute_rsi(df: pd.DataFrame, period: int = 14) -> float:
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = (100 - (100 / (1 + rs))).fillna(50)
    return float(rsi.iloc[-1])


def compute_vwap(df: pd.DataFrame, anchor_idx: Optional[int] = None) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    vol = df["Volume"].replace(0, 1)  # avoid div-by-zero

    if anchor_idx is not None and anchor_idx > 0:
        # Reset VWAP from anchor point
        result = df["Close"].copy()
        sub_tp = tp.iloc[anchor_idx:]
        sub_vol = vol.iloc[anchor_idx:]
        cum_vol = sub_vol.cumsum()
        vwap = (sub_tp * sub_vol).cumsum() / cum_vol
        result.iloc[anchor_idx:] = vwap
        return result.fillna(df["Close"])

    cum_vol = vol.cumsum()
    return ((tp * vol).cumsum() / cum_vol).fillna(df["Close"])


def compute_session_mean(df: pd.DataFrame, gap_min: float = 60.0) -> float:
    """세션 앵커드 누적 종가평균(등가중, volume-free). 직전 세션갭(>gap_min분) 이후
    종가들의 단순평균 = '이번 세션 평균 거래가격'. 가격이 여기서 ±N·ATR 벌어지면 과확장.
    df 인덱스가 DatetimeIndex가 아니면 전체 평균으로 폴백."""
    closes = df["Close"]
    idx = df.index
    anchor = 0
    try:
        mins = idx.to_series().diff().dt.total_seconds().to_numpy() / 60.0
        # 마지막 세션갭 위치 = 그 지점부터가 현재 세션
        breaks = np.where(mins > gap_min)[0]
        if len(breaks):
            anchor = int(breaks[-1])
    except (AttributeError, TypeError):
        anchor = 0
    seg = closes.iloc[anchor:]
    return float(seg.mean()) if len(seg) else float(closes.iloc[-1])


def compute_relative_volume(df: pd.DataFrame, lookback: int = 20) -> float:
    if len(df) < lookback + 1:
        return 1.0
    avg_vol = df["Volume"].iloc[-(lookback+1):-1].mean()
    if avg_vol <= 0:
        return 1.0
    return float(df["Volume"].iloc[-1] / avg_vol)


def analyze_wick(open_p: float, high: float, low: float, close: float, atr: float) -> Tuple[float, float, bool, bool]:
    """윅 비율 계산. 판단은 AI가 함. 비율만 제공."""
    candle_range = max(high - low, 0.0001)
    upper_wick = high - max(open_p, close)
    lower_wick = min(open_p, close) - low

    upper_ratio = upper_wick / candle_range
    lower_ratio = lower_wick / candle_range

    # 비율과 ATR 대비 크기를 AI에게 전달하기 위해 bool로 "큰 윅" 표시
    # AI가 최종적으로 이게 rejection인지 noise인지 판단
    is_upper_notable = upper_ratio > 0.40 and upper_wick > atr * 0.3
    is_lower_notable = lower_ratio > 0.40 and lower_wick > atr * 0.3

    return upper_ratio, lower_ratio, is_upper_notable, is_lower_notable


def compute_vol_multiplier(df_daily: pd.DataFrame, base_vol_pct: float = 0.015) -> float:
    if df_daily.empty or len(df_daily) < 10:
        return 1.0
    tr = pd.concat([
        df_daily["High"] - df_daily["Low"],
        (df_daily["High"] - df_daily["Close"].shift(1)).abs(),
        (df_daily["Low"] - df_daily["Close"].shift(1)).abs()
    ], axis=1).max(axis=1)
    atr_daily = float(tr.ewm(span=14, adjust=False).mean().iloc[-1])
    avg_close = float(df_daily["Close"].iloc[-1])
    if avg_close <= 0:
        return 1.0
    daily_vol_pct = atr_daily / avg_close
    return max(0.6, min(daily_vol_pct / base_vol_pct, 2.0))


def compute_atr_percentile(df: pd.DataFrame, period: int = 14, lookback: int = 200) -> float:
    """현재 5m ATR이 직전 lookback봉 ATR 대비 몇 분위인지 (0~1). 변동성 레짐."""
    if df is None or len(df) < 30:
        return 0.5
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat([high - low, (high - close.shift(1)).abs(),
                    (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(span=period, adjust=False).mean()
    win = atr.iloc[-lookback:]
    if len(win) < 20:
        return 0.5
    return float((win <= atr.iloc[-1]).mean())


def compute_atr_ratio(df: pd.DataFrame, cur_atr: float, period: int = 14,
                      lookback: int = 200) -> Tuple[float, float]:
    """(롤링 ATR 중앙값, 현재 ATR / 중앙값) 반환. 진입 변동성 버스트 게이트용.
    백분위(atr_pct)는 고변동 구간에서 포화되지만 median 대비 비율은 '평소의 몇 배'를
    직관적으로 표현하고 분리가 더 깨끗함(2026-06-13 백테스트). 데이터 부족 시 (cur,1.0)."""
    if df is None or len(df) < 30 or cur_atr <= 0:
        return cur_atr, 1.0
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat([high - low, (high - close.shift(1)).abs(),
                    (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(span=period, adjust=False).mean()
    med = float(atr.iloc[-lookback:].median())
    if not med or med <= 0:
        return cur_atr, 1.0
    return med, cur_atr / med


def compute_all(df_5m: pd.DataFrame, df_1m: pd.DataFrame, df_daily: pd.DataFrame,
                tick_size: float, base_vol_pct: float = 0.015) -> IndicatorSnapshot:
    """Compute all indicators from multi-timeframe data."""
    snap = IndicatorSnapshot()

    if df_5m.empty or df_1m.empty or len(df_5m) < 20:
        return snap

    # Pseudo-volume for zero-volume futures bars
    for target in [df_5m, df_1m]:
        pseudo = ((target["High"] - target["Low"]) / tick_size).replace(0, 1)
        target["Volume"] = target["Volume"].replace(0, np.nan).fillna(pseudo)

    # EMAs on 5m
    df_5m = compute_emas(df_5m)
    snap.ema5 = float(df_5m["EMA5"].iloc[-1])
    snap.ema8 = float(df_5m["EMA8"].iloc[-1])
    snap.ema13 = float(df_5m["EMA13"].iloc[-1])
    snap.ema21 = float(df_5m["EMA21"].iloc[-1])
    snap.ema55 = float(df_5m["EMA55"].iloc[-1])

    # ADX
    snap.adx, snap.plus_di, snap.minus_di = compute_adx(df_5m)

    # ATR
    snap.atr_5m = compute_atr(df_5m)
    snap.atr_1m = compute_atr(df_1m)
    snap.atr_pct = compute_atr_percentile(df_5m)   # 변동성 레짐 (Stream3)
    # 진입 변동성 게이트: 현재 5m ATR이 평소(롤링 중앙값) 대비 몇 배인지.
    # 2026-06-13 백테스트: 고변동(median 대비 ≥1.5배) 진입 코호트 순합 −609/승률31%.
    snap.atr_5m_median, snap.vol_ratio = compute_atr_ratio(df_5m, snap.atr_5m)
    # 진입 모멘텀 게이트: 직전 15분(3봉) 변화 ÷ 5m ATR. 역추세 칼받기 차단용.
    if snap.atr_5m > 0 and len(df_5m) >= 4:
        snap.mom_15m_atr = (float(df_5m["Close"].iloc[-1])
                            - float(df_5m["Close"].iloc[-4])) / snap.atr_5m
        # EMA13 15분 기울기(ATR단위) — 추세 구조 강도. 횡보 차단 게이트용(2026-06-17).
        snap.ema13_slope_atr = (float(df_5m["EMA13"].iloc[-1])
                                - float(df_5m["EMA13"].iloc[-4])) / snap.atr_5m
    snap.vol_multiplier = compute_vol_multiplier(df_daily, base_vol_pct)
    if not df_daily.empty:
        snap.atr_daily = compute_atr(df_daily)

    # Bollinger Bands
    snap.bb_upper, snap.bb_mid, snap.bb_lower = compute_bollinger(df_5m)

    # MFI & RSI
    snap.mfi = compute_mfi(df_5m)
    snap.rsi = compute_rsi(df_5m)

    # VWAP
    vwap_series = compute_vwap(df_5m)
    snap.vwap = float(vwap_series.iloc[-1])

    # Current price
    snap.current_price = float(df_1m["Close"].iloc[-1])
    snap.high_1m = float(df_1m["High"].iloc[-1])
    snap.low_1m = float(df_1m["Low"].iloc[-1])
    snap.prev_close_1m = float(df_1m["Close"].iloc[-2]) if len(df_1m) > 1 else snap.current_price

    # VWAP deviation
    if snap.atr_5m > 0:
        snap.vwap_dev = (snap.current_price - snap.vwap) / snap.atr_5m

    # 세션 앵커드 누적 종가평균 + 이격 (추격 게이트용)
    snap.sess_mean = compute_session_mean(df_5m)
    if snap.atr_5m > 0 and snap.sess_mean > 0:
        snap.sess_mean_dev = (snap.current_price - snap.sess_mean) / snap.atr_5m

    # Wick analysis 5m
    o5 = float(df_5m["Open"].iloc[-1])
    h5 = float(df_5m["High"].iloc[-1])
    l5 = float(df_5m["Low"].iloc[-1])
    c5 = float(df_5m["Close"].iloc[-1])
    snap.upper_wick_ratio_5m, snap.lower_wick_ratio_5m, snap.is_upper_rejection_5m, snap.is_lower_rejection_5m = \
        analyze_wick(o5, h5, l5, c5, snap.atr_5m)

    # Wick analysis 1m
    o1 = float(df_1m["Open"].iloc[-1])
    snap.upper_wick_ratio_1m, snap.lower_wick_ratio_1m, snap.is_upper_rejection_1m, snap.is_lower_rejection_1m = \
        analyze_wick(o1, snap.high_1m, snap.low_1m, snap.current_price, snap.atr_1m)

    # Relative volume
    snap.rvol_5m = compute_relative_volume(df_5m)
    snap.rvol_1m = compute_relative_volume(df_1m)

    # Trend structure
    snap.ema_stack_bullish = snap.ema5 > snap.ema13 > snap.ema21
    snap.ema_stack_bearish = snap.ema5 < snap.ema13 < snap.ema21
    snap.price_above_vwap = snap.current_price > snap.vwap

    # EMA reclaim
    ema8_1m = df_1m["Close"].ewm(span=8, adjust=False).mean()
    if len(ema8_1m) >= 2:
        prev_ema8 = float(ema8_1m.iloc[-2])
        cur_ema8 = float(ema8_1m.iloc[-1])
        snap.ema_reclaim_up = snap.prev_close_1m <= prev_ema8 and snap.current_price > cur_ema8
        snap.ema_reclaim_down = snap.prev_close_1m >= prev_ema8 and snap.current_price < cur_ema8

    # Drift (ETF proxy - computed elsewhere and injected)
    # Daily levels
    today_date = df_5m.index[-1].date()
    today_df = df_5m[df_5m.index.date == today_date]
    if not today_df.empty:
        snap.day_high = float(today_df["High"].max())
        snap.day_low = float(today_df["Low"].min())
        snap.day_open = float(today_df["Open"].iloc[0])
    else:
        snap.day_high = float(df_5m["High"].iloc[-1])
        snap.day_low = float(df_5m["Low"].iloc[-1])
        snap.day_open = float(df_5m["Open"].iloc[-1])

    # 어제 종가 + 일일 변동률 (추세 필터용).
    # df_daily는 prepost=False라 일봉이 일별로 들어옴. 마지막 행은 오늘일 수 있어
    # 직전 행을 어제 종가로 사용.
    if not df_daily.empty and len(df_daily) >= 2:
        last_daily_date = df_daily.index[-1].date() if hasattr(df_daily.index[-1], "date") else None
        if last_daily_date == today_date:
            snap.prev_daily_close = float(df_daily["Close"].iloc[-2])
        else:
            snap.prev_daily_close = float(df_daily["Close"].iloc[-1])
        if snap.prev_daily_close > 0:
            snap.daily_change_pct = (snap.current_price - snap.prev_daily_close) / snap.prev_daily_close

    # 15분 범위 대비 현재 위치 (AI가 crash/soar 여부를 판단)
    if len(df_1m) >= 15:
        f15_high = float(df_1m["High"].iloc[-15:].max())
        f15_low = float(df_1m["Low"].iloc[-15:].min())

        # 고정 임계값(2ATR)으로 판단하지 않음.
        # ATR 대비 비율만 계산하여 AI에게 전달.
        drop_from_15h = (f15_high - snap.current_price) / snap.atr_5m if snap.atr_5m > 0 else 0
        rise_from_15l = (snap.current_price - f15_low) / snap.atr_5m if snap.atr_5m > 0 else 0

        # AI 전달용 정보만 설정 (is_crashing은 더 이상 기계적 판단이 아님)
        if drop_from_15h > 1.5:
            snap.is_crashing = True
            snap.crash_reasons.append(f"15m drop {drop_from_15h:.1f}ATR")
        if rise_from_15l > 1.5:
            snap.is_soaring = True
            snap.soar_reasons.append(f"15m rise {rise_from_15l:.1f}ATR")

    # 윅은 더 이상 자동으로 crash/soar 판정하지 않음
    # 윅 정보는 AI 포맷(indicators string)에 비율로 포함됨
    # AI가 "이 윅이 rejection인지 noise인지" 시장 상황에 따라 판단

    return snap
