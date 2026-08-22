"""
트리플배리어 결과 라벨링.

진입 시점·방향이 주어지면 이후 봉을 전진(forward)하며 TP/SL/시간 중 무엇이 먼저 닿는지로
결과를 라벨한다. prob_model의 학습 타깃 y = "SL 전에 TP 도달했는가(1/0)"와, EV 추정용
실현 R·비용차감 PnL을 동시에 산출한다.

설계 원칙(scratch_fade_strategy_backtest 일반화):
  - 보수적 동일봉 처리: 한 봉 안에서 SL과 TP가 모두 닿을 수 있으면 **SL 우선**(최악 가정).
    이상화 백테스트가 과대평가되는 주원인을 제거.
  - 갭캡(gap cap): SL은 한도가에 체결(꼬리가 SL을 관통해도 SL가로 체결로 가정). 실제
    슬리피지는 costs.py가 별도 차감하므로 여기서 이중계산하지 않음.
  - 시간배리어: max_hold봉 내 미체결이면 마지막 봉 종가로 청산.
  - 비용: costs.round_trip_usd로 왕복비용 차감(EV가 비용을 넘는 신호만 살아남도록).
  - 라이브 미사용. BarArchive 히스토리에 대한 오프라인 라벨링/백테스트 전용.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from engine.quant import costs


@dataclass
class LabelResult:
    entry_idx: int
    exit_idx: int
    side: int            # +1 long, -1 short
    entry_px: float
    exit_px: float
    reason: str          # "tp" | "sl" | "time"
    y_tp: int            # 1 = TP가 SL보다 먼저, 0 = 아님
    sl_pts: float        # 1R 리스크 거리(포인트)
    r_gross: float       # 비용 전 실현 R
    r_net: float         # 비용 차감 실현 R
    pnl_usd_net: float   # 비용 차감 PnL(USD, 1계약)


def _barrier_walk(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                  i: int, side: int, tp_px: float, sl_px: float,
                  max_hold: int) -> Tuple[int, float, str]:
    """진입 다음 봉부터 전진하며 배리어 충돌 탐색. (exit_idx, exit_px, reason)."""
    n = len(close)
    end = min(i + 1 + max_hold, n)
    j = i + 1
    while j < end:
        if side == 1:
            if low[j] <= sl_px:          # SL 우선(보수)
                return j, sl_px, "sl"
            if high[j] >= tp_px:
                return j, tp_px, "tp"
        else:
            if high[j] >= sl_px:
                return j, sl_px, "sl"
            if low[j] <= tp_px:
                return j, tp_px, "tp"
        j += 1
    # 시간배리어: 마지막 관찰 봉 종가
    last = min(i + max_hold, n - 1)
    return last, float(close[last]), "time"


def label_one(high: np.ndarray, low: np.ndarray, close: np.ndarray,
              i: int, side: int, entry_px: float, tp_pts: float, sl_pts: float,
              max_hold: int, symbol: str) -> Optional[LabelResult]:
    """단일 진입 라벨. tp_pts/sl_pts는 진입가로부터의 거리(포인트, 양수)."""
    if sl_pts <= 0 or tp_pts <= 0 or i >= len(close) - 1:
        return None
    tp_px = entry_px + side * tp_pts
    sl_px = entry_px - side * sl_pts
    exit_idx, exit_px, reason = _barrier_walk(high, low, close, i, side, tp_px, sl_px, max_hold)

    move_pts = side * (exit_px - entry_px)
    r_gross = move_pts / sl_pts
    cost_pts = costs.round_trip_points(symbol)
    pnl_usd_net = move_pts * costs.dollars_per_point(symbol) - costs.round_trip_usd(symbol)
    r_net = (move_pts - cost_pts) / sl_pts
    return LabelResult(
        entry_idx=i, exit_idx=exit_idx, side=side, entry_px=float(entry_px),
        exit_px=float(exit_px), reason=reason, y_tp=1 if reason == "tp" else 0,
        sl_pts=float(sl_pts), r_gross=float(r_gross), r_net=float(r_net),
        pnl_usd_net=float(pnl_usd_net),
    )


def label_events(df: pd.DataFrame, events: Sequence[Tuple[int, int]], symbol: str,
                 tp_atr: float, sl_atr: float, max_hold: int = 10,
                 atr_col: str = "atr", nonoverlap: bool = True) -> pd.DataFrame:
    """
    여러 진입을 일괄 라벨.

    events   : (i, side) 시퀀스. i=봉 위치(iloc), side=+1/-1. 진입가는 해당 봉 종가.
    tp_atr   : TP 거리 = tp_atr * ATR_at_entry.
    sl_atr   : SL 거리 = sl_atr * ATR_at_entry.
    nonoverlap: True면 직전 거래 청산 이후 진입만 채택(중첩 제거 → 독립 표본).

    반환: LabelResult 컬럼들의 DataFrame. y_tp가 prob_model 타깃, r_net이 EV 입력.
    """
    high = df["High"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    close = df["Close"].to_numpy(float)
    atr = df[atr_col].to_numpy(float)

    rows: List[LabelResult] = []
    last_exit = -1
    for i, side in events:
        if i < 0 or i >= len(close) - 1:
            continue
        if nonoverlap and i <= last_exit:
            continue
        a = atr[i]
        if not (np.isfinite(a) and a > 0):
            continue
        res = label_one(high, low, close, i, int(side), float(close[i]),
                        tp_pts=tp_atr * a, sl_pts=sl_atr * a,
                        max_hold=max_hold, symbol=symbol)
        if res is None:
            continue
        rows.append(res)
        last_exit = res.exit_idx

    if not rows:
        return pd.DataFrame(columns=[f.name for f in LabelResult.__dataclass_fields__.values()])
    return pd.DataFrame([r.__dict__ for r in rows])


def base_rate(labels: pd.DataFrame) -> float:
    """TP 도달 기저확률(y_tp 평균). prob_model이 이겨야 하는 최소 baseline."""
    return float(labels["y_tp"].mean()) if len(labels) else float("nan")
