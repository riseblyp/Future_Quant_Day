"""
봉 영구 저장 — write-only 디스크 누적 (5분봉 / 1분봉 공용).

원칙:
  - 라이브 트레이딩 경로(reversal_check_entry/exits)에서 절대 read 안 함.
    라이브 BB 계산은 IG fresh fetch만 신뢰. 디스크 read는 백테스트/사후 분석 도구만.
  - timestamp 기준 dedup. 같은 봉 두 번 저장 안 함.
  - 파일 자르지 않음 (영구 누적). 1년치 ~5MB/티커.
  - append-only — 기존 데이터 변경/삭제 안 함.

저장 위치: memory_store/ig_bars_{suffix}/{ticker_safe}_{suffix}.csv
포맷: ts(UTC ISO),Open,High,Low,Close,Volume

1분봉 주의(2026-08-07): IG 1/MINUTE는 **한 번에 최대 ~2만봉(약 17일)**만 준다. 그 이상은
빈 응답이다. 즉 롤링 윈도우 — 17일 안에 받아두지 않으면 영구 소멸한다. points_needed()로
'비어 있는 만큼만' 요청해 평시 대역폭을 아끼되, 공백이 길면 자동으로 크게 요청해 메운다.
"""
from __future__ import annotations

import logging
import math
import os
from typing import Optional

import pandas as pd

logger = logging.getLogger("BarArchive")


def points_needed(last_ts: Optional[pd.Timestamp], now: pd.Timestamp,
                  bar_minutes: int, margin: int = 20, cap: int = 20000) -> int:
    """마지막 저장봉 이후 비어 있는 봉 수 + 여유분. last_ts=None이면 cap(최초 백필).

    margin은 세션 경계·정비시간·형성봉 제외분을 덮는 여유. cap은 IG 응답 상한(1분봉 실측 2만).
    반환 0이면 받을 것이 없다는 뜻 → 호출측은 요청 자체를 생략.
    """
    if last_ts is None:
        return cap
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    else:
        last_ts = last_ts.tz_convert("UTC")
    gap_min = (now - last_ts).total_seconds() / 60.0
    if gap_min <= 0:
        return 0
    return int(min(cap, math.ceil(gap_min / bar_minutes) + margin))


class BarArchive:
    HEADER = "ts,Open,High,Low,Close,Volume\n"

    def __init__(self, root_dir: str, suffix: str = "5m"):
        self.root = root_dir
        self.suffix = suffix
        os.makedirs(self.root, exist_ok=True)

    def _path_for(self, symbol: str) -> str:
        # NQ=F → NQ_F (윈도우 파일명 호환)
        safe = symbol.replace("=", "_").replace("/", "_")
        return os.path.join(self.root, f"{safe}_{self.suffix}.csv")

    def last_stored_ts(self, symbol: str) -> Optional[pd.Timestamp]:
        """파일 마지막 줄에서 timestamp 추출. 없으면 None.
        전체 파일 안 읽고 tail 4KB만 봄 (수십 MB 파일에서도 빠름).
        """
        path = self._path_for(symbol)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                if size == 0:
                    return None
                seek_back = min(size, 4096)
                f.seek(size - seek_back)
                tail = f.read().decode("utf-8", errors="ignore")
            lines = [l for l in tail.split("\n") if l.strip() and not l.startswith("ts,")]
            if not lines:
                return None
            last = lines[-1]
            ts_str = last.split(",", 1)[0]
            return pd.Timestamp(ts_str)
        except Exception as e:
            logger.debug("last_stored_ts read failed for %s: %s", symbol, e)
            return None

    def append_bars(self, symbol: str, df: pd.DataFrame) -> int:
        """
        df의 봉 중 마지막 저장된 ts보다 새로운 *닫힌* 봉만 append.
        df의 마지막 행은 forming 봉일 수 있으므로 제외 (iloc[:-1]).

        Returns: append된 봉 수.
        """
        if df is None or df.empty or len(df) < 2:
            return 0
        # 마지막 행은 forming bar로 간주, 제외
        closed = df.iloc[:-1]
        if closed.empty:
            return 0

        last_ts = self.last_stored_ts(symbol)
        if last_ts is not None:
            # tz 정규화 — 저장은 UTC, 비교도 UTC
            if last_ts.tzinfo is None:
                last_ts = last_ts.tz_localize("UTC")
            elif str(last_ts.tz) != "UTC":
                last_ts = last_ts.tz_convert("UTC")
            new_df = closed[closed.index > last_ts]
        else:
            new_df = closed

        if new_df.empty:
            return 0

        path = self._path_for(symbol)
        is_new = not os.path.exists(path) or os.path.getsize(path) == 0
        try:
            with open(path, "a", encoding="utf-8") as f:
                if is_new:
                    f.write(self.HEADER)
                for ts, row in new_df.iterrows():
                    ts_iso = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
                    f.write(
                        f"{ts_iso},"
                        f"{row['Open']},{row['High']},{row['Low']},"
                        f"{row['Close']},{row['Volume']}\n"
                    )
            return len(new_df)
        except Exception as e:
            logger.warning("append_bars write failed for %s: %s", symbol, e)
            return 0

    def load_history(self, symbol: str) -> Optional[pd.DataFrame]:
        """*분석 도구용* 전체 누적 봉 로드. 라이브 코드에서 호출 금지."""
        path = self._path_for(symbol)
        if not os.path.exists(path):
            return None
        try:
            df = pd.read_csv(path, parse_dates=["ts"])
            df = df.set_index("ts")
            return df
        except Exception as e:
            logger.warning("load_history failed for %s: %s", symbol, e)
            return None
