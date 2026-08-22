"""
실시간 봉 융합(splice_realtime_bars) 테스트.
사용자 지시(2026-06-17): 실시간 가격은 모든 알고리즘에서 IG 기준 →
Yahoo 긴 히스토리의 최근 구간을 IG 실시간 봉으로 덮어쓰고, 미가용 시 안전 폴백.
"""
import unittest

import numpy as np
import pandas as pd

from engine.data.bar_fusion import splice_realtime_bars


def _df(start, n, base=100.0, step=0.0, tz="UTC", vol=1000.0):
    idx = pd.date_range(start, periods=n, freq="5min", tz=tz)
    closes = base + np.arange(n) * step
    return pd.DataFrame({
        "Open": closes - 0.1,
        "High": closes + 0.2,
        "Low": closes - 0.2,
        "Close": closes,
        "Volume": np.full(n, vol),
    }, index=idx)


class SpliceTests(unittest.TestCase):
    def test_recent_bars_come_from_rt(self):
        hist = _df("2026-06-17 06:00", 60, base=100.0)       # 5시간 히스토리
        rt = _df("2026-06-17 10:00", 12, base=102.0)          # 최근 1시간, +2 레벨(2%<5%)
        out = splice_realtime_bars(hist, rt)
        self.assertIsNotNone(out)
        # rt 구간 봉은 rt 값 그대로
        for ts in rt.index:
            self.assertAlmostEqual(float(out.loc[ts, "Close"]),
                                   float(rt.loc[ts, "Close"]), places=6)

    def test_older_bars_shifted_to_rt_level(self):
        # hist close=100 평평, rt close=105 평평, 겹침 존재 → offset=+5
        hist = _df("2026-06-17 09:00", 30, base=100.0)
        rt = _df("2026-06-17 11:00", 12, base=105.0)  # 겹치는 구간 일부
        out = splice_realtime_bars(hist, rt)
        self.assertIsNotNone(out)
        # rt 시작 이전의 옛 봉은 +5 평행이동되어 ~105 레벨
        older_ts = hist.index[0]
        self.assertAlmostEqual(float(out.loc[older_ts, "Close"]), 105.0, places=4)

    def test_overlap_rt_wins(self):
        # 겹치는 timestamp에서 rt가 우선(keep last). 레벨차는 작게(0.5) 유지해 가드 통과.
        hist = _df("2026-06-17 09:00", 30, base=100.0)
        rt = _df("2026-06-17 11:00", 12, base=100.5)
        out = splice_realtime_bars(hist, rt)
        common = hist.index.intersection(rt.index)
        self.assertTrue(len(common) >= 1)
        for ts in common:
            self.assertAlmostEqual(float(out.loc[ts, "Close"]),
                                   float(rt.loc[ts, "Close"]), places=4)

    def test_ig_none_returns_none(self):
        hist = _df("2026-06-17 09:00", 30)
        self.assertIsNone(splice_realtime_bars(hist, None))

    def test_too_few_rt_bars_returns_none(self):
        hist = _df("2026-06-17 09:00", 30)
        rt = _df("2026-06-17 11:00", 2)
        self.assertIsNone(splice_realtime_bars(hist, rt))

    def test_abnormal_offset_returns_none(self):
        # rt 레벨이 hist 대비 비정상적으로 큼(>5%) → 폴백(None)
        hist = _df("2026-06-17 09:00", 30, base=100.0)
        rt = _df("2026-06-17 09:00", 12, base=200.0)  # 완전 겹침, offset≈100
        self.assertIsNone(splice_realtime_bars(hist, rt))

    def test_tz_naive_handled(self):
        hist = _df("2026-06-17 09:00", 30, base=100.0, tz=None)
        rt = _df("2026-06-17 11:00", 12, base=100.0, tz=None)
        out = splice_realtime_bars(hist, rt)
        self.assertIsNotNone(out)
        self.assertEqual(out.index.tz.zone if hasattr(out.index.tz, "zone")
                         else str(out.index.tz), "UTC")

    def test_result_sorted_and_unique(self):
        hist = _df("2026-06-17 09:00", 30, base=100.0)
        rt = _df("2026-06-17 11:00", 12, base=101.0)
        out = splice_realtime_bars(hist, rt)
        self.assertTrue(out.index.is_monotonic_increasing)
        self.assertEqual(out.index.duplicated().sum(), 0)

    def test_gap_no_overlap_still_concats(self):
        # hist가 rt 시작보다 한참 전에 끝남(겹침 없음) → offset=0, 그대로 이어붙임
        hist = _df("2026-06-17 06:00", 12, base=100.0)
        rt = _df("2026-06-17 10:00", 12, base=100.0)
        out = splice_realtime_bars(hist, rt)
        self.assertIsNotNone(out)
        self.assertEqual(len(out), 24)


class Splice1mTests(unittest.TestCase):
    """df_1m IG 확장(2026-06-17): freq='1min' 그리드 정렬."""

    def _df1(self, start, n, base=100.0):
        idx = pd.date_range(start, periods=n, freq="1min", tz="UTC")
        closes = np.full(n, base)
        return pd.DataFrame({
            "Open": closes - 0.05, "High": closes + 0.1,
            "Low": closes - 0.1, "Close": closes,
            "Volume": np.full(n, 100.0),
        }, index=idx)

    def test_1min_recent_from_rt_and_older_aligned(self):
        hist = self._df1("2026-06-17 08:00", 120, base=100.0)   # 2시간 1분봉
        rt = self._df1("2026-06-17 09:30", 30, base=100.4)       # 최근 30분, +0.4
        out = splice_realtime_bars(hist, rt, freq="1min")
        self.assertIsNotNone(out)
        # rt 구간은 rt 값
        self.assertAlmostEqual(float(out.loc[rt.index[-1], "Close"]), 100.4, places=4)
        # 옛 봉은 +0.4 정렬
        self.assertAlmostEqual(float(out.loc[hist.index[0], "Close"]), 100.4, places=4)

    def test_1min_grid_not_floored_to_5min(self):
        # 1분 간격이 5min floor로 뭉개지지 않아야 함
        hist = self._df1("2026-06-17 08:00", 60, base=100.0)
        rt = self._df1("2026-06-17 08:55", 10, base=100.0)
        out = splice_realtime_bars(hist, rt, freq="1min")
        self.assertIsNotNone(out)
        # 1분 간격 인덱스가 보존됨 (연속 두 봉 간격 60초)
        deltas = out.index.to_series().diff().dropna().dt.total_seconds()
        self.assertTrue((deltas == 60).any())


if __name__ == "__main__":
    unittest.main()
