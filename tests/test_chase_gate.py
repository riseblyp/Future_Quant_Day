"""
게이트 C(추격 진입 차단) + 세션 앵커드 평균 회귀 테스트.
2026-06-11 손실진단: 세션평균에서 과확장된 쪽으로 추격(아래서 SHORT/위서 LONG)하면
스퀴즈로 즉시 손절. 실거래 백테스트에서 차단 시 PnL −580→+177.
"""
import unittest
import numpy as np
import pandas as pd

from engine.analysis.indicators import compute_session_mean
from engine.core import TradingEngine


class SessionMeanTests(unittest.TestCase):
    def _df(self, closes, index):
        return pd.DataFrame({"Close": closes}, index=index)

    def test_continuous_session_is_full_mean(self):
        idx = pd.date_range("2026-06-11 09:00", periods=10, freq="5min", tz="UTC")
        df = self._df(np.arange(100, 110.0), idx)
        self.assertAlmostEqual(compute_session_mean(df), np.arange(100, 110.0).mean())

    def test_gap_resets_anchor(self):
        # 앞 5봉 뒤 3시간 갭 → 뒤 5봉만 평균
        idx = pd.DatetimeIndex(
            list(pd.date_range("2026-06-11 09:00", periods=5, freq="5min", tz="UTC"))
            + list(pd.date_range("2026-06-11 13:00", periods=5, freq="5min", tz="UTC")))
        df = self._df([100, 101, 102, 103, 104, 200, 201, 202, 203, 204], idx)
        self.assertAlmostEqual(compute_session_mean(df), 202.0)  # 뒤 5봉 평균

    def test_non_datetime_index_falls_back_to_full_mean(self):
        df = self._df([10.0, 20.0, 30.0], [0, 1, 2])
        self.assertAlmostEqual(compute_session_mean(df), 20.0)


class ChaseGateTests(unittest.TestCase):
    KC = TradingEngine._CHASE_GATE_ATR  # 2.0

    def test_short_far_below_mean_is_chase(self):
        # 평균보다 2.5ATR 아래에서 SHORT = 하락 과확장 추격 → 차단
        self.assertTrue(TradingEngine._is_chase_entry("SHORT", -2.5))

    def test_long_far_above_mean_is_chase(self):
        self.assertTrue(TradingEngine._is_chase_entry("LONG", 2.5))

    def test_short_above_mean_not_chase(self):
        # 평균 위에서 SHORT = 정상 페이드(되돌림) → 허용
        self.assertFalse(TradingEngine._is_chase_entry("SHORT", 1.5))

    def test_long_below_mean_not_chase(self):
        self.assertFalse(TradingEngine._is_chase_entry("LONG", -1.5))

    def test_threshold_boundary(self):
        # 정확히 임계(-2.0)는 차단, 약간 안쪽(-1.9)은 허용
        self.assertTrue(TradingEngine._is_chase_entry("SHORT", -self.KC))
        self.assertFalse(TradingEngine._is_chase_entry("SHORT", -self.KC + 0.1))

    def test_neutral_direction_never_chase(self):
        self.assertFalse(TradingEngine._is_chase_entry("WAIT", -5.0))


if __name__ == "__main__":
    unittest.main()
