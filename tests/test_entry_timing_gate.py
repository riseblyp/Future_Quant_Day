"""
진입 타이밍 게이트 D (2026-06-13 봉데이터 백테스트).
"AI 진입 후 5분 내 −$100"의 두 원인 — 변동성 버스트 한가운데 진입 / 추세 역행 칼받기 —
를 기계적으로 차단. 백테스트: 고변동 코호트 −609/승31%, 역행 코호트 −612/승28%.
"""
import unittest

import numpy as np
import pandas as pd

from engine.config import CONFIG
from engine.core import TradingEngine
from engine.analysis.indicators import IndicatorSnapshot, compute_atr_ratio


def _ind(vol_ratio=1.0, mom=0.0, stack_bull=True, stack_bear=False, slope=0.3):
    # 기본값: 추세 구조 있음(상승정렬+기울기) → chop 게이트 통과. vol/mom 테스트에 영향 없음.
    s = IndicatorSnapshot()
    s.vol_ratio = vol_ratio
    s.mom_15m_atr = mom
    s.ema_stack_bullish = stack_bull
    s.ema_stack_bearish = stack_bear
    s.ema13_slope_atr = slope
    return s


class VolGateTests(unittest.TestCase):
    def test_vol_burst_blocks_both_directions(self):
        i = _ind(vol_ratio=CONFIG.ENTRY_VOL_RATIO_MAX + 0.1)
        self.assertTrue(TradingEngine._entry_timing_block("LONG", i))
        self.assertTrue(TradingEngine._entry_timing_block("SHORT", i))

    def test_calm_vol_passes(self):
        i = _ind(vol_ratio=1.1, mom=0.1)
        self.assertEqual(TradingEngine._entry_timing_block("LONG", i), "")
        self.assertEqual(TradingEngine._entry_timing_block("SHORT", i), "")

    def test_vol_ratio_takes_priority_message(self):
        # 버스트면 모멘텀과 무관하게 Vol gate 사유
        i = _ind(vol_ratio=2.0, mom=0.0)
        self.assertIn("Vol gate", TradingEngine._entry_timing_block("LONG", i))


class MomentumGateTests(unittest.TestCase):
    def test_long_into_fast_drop_blocked(self):
        # 직전 15분 −1.2 ATR (급락) 인데 LONG = 칼받기
        i = _ind(vol_ratio=1.0, mom=-1.2)
        self.assertIn("Momentum gate", TradingEngine._entry_timing_block("LONG", i))

    def test_short_into_fast_spike_blocked(self):
        i = _ind(vol_ratio=1.0, mom=+1.2)
        self.assertIn("Momentum gate", TradingEngine._entry_timing_block("SHORT", i))

    def test_short_into_drop_is_aligned_allowed(self):
        # 급락중 SHORT = 모멘텀 순행 → 허용 (모멘텀 게이트 대상 아님)
        i = _ind(vol_ratio=1.0, mom=-1.2)
        self.assertEqual(TradingEngine._entry_timing_block("SHORT", i), "")

    def test_long_into_rise_is_aligned_allowed(self):
        i = _ind(vol_ratio=1.0, mom=+1.2)
        self.assertEqual(TradingEngine._entry_timing_block("LONG", i), "")

    def test_mild_adverse_below_threshold_allowed(self):
        i = _ind(vol_ratio=1.0, mom=-(CONFIG.ENTRY_ADVERSE_MOM_ATR - 0.1))
        self.assertEqual(TradingEngine._entry_timing_block("LONG", i), "")


class ComputeAtrRatioTests(unittest.TestCase):
    def _df(self, ranges):
        # 각 봉 High-Low = range, Close 일정 → ATR이 range 추종
        n = len(ranges)
        idx = pd.date_range("2026-06-13 00:00", periods=n, freq="5min", tz="UTC")
        close = np.full(n, 100.0)
        high = close + np.array(ranges) / 2
        low = close - np.array(ranges) / 2
        return pd.DataFrame({"Open": close, "High": high, "Low": low,
                             "Close": close, "Volume": np.zeros(n)}, index=idx)

    def test_ratio_one_when_steady(self):
        df = self._df([10.0] * 60)
        med, ratio = compute_atr_ratio(df, 10.0)
        self.assertAlmostEqual(ratio, 1.0, places=1)

    def test_ratio_high_on_burst(self):
        # 마지막에 변동성 폭증 → cur_atr가 중앙값보다 훨씬 큼
        df = self._df([10.0] * 55 + [50.0] * 5)
        med, ratio = compute_atr_ratio(df, 40.0)
        self.assertGreater(ratio, 1.5)

    def test_short_history_safe_default(self):
        df = self._df([10.0] * 5)
        med, ratio = compute_atr_ratio(df, 10.0)
        self.assertEqual(ratio, 1.0)


class ChopGateTests(unittest.TestCase):
    """gate D 확장(2026-06-17): 추세구조 없는 횡보 진입 차단. 손실은 강추세가 아니라
    횡보에 집중(−808). 방향 무관 — 역추세 되돌림도 구조만 있으면 통과."""

    def test_chop_no_stack_blocked(self):
        # EMA 미정렬 → 횡보 → 방향 무관 차단
        i = _ind(stack_bull=False, stack_bear=False, slope=0.05)
        self.assertIn("Chop gate", TradingEngine._entry_timing_block("LONG", i))
        self.assertIn("Chop gate", TradingEngine._entry_timing_block("SHORT", i))

    def test_stacked_but_flat_slope_blocked(self):
        # 정렬됐어도 기울기 부족 → 횡보로 간주, 차단
        i = _ind(stack_bull=True, slope=0.05)
        self.assertIn("Chop gate", TradingEngine._entry_timing_block("LONG", i))

    def test_strong_uptrend_long_allowed(self):
        i = _ind(stack_bull=True, slope=0.3)
        self.assertEqual(TradingEngine._entry_timing_block("LONG", i), "")

    def test_strong_uptrend_counter_short_allowed(self):
        # 강한 상승추세에 SHORT(되돌림 페이드) — 구조 있으므로 통과(차단 대상은 chop뿐)
        i = _ind(stack_bull=True, slope=0.3, mom=0.1)
        self.assertEqual(TradingEngine._entry_timing_block("SHORT", i), "")

    def test_strong_downtrend_short_allowed(self):
        i = _ind(stack_bull=False, stack_bear=True, slope=-0.3, mom=-0.1)
        self.assertEqual(TradingEngine._entry_timing_block("SHORT", i), "")

    def test_vol_blocks_in_weak_trend(self):
        # 약~중추세(slope 0.3 < 강추세 0.40)에선 vol 게이트 적용
        i = _ind(stack_bull=True, slope=0.3, vol_ratio=2.0)
        self.assertIn("Vol gate", TradingEngine._entry_timing_block("LONG", i))

    def test_strong_trend_exempts_vol_burst(self):
        # 강추세(slope≥0.40)면 고변동이어도 면제 — 추세가 변동성을 정당화
        i = _ind(stack_bull=True, slope=0.5, vol_ratio=2.0)
        self.assertEqual(TradingEngine._entry_timing_block("LONG", i), "")

    def test_strong_trend_exempts_adverse_momentum(self):
        # 강추세 되돌림 진입(역행 모멘텀)도 강추세면 허용
        i = _ind(stack_bull=False, stack_bear=True, slope=-0.5, mom=1.5)
        self.assertEqual(TradingEngine._entry_timing_block("SHORT", i), "")

    def test_chop_blocked_even_with_calm_vol(self):
        # chop은 vol/모멘텀과 무관하게 항상 차단(주력 게이트)
        i = _ind(stack_bull=False, stack_bear=False, slope=0.0, vol_ratio=1.0, mom=0.0)
        self.assertIn("Chop gate", TradingEngine._entry_timing_block("LONG", i))


if __name__ == "__main__":
    unittest.main()
