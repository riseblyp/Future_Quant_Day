"""
BB 스퀴즈 해소 '강돌파 페이드' 알림 단위 테스트.

검증:
  - detect_squeeze_resolution: 스퀴즈 해소 + 사전휩쏘 + 강한포크 → 포크 반대 페이드
  - 비발화: 약한 몸통 / 약한 휩쏘 / 스퀴즈 아님 / 봉 부족
  - SqueezeAlertManager: 자산 게이팅(GC 제외) / idempotent / cooldown
"""
import math
import os
import sys
import tempfile
import unittest
from dataclasses import dataclass

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.analysis.squeeze_alert import (
    SqueezeAlertManager,
    detect_squeeze_resolution,
    _COOLDOWN_BARS,
)


@dataclass
class FakeSnap:
    atr_5m: float = 0.5
    current_price: float = 100.0


def make_squeeze_df(
    poke_sign: int = +1,
    atr: float = 0.5,
    body_mult: float = 1.2,
    whip: bool = True,
    squeeze: bool = True,
    n: int = 140,
) -> pd.DataFrame:
    """
    수축형 변동성(squeeze=True)으로 목을 만들고, 사전휩쏘(whip) + 강한 해소봉 구성.
    df.iloc[-1]은 형성 중 바, 해소봉 = iloc[-2].
    """
    idx = pd.date_range("2026-05-20 00:00", periods=n, freq="5min", tz="UTC")
    o = np.zeros(n)
    c = np.zeros(n)
    prev = 100.0
    for i in range(n):
        if squeeze:
            amp = max(0.08, 6.0 * (1.0 - i / 108.0))   # 수축 → 목 형성
        else:
            amp = 3.0                                   # 일정 변동 → 스퀴즈 없음
        cl = 100.0 + amp * math.sin(i * 1.7)
        o[i] = prev
        c[i] = cl
        prev = cl
    h = np.maximum(o, c) + 0.02
    l = np.minimum(o, c) - 0.02
    res = n - 2
    if whip:
        for j, side in zip([res - 4, res - 3, res - 2, res - 1], ["u", "d", "u", "d"]):
            if side == "u":
                h[j] = max(o[j], c[j]) + 0.6
            else:
                l[j] = min(o[j], c[j]) - 0.6
    # 해소봉
    o[res] = 100.0
    c[res] = 100.0 + poke_sign * body_mult * atr
    h[res] = max(o[res], c[res]) + 0.03
    l[res] = min(o[res], c[res]) - 0.03
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c}, index=idx)


class DetectTests(unittest.TestCase):
    def test_up_poke_fades_short(self):
        ev = detect_squeeze_resolution(make_squeeze_df(+1), 0.5)
        self.assertTrue(ev.fired)
        self.assertEqual(ev.poke_dir, "UP")
        self.assertEqual(ev.fade_bias, "SHORT")
        self.assertLess(ev.target, ev.last_close)       # 페이드 SHORT 타겟은 아래
        self.assertLessEqual(ev.neck_bw_pct, 0.10)
        self.assertGreater(ev.bw_pct, 0.10)
        self.assertGreaterEqual(ev.pierces, 2)

    def test_down_poke_fades_long(self):
        ev = detect_squeeze_resolution(make_squeeze_df(-1), 0.5)
        self.assertTrue(ev.fired)
        self.assertEqual(ev.poke_dir, "DOWN")
        self.assertEqual(ev.fade_bias, "LONG")
        self.assertGreater(ev.target, ev.last_close)

    def test_weak_body_no_fire(self):
        ev = detect_squeeze_resolution(make_squeeze_df(+1, body_mult=0.3), 0.5)
        self.assertFalse(ev.fired)
        self.assertEqual(ev.reason, "weak_body")

    def test_weak_whipsaw_no_fire(self):
        ev = detect_squeeze_resolution(make_squeeze_df(+1, whip=False), 0.5)
        self.assertFalse(ev.fired)
        self.assertEqual(ev.reason, "weak_whipsaw")

    def test_no_squeeze_no_fire(self):
        ev = detect_squeeze_resolution(make_squeeze_df(+1, squeeze=False), 0.5)
        self.assertFalse(ev.fired)
        self.assertEqual(ev.reason, "no_resolution")

    def test_insufficient_bars(self):
        df = make_squeeze_df(+1).iloc[-50:]
        ev = detect_squeeze_resolution(df, 0.5)
        self.assertFalse(ev.fired)
        self.assertEqual(ev.reason, "bars_insufficient")

    def test_invalid_atr(self):
        ev = detect_squeeze_resolution(make_squeeze_df(+1), 0.0)
        self.assertFalse(ev.fired)
        self.assertEqual(ev.reason, "atr_invalid")


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(
            mode="w", delete=False, suffix=".json", encoding="utf-8"
        )
        self.tmp.close()
        self.path = self.tmp.name
        self.snap = FakeSnap()

    def tearDown(self):
        try:
            os.remove(self.path)
        except OSError:
            pass

    def _mgr(self):
        return SqueezeAlertManager(state_path=self.path)

    def test_fires_for_mnq(self):
        m = self._mgr()
        evt = m.update("MNQ", make_squeeze_df(+1), self.snap)
        self.assertIsNotNone(evt)
        self.assertEqual(evt["kind"], "squeeze_fade")
        self.assertEqual(evt["fade_bias"], "SHORT")
        self.assertIn("페이드", evt["message"])

    def test_disabled_symbol_gc(self):
        m = self._mgr()
        evt = m.update("GC", make_squeeze_df(+1), self.snap)
        self.assertIsNone(evt)

    def test_idempotent_same_bar(self):
        m = self._mgr()
        df = make_squeeze_df(+1)
        first = m.update("MNQ", df, self.snap)
        second = m.update("MNQ", df, self.snap)   # 같은 closed bar
        self.assertIsNotNone(first)
        self.assertIsNone(second)

    def test_cooldown_blocks_then_allows(self):
        m = self._mgr()
        df1 = make_squeeze_df(+1)
        e1 = m.update("MNQ", df1, self.snap)
        self.assertIsNotNone(e1)
        # cooldown 미만(직후 봉) → 차단되는지: 다음 closed bar ts를 cooldown 미만으로
        df2 = df1.copy()
        # 인덱스를 한 봉(5분) 뒤로 → bars_since=1 < cooldown
        df2.index = df1.index + pd.Timedelta(minutes=5)
        e2 = m.update("MNQ", df2, self.snap)
        self.assertIsNone(e2)
        # cooldown 이상 경과 → 재발화
        df3 = df1.copy()
        df3.index = df1.index + pd.Timedelta(minutes=5 * (_COOLDOWN_BARS + 1))
        e3 = m.update("MNQ", df3, self.snap)
        self.assertIsNotNone(e3)


if __name__ == "__main__":
    unittest.main()
