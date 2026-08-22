"""
맥락별 confidence 보정(calibration) 루프 + 사례검색 테스트 (2026-06-12).
AI conf가 무의미(~72% 일정)한 문제 → 맥락(자산×방향×세션) 실제 실적으로 진입허들 보정.
"""
import json
import os
import tempfile
import time
import unittest

from engine.analysis.shadow_tracker import (
    ShadowTracker, et_session, _epoch_to_et_hour,
    CALIB_MIN_N, CAL_MAX_PEN, CAL_MAX_BONUS,
)
from engine.memory.store import format_recent_cases_for_ai


class SessionBucketTests(unittest.TestCase):
    def test_session_boundaries(self):
        self.assertEqual(et_session(20), "ASIA")
        self.assertEqual(et_session(0), "ASIA")
        self.assertEqual(et_session(3), "LONDON")
        self.assertEqual(et_session(8), "NYPRE")
        self.assertEqual(et_session(10), "NYAM")
        self.assertEqual(et_session(14), "NYPM")
        self.assertEqual(et_session(17), "OFF")


class CalibrationTests(unittest.TestCase):
    def _tracker(self, records):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "shadow_trades.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        return ShadowTracker(d)

    def _rec(self, sym, action, move_pct, ts):
        return {"ts": ts, "symbol": sym, "price_at_call": 100.0,
                "price_after": 100.0 * (1 + move_pct / 100), "move_pct": move_pct,
                "action": action, "confidence": 72.0, "tier": 2,
                "verdict_type": "X", "reason": "t"}

    def test_losing_context_raises_bar(self):
        now = time.time()
        h = _epoch_to_et_hour(now)
        # MNQ LONG 20건 모두 손실(move<0 → LONG fav<0 → hit 0)
        recs = [self._rec("MNQ", "LONG", -0.5, now) for _ in range(20)]
        tk = self._tracker(recs)
        c = tk.get_calibration("MNQ", "LONG", h)
        self.assertEqual(c["n"], 20)
        self.assertLess(c["shrunk"], 0.2)               # 거의 0 승률
        adj = tk.calibration_adjust("MNQ", "LONG", h)
        self.assertGreater(adj, 0)                       # 허들 상향
        self.assertLessEqual(adj, CAL_MAX_PEN)           # 클램프

    def test_winning_context_lowers_bar(self):
        now = time.time()
        h = _epoch_to_et_hour(now)
        # GC SHORT 20건 모두 적중(move<0 → SHORT fav>0 → hit 1)
        recs = [self._rec("GC", "SHORT", -0.5, now) for _ in range(20)]
        tk = self._tracker(recs)
        adj = tk.calibration_adjust("GC", "SHORT", h)
        self.assertLess(adj, 0)                          # 허들 하향
        self.assertGreaterEqual(adj, -CAL_MAX_BONUS)     # 클램프

    def test_insufficient_sample_no_adjust(self):
        now = time.time()
        h = _epoch_to_et_hour(now)
        recs = [self._rec("CL", "LONG", -0.5, now) for _ in range(CALIB_MIN_N - 5)]
        tk = self._tracker(recs)
        self.assertEqual(tk.calibration_adjust("CL", "LONG", h), 0.0)

    def test_wait_direction_no_adjust(self):
        tk = self._tracker([])
        self.assertEqual(tk.calibration_adjust("MNQ", "WAIT", 10), 0.0)

    def test_format_for_ai_mentions_context(self):
        now = time.time()
        h = _epoch_to_et_hour(now)
        recs = [self._rec("MNQ", "LONG", -0.5, now) for _ in range(12)]
        tk = self._tracker(recs)
        s = tk.format_calibration_for_ai("MNQ", h)
        self.assertIn("calib[MNQ", s)
        self.assertIn("LONG", s)


class RecentCasesTests(unittest.TestCase):
    def _history(self, rows):
        fd, path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f)
        return path

    def test_returns_same_session_cases(self):
        # MNQ NYAM(ET 10시) 진입→청산 페어 2건
        rows = [
            {"timestamp": "2026-06-11T10:17:00-04:00", "symbol": "MNQ",
             "action": "TREND_SHORT", "price": 28764, "reason": "VWAP 저항"},
            {"timestamp": "2026-06-11T10:23:00-04:00", "symbol": "MNQ",
             "action": "EXIT_SHORT_GAP", "price": 28824, "pnl": -120.1},
            {"timestamp": "2026-06-11T03:00:00-04:00", "symbol": "MNQ",  # LONDON, 제외돼야
             "action": "TREND_LONG", "price": 28800, "reason": "런던"},
            {"timestamp": "2026-06-11T03:10:00-04:00", "symbol": "MNQ",
             "action": "EXIT_AI", "price": 28810, "pnl": +20.0},
        ]
        path = self._history(rows)
        s = format_recent_cases_for_ai("MNQ", 10, trade_history_path=path)
        self.assertIn("recent_cases[MNQ NYAM]", s)
        self.assertIn("SHORT", s)
        self.assertIn("-120", s)
        self.assertNotIn("런던", s)   # 다른 세션 제외
        os.unlink(path)

    def test_empty_when_no_match(self):
        path = self._history([])
        self.assertEqual(format_recent_cases_for_ai("MNQ", 10, trade_history_path=path), "")
        os.unlink(path)


if __name__ == "__main__":
    unittest.main()
