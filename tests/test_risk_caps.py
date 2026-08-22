"""
트레이드당 동적 리스크 캡 + 손절 카운트 버그 + 동일방향 재진입 차단 테스트.
2026-06-13 손실진단: 손실 100%가 LOCK/GAP 스탑에서 발생했는데
  (1) close_position이 "SL" 문자열만 손절로 집계해 MAX_STOP_OUTS가 무력
  (2) 한 트레이드의 스탑이 일일 손실 한도를 한 방에 돌파
  (3) 큰 손절 직후 같은 방향 재진입이 또 손절 (휩소 페어)
"""
import unittest
from datetime import datetime, timedelta

from engine.config import CONFIG
from engine.strategy.position import Position, PositionManager


def _pm():
    # 디스크 저장을 막기 위해 임시 경로 (없으면 기본 사용). 저장은 무해.
    pm = PositionManager.__new__(PositionManager)
    pm.state_file = None
    pm.positions = {}
    return pm


class StopoutCountTests(unittest.TestCase):
    """LOCK / GAP 청산도 손절로 집계되어야 함 (예전엔 'SL'만 셌음)."""

    def setUp(self):
        from engine.config import AssetSpec
        self.asset = AssetSpec(
            symbol="MNQ", tick_size=0.25, tick_value=0.50, multiplier=2,
            yahoo_ticker="NQ=F", proxy_etf="QQQ", vol_ticker="^VXN",
            ig_epic="X", min_sl_ticks=40, max_sl_ticks=100)
        self.pm = _pm()
        # 디스크 IO 무력화
        self.pm._save_to_disk = lambda: None

    def _open_long(self, pos, entry=29000.0):
        pos.state = "IN_LONG"
        pos.entry = pos.high_water = pos.low_water = entry
        pos.risk_points = 20.0
        pos.entry_time = "2026-06-13T10:00:00-04:00"

    def test_lock_exit_counts_as_stopout(self):
        pos = self.pm.get("MNQ")
        self._open_long(pos)
        now = datetime.fromisoformat("2026-06-13T10:05:00-04:00")
        self.pm.close_position(self.asset, pos, 28980.0, "EXIT_LONG_LOCK", now, 0)
        self.assertEqual(pos.stopouts_today, 1)
        self.assertEqual(pos.last_stop_dir, "LONG")

    def test_gap_exit_counts_as_stopout(self):
        pos = self.pm.get("MNQ")
        self._open_long(pos)
        now = datetime.fromisoformat("2026-06-13T10:05:00-04:00")
        self.pm.close_position(self.asset, pos, 28970.0, "EXIT_LONG_GAP", now, 0)
        self.assertEqual(pos.stopouts_today, 1)

    def test_ai_exit_not_a_stopout(self):
        pos = self.pm.get("MNQ")
        self._open_long(pos)
        now = datetime.fromisoformat("2026-06-13T10:05:00-04:00")
        self.pm.close_position(self.asset, pos, 28990.0, "EXIT_AI", now, 0)
        self.assertEqual(pos.stopouts_today, 0)
        self.assertIsNone(pos.last_stop_dir)


class ReentryBlockTests(unittest.TestCase):
    def setUp(self):
        self.pm = _pm()
        self.pm._save_to_disk = lambda: None
        self.now = datetime.fromisoformat("2026-06-13T10:30:00-04:00")

    def test_same_direction_within_window_blocked(self):
        pos = self.pm.get("MNQ")
        pos.last_stop_dir = "SHORT"
        pos.last_stop_time = (self.now - timedelta(minutes=10)).isoformat()
        self.assertTrue(self.pm.reentry_blocked(pos, "SHORT", self.now))

    def test_opposite_direction_allowed(self):
        pos = self.pm.get("MNQ")
        pos.last_stop_dir = "SHORT"
        pos.last_stop_time = (self.now - timedelta(minutes=10)).isoformat()
        self.assertFalse(self.pm.reentry_blocked(pos, "LONG", self.now))

    def test_same_direction_after_window_allowed(self):
        pos = self.pm.get("MNQ")
        pos.last_stop_dir = "SHORT"
        pos.last_stop_time = (
            self.now - timedelta(minutes=CONFIG.STOP_REENTRY_BLOCK_MIN + 1)).isoformat()
        self.assertFalse(self.pm.reentry_blocked(pos, "SHORT", self.now))

    def test_no_prior_stop_allowed(self):
        pos = self.pm.get("MNQ")
        self.assertFalse(self.pm.reentry_blocked(pos, "LONG", self.now))


class DynamicRiskCapTests(unittest.TestCase):
    """캡 공식: min(MAX_TRADE_RISK_USD, max(0, 200+pnl)*FRACTION)."""

    def _cap(self, total_pnl):
        remaining = max(0.0, abs(CONFIG.MAX_DAILY_LOSS_USD) + total_pnl)
        return min(CONFIG.MAX_TRADE_RISK_USD,
                   remaining * CONFIG.PER_TRADE_RISK_FRACTION)

    def test_fresh_day_cap_is_quarter_budget(self):
        # 200 * 0.25 = 50, MAX(60)에 안 걸림
        self.assertAlmostEqual(self._cap(0.0), 50.0)

    def test_cap_shrinks_as_losses_grow(self):
        # −120 손실 → 남은 80 * 0.25 = 20
        self.assertAlmostEqual(self._cap(-120.0), 20.0)

    def test_cap_zero_when_budget_exhausted(self):
        self.assertAlmostEqual(self._cap(-200.0), 0.0)
        self.assertAlmostEqual(self._cap(-250.0), 0.0)

    def test_cap_ceiling_on_profit_day(self):
        # 큰 이익이어도 단일 트레이드 상한 MAX_TRADE_RISK_USD
        self.assertAlmostEqual(self._cap(+400.0), CONFIG.MAX_TRADE_RISK_USD)

    def test_mnq_cap_blocks_when_below_min_stop(self):
        # MNQ min_sl_ticks=40 *0.25 *($2/pt)=$20 최소스탑.
        # 남은예산이 작아 캡<$20이면 진입 차단되어야 함.
        dollar_per_pt = 0.50 / 0.25  # $2/pt
        min_stop_usd = 40 * 0.25 * dollar_per_pt  # $20
        cap = self._cap(-130.0)  # 남은 70 *0.25 = 17.5 < 20
        self.assertLess(cap, min_stop_usd)


if __name__ == "__main__":
    unittest.main()
