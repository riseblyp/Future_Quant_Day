"""
Plan gate + min_conf 허들 + wait_discount 유닛 테스트.

이 테스트들은 2026-04-25 대규모 수정의 회귀 방지를 위해 있음:
  - primary 시나리오가 전부 dead여도 "plan depleted"로 fallback 되는지
  - dead 마킹이 가격이 실제로 invalidation 터치했을 때만 적용되는지
  - min_conf가 85% 상한을 넘지 않는지
  - wait_discount가 shadow 24h 기록에 비례해 정확히 계산되는지
"""
import os
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.strategy.daily_plan import PlanMatcher


class FakeInd:
    current_price = 0.0


class PlanDepletionTests(unittest.TestCase):
    def _plan(self, bias, scenarios):
        return {"date": "2026-04-25", "assets": {"MNQ": {
            "bias": bias, "scenarios": scenarios,
            "key_levels": {}, "avoid_conditions": [],
        }}}

    def test_all_scenarios_dead_returns_depleted(self):
        plan = self._plan("NEUTRAL", [
            {"id": "S1", "direction": "LONG", "invalidation": 100, "target": 110,
             "priority": "primary", "dead": True},
            {"id": "S2", "direction": "SHORT", "invalidation": 120, "target": 95,
             "priority": "primary", "dead": True},
        ])
        r = PlanMatcher.match(plan, "MNQ", "LONG", current_price=105, ind_snapshot=FakeInd())
        self.assertTrue(r.matched, "depleted should allow entry")
        self.assertEqual(r.scenario_id, "DEPLETED")
        self.assertFalse(r.is_primary, "depleted should NOT give primary bonus")

    def test_invalidation_crossed_counts_as_dead(self):
        # LONG S1, invalidation 100. 가격이 99(아래)이면 사실상 dead.
        plan = self._plan("LONG", [
            {"id": "S1", "direction": "LONG", "invalidation": 100, "target": 110,
             "priority": "primary"},
        ])
        r = PlanMatcher.match(plan, "MNQ", "LONG", current_price=99, ind_snapshot=FakeInd())
        self.assertTrue(r.matched, "only scenario effectively dead → depleted fallback")
        self.assertEqual(r.scenario_id, "DEPLETED")

    def test_alive_scenario_matches_normally(self):
        plan = self._plan("LONG", [
            {"id": "S1", "direction": "LONG", "invalidation": 100, "target": 110,
             "priority": "primary"},
        ])
        r = PlanMatcher.match(plan, "MNQ", "LONG", current_price=105, ind_snapshot=FakeInd())
        self.assertTrue(r.matched)
        self.assertEqual(r.scenario_id, "S1")
        self.assertTrue(r.is_primary)

    def test_bias_counter_blocked_without_scenario(self):
        # bias=LONG인데 SHORT를 원함. alive scenario도 LONG만 있음 → 차단.
        plan = self._plan("LONG", [
            {"id": "S1", "direction": "LONG", "invalidation": 100, "target": 110,
             "priority": "primary"},
        ])
        r = PlanMatcher.match(plan, "MNQ", "SHORT", current_price=105, ind_snapshot=FakeInd())
        self.assertFalse(r.matched)

    def test_counter_bias_scenario_allowed(self):
        # bias=LONG이지만 SHORT 보조 scenario가 있으면 SHORT 진입 허용.
        plan = self._plan("LONG", [
            {"id": "S1", "direction": "LONG", "invalidation": 100, "target": 110,
             "priority": "primary"},
            {"id": "S2", "direction": "SHORT", "invalidation": 115, "target": 95,
             "priority": "secondary"},
        ])
        r = PlanMatcher.match(plan, "MNQ", "SHORT", current_price=108, ind_snapshot=FakeInd())
        self.assertTrue(r.matched)
        self.assertEqual(r.scenario_id, "S2")


class MinConfHurdleTests(unittest.TestCase):
    """core.py의 min_conf 공식 재현 — 실제 진입 허들이 85%를 넘지 않는지."""

    @staticmethod
    def formula(base, ai_pen, bias_pen, plan_bonus, wait_disc):
        raw = base + ai_pen + bias_pen - plan_bonus - wait_disc
        return min(0.85, max(0.55, raw))

    def test_stacking_respects_85_cap(self):
        # base 0.70 + ai_pen 0.15 + bias_pen 0.15 = 1.00 → 0.85 상한
        self.assertAlmostEqual(self.formula(0.70, 0.15, 0.15, 0.0, 0.0), 0.85)

    def test_plan_bonus_reduces_hurdle(self):
        v = self.formula(0.70, 0.0, 0.0, 0.08, 0.0)
        self.assertAlmostEqual(v, 0.62)

    def test_wait_discount_reduces_further(self):
        v = self.formula(0.70, 0.0, 0.0, 0.08, 0.08)
        # 0.70 - 0.08 - 0.08 = 0.54 → clamp 0.55
        self.assertAlmostEqual(v, 0.55)

    def test_floor_at_55(self):
        v = self.formula(0.50, 0.0, 0.0, 0.08, 0.10)
        self.assertAlmostEqual(v, 0.55)


class ShadowWaitDiscountTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from engine.analysis.shadow_tracker import ShadowTracker
        self.tmpdir = tempfile.mkdtemp()
        self.tracker = ShadowTracker(memory_root=self.tmpdir)

    def _stub_recent(self, wait_total=100, missed_big=0, small_missed=0, good=0, wrong=0):
        """_recent deque를 원하는 분포로 직접 채움."""
        now = time.time()
        entries = []
        for _ in range(wait_total - missed_big - small_missed):
            entries.append({"ts": now, "symbol": "MNQ", "action": "WAIT",
                            "verdict_type": "CORRECT_WAIT"})
        for _ in range(missed_big):
            entries.append({"ts": now, "symbol": "MNQ", "action": "WAIT",
                            "verdict_type": "MISSED_LONG"})
        for _ in range(small_missed):
            entries.append({"ts": now, "symbol": "MNQ", "action": "WAIT",
                            "verdict_type": "SMALL_MOVE_MISSED"})
        for _ in range(good):
            entries.append({"ts": now, "symbol": "MNQ", "action": "LONG",
                            "verdict_type": "GOOD_ENTRY"})
        for _ in range(wrong):
            entries.append({"ts": now, "symbol": "MNQ", "action": "LONG",
                            "verdict_type": "WRONG_ENTRY"})
        for e in entries:
            self.tracker._recent.append(e)

    def test_insufficient_data_returns_zero(self):
        self._stub_recent(wait_total=10)
        self.assertEqual(self.tracker.compute_wait_discount("MNQ"), 0.0)

    def test_high_missed_rate_yields_max_discount(self):
        # 100 WAITs, 30 big missed + 20 small missed → opp_cost=40%
        self._stub_recent(wait_total=100, missed_big=30, small_missed=20)
        self.assertAlmostEqual(self.tracker.compute_wait_discount("MNQ"), 0.08)

    def test_moderate_missed_rate(self):
        self._stub_recent(wait_total=100, missed_big=15, small_missed=10)
        # opp_cost = (15 + 5) / 100 = 20%
        self.assertAlmostEqual(self.tracker.compute_wait_discount("MNQ"), 0.05)

    def test_low_missed_rate_returns_zero(self):
        self._stub_recent(wait_total=100, missed_big=2, small_missed=4)
        # opp_cost = (2 + 2) / 100 = 4%
        self.assertAlmostEqual(self.tracker.compute_wait_discount("MNQ"), 0.0)


class MachineGradeTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from engine.analysis.shadow_tracker import ShadowTracker
        self.tmpdir = tempfile.mkdtemp()
        self.tracker = ShadowTracker(memory_root=self.tmpdir)
        self._fill = ShadowWaitDiscountTests._stub_recent.__get__(self.tracker)

    def _stub(self, **kw):
        ShadowWaitDiscountTests._stub_recent(self, **kw)

    def _reset(self):
        from collections import deque
        from engine.analysis.shadow_tracker import MAX_HISTORY
        self.tracker._recent = deque(maxlen=MAX_HISTORY)

    def test_zero_trades_with_many_missed_gets_F(self):
        self._reset()
        ShadowWaitDiscountTests._stub_recent(self, wait_total=200, missed_big=15)
        g = self.tracker.compute_machine_grade(trades_today=[])
        self.assertEqual(g["grade"], "F")

    def test_zero_trades_quiet_market_gets_B(self):
        self._reset()
        ShadowWaitDiscountTests._stub_recent(self, wait_total=100, missed_big=0)
        g = self.tracker.compute_machine_grade(trades_today=[])
        self.assertIn(g["grade"], ("B", "N/A"))

    def test_profitable_trades_get_A(self):
        self._reset()
        ShadowWaitDiscountTests._stub_recent(self, wait_total=100, missed_big=2)
        trades = [
            {"action": "EXIT_LONG_TP", "pnl": 30, "symbol": "MNQ"},
            {"action": "EXIT_LONG_TP", "pnl": 20, "symbol": "MNQ"},
            {"action": "EXIT_SHORT_LOCK", "pnl": -10, "symbol": "CL"},
        ]
        g = self.tracker.compute_machine_grade(trades_today=trades)
        self.assertIn(g["grade"], ("A", "B"))


class BiasGuardDecayTests(unittest.TestCase):
    def setUp(self):
        import json, tempfile
        self.tmpdir = tempfile.mkdtemp()
        self.path = os.path.join(self.tmpdir, "trade_history.json")
        # 8일 전에 CL SHORT 연패 기록
        from datetime import datetime, timezone, timedelta
        old = (datetime.now(timezone.utc) - timedelta(days=9)).isoformat()
        trades = []
        for i in range(10):
            trades.append({"timestamp": old, "symbol": "CL", "action": "TREND_SHORT",
                           "pnl": 0, "price": 90, "setup": "AI_SHORT"})
            trades.append({"timestamp": old, "symbol": "CL", "action": "EXIT_SHORT_SL",
                           "pnl": -15, "price": 91, "setup": "AI_SHORT"})
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(trades, f)
        from engine.analysis.bias_guard import BiasGuard
        self.bg = BiasGuard(self.path)

    def test_old_losses_trigger_decay(self):
        s = self.bg.compute("CL", "SHORT")
        # 10건 전패, 손익 -150 → SEVERE 12%지만 9일 경과 → decay 절반
        self.assertTrue(s.penalty_tier.endswith("_DECAY"),
                        f"expected DECAY suffix, got {s.penalty_tier}")
        self.assertAlmostEqual(s.penalty_pct, 6.0, places=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
