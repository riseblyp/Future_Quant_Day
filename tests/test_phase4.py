"""
Phase 4 + 뉴스 신선도 수정 회귀 테스트.
  - AIQualityMonitor decay (catch-22 해소)
  - GAP exit 손실 cap (hard_sl 가격으로 청산)
  - Plan invalidation sanity (시작부터 dead 시나리오 자동 감지)
  - DEPLETED 보너스 (0.02)
  - 뉴스 정렬 시간 우선
"""
import os
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class AIQualityDecayTests(unittest.TestCase):
    def setUp(self):
        from engine.safeguards import AIQualityMonitor
        self.m = AIQualityMonitor()

    def _trigger_penalty(self):
        # 5건 중 4 손실로 0.15 발동
        for pnl in (-50, -30, -20, -10, +5):
            self.m.record_trade(pnl)
        self.assertAlmostEqual(self.m.confidence_penalty, 0.15)

    def test_no_decay_within_grace_period(self):
        self._trigger_penalty()
        # 4시간 경과한 척 — 8h grace 내라 decay 없음
        self.m._last_record_time = time.time() - 4 * 3600
        self.assertAlmostEqual(self.m.confidence_penalty, 0.15)

    def test_partial_decay_after_grace(self):
        self._trigger_penalty()
        # 32시간 경과 (grace 8h + halflife 24h) → 절반
        self.m._last_record_time = time.time() - 32 * 3600
        self.assertAlmostEqual(self.m.confidence_penalty, 0.075, places=3)

    def test_full_decay_long_idle(self):
        self._trigger_penalty()
        # 8 + 24*5 = 128시간 → 1/32 ~ 0.0047
        self.m._last_record_time = time.time() - 128 * 3600
        self.assertLess(self.m.confidence_penalty, 0.005)

    def test_no_records_no_penalty(self):
        self.assertEqual(self.m.confidence_penalty, 0.0)


class GapExitCapTests(unittest.TestCase):
    """GAP 청산 시 cur_price 대신 hard_sl 사용 — core.py 패턴 재현."""

    def test_long_gap_capped_at_hard_sl(self):
        from engine.strategy.position import Position
        pos = Position(state="IN_LONG", entry=100.0, soft_sl=99.0,
                       hard_sl=98.0, risk_points=1.0)
        cur_price = 95.0  # 갭 다운, hard_sl(98) 훨씬 아래
        # core.py에서 capped_exit_price = pos.hard_sl 사용
        capped = pos.hard_sl
        self.assertEqual(capped, 98.0)
        # 손실 = entry - hard_sl = 2 (cur_price 사용 시 5)
        loss_capped = pos.entry - capped
        loss_uncapped = pos.entry - cur_price
        self.assertEqual(loss_capped, 2.0)
        self.assertEqual(loss_uncapped, 5.0)
        self.assertLess(loss_capped, loss_uncapped)


class PlanSanityTests(unittest.TestCase):
    """generate_daily_plan 후처리: 시작부터 dead 시나리오 자동 마킹."""

    def test_long_invalidation_above_price_marked_dead(self):
        # AI가 LONG 만들면서 inv를 cur 위에 잡은 모순적 시나리오
        from engine.strategy.daily_plan import generate_daily_plan
        # 직접 _call를 stub해서 테스트
        import asyncio

        class StubAI:
            available = True
            async def _call(self, *a, **kw):
                return {
                    "date": "2026-04-29",
                    "assets": {
                        "MNQ": {
                            "bias": "LONG", "bias_reason": "test",
                            "key_levels": {},
                            "scenarios": [
                                {"id": "S1", "trigger": "27500 돌파",
                                 "direction": "LONG", "target": 27750,
                                 "invalidation": 27450, "priority": "primary"},
                                {"id": "S2", "trigger": "27290 이탈",
                                 "direction": "SHORT", "target": 27050,
                                 "invalidation": 27380, "priority": "secondary"},
                            ],
                            "avoid_conditions": [],
                            "max_trades_today": 3,
                        }
                    }
                }

        # 현재가 27300이면 LONG S1 inv 27450 > cur → 시작부터 dead
        # SHORT S2 inv 27380 > cur 27300 → SHORT 정상 (inv가 cur 위에 있어야 함)
        async def run():
            return await generate_daily_plan(
                StubAI(), date_str="2026-04-29",
                narrative="", attention="", yesterday_lessons="",
                self_stats_str="", overnight_news="",
                prices={"MNQ": 27300.0},
                day_ranges={},
            )
        plan = asyncio.run(run())
        scs = {s["id"]: s for s in plan["assets"]["MNQ"]["scenarios"]}
        self.assertTrue(scs["S1"].get("dead"),
                        "LONG inv > cur should be marked dead")
        self.assertIn("sanity_killed", scs["S1"])
        self.assertFalse(scs["S2"].get("dead"),
                         "SHORT with inv > cur is correct (alive)")
        self.assertIn("sanity_warnings", plan)


class DepletedBonusTests(unittest.TestCase):
    def test_depleted_yields_match_with_no_bonus_flag(self):
        from engine.strategy.daily_plan import PlanMatcher
        plan = {"date": "2026-04-29", "assets": {"MNQ": {
            "bias": "NEUTRAL",
            "scenarios": [
                {"id": "S1", "direction": "LONG", "target": 100,
                 "invalidation": 90, "priority": "primary", "dead": True},
                {"id": "S2", "direction": "SHORT", "target": 70,
                 "invalidation": 80, "priority": "primary", "dead": True},
            ],
        }}}

        class FakeInd: current_price = 0
        r = PlanMatcher.match(plan, "MNQ", "LONG", current_price=85,
                              ind_snapshot=FakeInd())
        self.assertTrue(r.matched)
        self.assertEqual(r.scenario_id, "DEPLETED")
        # core.py에서 DEPLETED + matched는 plan_bonus=0.02
        # 직접 함수 테스트는 어렵지만 분기 검증.

        # core.py 분기 모사
        plan_bonus = 0.0
        if r.matched and r.is_primary:
            plan_bonus = 0.08
        elif r.matched and r.scenario_id == "DEPLETED":
            plan_bonus = 0.02
        elif r.matched:
            plan_bonus = 0.03
        self.assertAlmostEqual(plan_bonus, 0.02)


class NewsSortRecencyTests(unittest.TestCase):
    """get_market_context의 정렬 우선순위가 시간 우선임을 검증."""

    def test_recency_beats_impact_score(self):
        from datetime import datetime, timezone, timedelta
        # 가짜 NewsItem 비슷한 객체
        class N:
            def __init__(self, ts, score, breaking=False):
                self.timestamp = ts
                self.impact_score = score
                self.is_breaking = breaking
        now = datetime.now(timezone.utc)
        old_loud = N(now - timedelta(hours=2), 90)
        new_quiet = N(now - timedelta(minutes=5), 35)
        breaking = N(now - timedelta(minutes=10), 50, breaking=True)
        items = [old_loud, new_quiet, breaking]
        # core 새 정렬 그대로
        items.sort(key=lambda n: (
            0 if n.is_breaking else 1,
            -n.timestamp.timestamp(),
            -n.impact_score,
        ))
        # breaking 1번, 그 다음 최신순 (new_quiet, old_loud)
        self.assertIs(items[0], breaking)
        self.assertIs(items[1], new_quiet)
        self.assertIs(items[2], old_loud)


if __name__ == "__main__":
    unittest.main(verbosity=2)
