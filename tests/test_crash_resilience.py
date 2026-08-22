"""
2026-06-05 폭락 미체결 대응(P0 기계적 폴백 + P1 가격액션 앵커) 단위 테스트.
"""
import os
import sys
import unittest
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import pytz

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import engine.core as core_mod
from engine.core import TradingEngine
from engine.analysis.regime import RegimeState, RegimeType
from engine.data.news_feed import _classify_sentiment

_ET = pytz.timezone("US/Eastern")


def _bars(pairs):
    idx = pd.date_range("2026-06-05 09:00", periods=len(pairs), freq="5min", tz="UTC")
    rows = [{"Open": o, "High": max(o, c), "Low": min(o, c), "Close": c, "Volume": 1000.0}
            for o, c in pairs]
    return pd.DataFrame(rows, index=idx)


@dataclass
class FakeInd:
    atr_5m: float = 20.0
    atr_1m: float = 8.0
    vol_multiplier: float = 1.0
    daily_change_pct: float = 0.0


class FakePos:
    def __init__(self, active=False):
        self._active = active
    def is_active(self):
        return self._active


def _regime(adx=50.0, tradeable=True, gex=-1e5, gex_status="NORMAL",
            in_zone=False, rt=RegimeType.TREND):
    return RegimeState(regime=rt, description="t", adx=adx, gex_value=gex,
                       gex_status=gex_status, in_gamma_zone=in_zone, tradeable=tradeable)


class FakeMS:
    def __init__(self):
        self.now_et = datetime(2026, 6, 5, 22, 0, tzinfo=_ET)
        self.futures_open = True


class AiDownTests(unittest.TestCase):
    def _ai(self):
        from engine.ai.decision import TieredAI
        ai = TieredAI.__new__(TieredAI)
        ai._rate_limited_until = 0.0
        ai._consecutive_failures = 0
        return ai

    def test_ai_down_after_3_failures(self):
        ai = self._ai()
        self.assertFalse(ai.ai_down)
        ai._consecutive_failures = 2
        self.assertFalse(ai.ai_down)
        ai._consecutive_failures = 3
        self.assertTrue(ai.ai_down)

    def test_ai_down_when_rate_limited(self):
        import time as _t
        ai = self._ai()
        ai._rate_limited_until = _t.monotonic() + 30
        self.assertTrue(ai.ai_down)


class BillingDepletedTests(unittest.TestCase):
    """결제 크레딧 소진 429 → 긴 쿨다운 + billing_depleted, 재시도 없음."""
    def _ai(self, msg):
        from collections import deque
        from engine.ai.decision import TieredAI
        calls = {"models": []}
        class M:
            async def generate_content(s, model=None, **kw):
                calls["models"].append(model)
                raise Exception(msg)
        class A:
            def __init__(s): s.models = M()
        class C:
            def __init__(s): s.aio = A()
        ai = TieredAI.__new__(TieredAI)
        ai.client = C(); ai._types = type("T", (), {"GenerateContentConfig": lambda s, **k: None})()
        ai.model = "primary"; ai._fallback_model = "fallback"
        ai._token_usage = {"input": 0, "output": 0, "cached": 0, "calls": 0,
                           "fallback_calls": 0, "rate_limited": 0, "throttled": 0}
        ai._rate_limited_until = 0.0; ai._consecutive_429 = 0
        ai._consecutive_failures = 0; ai._billing_depleted = False
        ai._call_times = deque(); ai._rpd_count = 0; ai._rpd_day = None
        ai._rpm_limit = 4000; ai._rpd_limit = 150000
        return ai, calls

    def test_billing_429_long_cooldown_no_retry(self):
        import time as _t
        msg = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': "
               "'Your prepayment credits are depleted. Please go to AI Studio "
               "to manage your project and billing.', 'status': 'RESOURCE_EXHAUSTED'}}")
        ai, calls = self._ai(msg)
        import asyncio
        asyncio.run(ai._call("p", {"action": "WAIT"}))
        self.assertTrue(ai.billing_depleted)
        self.assertEqual(calls["models"], ["primary", "fallback"])   # 동일모델 재시도 X
        cd = ai._rate_limited_until - _t.monotonic()
        self.assertGreater(cd, 1000)   # 30분급 긴 쿨다운


class MechanicalFallbackTests(unittest.TestCase):
    def setUp(self):
        self.eng = TradingEngine.__new__(TradingEngine)
        # 가드 스텁: 전부 통과(None/False)
        class _P:
            def get_entry_guard(s, *a): return None
        class _DD:
            def check(s, *a): return None
        class _ST:
            def check_for_entry(s, *a): return None
        class _W:
            def is_in_rumor_mode(s, *a): return False
        self.eng.positions = _P()
        self.eng.drawdown = _DD()
        self.eng.staleness = _ST()
        self.eng.whipsaw = _W()
        # rollover 함수 무력화
        self._orig_ro = core_mod.check_rollover_risk
        core_mod.check_rollover_risk = lambda d: ""
        self.df = _bars([(110, 109)] * 8 + [(109, 109.3)])   # 음봉 8연속 + 형성봉
        self.ms = FakeMS()

    def tearDown(self):
        core_mod.check_rollover_risk = self._orig_ro

    def _eval(self, regime, pos=None, event=False):
        @dataclass
        class _A:
            symbol: str = "MNQ"
        return self.eng._eval_mechanical_fallback(
            asset=_A(), ind=FakeInd(), regime=regime, df_5m=self.df,
            pos=pos or FakePos(False), cur_price=29100.0, ms=self.ms,
            price_source="IG", today_plan={"x": 1}, event_imminent=event,
            total_pnl_today=0.0)

    def test_fires_short_on_strong_downtrend(self):
        r = self._eval(_regime(adx=50, gex=-1e5))
        self.assertIsNotNone(r)
        self.assertEqual(r["bias"], "SHORT")
        self.assertIsNone(r["guard"])
        self.assertIn("연속", r["basis"])

    def test_blocked_when_guard(self):
        class _P:
            def get_entry_guard(s, *a): return "cooldown active"
        self.eng.positions = _P()
        r = self._eval(_regime(adx=50))
        self.assertIsNotNone(r)
        self.assertEqual(r["guard"], "cooldown active")

    def test_none_when_adx_low(self):
        self.assertIsNone(self._eval(_regime(adx=20)))

    def test_none_when_not_trend(self):
        self.assertIsNone(self._eval(_regime(adx=50, rt=RegimeType.RANGE)))

    def test_none_when_position_active(self):
        self.assertIsNone(self._eval(_regime(adx=50), pos=FakePos(True)))

    def test_none_when_event_imminent(self):
        self.assertIsNone(self._eval(_regime(adx=50), event=True))

    def test_none_when_pos_gamma_pinning(self):
        # 양감마 + ZG zone → 핀닝 위험으로 보류
        self.assertIsNone(self._eval(_regime(adx=50, gex=+1e9, in_zone=True)))


class PriceAnchorTests(unittest.TestCase):
    def setUp(self):
        self.eng = TradingEngine.__new__(TradingEngine)

    def test_risk_off_on_big_drop(self):
        self.eng.latest_status = {"MNQ": {"ind": FakeInd(daily_change_pct=-0.046)}}
        state, nq = self.eng._price_risk_state()
        self.assertEqual(state, "RISK_OFF")

    def test_risk_on_and_normal(self):
        self.eng.latest_status = {"MNQ": {"ind": FakeInd(daily_change_pct=+0.03)}}
        self.assertEqual(self.eng._price_risk_state()[0], "RISK_ON")
        self.eng.latest_status = {"MNQ": {"ind": FakeInd(daily_change_pct=-0.005)}}
        self.assertEqual(self.eng._price_risk_state()[0], "NORMAL")

    def test_price_summary(self):
        self.eng.latest_status = {
            "MNQ": {"ind": FakeInd(daily_change_pct=-0.046)},
            "CL": {"ind": FakeInd(daily_change_pct=+0.003)},
        }
        s = self.eng._price_summary_str()
        self.assertIn("MNQ -4.6%", s)
        self.assertIn("CL +0.3%", s)


class PrefilterRateFloorTests(unittest.TestCase):
    """P2-2: 직전 AI 호출 후 30s 미만이면 비크리티컬 스캔 스킵(429 폭주 방지)."""
    def setUp(self):
        from engine.analysis.prefilter import prefilter, _MIN_AI_GAP_SEC
        from engine.analysis.indicators import IndicatorSnapshot
        from engine.strategy.position import Position
        from engine.analysis.regime import RegimeState, RegimeType
        self.prefilter = prefilter
        self.gap = _MIN_AI_GAP_SEC
        self.ind = IndicatorSnapshot(current_price=30000.0, atr_5m=20.0)
        self.reg = RegimeState(regime=RegimeType.TREND, description="t", adx=40)
        self.pos = Position()   # state NONE → 무포지션

    def _pf(self, last_ai_time, now_ts, last_price=29900.0, event=False, news=False):
        return self.prefilter(self.ind, self.reg, self.pos, last_price,
                              last_ai_time, news, event, now_ts)

    def test_floor_blocks_within_gap(self):
        # 큰 가격이동(>0.5ATR)이어도 직전 호출 후 10s면 스킵
        r = self._pf(last_ai_time=1000.0, now_ts=1010.0)
        self.assertEqual(r.tier, 0)
        self.assertEqual(r.trigger, "rate_floor")

    def test_fires_after_gap(self):
        # 간격 지난 뒤 큰 이동이면 Tier2
        r = self._pf(last_ai_time=1000.0, now_ts=1000.0 + self.gap + 5)
        self.assertEqual(r.tier, 2)

    def test_event_exempt_from_floor(self):
        # 이벤트 임박은 floor 위에서 Tier3로 먼저 반환(예외)
        r = self._pf(last_ai_time=1000.0, now_ts=1005.0, event=True)
        self.assertEqual(r.tier, 3)


class NewsSentimentTests(unittest.TestCase):
    def test_rout_is_bearish(self):
        self.assertEqual(_classify_sentiment("Tech Rout Sends Markets Lower"), "BEARISH")

    def test_meltdown_bearish(self):
        self.assertEqual(_classify_sentiment("Market meltdown accelerates"), "BEARISH")

    def test_rally_bullish(self):
        self.assertEqual(_classify_sentiment("Stocks rally to record on strong data"), "BULLISH")

    def test_neutral(self):
        self.assertEqual(_classify_sentiment("Fed officials speak on policy"), "NEUTRAL")


if __name__ == "__main__":
    unittest.main()
