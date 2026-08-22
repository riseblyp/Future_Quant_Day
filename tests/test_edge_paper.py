"""
Phase B 격리 페이퍼 트레이딩 검증 — _edge_paper_entry → edge_check_exits 사이클.
TradingEngine을 __new__로 띄워(피드 미기동) edge 경로만 구동. 라이브 AI 포지션과 격리 확인.
"""
import os
import tempfile
import unittest
from datetime import datetime

import pytz

from engine.config import ASSETS, CONFIG
from engine.core import TradingEngine
from engine.quant.edge_engine import EdgeDecision
from engine.strategy.position import PositionManager

_ET = pytz.timezone("US/Eastern")


class _IGStub:
    def __init__(self, price):
        self.price = price

    def get_mid_price(self, ticker):
        return self.price

    def get_cached_price(self, ticker, max_age_sec=30):
        return self.price


class _MS:
    futures_open = True
    now_et = datetime(2026, 6, 22, 10, 0, tzinfo=_ET)


def _decision(direction="LONG", sl=0.20, tp=0.20, tp_r=1.0, size=0):
    return EdgeDecision(direction=direction, source="ou_rule", p_target=None,
                        ev_r=0.5, sl_points=sl, tp_points=tp, tp_r=tp_r,
                        size_contracts=size, ou_z=2.5, half_life=4.0,
                        vol_sigma_bar=0.002)


def _engine(tmp, price):
    e = TradingEngine.__new__(TradingEngine)
    e.edge_positions = PositionManager(
        state_file=os.path.join(tmp, "position_state_edge.json"))
    e._edge_meta = {}
    e._edge_history_path = os.path.join(tmp, "trade_history_edge.json")
    e.telegram = None
    e.bus = None
    e.dash_state = None   # 프로덕션 __init__과 동일(대시보드 push 무력화)
    e.ig = _IGStub(price)
    return e


class EdgePaperTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        CONFIG.EDGE_PAPER_ENABLED = True

    async def test_entry_then_tp_exit(self):
        e = _engine(self.tmp, 75.0)
        asset = ASSETS["CL"]
        await e._edge_paper_entry(asset, _decision("LONG"), 75.0, "bar1", _MS())
        pos = e.edge_positions.get("CL")
        self.assertTrue(pos.is_active())
        self.assertEqual(pos.state, "IN_LONG")
        self.assertAlmostEqual(pos.tp, 75.20, places=4)
        self.assertAlmostEqual(pos.soft_sl, 74.80, places=4)
        # 가격이 TP 위로 → 청산
        e.ig.price = 75.25
        await e.edge_check_exits()
        pos = e.edge_positions.get("CL")
        self.assertFalse(pos.is_active())
        self.assertGreater(pos.cum_pnl, 0)
        self.assertTrue(os.path.exists(e._edge_history_path))

    async def test_sl_gap_capped(self):
        e = _engine(self.tmp, 75.0)
        asset = ASSETS["CL"]
        await e._edge_paper_entry(asset, _decision("LONG", sl=0.20), 75.0, "b", _MS())
        # 갭으로 SL 한참 아래 → 체결가는 soft_sl(74.80)로 캡
        e.ig.price = 74.50
        await e.edge_check_exits()
        pos = e.edge_positions.get("CL")
        self.assertFalse(pos.is_active())
        # 손실은 1R(=sl_points 0.20 × $100/pt = $20)로 제한, 74.50 체결($50손)이 아님
        self.assertAlmostEqual(pos.this_trade_pnl, -20.0, delta=0.5)

    async def test_short_tp(self):
        e = _engine(self.tmp, 75.0)
        await e._edge_paper_entry(ASSETS["CL"], _decision("SHORT"), 75.0, "b", _MS())
        pos = e.edge_positions.get("CL")
        self.assertEqual(pos.state, "IN_SHORT")
        self.assertAlmostEqual(pos.tp, 74.80, places=4)
        e.ig.price = 74.75
        await e.edge_check_exits()
        self.assertFalse(e.edge_positions.get("CL").is_active())
        self.assertGreater(e.edge_positions.get("CL").cum_pnl, 0)

    async def test_size_scaling(self):
        e = _engine(self.tmp, 75.0)
        await e._edge_paper_entry(ASSETS["CL"], _decision("LONG", size=3), 75.0, "b", _MS())
        self.assertEqual(e._edge_meta["CL"]["size"], 3)
        e.ig.price = 75.25
        await e.edge_check_exits()
        pos = e.edge_positions.get("CL")
        # 1계약 TP=+0.20pt×$100=$20 → ×3 = $60
        self.assertAlmostEqual(pos.this_trade_pnl, 60.0, delta=1.0)

    async def test_no_double_entry(self):
        e = _engine(self.tmp, 75.0)
        await e._edge_paper_entry(ASSETS["CL"], _decision("LONG"), 75.0, "b1", _MS())
        t1 = e.edge_positions.get("CL").trades_today
        # 같은 포지션 활성 중 재진입 시도 → 무시
        await e._edge_paper_entry(ASSETS["CL"], _decision("LONG"), 75.0, "b2", _MS())
        self.assertEqual(e.edge_positions.get("CL").trades_today, t1)

    async def test_isolated_from_live_positions(self):
        # edge_positions는 라이브 self.positions와 완전 별개 인스턴스
        e = _engine(self.tmp, 75.0)
        e.positions = PositionManager(
            state_file=os.path.join(self.tmp, "position_state_live.json"))
        await e._edge_paper_entry(ASSETS["CL"], _decision("LONG"), 75.0, "b", _MS())
        self.assertTrue(e.edge_positions.get("CL").is_active())
        self.assertFalse(e.positions.get("CL").is_active())  # 라이브는 무영향


if __name__ == "__main__":
    unittest.main()
