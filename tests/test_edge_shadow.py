"""
Phase A SHADOW 배선 검증 — ShadowTracker #EDGE 태그 통합 + edge_engine→record→resolve.
거래 0 경로가 AI 판정 오염 없이 별도로 평가되는지 확인.
"""
import os
import tempfile
import time as _t
import unittest

import numpy as np
import pandas as pd

from engine.analysis.shadow_tracker import ShadowTracker, THRESHOLDS, EVAL_AFTER_SEC
from engine.config import ASSETS
from engine.quant import edge_engine, ou_model


class ClassifyTagTests(unittest.TestCase):
    def test_edge_tag_uses_base_thresholds(self):
        # MNQ#EDGE 는 MNQ 임계(quiet 0.2/move 0.4)와 동일 분류여야 A/B 공정
        mv = 0.5  # MNQ move(0.4) 초과 → GOOD/MISSED
        base = ShadowTracker._classify("MNQ", "LONG", mv)
        edge = ShadowTracker._classify("MNQ#EDGE", "LONG", mv)
        self.assertEqual(base, edge)
        self.assertEqual(edge, "GOOD_ENTRY")


class RecordResolveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.st = ShadowTracker(memory_root=self.tmp)

    def test_edge_verdict_resolves_separately(self):
        tag = "CL#EDGE"
        self.st.record_verdict(tag, 75.0, "LONG", 80, tier=2, reason="ou z=2.5")
        # 30분 경과 시뮬: pending ts를 과거로
        self.st._pending[0].ts -= (EVAL_AFTER_SEC + 60)
        # 가격 상승 → LONG GOOD
        self.st.update_price(tag, 76.0)  # +1.3% > CL move 0.7%
        self.st.resolve_due()
        edge_rows = [r for r in self.st._recent if r.get("symbol") == tag]
        self.assertEqual(len(edge_rows), 1)
        self.assertEqual(edge_rows[0]["verdict_type"], "GOOD_ENTRY")

    def test_edge_does_not_pollute_base_calibration(self):
        # #EDGE 행은 베이스 심볼 캘리브레이션에 안 들어감
        tag = "CL#EDGE"
        self.st.record_verdict(tag, 75.0, "SHORT", 80, tier=2)
        self.st._pending[0].ts -= (EVAL_AFTER_SEC + 60)
        self.st.update_price(tag, 75.1)
        self.st.resolve_due()
        c = self.st.get_calibration("CL", "SHORT", et_hour=10)
        self.assertEqual(c["n"], 0)  # 베이스 CL 버킷엔 표본 없음


class EdgeEngineShadowPathTests(unittest.TestCase):
    """edge_engine.evaluate가 shadow에 넣을 수 있는 EdgeDecision을 내는지(폴백 경로)."""

    def _synthetic_overextended(self):
        # 평균회귀 계열에 끝부분만 강한 하향 과확장 만들기
        rng = np.random.default_rng(11)
        n = 600
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.85 * x[i - 1] + rng.normal(0, 1)
        base = 100 + np.cumsum(rng.normal(0, 0.02, n))
        price = base + x * 0.1
        price[-1] = price[-2] - 3.0  # 마지막 봉 급락(과확장) + 되돌림은 evaluate가 OU로 판단
        idx = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
        return pd.DataFrame({"Open": price, "Close": price,
                             "High": price + 0.3, "Low": price - 0.3,
                             "Volume": rng.integers(50, 200, n)}, index=idx)

    def test_evaluate_returns_decision(self):
        df = self._synthetic_overextended()
        asset = ASSETS["CL"]
        ou_p = ou_model.fit_ou(ou_model.deviation_series(df, anchor="ema13", atr_units=True))
        d = edge_engine.evaluate(asset, df, None, None, None, None,
                                 ou_params=ou_p, prob=None)
        # NONE이든 방향이든 EdgeDecision 구조는 유효해야
        self.assertIn(d.direction, ("LONG", "SHORT", "NONE"))
        self.assertEqual(d.size_contracts, 0)  # 규칙기반/shadow → 0계약

    def test_blackout_regime_blocks(self):
        df = self._synthetic_overextended()

        class _R:
            tradeable = False
        d = edge_engine.evaluate(ASSETS["CL"], df, None, None, _R(), None)
        self.assertEqual(d.direction, "NONE")


if __name__ == "__main__":
    unittest.main()
