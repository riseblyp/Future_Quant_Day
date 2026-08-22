"""
engine.quant 패키지 회귀 테스트 (정량 엣지모델 개편).
합성/소량 데이터로 빠르게: 비용 상수 재현, 트리플배리어 정확성, 변동성 추정량, OU 회복,
Kelly 수학, prob_model 데이터게이트, 다중검정 보정.
"""
import math
import unittest

import numpy as np
import pandas as pd

from engine.quant import costs, labeler, ou_model, sizing, features
from engine.quant import volatility as vol
from engine.quant import prob_model
try:                       # research/ (탐색용 백테스트)는 공개 저장소에 포함되지 않음.
    from research import harness
except ImportError:        # → 통계 하네스 테스트만 스킵하고 나머지는 그대로 수행.
    harness = None


class CostTests(unittest.TestCase):
    def test_reproduces_scratch_constants(self):
        # scratch_fade_strategy_backtest 왕복비용($): NQ 1.5 / CL 3.0 / GC 2.5
        self.assertAlmostEqual(costs.round_trip_usd("MNQ"), 1.5, places=6)
        self.assertAlmostEqual(costs.round_trip_usd("CL"), 3.0, places=6)
        self.assertAlmostEqual(costs.round_trip_usd("GC"), 2.5, places=6)

    def test_dollars_per_point(self):
        self.assertAlmostEqual(costs.dollars_per_point("MNQ"), 2.0)
        self.assertAlmostEqual(costs.dollars_per_point("CL"), 100.0)
        self.assertAlmostEqual(costs.dollars_per_point("GC"), 10.0)

    def test_vol_ratio_increases_cost(self):
        self.assertGreater(costs.round_trip_usd("CL", vol_ratio=2.0),
                           costs.round_trip_usd("CL", vol_ratio=1.0))


class LabelerTests(unittest.TestCase):
    def _ramp_df(self, prices):
        idx = pd.date_range("2026-01-01", periods=len(prices), freq="5min", tz="UTC")
        df = pd.DataFrame({"Open": prices, "High": [p + 0.5 for p in prices],
                           "Low": [p - 0.5 for p in prices], "Close": prices,
                           "Volume": [100] * len(prices)}, index=idx)
        df["atr"] = 1.0
        return df

    def test_tp_hit_long(self):
        # 진입 후 상승 → LONG TP 도달
        df = self._ramp_df([100, 100, 101, 102, 103, 104])
        out = labeler.label_events(df, [(1, 1)], "CL", tp_atr=2.0, sl_atr=1.0, max_hold=5)
        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["reason"], "tp")
        self.assertEqual(out.iloc[0]["y_tp"], 1)

    def test_sl_hit_long(self):
        # 진입 후 하락 → LONG SL
        df = self._ramp_df([100, 100, 99, 98, 97, 96])
        out = labeler.label_events(df, [(1, 1)], "CL", tp_atr=2.0, sl_atr=1.0, max_hold=5)
        self.assertEqual(out.iloc[0]["reason"], "sl")
        self.assertEqual(out.iloc[0]["y_tp"], 0)

    def test_cost_reduces_r(self):
        df = self._ramp_df([100, 100, 101, 102, 103, 104])
        out = labeler.label_events(df, [(1, 1)], "CL", tp_atr=2.0, sl_atr=1.0, max_hold=5)
        self.assertLess(out.iloc[0]["r_net"], out.iloc[0]["r_gross"])


class VolatilityTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        n = 1000
        rets = rng.normal(0, 0.002, n)
        price = 100 * np.exp(np.cumsum(rets))
        idx = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
        self.df = pd.DataFrame({
            "Open": price, "Close": price,
            "High": price * 1.001, "Low": price * 0.999,
            "Volume": rng.integers(50, 200, n)}, index=idx)

    def test_estimators_positive_and_close(self):
        yz, gk, cc = vol.yang_zhang(self.df), vol.garman_klass(self.df), vol.close_to_close(self.df)
        for s in (yz, gk, cc):
            self.assertGreater(s, 0)
        # 같은 자릿수 (대략 일치)
        self.assertLess(abs(yz - cc) / cc, 1.0)

    def test_forecast_points(self):
        f = vol.forecast(self.df)
        self.assertGreater(f.bar_points(), 0)
        self.assertGreater(f.horizon_points(10), f.bar_points())

    def test_garch_fit_sane(self):
        r = np.diff(np.log(self.df["Close"].to_numpy()))
        g = vol.fit_garch(r)
        self.assertIsNotNone(g)
        self.assertLess(g.persistence(), 1.0)
        self.assertGreaterEqual(g.alpha, 0)
        self.assertGreaterEqual(g.beta, 0)


class OUTests(unittest.TestCase):
    def test_recovers_mean_reversion(self):
        # 알려진 OU/AR(1) 합성: b=0.8 → 회귀. half_life ≈ ln2/(-ln0.8)=3.1
        rng = np.random.default_rng(1)
        n, b, mu = 4000, 0.8, 5.0
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = mu * (1 - b) + b * x[i - 1] + rng.normal(0, 1)
        p = ou_model.fit_ou(x)
        self.assertIsNotNone(p)
        self.assertTrue(p.is_mean_reverting())
        self.assertAlmostEqual(p.b, b, delta=0.05)
        self.assertAlmostEqual(p.mu, mu, delta=0.5)
        self.assertAlmostEqual(p.half_life, math.log(2) / (-math.log(b)), delta=0.6)

    def test_random_walk_not_reverting(self):
        rng = np.random.default_rng(2)
        x = np.cumsum(rng.normal(0, 1, 3000))  # 단위근
        p = ou_model.fit_ou(x)
        # b≈1 → 회귀 아님
        if p is not None:
            self.assertFalse(p.is_mean_reverting())

    def test_signal_direction(self):
        rng = np.random.default_rng(3)
        n, b, mu = 4000, 0.8, 0.0
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = b * x[i - 1] + rng.normal(0, 1)
        p = ou_model.fit_ou(x)
        # 평균보다 한참 위 → SHORT(−1)
        s_hi = ou_model.signal(p, x_now=10.0, z_enter=2.0)
        self.assertEqual(s_hi.direction, -1)
        s_lo = ou_model.signal(p, x_now=-10.0, z_enter=2.0)
        self.assertEqual(s_lo.direction, 1)


class SizingTests(unittest.TestCase):
    def test_no_edge_zero(self):
        # p=0.4, b=1 → kelly 음수 → 0계약
        d = sizing.size(0.4, 1.0, n_samples=500)
        self.assertEqual(d.contracts, 0)

    def test_positive_edge_sizes(self):
        d = sizing.size(0.70, 1.5, n_samples=500)
        self.assertGreaterEqual(d.contracts, 1)
        self.assertGreater(d.kelly_raw, 0)

    def test_small_sample_shrinks(self):
        big = sizing.size(0.70, 1.5, n_samples=1000).shrink
        small = sizing.size(0.70, 1.5, n_samples=10).shrink
        self.assertGreater(big, small)


class ProbModelGateTests(unittest.TestCase):
    def test_rejects_small_sample(self):
        rng = np.random.default_rng(5)
        X = rng.normal(0, 1, (50, 4))
        y = (X[:, 0] > 0).astype(float)
        self.assertIsNone(prob_model.fit(X, y, ["a", "b", "c", "d"]))

    def test_fits_with_enough_data(self):
        rng = np.random.default_rng(6)
        n = 600
        X = rng.normal(0, 1, (n, 3))
        # 진짜 신호: 첫 피처가 결과 결정
        y = (X[:, 0] + rng.normal(0, 0.5, n) > 0).astype(float)
        m = prob_model.fit(X, y, ["a", "b", "c"])
        self.assertIsNotNone(m)
        # base-rate Brier보다 낮아야(정보 추가)
        base = m.base_rate * (1 - m.base_rate)
        self.assertLess(m.brier, base)


class HarnessStatTests(unittest.TestCase):
    """`research/harness.py` 가 있을 때만 수행 (공개 저장소에는 미포함)."""

    def setUp(self):
        if harness is None:
            self.skipTest("research.harness not available in this checkout")

    def test_bh_monotone(self):
        # 강한 신호 1개 + 노이즈 → 적어도 그 1개는 잡거나 0개(보수)
        pvals = [0.001, 0.5, 0.6, 0.7, 0.8]
        sig = harness.benjamini_hochberg(pvals, q=0.10)
        self.assertTrue(sig[0])
        self.assertFalse(sig[-1])

    def test_perf_basic(self):
        r = np.array([1.0, -0.5, 1.0, -0.5, 1.0, -0.5, 1.0])
        pr = harness.perf(r)
        self.assertIsNotNone(pr)
        self.assertGreater(pr.pf, 1.0)

    def test_dsr_penalizes_many_trials(self):
        rng = np.random.default_rng(9)
        r = rng.normal(0.05, 1.0, 100)
        sr = float(r.mean() / r.std(ddof=1))
        few = harness.deflated_sharpe(sr, [sr, sr * 0.9], n_obs=100)
        many = harness.deflated_sharpe(sr, list(rng.normal(0, 0.05, 50)) + [sr], n_obs=100)
        # 시도 많고 분산 크면 DSR 낮아짐(선택편향 페널티)
        self.assertTrue(math.isnan(few) or math.isnan(many) or many <= few + 1e-9)


class FeaturesTests(unittest.TestCase):
    def test_microstructure_runs(self):
        rng = np.random.default_rng(4)
        n = 200
        price = 100 + np.cumsum(rng.normal(0, 0.1, n))
        df = pd.DataFrame({"Open": price, "Close": price, "High": price + 0.1,
                           "Low": price - 0.1, "Volume": rng.integers(50, 200, n)})
        m = features.microstructure(df)
        for k in ("roll_spread", "amihud", "kyle_lambda", "vpin"):
            self.assertIn(k, m)
            self.assertTrue(np.isfinite(m[k]))

    def test_assemble_length(self):
        class _Ind:
            current_price = 100.0; ema13 = 99.0; atr_5m = 1.0; adx = 20.0
            plus_di = 25.0; minus_di = 15.0; rsi = 55.0; mfi = 50.0
            sess_mean_dev = 0.5; atr_pct = 0.5; vol_ratio = 1.0
            ema13_slope_atr = 0.1; mom_15m_atr = 0.2
        names, vec = features.assemble(_Ind(), ou_z=2.0, ou_exp_move=1.0)
        self.assertEqual(len(names), len(vec))
        self.assertEqual(len(names), len(features.FEATURE_NAMES))


if __name__ == "__main__":
    unittest.main()
