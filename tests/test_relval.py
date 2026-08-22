"""
KRV(Kalman 동적-β 상대가치) 회귀 테스트 — 적대적 검증(ultracode wf_ee2a385e)이 요구한 불변식.
합성 데이터(시드 고정), 네트워크 없음, 빠름.
"""
import unittest

import numpy as np

from engine.quant import relval


def _synth(beta_path, n, seed=7, spike_at=None, spike_size=0.0, phi=0.9, eps=0.0008):
    rng = np.random.default_rng(seed)
    lpx = np.cumsum(rng.normal(0, 0.002, n)) + 4.6
    s = np.zeros(n)
    for i in range(1, n):
        s[i] = phi * s[i - 1] + rng.normal(0, eps)
    if spike_at is not None:
        s[spike_at] += spike_size
    lpy = beta_path * lpx + 8.0 + s
    return lpy, lpx


def _run(lpy, lpx, cfg, b, a):
    f = relval.KalmanRelVal(cfg, beta_init=b, alpha_init=a)
    sigs = []
    for i in range(len(lpy)):
        f.step(lpy[i], lpx[i])
        sigs.append(f.signal())
    return f, sigs


class ReductionTests(unittest.TestCase):
    def test_q0_equals_batch_ols(self):
        n = 1500
        lpy, lpx = _synth(np.full(n, -0.8), n)
        b_ols, a_ols = relval.batch_ols(lpy, lpx)
        cfg = relval.RelValConfig(q_beta=0.0, R=relval.fit_R(lpy, lpx), p0=1e6)
        f, _ = _run(lpy, lpx, cfg, b_ols, a_ols)
        self.assertAlmostEqual(f.x[0], b_ols, places=3)
        self.assertAlmostEqual(f.x[1], a_ols, places=3)


class CovarianceTests(unittest.TestCase):
    def test_P_symmetric_and_psd(self):
        n = 800
        lpy, lpx = _synth(np.full(n, -0.8), n)
        cfg = relval.RelValConfig(q_beta=1e-6, R=relval.fit_R(lpy, lpx))
        f, _ = _run(lpy, lpx, cfg, -0.8, 8.0)
        # 대칭 + 양의 준정부호(고유값 ≥ 0)
        self.assertTrue(np.allclose(f.P, f.P.T, atol=1e-10))
        self.assertTrue(np.all(np.linalg.eigvalsh(f.P) >= -1e-9))


class GateTests(unittest.TestCase):
    def _cfg(self, lpy, lpx, calib_end=None):
        R = relval.fit_R(lpy[:calib_end], lpx[:calib_end])
        cfg0 = relval.RelValConfig(q_beta=R * 1e-3, R=R, beta0=-0.8, alpha0=8.0)
        end = calib_end or len(lpy)
        return relval.calibrate(lpy[:end], lpx[:end], cfg0, -0.8, 8.0)

    def test_clean_low_false_positive(self):
        n = 2200
        lpy, lpx = _synth(np.full(n, -0.8), n)
        cfg = self._cfg(lpy, lpx)
        _, sigs = _run(lpy, lpx, cfg, -0.8, 8.0)
        warm = [s for s in sigs if s.warmed_up]
        rate = sum(1 for s in warm if s.break_flag) / max(len(warm), 1)
        self.assertLess(rate, 0.10)  # 원 스펙 39% → <10%

    def test_slow_drift_detected(self):
        n = 2400
        beta = np.full(n, -0.8)
        beta[1400:1900] = np.linspace(-0.8, -0.4, 500)
        beta[1900:] = -0.4
        lpy, lpx = _synth(beta, n)
        cfg = self._cfg(lpy, lpx, calib_end=1300)
        _, sigs = _run(lpy, lpx, cfg, -0.8, 8.0)
        region = sigs[1400:2100]
        self.assertTrue(any(s.break_flag for s in region))
        self.assertTrue(any("state_drift" in s.break_reasons for s in region))

    def test_spike_is_traded(self):
        n = 1800
        lpy, lpx = _synth(np.full(n, -0.8), n, spike_at=1400, spike_size=0.012)
        cfg = self._cfg(lpy, lpx, calib_end=1300)
        _, sigs = _run(lpy, lpx, cfg, -0.8, 8.0)
        window = sigs[1400:1405]
        self.assertTrue(any(s.direction in ("LONG", "SHORT") for s in window))

    def test_break_blocks_trade(self):
        # break_flag가 켜진 봉은 절대 LONG/SHORT 아님
        n = 2400
        beta = np.full(n, -0.8)
        beta[1400:1900] = np.linspace(-0.8, -0.3, 500)
        lpy, lpx = _synth(beta, n)
        cfg = self._cfg(lpy, lpx, calib_end=1300)
        _, sigs = _run(lpy, lpx, cfg, -0.8, 8.0)
        for s in sigs:
            if s.break_flag:
                self.assertEqual(s.direction, "NO_TRADE")

    def test_warmup_no_trade(self):
        n = 1500
        lpy, lpx = _synth(np.full(n, -0.8), n)
        cfg = relval.RelValConfig(q_beta=1e-6, R=relval.fit_R(lpy, lpx))
        _, sigs = _run(lpy, lpx, cfg, -0.8, 8.0)
        # warmup 이전엔 거래 없음
        for s in sigs:
            if not s.warmed_up:
                self.assertEqual(s.direction, "NO_TRADE")


class LatestSignalTests(unittest.TestCase):
    """라이브 shadow용 stateless 헬퍼."""

    def test_latest_signal_runs(self):
        n = 1500
        lpy, lpx = _synth(np.full(n, -0.8), n)
        sig = relval.latest_signal(lpy, lpx)
        self.assertIsNotNone(sig)
        self.assertIn(sig.direction, ("LONG", "SHORT", "FLAT", "NO_TRADE"))

    def test_latest_signal_insufficient(self):
        lpy, lpx = _synth(np.full(200, -0.8), 200)
        self.assertIsNone(relval.latest_signal(lpy, lpx, min_bars=400))


if __name__ == "__main__":
    unittest.main()
