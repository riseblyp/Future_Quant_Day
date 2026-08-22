"""model-free IV(VIX식) 단위 테스트 — 알려진 flat IV를 복원하는가."""
import math
import unittest

from scipy.stats import norm

from engine.data.cboe_feed import model_free_iv, _T_years


def bs_price(S, K, T, r, sigma, cp):
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if cp == "C":
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def _chain(S, sigma, T, r=0.045, lo=0.7, hi=1.3, step=0.02):
    """flat IV σ로 BS 가격 옵션체인 생성. rows=(cp,K,{bid,ask})."""
    rows = []
    k = S * lo
    while k <= S * hi:
        for cp in ("C", "P"):
            p = bs_price(S, k, T, r, sigma, cp)
            if p > 0.01:
                rows.append((cp, round(k, 2), {"bid": p * 0.999, "ask": p * 1.001}))
        k += S * step
    return rows


class ModelFreeIVTests(unittest.TestCase):
    def test_recovers_flat_iv_20pct(self):
        S, sigma, T = 100.0, 0.20, 30 / 365
        rows = _chain(S, sigma, T)
        mf = model_free_iv(rows, S, T)
        self.assertIsNotNone(mf)
        # flat IV(스마일 없음) → model-free ≈ IV. 이산화 오차 허용.
        self.assertAlmostEqual(mf, 20.0, delta=2.0)

    def test_recovers_flat_iv_40pct(self):
        S, sigma, T = 500.0, 0.40, 7 / 365
        rows = _chain(S, sigma, T, lo=0.6, hi=1.4, step=0.01)
        mf = model_free_iv(rows, S, T)
        self.assertIsNotNone(mf)
        self.assertAlmostEqual(mf, 40.0, delta=3.0)

    def test_none_on_sparse(self):
        rows = [("C", 100, {"bid": 1, "ask": 1.1}), ("P", 100, {"bid": 1, "ask": 1.1})]
        self.assertIsNone(model_free_iv(rows, 100, 30 / 365))

    def test_none_on_zero_T(self):
        rows = _chain(100, 0.2, 30 / 365)
        self.assertIsNone(model_free_iv(rows, 100, 0.0))

    def test_T_years_positive(self):
        self.assertGreater(_T_years(0), 0)      # 0DTE도 양수(하한)
        self.assertGreater(_T_years(30), _T_years(0))


if __name__ == "__main__":
    unittest.main()
