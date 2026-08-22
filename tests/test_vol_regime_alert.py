"""정보성 변동성 레짐 알림 — 자산별 vol지수(메인) + SPX VIX 텀(보조, 만기롤 필터)."""
import unittest

import numpy as np

from engine.analysis.vol_regime_alert import VolRegimeAlerter, _VOL_LOOKBACK
from engine.data.cboe_feed import VolTerm


def _vt(vix1d, vix, vix9d=None, vix3m=None, vvix=90.0):
    return VolTerm(ts="t", vix1d=vix1d, vix9d=vix9d or vix, vix=vix,
                   vix3m=vix3m or vix, vvix=vvix)


class AssetVolTests(unittest.TestCase):
    def test_high_regime_transition(self):
        a = VolRegimeAlerter()
        # 저변동 베이스 → 첫 호출로 상태 LOW 등록(분위 낮음)
        base = list(np.linspace(20, 22, 60))   # 낮은 수준 안정
        a.update_asset_vol("MNQ", base)
        # 급등하여 고변동(분위 상위)
        spiked = base + [35.0]
        msgs = a.update_asset_vol("MNQ", spiked)
        self.assertTrue(any("변동성 확대" in m or "변동성 급등" in m for m in msgs))

    def test_low_regime_transition(self):
        a = VolRegimeAlerter()
        rng = np.random.default_rng(1)
        hist = list(20 + rng.normal(0, 1, 80)) + [30.0]   # 현재 고변동
        a.update_asset_vol("GC", hist)                      # HIGH 등록
        calm = hist + [18.0]                                # 저변동 복귀
        msgs = a.update_asset_vol("GC", calm)
        self.assertTrue(any("변동성 진정" in m for m in msgs))

    def test_spike(self):
        a = VolRegimeAlerter()
        base = list(20 + np.zeros(40))
        a.update_asset_vol("CL", base)
        msgs = a.update_asset_vol("CL", base + [24.5])   # +22.5% in ~30min
        self.assertTrue(any("급등" in m for m in msgs))

    def test_insufficient(self):
        a = VolRegimeAlerter()
        self.assertEqual(a.update_asset_vol("MNQ", [20, 21]), [])

    def test_context_not_signal(self):
        a = VolRegimeAlerter()
        base = list(np.linspace(20, 21, 60))
        a.update_asset_vol("MNQ", base)
        msgs = a.update_asset_vol("MNQ", base + [40.0])
        self.assertTrue(all("거래신호 아님" in m for m in msgs))


class Asset0DTETests(unittest.TestCase):
    def test_0dte_label_and_regime(self):
        a = VolRegimeAlerter()
        base = list(np.linspace(40, 42, 60))
        a.update_asset_vol("MNQ", base, kind="0DTE", dte=0)   # 등록
        msgs = a.update_asset_vol("MNQ", base + [70.0], kind="0DTE", dte=0)
        self.assertTrue(any("0DTE" in m for m in msgs))
        self.assertTrue(any("확대" in m or "급등" in m for m in msgs))

    def test_0dte_roll_filters_spike(self):
        # 만기롤(dte 변경) 시 급등 억제
        a = VolRegimeAlerter()
        base = list(40 + np.zeros(40))
        a.update_asset_vol("CL", base, kind="0DTE", dte=0)
        # dte가 0→1(롤)로 바뀌며 값 급등 → 급등 알림 억제(롤 노이즈)
        msgs = a.update_asset_vol("CL", base + [55.0], kind="0DTE", dte=1)
        self.assertFalse(any("급등" in m for m in msgs))

    def test_0dte_message_has_delay_warning(self):
        a = VolRegimeAlerter()
        base = list(np.linspace(40, 42, 60))
        a.update_asset_vol("MNQ", base, kind="0DTE", dte=0)
        msgs = a.update_asset_vol("MNQ", base + [70.0], kind="0DTE", dte=0)
        self.assertTrue(any("15분지연" in m or "급변장" in m for m in msgs))

    def test_30d_no_delay_warning(self):
        a = VolRegimeAlerter()
        base = list(np.linspace(20, 21, 60))
        a.update_asset_vol("MNQ", base, kind="30D")
        msgs = a.update_asset_vol("MNQ", base + [40.0], kind="30D")
        self.assertFalse(any("15분지연" in m for m in msgs))

    def test_0dte_and_30d_independent(self):
        # 같은 sym의 30D와 0DTE 상태가 분리됨
        a = VolRegimeAlerter()
        b30 = list(np.linspace(20, 21, 60))
        b0 = list(np.linspace(45, 46, 60))
        a.update_asset_vol("GC", b30, kind="30D")
        a.update_asset_vol("GC", b0, kind="0DTE", dte=0)
        self.assertIn(("GC", "30D"), a._asset_state)
        self.assertIn(("GC", "0DTE"), a._asset_state)


class GapLineTests(unittest.TestCase):
    def test_gap_line_in_message(self):
        a = VolRegimeAlerter()
        base = list(np.linspace(20, 21, 60))
        anchor = {"price": 29500.0, "ema13": 29450.0, "atr": 20.0, "sess_mean": 29400.0}
        a.update_asset_vol("MNQ", base, anchor=anchor)
        msgs = a.update_asset_vol("MNQ", base + [40.0], anchor=anchor)
        self.assertTrue(any("EMA13" in m and "ATR" in m for m in msgs))
        self.assertTrue(any("세션평균" in m for m in msgs))

    def test_no_gap_without_anchor(self):
        a = VolRegimeAlerter()
        base = list(np.linspace(20, 21, 60))
        a.update_asset_vol("MNQ", base)
        msgs = a.update_asset_vol("MNQ", base + [40.0])
        self.assertFalse(any("EMA13" in m for m in msgs))

    def test_gap_line_handles_missing(self):
        self.assertEqual(VolRegimeAlerter._gap_line(None), "")
        self.assertEqual(VolRegimeAlerter._gap_line({"price": 0, "ema13": 0, "atr": 0}), "")


class SPXTermTests(unittest.TestCase):
    def test_backwardation(self):
        a = VolRegimeAlerter()
        a.update(_vt(12, 20))
        msgs = a.update(_vt(22, 20))
        self.assertTrue(any("백워데이션" in m for m in msgs))

    def test_vix1d_spike_confirmed(self):
        # VIX1D +30% AND VIX도 상승 → 진짜 스파이크
        a = VolRegimeAlerter()
        a.update(_vt(12, 18))
        msgs = a.update(_vt(16, 20))     # VIX1D +33%, VIX +11%
        self.assertTrue(any("스파이크" in m for m in msgs))

    def test_vix1d_roll_noise_filtered(self):
        # VIX1D 급변인데 VIX 정체 → 0DTE 만기롤 노이즈, 억제
        a = VolRegimeAlerter()
        a.update(_vt(12, 20))
        msgs = a.update(_vt(16, 20.0))   # VIX1D +33%, VIX 0%
        self.assertFalse(any("스파이크" in m for m in msgs))

    def test_no_alert_first(self):
        a = VolRegimeAlerter()
        self.assertEqual(a.update(_vt(12, 20)), [])


if __name__ == "__main__":
    unittest.main()
