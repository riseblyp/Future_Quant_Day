"""
5분봉 streak/dominance 알림 단위 테스트.

검증 항목:
  - detect_streak: bull/bear/doji/forming-bar 제외
  - detect_dominance: 20봉 ≥80% + 윈도우 net 방향 일치
  - decide_bet: regime × GEX 매트릭스
  - StreakAlertManager:
      * streak_8 재알림 정책 (broken까지 침묵 → broken → 재발화)
      * dominance_20 cooldown 정책 (10봉 = 50분, 방향 무관)
      * 같은 closed bar에서 두 종류가 함께 발화 시 단일 통합 메시지
"""
import json
import os
import sys
import tempfile
import unittest
from dataclasses import dataclass

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.analysis.regime import RegimeState, RegimeType
from engine.analysis.streak_alert import (
    StreakAlertManager,
    decide_bet,
    detect_dominance,
    detect_streak,
    is_data_stale,
)


@dataclass
class FakeInd:
    """IndicatorSnapshot의 streak_alert에서 쓰는 필드만 흉내."""
    atr_5m: float = 10.0
    vwap: float = 100.0
    ema21: float = 99.0
    bb_mid: float = 98.0
    current_price: float = 110.0
    # 추세 확신 게이트용 DI. 기본값은 BULL 방향 강한 확신(spread +32).
    plus_di: float = 40.0
    minus_di: float = 8.0
    atr_pct: float = 0.5   # 변동성 레짐(기본 MID). 평균회귀는 ≥0.6, 추세추종 강등은 ≥0.66.
    ema13: float = 0.0     # 평균회귀 dev 기준(Stream2). 0이면 ema21 폴백.


def make_df(bars, start="2026-05-29 09:00"):
    """
    bars: list of (open, close) tuples. High/Low는 max/min으로 자동.
    인덱스는 5분 간격 datetime (UTC). 매니저 테스트는 update(now_utc=fresh_now(df))로
    신선도 가드를 통과시킨다(fresh_now 헬퍼 참고).
    """
    idx = pd.date_range(start, periods=len(bars), freq="5min", tz="UTC")
    rows = []
    for o, c in bars:
        rows.append({
            "Open": float(o),
            "High": max(float(o), float(c)),
            "Low": min(float(o), float(c)),
            "Close": float(c),
            "Volume": 1000.0,
        })
    return pd.DataFrame(rows, index=idx)


def _regime(
    regime: RegimeType = RegimeType.TREND,
    adx: float = 22.0,
    gex_value: float = -1e9,
    gex_status: str = "NORMAL",
    in_gamma_zone: bool = False,
    gex_zg: float = 0.0,
) -> RegimeState:
    return RegimeState(
        regime=regime,
        description="test",
        adx=adx,
        gex_value=gex_value,
        gex_status=gex_status,
        in_gamma_zone=in_gamma_zone,
        gex_zg=gex_zg,
    )


def _find_event(evt: dict, kind: str):
    """events 리스트에서 특정 kind의 이벤트를 반환. 없으면 None."""
    if not evt:
        return None
    for e in evt.get("events", []):
        if e.get("kind") == kind:
            return e
    return None


# ───────────────────────────────────────────────────────────
# detect_streak
# ───────────────────────────────────────────────────────────
class DetectStreakTests(unittest.TestCase):
    def test_eight_bullish_then_forming(self):
        bars = [(100, 101)] * 8 + [(101, 100.5)]
        df = make_df(bars)
        d, c = detect_streak(df)
        self.assertEqual(d, "BULL")
        self.assertEqual(c, 8)

    def test_eight_bearish(self):
        bars = [(110, 109)] * 8 + [(109, 109.2)]
        df = make_df(bars)
        d, c = detect_streak(df)
        self.assertEqual(d, "BEAR")
        self.assertEqual(c, 8)

    def test_seven_bullish_below_threshold(self):
        bars = [(100, 101)] * 7 + [(101, 102)]
        df = make_df(bars)
        d, c = detect_streak(df)
        self.assertEqual(d, "BULL")
        self.assertEqual(c, 7)

    def test_doji_at_closed_position(self):
        bars = [(100, 101)] * 7 + [(101, 101)] + [(101, 102)]
        df = make_df(bars)
        d, c = detect_streak(df)
        self.assertIsNone(d)
        self.assertEqual(c, 0)

    def test_mixed_breaks_streak(self):
        bars = [(100, 101)] * 7 + [(101, 100)] + [(100, 100.5)]
        df = make_df(bars)
        d, c = detect_streak(df)
        self.assertEqual(d, "BEAR")
        self.assertEqual(c, 1)

    def test_too_few_bars(self):
        df = make_df([(100, 101)])
        d, c = detect_streak(df)
        self.assertIsNone(d)
        self.assertEqual(c, 0)


# ───────────────────────────────────────────────────────────
# detect_dominance
# ───────────────────────────────────────────────────────────
class DetectDominanceTests(unittest.TestCase):
    def _seq(self, bull_count: int, bear_count: int, end_offset: float = 0.0):
        """양봉 N개 + 음봉 M개 시퀀스 + 형성 중 1봉. 모든 봉은 +/-1pt 폭."""
        bars = []
        price = 100.0
        # 양봉 먼저
        for _ in range(bull_count):
            bars.append((price, price + 1.0)); price += 1.0
        # 그 다음 음봉
        for _ in range(bear_count):
            bars.append((price, price - 1.0)); price -= 1.0
        # 마지막 closed bar의 close를 end_offset만큼 보정(필요 시)
        if end_offset != 0.0:
            last_o, last_c = bars[-1]
            bars[-1] = (last_o, last_c + end_offset)
        bars.append((price, price + 0.1))  # forming
        return make_df(bars)

    def test_all_bull_20(self):
        # 양봉 20개 (forming 제외) → BULL 20/20 net 상승
        df = self._seq(20, 0)
        d, count, total, s, e = detect_dominance(df)
        self.assertEqual(d, "BULL")
        self.assertEqual(count, 20)
        self.assertEqual(total, 20)
        self.assertGreater(e, s)

    def test_16_bull_4_bear_with_net_up(self):
        # 16양 + 4음 = 16/20 = 80% 양 + 시작 100, 최종은 +16-4=+12 → net up
        df = self._seq(16, 4)
        d, count, total, s, e = detect_dominance(df)
        self.assertEqual(d, "BULL")
        self.assertEqual(count, 16)
        self.assertGreater(e, s)

    def test_15_bull_5_bear_below_ratio(self):
        # 15/20 = 75% → 비율 미달
        df = self._seq(15, 5)
        d, _, _, _, _ = detect_dominance(df)
        self.assertIsNone(d)

    def test_bear_dominance(self):
        # 음봉 18 + 양봉 2 = 90% 음 + 시작 100, 최종 -18+2=-16 → net down
        df = self._seq(2, 18)
        d, count, total, s, e = detect_dominance(df)
        self.assertEqual(d, "BEAR")
        self.assertGreaterEqual(count, 16)
        self.assertLess(e, s)

    def test_80pct_bull_but_net_down(self):
        # 16양 + 4음 + 마지막 봉의 close 인위적으로 -30 보정 → 윈도우 net 음수
        df = self._seq(16, 4, end_offset=-30.0)
        d, _, _, s, e = detect_dominance(df)
        # 비율은 통과해도 net 방향 불일치 → None
        self.assertIsNone(d)
        self.assertLess(e, s)

    def test_too_few_bars(self):
        df = make_df([(100, 101)] * 10)  # 9 closed
        d, count, total, s, e = detect_dominance(df)
        self.assertIsNone(d)
        self.assertEqual(total, 0)


# ───────────────────────────────────────────────────────────
# decide_bet matrix (변경 없음, 기존 16 케이스 일부)
# ───────────────────────────────────────────────────────────
class DecideBetMatrixTests(unittest.TestCase):
    def setUp(self):
        self.snap = FakeInd(atr_5m=10.0, vwap=100.0, ema21=99.0, bb_mid=98.0)
        self.last_close = 110.0

    def test_trend_neg_gex_bull(self):
        # 강한 추세(ADX 38) + DI 확신 강 → 정상 continuation (ATR×1.5)
        r = _regime(RegimeType.TREND, adx=38.0, gex_value=-2e9)
        d = decide_bet("BULL", r, self.snap, self.last_close)
        self.assertEqual(d.bias, "LONG")
        self.assertEqual(d.logic, "continuation")
        self.assertAlmostEqual(d.target, 110.0 + 1.5 * 10.0, places=4)

    def test_trend_pos_gex_in_zone_bull(self):
        r = _regime(RegimeType.TREND, gex_value=+2e9, in_gamma_zone=True, gex_zg=105.0)
        d = decide_bet("BULL", r, self.snap, self.last_close)
        self.assertEqual(d.bias, "SHORT")
        self.assertEqual(d.logic, "mean_reversion")
        self.assertEqual(d.target, 105.0)

    def test_range_pos_gex_moderate_dev_neutral(self):
        # Stream1 게이트: EMA21(99)에서 110은 1.1ATR(<2.5) → 과확장 부족 → 보류
        r = _regime(RegimeType.RANGE, adx=14.0, gex_value=+1e9)
        d = decide_bet("BULL", r, self.snap, self.last_close)   # last_close=110, atr=10
        self.assertEqual(d.bias, "NEUTRAL")
        self.assertEqual(d.logic, "no_edge")

    def test_range_pos_gex_extreme_dev_highvol_mr(self):
        # 극단 과확장(2.6ATR) + 고변동(atr_pct 0.7≥0.6) → 평균회귀 발화
        snap = FakeInd(atr_5m=10.0, vwap=100.0, ema21=99.0, bb_mid=98.0, atr_pct=0.7)
        r = _regime(RegimeType.RANGE, adx=14.0, gex_value=+1e9)
        d = decide_bet("BULL", r, snap, 125.0)
        self.assertEqual(d.bias, "SHORT")
        self.assertEqual(d.logic, "mean_reversion")
        self.assertEqual(d.target, 100.0)        # VWAP=100, 현재가 아래 가장 가까움
        self.assertEqual(d.target_method, "VWAP")

    def test_mr_dev_uses_ema13_when_present(self):
        # Stream2: ema13이 있으면 그걸 dev 기준으로(ema21 아님). ema13=120이면
        # close=125는 0.5ATR(<2.5)뿐 → 과확장 부족 보류. (ema21=99였다면 발화했을 것)
        snap = FakeInd(atr_5m=10.0, vwap=100.0, ema21=99.0, ema13=120.0,
                       bb_mid=98.0, atr_pct=0.7)
        r = _regime(RegimeType.RANGE, adx=14.0, gex_value=+1e9)
        d = decide_bet("BULL", r, snap, 125.0)
        self.assertEqual(d.bias, "NEUTRAL")   # ema13 기준 dev 0.5 → 보류

    def test_range_extreme_dev_lowvol_suppressed(self):
        # Stream3: 극단 과확장이어도 저변동(0.3<0.6)이면 평균회귀 −EV → 보류
        snap = FakeInd(atr_5m=10.0, vwap=100.0, ema21=99.0, bb_mid=98.0, atr_pct=0.3)
        r = _regime(RegimeType.RANGE, adx=14.0, gex_value=+1e9)
        d = decide_bet("BULL", r, snap, 125.0)
        self.assertEqual(d.bias, "NEUTRAL")
        self.assertEqual(d.logic, "no_edge")

    def test_continuation_downgraded_in_high_vol(self):
        # Stream3: 고변동(0.7)이면 추세추종 STRONG → MODERATE 강등(약한 타겟)
        snap = FakeInd(atr_5m=10.0, plus_di=40.0, minus_di=8.0, atr_pct=0.7)
        r = _regime(RegimeType.TREND, adx=38.0, gex_value=-2e9)
        d = decide_bet("BULL", r, snap, self.last_close)
        self.assertEqual(d.logic, "continuation")
        self.assertAlmostEqual(d.target, 110.0 + 1.0 * 10.0, places=4)  # 약한 타겟(강등)

    def test_news_driven_skip(self):
        r = _regime(RegimeType.NEWS_DRIVEN)
        d = decide_bet("BULL", r, self.snap, self.last_close)
        self.assertEqual(d.bias, "SKIP")
        self.assertEqual(d.logic, "skip")

    def test_gex_unavailable_trend(self):
        # GEX 없음 + 강한 추세(ADX 38)·DI 확신 → continuation
        r = _regime(RegimeType.TREND, adx=38.0, gex_value=0, gex_status="OPTIONS_CLOSED")
        d = decide_bet("BULL", r, self.snap, self.last_close)
        self.assertEqual(d.bias, "LONG")
        self.assertEqual(d.logic, "continuation")
        self.assertIn("GEX unavailable", d.rationale)

    # ── 추세 확신 게이트 (ADX·DI) ──────────────────────────
    def test_gex_unavailable_trend_weak_adx_neutral(self):
        # GEX 없음 + 약한 추세(ADX 20) → 추격 보류(NEUTRAL). 사용자 손절 케이스 방지.
        r = _regime(RegimeType.TREND, adx=20.0, gex_value=0, gex_status="OPTIONS_CLOSED")
        d = decide_bet("BULL", r, self.snap, self.last_close)
        self.assertEqual(d.bias, "NEUTRAL")
        self.assertEqual(d.logic, "no_edge")
        self.assertIsNone(d.target)

    def test_trend_moderate_adx_weak_target(self):
        # 중간 ADX(30): continuation이되 약한 타겟(ATR×1.0)·익절 짧게
        r = _regime(RegimeType.TREND, adx=30.0, gex_value=-2e9)
        d = decide_bet("BULL", r, self.snap, self.last_close)
        self.assertEqual(d.bias, "LONG")
        self.assertEqual(d.logic, "continuation")
        self.assertAlmostEqual(d.target, 110.0 + 1.0 * 10.0, places=4)

    def test_trend_di_conflict_neutral(self):
        # 고ADX(42)여도 DI가 streak 방향과 반대면 확신 없음 → 보류.
        # (사용자 케이스: ADX 높아도 DI 약/반대 → 동전던지기)
        snap = FakeInd(atr_5m=10.0, plus_di=10.0, minus_di=40.0)  # BULL인데 -DI 우위
        r = _regime(RegimeType.TREND, adx=42.0, gex_value=-2e9)
        d = decide_bet("BULL", r, snap, self.last_close)
        self.assertEqual(d.bias, "NEUTRAL")
        self.assertEqual(d.logic, "no_edge")

    def test_weak_trend_now_neutral_all_symbols(self):
        # 2026-06-18: 약추세 streak 페이드는 재검증서 robust +EV 아님(전 자산 표본 7~14·NQ 음전)
        # → _FADE_ON_WEAK_SYMBOLS 비움. MNQ·CL 모두 WEAK 구간엔 NEUTRAL(보류).
        r = _regime(RegimeType.TREND, adx=20.0, gex_value=0, gex_status="OPTIONS_CLOSED")
        for sym in ("MNQ", "CL", "GC"):
            d = decide_bet("BULL", r, self.snap, self.last_close, symbol=sym)
            self.assertEqual(d.bias, "NEUTRAL", f"{sym} should hold on weak trend")
            self.assertEqual(d.logic, "no_edge")

    def test_mr_direction_below_means_is_long(self):
        # 2026-06-11 방향 교정 회귀 보호 (페이드가 살아있는 RANGE+극단과확장+고변동 경로로 검증):
        # 현재가가 모든 평균 아래면 평균회귀는 LONG(위로 되돌림), 타겟은 현재가 위 가장 가까운 mean.
        snap = FakeInd(atr_5m=10.0, vwap=120.0, ema21=125.0, ema13=130.0, bb_mid=128.0,
                       atr_pct=0.7)
        r = _regime(RegimeType.RANGE, adx=14.0, gex_value=+1e9)
        d = decide_bet("BULL", r, snap, 100.0)   # 100 < EMA13 130, dev=-3.0(>2.5), 고변동
        self.assertEqual(d.bias, "LONG")
        self.assertEqual(d.logic, "mean_reversion")
        self.assertEqual(d.target, 120.0)        # 현재가 100 위 가장 가까운 mean = VWAP
        self.assertGreater(d.target, 100.0)      # 타겟이 진입가 위(회귀 방향) — 모순 없음

    def test_trend_high_adx_weak_di_downgrades(self):
        # ADX는 높지만(38) DI 스프레드가 약하면(20 < 30) STRONG 아님 → MODERATE
        snap = FakeInd(atr_5m=10.0, plus_di=25.0, minus_di=5.0)  # spread +20
        r = _regime(RegimeType.TREND, adx=38.0, gex_value=-2e9)
        d = decide_bet("BULL", r, snap, self.last_close)
        self.assertEqual(d.logic, "continuation")
        self.assertAlmostEqual(d.target, 110.0 + 1.0 * 10.0, places=4)  # 약한 타겟

    def test_adx_extreme_overrides_weak_di(self):
        # P2: ADX 극단(50≥45)이면 DI 격차 약해도(spread 15<30) STRONG → 풀타겟.
        # 2026-06-05 폭락(ADX 50.7·di_spread<30)이 "약한 지속"으로 강등된 문제 대응.
        snap = FakeInd(atr_5m=10.0, plus_di=22.0, minus_di=7.0)  # spread +15
        r = _regime(RegimeType.TREND, adx=50.0, gex_value=-2e9)
        d = decide_bet("BULL", r, snap, self.last_close)
        self.assertEqual(d.logic, "continuation")
        self.assertAlmostEqual(d.target, 110.0 + 1.5 * 10.0, places=4)  # STRONG 풀타겟

    def test_adx_extreme_but_di_reversed_still_weak(self):
        # ADX 극단이어도 DI가 streak 반대(spread<0)면 WEAK 유지 → 보류.
        snap = FakeInd(atr_5m=10.0, plus_di=8.0, minus_di=40.0)  # BULL인데 -DI 우위
        r = _regime(RegimeType.TREND, adx=50.0, gex_value=-2e9)
        d = decide_bet("BULL", r, snap, self.last_close)
        self.assertEqual(d.bias, "NEUTRAL")
        self.assertEqual(d.logic, "no_edge")


# ───────────────────────────────────────────────────────────
# StreakAlertManager — streak_8 정책 (기존)
# ───────────────────────────────────────────────────────────
class ManagerStreak8Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(
            mode="w", delete=False, suffix=".json", encoding="utf-8"
        )
        self.tmp.close()
        os.remove(self.tmp.name)
        self.manager = StreakAlertManager(
            state_path=self.tmp.name, asset_symbols=["MNQ"]
        )
        self.snap = FakeInd(atr_5m=10.0, vwap=100.0, ema21=99.0, bb_mid=98.0)
        self.regime = _regime(RegimeType.TREND, gex_value=-2e9)
        # 이 클래스는 streak 상태머신을 검증(신선도와 무관). make_df는 고정 과거날짜라
        # 신선도 가드가 모두 억제하므로 가드를 무력화. 신선도는 DataStalenessTests에서 검증.
        import engine.analysis.streak_alert as _sa
        self._orig_stale = _sa.is_data_stale
        _sa.is_data_stale = lambda *a, **k: False

    def tearDown(self):
        import engine.analysis.streak_alert as _sa
        _sa.is_data_stale = self._orig_stale
        try:
            os.remove(self.tmp.name)
        except OSError:
            pass

    def _bars_bull(self, n_closed, last_close=110.0):
        bars = []
        price = 100.0
        for _ in range(n_closed):
            bars.append((price, price + 1.0)); price += 1.0
        bars.append((price, last_close))  # forming
        return make_df(bars)

    def test_first_eight_fires_alert(self):
        df = self._bars_bull(8)
        evt = self.manager.update("MNQ", df, self.regime, self.snap)
        self.assertIsNotNone(evt)
        self.assertEqual(evt["kind"], "streak_8")
        s = _find_event(evt, "streak_8")
        self.assertIsNotNone(s)
        self.assertEqual(s["direction"], "BULL")
        self.assertEqual(s["count"], 8)

    def test_seven_does_not_fire(self):
        df = self._bars_bull(7)
        evt = self.manager.update("MNQ", df, self.regime, self.snap)
        self.assertIsNone(evt)

    def test_nine_after_eight_silent(self):
        evt1 = self.manager.update("MNQ", self._bars_bull(8), self.regime, self.snap)
        self.assertIsNotNone(evt1)
        evt2 = self.manager.update("MNQ", self._bars_bull(9), self.regime, self.snap)
        self.assertIsNone(evt2)
        evt3 = self.manager.update("MNQ", self._bars_bull(10), self.regime, self.snap)
        self.assertIsNone(evt3)

    def test_same_bar_idempotent(self):
        df = self._bars_bull(8)
        evt1 = self.manager.update("MNQ", df, self.regime, self.snap)
        self.assertIsNotNone(evt1)
        evt2 = self.manager.update("MNQ", df, self.regime, self.snap)
        self.assertIsNone(evt2)

    def test_break_fires_broken_alert(self):
        self.manager.update("MNQ", self._bars_bull(8), self.regime, self.snap)
        bars = []
        price = 100.0
        for _ in range(8):
            bars.append((price, price + 1.0)); price += 1.0
        bars.append((price, price - 0.5))  # break
        bars.append((price - 0.5, price - 0.3))  # forming
        df_break = make_df(bars)
        evt = self.manager.update("MNQ", df_break, self.regime, self.snap)
        self.assertIsNotNone(evt)
        broken = _find_event(evt, "streak_broken")
        self.assertIsNotNone(broken)
        self.assertEqual(broken["direction"], "BULL")
        self.assertGreaterEqual(broken["count"], 8)

    def test_realert_after_break_and_new_eight(self):
        self.manager.update("MNQ", self._bars_bull(8), self.regime, self.snap)
        # doji로 break
        bars = []
        price = 100.0
        for _ in range(8):
            bars.append((price, price + 1.0)); price += 1.0
        bars.append((price, price))
        bars.append((price, price + 0.1))
        df_break = make_df(bars)
        evt_break = self.manager.update("MNQ", df_break, self.regime, self.snap)
        self.assertIsNotNone(_find_event(evt_break, "streak_broken"))
        # 새 BEAR 8연속 (총 13봉 — dominance window 20 미충족 → dominance 동시발화 없음)
        bars2 = []
        price = 120.0
        for _ in range(5):
            bars2.append((price, price + 1.0)); price += 1.0
        for _ in range(8):
            bars2.append((price, price - 1.0)); price -= 1.0
        bars2.append((price, price - 0.2))  # forming
        df_new = make_df(bars2)
        evt_new = self.manager.update("MNQ", df_new, self.regime, self.snap)
        self.assertIsNotNone(evt_new)
        s8 = _find_event(evt_new, "streak_8")
        self.assertIsNotNone(s8)
        self.assertEqual(s8["direction"], "BEAR")
        self.assertGreaterEqual(s8["count"], 8)

    def test_bootstrap_does_not_realert(self):
        df8 = self._bars_bull(8)
        self.manager.update("MNQ", df8, self.regime, self.snap)
        manager2 = StreakAlertManager(state_path=self.tmp.name, asset_symbols=["MNQ"])
        self.assertIsNone(manager2.update("MNQ", df8, self.regime, self.snap))
        self.assertIsNone(manager2.update("MNQ", self._bars_bull(9), self.regime, self.snap))

    def test_state_persists_to_disk(self):
        self.manager.update("MNQ", self._bars_bull(8), self.regime, self.snap)
        with open(self.tmp.name, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("MNQ", data)
        self.assertTrue(data["MNQ"]["alerted"])
        self.assertEqual(data["MNQ"]["direction"], "BULL")


# ───────────────────────────────────────────────────────────
# StreakAlertManager — dominance_20 cooldown 정책 (신규)
# ───────────────────────────────────────────────────────────
class ManagerDominanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(
            mode="w", delete=False, suffix=".json", encoding="utf-8"
        )
        self.tmp.close()
        os.remove(self.tmp.name)
        self.manager = StreakAlertManager(
            state_path=self.tmp.name, asset_symbols=["MNQ"]
        )
        self.snap = FakeInd(atr_5m=10.0, vwap=100.0, ema21=99.0, bb_mid=98.0)
        self.regime = _regime(RegimeType.TREND, gex_value=-2e9)
        import engine.analysis.streak_alert as _sa
        self._orig_stale = _sa.is_data_stale
        _sa.is_data_stale = lambda *a, **k: False

    def tearDown(self):
        import engine.analysis.streak_alert as _sa
        _sa.is_data_stale = self._orig_stale
        try:
            os.remove(self.tmp.name)
        except OSError:
            pass

    def _bars_mixed(self, n_bull: int, n_bear_interleave: int = 0, extra_after: int = 0,
                   final_close_offset: float = 0.0):
        """
        n_bull 양봉 + (선택적으로) n_bear_interleave 음봉이 중간에 섞임.
        간단한 시퀀스: 처음 4봉 양 → 1봉 음 → 12 양 → 3 음 같은 패턴 만들 때는 직접 작성.
        여기선 기본: n_bull 양봉 + n_bear_interleave 음봉(끝 직전에 배치) + extra_after 양봉.
        forming은 항상 +0.1.
        """
        bars = []
        price = 100.0
        for _ in range(n_bull):
            bars.append((price, price + 1.0)); price += 1.0
        for _ in range(n_bear_interleave):
            bars.append((price, price - 1.0)); price -= 1.0
        for _ in range(extra_after):
            bars.append((price, price + 1.0)); price += 1.0
        if final_close_offset != 0.0 and bars:
            o, c = bars[-1]
            bars[-1] = (o, c + final_close_offset)
        bars.append((price, price + 0.1))
        return make_df(bars)

    def test_first_dominance_fires(self):
        # 16 양 + 4 음 + forming. window=20, 양봉 16/20 = 80%, net 상승
        df = self._bars_mixed(n_bull=16, n_bear_interleave=4)
        evt = self.manager.update("MNQ", df, self.regime, self.snap)
        self.assertIsNotNone(evt)
        d = _find_event(evt, "dominance_20")
        self.assertIsNotNone(d)
        self.assertEqual(d["direction"], "BULL")
        self.assertEqual(d["count"], 16)
        self.assertEqual(d["total"], 20)
        # decision 포함 확인
        self.assertIn("decision", d)
        self.assertIn(d["decision"]["bias"], ("LONG", "SHORT", "NEUTRAL", "SKIP"))

    def test_15_of_20_does_not_fire(self):
        # 15 양 + 5 음 = 75% → 미충족
        df = self._bars_mixed(n_bull=15, n_bear_interleave=5)
        evt = self.manager.update("MNQ", df, self.regime, self.snap)
        # dominance만 평가 (8연속 streak도 없음)
        if evt is not None:
            self.assertIsNone(_find_event(evt, "dominance_20"))

    def test_80pct_but_net_negative_does_not_fire(self):
        # 16 양 + 4 음, 마지막 closed의 close를 -50 보정해 윈도우 net 음수로 만듦
        df = self._bars_mixed(n_bull=16, n_bear_interleave=4, final_close_offset=-50.0)
        evt = self.manager.update("MNQ", df, self.regime, self.snap)
        if evt is not None:
            self.assertIsNone(_find_event(evt, "dominance_20"))

    def test_cooldown_blocks_then_releases(self):
        # 1) 첫 dominance fire
        df_fire = self._bars_mixed(n_bull=16, n_bear_interleave=4)
        evt1 = self.manager.update("MNQ", df_fire, self.regime, self.snap)
        self.assertIsNotNone(_find_event(evt1, "dominance_20"))

        # 2) 다음 5봉 동안 같은 dominance 유지 — cooldown 미경과 → 침묵
        for i in range(1, 6):
            df_more = self._bars_mixed(n_bull=16 + i, n_bear_interleave=4)
            evt = self.manager.update("MNQ", df_more, self.regime, self.snap)
            # 가능한 부수: 8연속 양봉 streak_8 이벤트는 별개로 fire 가능 (16봉 중 끝쪽 연속 양)
            # 여기서 우리가 보장하는 것은 dominance_20이 침묵이라는 점만
            if evt is not None:
                self.assertIsNone(
                    _find_event(evt, "dominance_20"),
                    f"dominance fired too early at +{i}봉",
                )

        # 3) 10봉 경과 후 (cooldown 종료) → 조건 충족 시 재발화
        df_after = self._bars_mixed(n_bull=16 + 10, n_bear_interleave=4)
        evt2 = self.manager.update("MNQ", df_after, self.regime, self.snap)
        self.assertIsNotNone(evt2)
        d2 = _find_event(evt2, "dominance_20")
        self.assertIsNotNone(d2, "dominance should re-fire after cooldown")

    def test_streak8_and_dominance_combined(self):
        # 4 음봉 먼저 + 그 후 16 양봉 (양봉 16/20 = 80%, 그 중 끝 16개가 연속 → streak도 충족)
        # → 같은 closed bar에 streak_8과 dominance_20이 모두 fire되어야 함
        bars = []
        price = 100.0
        for _ in range(4):
            bars.append((price, price - 1.0)); price -= 1.0
        for _ in range(16):
            bars.append((price, price + 1.0)); price += 1.0
        bars.append((price, price + 0.1))  # forming
        df = make_df(bars)
        evt = self.manager.update("MNQ", df, self.regime, self.snap)
        self.assertIsNotNone(evt)
        self.assertIsNotNone(_find_event(evt, "streak_8"))
        self.assertIsNotNone(_find_event(evt, "dominance_20"))
        # 통합 메시지에 두 섹션이 모두 포함
        self.assertIn("STREAK", evt["message"])
        self.assertIn("DOMINANCE", evt["message"])
        # top kind는 결합 표기
        self.assertIn("streak_8", evt["kind"])
        self.assertIn("dominance_20", evt["kind"])

    def test_dominance_state_persists(self):
        df = self._bars_mixed(n_bull=16, n_bear_interleave=4)
        self.manager.update("MNQ", df, self.regime, self.snap)
        with open(self.tmp.name, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("MNQ", data)
        self.assertEqual(data["MNQ"]["dom_direction"], "BULL")
        self.assertIsNotNone(data["MNQ"]["dom_last_alert_bar_ts"])
        self.assertEqual(data["MNQ"]["dom_count_at_alert"], 16)


# ───────────────────────────────────────────────────────────
# 데이터 신선도(recency) 가드 — 2026-06-17 오탐(지연된 양봉8연속) 진단
# ───────────────────────────────────────────────────────────
class DataStalenessTests(unittest.TestCase):
    def _df_ending(self, end_ts, n=10):
        # n개 양봉, 마지막(형성)봉 ts = end_ts
        bars = [(100.0 + i, 100.5 + i) for i in range(n)]
        return make_df(bars, start=pd.Timestamp(end_ts, tz="UTC")
                       - pd.Timedelta(minutes=5 * (n - 1)))

    def test_fresh_data_not_stale(self):
        now = pd.Timestamp("2026-06-17 09:00", tz="UTC")
        df = self._df_ending("2026-06-17 09:00")  # 형성봉 = 현재 슬롯
        self.assertFalse(is_data_stale(df, now_utc=now))

    def test_one_slot_behind_allowed(self):
        now = pd.Timestamp("2026-06-17 09:04", tz="UTC")
        df = self._df_ending("2026-06-17 08:55")  # 직전 슬롯(신규봉 미배달)
        self.assertFalse(is_data_stale(df, now_utc=now))

    def test_two_slots_behind_is_stale(self):
        # 실제 사건 재현: 18:01 KST(09:01 UTC)에 형성봉이 08:50 → 2슬롯 지연
        now = pd.Timestamp("2026-06-17 09:01", tz="UTC")
        df = self._df_ending("2026-06-17 08:50")
        self.assertTrue(is_data_stale(df, now_utc=now))

    def test_far_stale(self):
        now = pd.Timestamp("2026-06-17 09:30", tz="UTC")
        df = self._df_ending("2026-06-17 08:50")
        self.assertTrue(is_data_stale(df, now_utc=now))

    def test_non_datetime_index_safe(self):
        # 비datetime 인덱스 → 판단 불가 → 억제 안 함(False)
        df = pd.DataFrame({"Open": [1, 2], "High": [1, 2],
                           "Low": [1, 2], "Close": [1, 2]}, index=[0, 1])
        self.assertFalse(is_data_stale(df, now_utc=pd.Timestamp("2026-06-17 09:01", tz="UTC")))

    def test_update_suppresses_when_stale(self):
        """지연 데이터로 8연속이어도 알람이 발화하지 않아야 한다(실제 버그 재현)."""
        tmp = tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".json")
        tmp.close(); os.remove(tmp.name)
        mgr = StreakAlertManager(state_path=tmp.name, asset_symbols=["CL"])
        snap = FakeInd(atr_5m=0.23, vwap=75.0, ema21=75.0, bb_mid=75.0)
        regime = _regime(RegimeType.TREND, gex_value=-4582.0)
        # 양봉 8연속 + 형성봉이 2슬롯 지연
        bars = [(75.0 + i * 0.05, 75.04 + i * 0.05) for i in range(8)]
        bars.append((75.4, 75.4))  # 형성봉
        df = make_df(bars, start=pd.Timestamp("2026-06-17 08:10", tz="UTC"))
        now = pd.Timestamp("2026-06-17 09:01", tz="UTC")  # 형성봉(08:50)보다 2슬롯 뒤
        evt = mgr.update("CL", df, regime, snap, now_utc=now)
        self.assertIsNone(evt, "지연 데이터인데 알람이 발화됨")
        # 같은 데이터가 신선하면(now가 형성봉 직후) 정상 발화
        now_fresh = pd.Timestamp("2026-06-17 08:51", tz="UTC")
        evt2 = mgr.update("CL", df, regime, snap, now_utc=now_fresh)
        self.assertIsNotNone(evt2)
        self.assertEqual(_find_event(evt2, "streak_8")["count"], 8)
        try:
            os.remove(tmp.name)
        except OSError:
            pass


if __name__ == "__main__":
    unittest.main()
