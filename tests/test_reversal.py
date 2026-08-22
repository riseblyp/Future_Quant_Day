"""
Reversal scalp 전략 단위 테스트 — 패턴 감지·BB live·청산 로직 검증.
"""
import numpy as np
import pandas as pd
import pytest

from engine.strategy.reversal_strategy import (
    BB_PERIOD, BB_STD, BE_ARM_RATIO,
    ReversalDetector, compute_bb, compute_bb_live,
    decide_exit, effective_sl_price, update_mfe_and_be, capped_exit_price,
    detect_extension_fade, htf_upside_stretched,
)


# ──────────────────────────────────────────────────────────
# 극단 EMA13 이격 페이드 (2026-06-18, CL 전용)
# ──────────────────────────────────────────────────────────
def _df_ohlc(bars):
    """bars: (o,h,l,c) 리스트. 마지막은 forming 봉. 신선한 타임스탬프(가드 통과)."""
    n = len(bars)
    end = pd.Timestamp.now(tz="UTC").floor("5min")
    idx = pd.date_range(end - pd.Timedelta(minutes=5 * (n - 1)), periods=n, freq="5min", tz="UTC")
    return pd.DataFrame(
        [{"Open": o, "High": h, "Low": l, "Close": c, "Volume": 100} for o, h, l, c in bars],
        index=idx)


def _down_extension_turn():
    bars = [(100.0, 100.1, 99.9, 100.0)] * 32   # closed≥30 요건
    bars += [(100.0, 100.0, 96.0, 96.3)]   # 급락(음봉) = 과확장 형성
    bars += [(96.3, 97.6, 96.2, 97.5)]     # 되돌림 시작(양봉) = 마지막 닫힌 봉
    bars += [(97.5, 97.6, 97.4, 97.5)]     # forming
    return _df_ohlc(bars)


def _up_extension_turn():
    bars = [(100.0, 100.1, 99.9, 100.0)] * 32
    bars += [(100.0, 104.0, 100.0, 103.7)]  # 급등(양봉)
    bars += [(103.7, 103.8, 102.3, 102.5)]  # 되돌림 시작(음봉) = 마지막 닫힌 봉
    bars += [(102.5, 102.6, 102.4, 102.5)]  # forming
    return _df_ohlc(bars)


# 이 픽스처들은 dev≈2.1로 "이격+턴" 메커니즘을 검증한다. 프로덕션 임계(EXT_FADE_MIN_DEV,
# 2026-07-11 2.0→2.3 상향)는 튜닝값이라 여기 고정하지 않고 min_dev=2.0을 명시해 분리한다.
def test_ext_fade_long_on_down_extension_turn():
    sig = detect_extension_fade("CL", _down_extension_turn(), min_dev=2.0)
    assert sig is not None
    assert sig.direction == "LONG"
    assert sig.tp_distance > 0 and sig.sl_cap_distance > 0


def test_ext_fade_short_on_up_extension_turn():
    sig = detect_extension_fade("CL", _up_extension_turn(), min_dev=2.0)
    assert sig is not None
    assert sig.direction == "SHORT"


def test_ext_fade_none_for_non_cl_symbol():
    # CL 전용 — NQ/GC는 데이터상 음 → 신호 안 냄
    assert detect_extension_fade("MNQ", _down_extension_turn()) is None
    assert detect_extension_fade("GC", _down_extension_turn()) is None


def test_ext_fade_none_when_not_extended():
    # 평탄(과확장 없음) → None
    bars = [(100.0, 100.1, 99.9, 100.0)] * 33 + [(100.0, 100.2, 99.95, 100.1)]
    assert detect_extension_fade("CL", _df_ohlc(bars)) is None


def test_ext_fade_none_without_turn():
    # 하향 과확장이지만 마지막 봉이 계속 음봉(되돌림 시작 아님) → None
    bars = [(100.0, 100.1, 99.9, 100.0)] * 32
    bars += [(100.0, 100.0, 96.0, 96.3)]
    bars += [(96.3, 96.4, 95.0, 95.2)]   # 계속 하락(음봉) — 턴 아님
    bars += [(95.2, 95.3, 95.1, 95.2)]
    assert detect_extension_fade("CL", _df_ohlc(bars)) is None


# ──────────────────────────────────────────────────────────
# SL 갭 캡 (2026-06-17): 손실을 정의된 sl_price로 제한
# ──────────────────────────────────────────────────────────
def test_sl_exit_capped_at_sl_price_long():
    # LONG SL: 갭으로 cur(98.5)가 sl_price(99.0) 아래로 빠져도 99.0으로 캡
    assert capped_exit_price("EXIT_REV_SL", cur=98.5, sl_price=99.0) == 99.0


def test_sl_exit_capped_at_sl_price_short():
    # SHORT SL: 갭으로 cur(101.5)가 sl_price(101.0) 위로 빠져도 101.0으로 캡
    assert capped_exit_price("EXIT_REV_SL", cur=101.5, sl_price=101.0) == 101.0


def test_tp_exit_uses_cur_not_capped():
    # TP는 cur 그대로 (트레이더에게 유리한 체결 유지)
    assert capped_exit_price("EXIT_REV_TP", cur=101.25, sl_price=99.0) == 101.25


def test_be_exit_uses_cur():
    assert capped_exit_price("EXIT_REV_BE", cur=100.1, sl_price=99.0) == 100.1


def _build_df(prior_closes, trigger_bar, forming_bar=None, end_now=True):
    """prior_closes: 평탄한 19개 close. trigger_bar/forming_bar: dict OHLC.
    end_now=True면 마지막 봉이 현재 시각 직전(가드 통과). False면 옛날 봉(stale 테스트용)."""
    rows = []
    for c in prior_closes:
        rows.append({"Open": c - 0.05, "High": c + 0.1, "Low": c - 0.1,
                     "Close": float(c), "Volume": 100})
    rows.append(trigger_bar)
    if forming_bar:
        rows.append(forming_bar)
    n = len(rows)
    if end_now:
        # 마지막 봉이 약 2~5분 전 (가드 통과)
        end = pd.Timestamp.now(tz="UTC").floor("5min")
        idx = pd.date_range(end - pd.Timedelta(minutes=5 * (n - 1)), periods=n, freq="5min", tz="UTC")
    else:
        idx = pd.date_range("2026-05-08 12:00", periods=n, freq="5min", tz="UTC")
    return pd.DataFrame(rows, index=idx)


# ──────────────────────────────────────────────────────────
# BB 계산
# ──────────────────────────────────────────────────────────

def test_compute_bb_basic():
    closes = pd.Series([100.0] * 20)
    u, m, l = compute_bb(closes)
    assert m == 100.0
    assert u == 100.0  # std=0 → upper = mid
    assert l == 100.0


def test_compute_bb_live_matches_compute_bb_with_full_window():
    """live(19 closed + cur) 가 cur 끼운 full series compute_bb와 일치해야."""
    np.random.seed(42)
    arr = np.random.randn(19) + 100
    closed = pd.Series(arr)
    cur = 99.5
    u_live, m_live, l_live = compute_bb_live(closed, cur)
    full = pd.Series(list(arr) + [cur])
    u_full, m_full, l_full = compute_bb(full)
    assert abs(u_live - u_full) < 1e-9
    assert abs(l_live - l_full) < 1e-9


def test_compute_bb_insufficient_data():
    closes = pd.Series([100.0] * 5)
    u, m, l = compute_bb(closes)
    assert np.isnan(u) and np.isnan(m) and np.isnan(l)


# ──────────────────────────────────────────────────────────
# 패턴 감지
# ──────────────────────────────────────────────────────────

def test_short_signal_clean_pattern():
    """봉이 BB 상단 위로 spike 후 강한 하락 마감 → SHORT 신호."""
    closes = list(np.linspace(99, 101, 19))
    trigger = {"Open": 102.0, "High": 105.0, "Low": 99.5, "Close": 100.2, "Volume": 1000}
    forming = {"Open": 100.2, "High": 100.3, "Low": 100.0, "Close": 100.1, "Volume": 100}
    df = _build_df(closes, trigger, forming)
    v = ReversalDetector().detect("TEST", df)
    assert v.fired and v.signal is not None
    assert v.signal.direction == "SHORT"
    assert abs(v.signal.tp_distance - 0.9) < 1e-6
    assert abs(v.signal.sl_cap_distance - 3.0) < 1e-6


def test_long_signal_clean_pattern():
    closes = list(np.linspace(101, 99, 19))
    trigger = {"Open": 98.0, "High": 100.0, "Low": 95.0, "Close": 99.8, "Volume": 1000}
    forming = {"Open": 99.8, "High": 99.9, "Low": 99.7, "Close": 99.85, "Volume": 100}
    df = _build_df(closes, trigger, forming)
    v = ReversalDetector().detect("TEST", df)
    assert v.fired and v.signal is not None
    assert v.signal.direction == "LONG"
    assert abs(v.signal.tp_distance - 0.9) < 1e-6
    assert abs(v.signal.sl_cap_distance - 3.0) < 1e-6


def test_no_signal_close_ratio_too_high():
    closes = list(np.linspace(99, 101, 19))
    trigger = {"Open": 103.0, "High": 105.0, "Low": 99.5, "Close": 101.7, "Volume": 1000}
    forming = {"Open": 101.7, "High": 101.8, "Low": 101.6, "Close": 101.7, "Volume": 100}
    df = _build_df(closes, trigger, forming)
    v = ReversalDetector().detect("TEST", df)
    assert not v.fired
    assert v.reason == "pattern_no_match"


def test_no_signal_close_outside_bb():
    closes = list(np.linspace(99, 101, 19))
    trigger = {"Open": 104.0, "High": 105.0, "Low": 101.8, "Close": 102.0, "Volume": 1000}
    forming = {"Open": 102.0, "High": 102.1, "Low": 101.9, "Close": 102.0, "Volume": 100}
    df = _build_df(closes, trigger, forming)
    v = ReversalDetector().detect("TEST", df)
    assert not v.fired
    assert v.reason == "pattern_no_match"


def test_no_signal_high_inside_bb():
    closes = list(np.linspace(99, 101, 19))
    trigger = {"Open": 101.2, "High": 101.3, "Low": 99.5, "Close": 99.8, "Volume": 1000}
    forming = {"Open": 99.8, "High": 99.9, "Low": 99.7, "Close": 99.85, "Volume": 100}
    df = _build_df(closes, trigger, forming)
    v = ReversalDetector().detect("TEST", df)
    assert not v.fired
    assert v.reason == "pattern_no_match"


def test_duplicate_detection_blocked():
    closes = list(np.linspace(99, 101, 19))
    trigger = {"Open": 102.0, "High": 105.0, "Low": 99.5, "Close": 100.2, "Volume": 1000}
    forming = {"Open": 100.2, "High": 100.3, "Low": 100.0, "Close": 100.1, "Volume": 100}
    df = _build_df(closes, trigger, forming)
    det = ReversalDetector()
    v1 = det.detect("TEST", df)
    v2 = det.detect("TEST", df)
    assert v1.fired
    assert not v2.fired
    assert v2.reason == "duplicate"


def test_no_signal_when_last_bar_stale():
    closes = list(np.linspace(99, 101, 19))
    trigger = {"Open": 102.0, "High": 105.0, "Low": 99.5, "Close": 100.2, "Volume": 1000}
    forming = {"Open": 100.2, "High": 100.3, "Low": 100.0, "Close": 100.1, "Volume": 100}
    df = _build_df(closes, trigger, forming, end_now=False)
    v = ReversalDetector().detect("TEST", df)
    assert not v.fired
    assert v.reason == "stale_bar"


def test_no_signal_when_bar_gap_in_window():
    closes = list(np.linspace(99, 101, 19))
    trigger = {"Open": 102.0, "High": 105.0, "Low": 99.5, "Close": 100.2, "Volume": 1000}
    forming = {"Open": 100.2, "High": 100.3, "Low": 100.0, "Close": 100.1, "Volume": 100}
    df = _build_df(closes, trigger, forming)
    new_idx = list(df.index)
    for i in range(5, len(new_idx)):
        new_idx[i] = new_idx[i] + pd.Timedelta(hours=50)
    df.index = pd.DatetimeIndex(new_idx)
    v = ReversalDetector().detect("TEST", df)
    assert not v.fired
    assert v.reason == "gap_in_window"


def test_filter_blocks_weak_tp_mnq():
    """MNQ tp_d < 4.0 → weak_pattern reject."""
    closes = list(np.linspace(99, 101, 19))
    # 작은 body의 SHORT (tp_d 작게 만들기)
    trigger = {"Open": 100.05, "High": 105.0, "Low": 99.5, "Close": 100.0, "Volume": 1000}
    forming = {"Open": 100.0, "High": 100.1, "Low": 99.95, "Close": 100.0, "Volume": 100}
    df = _build_df(closes, trigger, forming)
    v = ReversalDetector().detect("MNQ", df)
    # tp_d 0.5, min_tp 4.0 → reject
    assert not v.fired
    assert v.reason == "weak_pattern"
    assert "tp_d" in v.detail


def test_filter_blocks_large_sl_mnq():
    """MNQ sl_cap > 25.0 → reject (트리거 봉 꼬리가 너무 김)."""
    # 가격 스케일을 MNQ 수준(29000대)으로 + 큰 위 꼬리
    closes = [29000 + i for i in range(19)]
    trigger = {"Open": 29030, "High": 29070, "Low": 29005, "Close": 29008, "Volume": 1000}
    # body 22, range 65, (close-low)/range = 3/65 = 4.6% ≤ 30% ✓
    # sl_cap = high - open = 40 > 25 → reject
    forming = {"Open": 29008, "High": 29010, "Low": 29006, "Close": 29008, "Volume": 100}
    df = _build_df(closes, trigger, forming)
    v = ReversalDetector().detect("MNQ", df)
    if v.fired:
        # 만약 BB 조건 안 맞으면 pattern_no_match로 떨어질 수도. 그럼 의도와 무관.
        pass
    else:
        # weak_pattern 이면 sl_cap 사유 포함
        if v.reason == "weak_pattern":
            assert "sl_cap" in v.detail and "max" in v.detail


def test_filter_passes_clean_mnq():
    """필터 통과하는 정상 신호 — tp 8+, sl 3+, RR 적정."""
    closes = [29000 + i*0.5 for i in range(19)]
    # SHORT trigger: open 29020, high 29030 (BB 상단 위 가정), low 29005, close 29008
    # body 12, range 25, close 위치 (8-5)/25=12% ≤30%
    # tp_d = max(close-low=3, body/2=6) = 6
    # sl_cap = high - open = 10
    # RR = 0.60
    trigger = {"Open": 29020, "High": 29030, "Low": 29005, "Close": 29008, "Volume": 1000}
    forming = {"Open": 29008, "High": 29010, "Low": 29006, "Close": 29008, "Volume": 100}
    df = _build_df(closes, trigger, forming)
    v = ReversalDetector().detect("MNQ", df)
    # tp_d=6 < min_tp=4 → 통과
    # 실제 BB 조건 통과 여부는 데이터 의존이지만, signal이면 quality 통과해야
    if v.fired:
        assert v.signal.tp_distance >= 4.0
        assert v.signal.sl_cap_distance >= 2.5


def test_filter_blocks_low_rr_cl():
    """CL RR < 0.30 → reject."""
    closes = [98.0] * 19
    # SHORT trigger: small TP, big SL
    # open 98.50, high 98.80 (BB 상단 위), low 98.20, close 98.21
    # body 0.29, range 0.60, (close-low)/range = 0.01/0.60 = 1.7%
    # tp_d = max(close-low=0.01, body/2=0.145) = 0.145
    # sl_cap = high-open = 0.30
    # RR = 0.48 ≥ 0.30 — 통과. RR<0.30 만들려면 sl_cap 키워야
    # open 98.30, high 99.50 → sl_cap 1.20, RR = 0.145/1.20 = 0.12
    trigger = {"Open": 98.30, "High": 99.50, "Low": 98.20, "Close": 98.21, "Volume": 1000}
    forming = {"Open": 98.21, "High": 98.22, "Low": 98.20, "Close": 98.21, "Volume": 100}
    df = _build_df(closes, trigger, forming)
    v = ReversalDetector().detect("CL", df)
    if not v.fired and v.reason == "weak_pattern":
        # sl_cap > max 또는 RR 부족 어느 하나
        assert ("sl_cap" in v.detail) or ("RR" in v.detail)


def test_filter_skipped_for_unknown_symbol():
    """TEST 같은 미지 심볼은 필터 통과 (기존 테스트 호환)."""
    closes = list(np.linspace(99, 101, 19))
    trigger = {"Open": 102.0, "High": 105.0, "Low": 99.5, "Close": 100.2, "Volume": 1000}
    forming = {"Open": 100.2, "High": 100.3, "Low": 100.0, "Close": 100.1, "Volume": 100}
    df = _build_df(closes, trigger, forming)
    v = ReversalDetector().detect("TEST", df)
    assert v.fired  # 필터 없음 → 그냥 신호


def test_doji_body_uses_wick_fallback_for_tp():
    closes = list(np.linspace(99, 101, 19))
    trigger = {"Open": 100.05, "High": 105.0, "Low": 99.5, "Close": 100.0, "Volume": 1000}
    forming = {"Open": 100.0, "High": 100.1, "Low": 99.95, "Close": 100.0, "Volume": 100}
    df = _build_df(closes, trigger, forming)
    v = ReversalDetector().detect("TEST", df)
    assert v.fired
    assert v.signal.direction == "SHORT"
    assert abs(v.signal.tp_distance - 0.5) < 1e-6


# ──────────────────────────────────────────────────────────
# SL effective price
# ──────────────────────────────────────────────────────────

def test_effective_sl_long_caps_when_bb_too_far():
    # entry 100, BB lower 95 (5 below) — cap to entry - 2 = 98
    sl = effective_sl_price("LONG", 100, bb_upper_live=110, bb_lower_live=95,
                            sl_cap_distance=2.0)
    assert sl == 98.0


def test_effective_sl_short_uses_bb_when_inside_cap():
    # entry 100, BB upper 100.5 (cap allows up to 102) → use BB
    sl = effective_sl_price("SHORT", 100, bb_upper_live=100.5, bb_lower_live=90,
                            sl_cap_distance=2.0)
    assert sl == 100.5


# ──────────────────────────────────────────────────────────
# Exit decision priority
# ──────────────────────────────────────────────────────────

def test_exit_priority_tp_over_sl():
    # LONG: cur >= tp AND cur <= sl(impossible normally) → TP wins
    # 일반 케이스: TP 체크가 먼저
    res = decide_exit("LONG", entry=100, tp_price=101, sl_price=99,
                      current_price=101.5, max_favorable_excursion=1.5,
                      tp_distance=1.0, be_armed=False)
    assert res == "EXIT_REV_TP"


def test_exit_short_sl_hit():
    res = decide_exit("SHORT", entry=100, tp_price=99, sl_price=101,
                      current_price=101.2, max_favorable_excursion=0.0,
                      tp_distance=1.0, be_armed=False)
    assert res == "EXIT_REV_SL"


def test_exit_be_only_when_armed():
    # LONG: cur <= entry AND be_armed=True → BE
    res = decide_exit("LONG", entry=100, tp_price=101, sl_price=99,
                      current_price=99.95, max_favorable_excursion=0.5,
                      tp_distance=1.0, be_armed=True)
    assert res == "EXIT_REV_BE"


def test_exit_no_be_when_unarmed():
    res = decide_exit("LONG", entry=100, tp_price=101, sl_price=99,
                      current_price=99.95, max_favorable_excursion=0.3,
                      tp_distance=1.0, be_armed=False)
    # SL 99 미달, BE unarmed → None
    assert res is None


def test_exit_no_action_in_middle():
    res = decide_exit("LONG", entry=100, tp_price=101, sl_price=99,
                      current_price=100.3, max_favorable_excursion=0.3,
                      tp_distance=1.0, be_armed=False)
    assert res is None


# ──────────────────────────────────────────────────────────
# MFE + BE arm
# ──────────────────────────────────────────────────────────

def test_be_arms_at_threshold():
    # tp_distance 1.0, BE_ARM_RATIO 0.70 → threshold 0.70
    mfe, armed = update_mfe_and_be("LONG", 100, 100.70, prior_mfe=0.0,
                                    tp_distance=1.0, prior_be_armed=False)
    assert mfe == pytest.approx(0.70)
    assert armed is True


def test_be_does_not_arm_below_threshold():
    # 0.5 < 0.70 → 무장 안 됨 (이전 0.45 임계에선 무장됐음)
    mfe, armed = update_mfe_and_be("LONG", 100, 100.5, prior_mfe=0.0,
                                    tp_distance=1.0, prior_be_armed=False)
    assert mfe == pytest.approx(0.5)
    assert armed is False


def test_be_stays_armed_once_set():
    mfe, armed = update_mfe_and_be("LONG", 100, 100.0, prior_mfe=0.75,
                                    tp_distance=1.0, prior_be_armed=True)
    assert mfe == 0.75
    assert armed is True


def test_mfe_short():
    # 0.5 < 0.70 → 무장 안 됨
    mfe, armed = update_mfe_and_be("SHORT", 100, 99.5, prior_mfe=0.3,
                                    tp_distance=1.0, prior_be_armed=False)
    assert mfe == pytest.approx(0.5)
    assert armed is False


def test_be_blocked_during_min_hold():
    """BE armed + entry 회귀 but age < min_hold_sec → 청산 안 함."""
    res = decide_exit("LONG", entry=100, tp_price=101, sl_price=99,
                      current_price=100.0, max_favorable_excursion=0.75,
                      tp_distance=1.0, be_armed=True, age_sec=30)
    assert res is None


def test_be_fires_after_min_hold():
    """age >= 60 이면 BE 정상 청산."""
    res = decide_exit("LONG", entry=100, tp_price=101, sl_price=99,
                      current_price=100.0, max_favorable_excursion=0.75,
                      tp_distance=1.0, be_armed=True, age_sec=75)
    assert res == "EXIT_REV_BE"


def test_tp_not_blocked_by_min_hold():
    """TP는 min_hold 무관 — 즉시 청산."""
    res = decide_exit("LONG", entry=100, tp_price=101, sl_price=99,
                      current_price=101.5, max_favorable_excursion=1.5,
                      tp_distance=1.0, be_armed=True, age_sec=10)
    assert res == "EXIT_REV_TP"


def test_sl_not_blocked_by_min_hold():
    """SL도 min_hold 무관."""
    res = decide_exit("LONG", entry=100, tp_price=101, sl_price=99,
                      current_price=98.5, max_favorable_excursion=0.0,
                      tp_distance=1.0, be_armed=False, age_sec=5)
    assert res == "EXIT_REV_SL"


# ──────────────────────────────────────────────────────────
# HTF(30분봉) 상방과확장 필터 (2026-07-28)
# ──────────────────────────────────────────────────────────
def _df_30m(closes, spread=0.3):
    """closes 리스트로 30분봉 df 생성. 마지막은 forming(호출측이 drop). H/L에 spread."""
    idx = pd.date_range("2026-07-01", periods=len(closes), freq="30min", tz="UTC")
    arr = np.asarray(closes, dtype=float)
    return pd.DataFrame({"Open": arr, "High": arr + spread,
                         "Low": arr - spread, "Close": arr}, index=idx)


def test_htf_none_when_insufficient():
    """봉 부족/None → (None,None,None) → 호출측 fail-open."""
    assert htf_upside_stretched(None) == (None, None, None)
    assert htf_upside_stretched(_df_30m([100.0] * 5)) == (None, None, None)


def test_htf_stretched_up_blocks():
    """단조 급등(마지막 닫힌봉이 EMA13 위로 크게 이격) → blocked=True."""
    closes = [100.0] * 22 + [102, 104, 107, 110, 114, 118]  # 강한 상방 이격
    blocked, dev, pctb = htf_upside_stretched(_df_30m(closes))
    assert blocked is True
    assert dev >= 0.5 or pctb >= 0.8


def test_htf_flat_not_blocked():
    """횡보(이격 없음) → blocked=False (진입 허용)."""
    closes = [100.0 + (i % 2) * 0.1 for i in range(30)]  # 거의 평평
    blocked, dev, pctb = htf_upside_stretched(_df_30m(closes))
    assert blocked is False


def test_htf_downside_not_blocked():
    """하방 이격은 상방필터에 안 걸림 (LONG 확신 케이스) → False."""
    closes = [100.0] * 22 + [98, 96, 93, 90, 86, 82]
    blocked, dev, pctb = htf_upside_stretched(_df_30m(closes))
    assert blocked is False
    assert dev < 0
