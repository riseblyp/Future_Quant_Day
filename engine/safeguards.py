"""
System safeguards — 돈을 지키는 안전장치 모음.

1. Daily drawdown circuit breaker (일일 최대 손실 차단)
2. Portfolio-level risk (동시 포지션 상관관계 체크)
3. Gap protection (갭 다운/업 방어)
4. Data staleness guard (데이터 노후 시 매매 중단)
5. AI quality monitor (AI 연속 실패 감지)
6. System health reporter (텔레그램 주기 보고)
7. Rollover awareness (선물 만기 경고)
8. Crash-safe persistence (저장 먼저, 실행 나중)
9. Remote status summary (원격 상태 확인)
"""
import logging
import time as time_module
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional

logger = logging.getLogger("Safeguard")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. DAILY DRAWDOWN CIRCUIT BREAKER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class DrawdownBreaker:
    """일일 누적 손실이 한도를 넘으면 금일 매매 완전 중단."""

    def __init__(self, max_daily_loss: float = -200.0):
        self.max_daily_loss = max_daily_loss  # USD, 음수
        self._tripped = False
        self._trip_date: Optional[str] = None

    def check(self, cum_pnl: float, today: str) -> str:
        """Returns empty string if OK, reason string if tripped."""
        # 날짜 바뀌면 리셋
        if self._trip_date != today:
            self._tripped = False
            self._trip_date = today

        if self._tripped:
            return f"CIRCUIT BREAKER: daily loss limit (${self.max_daily_loss}) hit"

        if cum_pnl <= self.max_daily_loss:
            self._tripped = True
            logger.warning("CIRCUIT BREAKER TRIPPED: cum P&L $%.0f <= $%.0f", cum_pnl, self.max_daily_loss)
            return f"CIRCUIT BREAKER: P&L ${cum_pnl:.0f} exceeded limit ${self.max_daily_loss:.0f}"

        return ""

    @property
    def is_tripped(self) -> bool:
        return self._tripped


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. PORTFOLIO RISK CHECK
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def check_portfolio_risk(positions: dict, new_symbol: str, new_side: str,
                         corr_data: dict) -> str:
    """
    새 포지션이 기존 포지션과 상관관계상 위험한지 체크.
    둘 다 같은 방향 + 양의 상관 = 더블 리스크.
    Returns empty string if OK, warning if risky.
    """
    for sym, pos in positions.items():
        if sym == new_symbol or not pos.is_active():
            continue

        existing_side = "LONG" if pos.is_long() else "SHORT"

        # 같은 방향인지 체크
        if existing_side != new_side:
            continue  # 반대 방향이면 헤지 효과, OK

        # 상관관계 체크
        pair_keys = [f"NQ_{sym.replace('MNQ','').replace('CL','CL')}", f"{new_symbol}_CL", "NQ_CL"]
        corrs = corr_data.get("correlations", {})
        for key in pair_keys:
            corr_val = corrs.get(key)
            if corr_val is not None and corr_val > 0.3:
                return (f"Portfolio risk: {sym}({existing_side}) + {new_symbol}({new_side}) "
                        f"same direction with correlation {corr_val:+.2f}")

    return ""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. GAP PROTECTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def check_gap(pos, current_price: float) -> Optional[str]:
    """
    포지션이 있는데 가격이 하드SL 너머에서 시작한 경우 (갭).
    Returns exit action string or None.
    """
    if not pos.is_active():
        return None

    if pos.is_long() and current_price < pos.hard_sl:
        gap_pts = pos.hard_sl - current_price
        logger.warning("GAP DOWN detected: price %.2f below hard SL %.2f (gap: %.2f)",
                       current_price, pos.hard_sl, gap_pts)
        return "EXIT_LONG_GAP"

    if not pos.is_long() and current_price > pos.hard_sl:
        gap_pts = current_price - pos.hard_sl
        logger.warning("GAP UP detected: price %.2f above hard SL %.2f (gap: %.2f)",
                       current_price, pos.hard_sl, gap_pts)
        return "EXIT_SHORT_GAP"

    return None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3.5. HARD TREND FILTER (counter-trend block)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# 일일 변동률 임계값. 자산이 이미 큰 폭으로 한 방향 움직인 상태면 그 반대
# 방향 신규 진입은 기계적으로 차단. AI가 매크로/뉴스 해석을 잘못해 추세
# 반대편에 잡는 사고(2026-05-06 CL -7% 상황에서 LONG 4회 도배)를 막는
# 안전장치. AI 판단 이전에 게이트로 작동.
TREND_FILTER_DAILY_PCT = 0.030  # 3% (default — MNQ/CL)
# 자산별 임계: 골드는 역사적 일일 변동성 ±1-2%라 3% 한도는 무의미 → 1.5%로 타이트.
_TREND_FILTER_PER_ASSET = {"MNQ": 0.030, "CL": 0.030, "GC": 0.015}
# 보유 포지션이 이미 같은 방향이면 진입 자체가 안 들어오므로 게이트는
# 신규 진입에만 적용됨. EXIT 결정엔 영향 없음.

def check_correlation_coherence(
    symbol: str,
    side: str,
    asset_change_pct: float,
    peer_changes: Dict[str, float],
    correlations: Dict[str, float],
    min_asset_move: float = 0.012,
    min_peer_move: float = 0.004,
    min_abs_corr: float = 0.40,
    min_confirms: int = 2,
) -> str:
    """
    상관 regime이 자산 X의 현재 방향을 확증할 때, 반대 방향 신규 진입 차단.

    예) NQ +1.5%, CL -2.5%, NQ_CL=-0.56 → corr regime intact.
        AI가 "stocks 랠리하니 CL LONG" 시도 → 매크로 거스르는 역추세 → BLOCK.

    파라미터:
      asset_change_pct: 우리 자산의 일일 변동률 (-0.07 = -7%)
      peer_changes: {peer_label: change_pct} like {"NQ": +0.015, "DXY": -0.005}
      correlations: corr_regime["correlations"] = {"NQ_CL": -0.56, ...}
      min_asset_move: 자산이 이만큼 움직여야 의미. 미만은 통과.
      min_peer_move: peer가 이만큼 움직여야 confirm 후보로 카운트.
      min_abs_corr: |r| 이만큼 이상이어야 직접 인용.
      min_confirms: 이만큼 peer가 확증해야 차단. 1개로는 노이즈 가능.

    Returns: 차단 사유 문자열, OK면 빈 문자열.
    """
    if abs(asset_change_pct) < min_asset_move or side not in ("LONG", "SHORT"):
        return ""

    # MNQ는 NQ로 매핑 (correlation 키 NQ_* 사용).
    asset_label = "NQ" if symbol in ("MNQ", "NQ") else symbol
    asset_sign = 1 if asset_change_pct > 0 else -1
    proposed_sign = 1 if side == "LONG" else -1

    # 추세 추종 진입이면 통과.
    if asset_sign == proposed_sign:
        return ""

    confirms: List[str] = []
    for peer_label, peer_change in peer_changes.items():
        if peer_label == asset_label or abs(peer_change) < min_peer_move:
            continue
        peer_sign = 1 if peer_change > 0 else -1
        r = correlations.get(f"{asset_label}_{peer_label}")
        if r is None:
            r = correlations.get(f"{peer_label}_{asset_label}")
        if r is None or abs(r) < min_abs_corr:
            continue
        corr_sign = 1 if r > 0 else -1
        # peer 방향 × corr 부호가 asset 방향과 일치 → corr regime이 asset 움직임을 설명함.
        if peer_sign * corr_sign == asset_sign:
            confirms.append(f"{peer_label}{peer_change*100:+.1f}%(r={r:+.2f})")

    if len(confirms) >= min_confirms:
        return (f"Correlation coherence: {symbol} {asset_change_pct*100:+.1f}% "
                f"confirmed by peers [{', '.join(confirms)}] — counter-trend "
                f"{side} fights the regime")
    return ""


def check_trend_filter(symbol: str, side: str, daily_change_pct: float,
                       threshold: Optional[float] = None) -> str:
    """
    자산이 일일 ± 임계 이상 한 방향이면 그 반대 방향 신규 진입 차단.
    threshold 미지정 시 자산별 default 사용 (MNQ/CL 3%, GC 1.5%).
    Returns empty string if OK, reason string if blocked.

    예) CL -7% 일 때 LONG 신청 → blocked.
        MNQ +4% 일 때 SHORT 신청 → blocked.
    """
    if not daily_change_pct or side not in ("LONG", "SHORT"):
        return ""
    if threshold is None:
        threshold = _TREND_FILTER_PER_ASSET.get(symbol, TREND_FILTER_DAILY_PCT)
    if side == "LONG" and daily_change_pct <= -threshold:
        return (f"Trend filter: {symbol} {daily_change_pct*100:+.1f}% today "
                f"(<= -{threshold*100:.0f}%) — counter-trend LONG blocked")
    if side == "SHORT" and daily_change_pct >= threshold:
        return (f"Trend filter: {symbol} {daily_change_pct*100:+.1f}% today "
                f"(>= +{threshold*100:.0f}%) — counter-trend SHORT blocked")
    return ""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. DATA STALENESS GUARD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class DataStalenessGuard:
    """마지막으로 유효한 가격을 받은 시각을 추적."""

    def __init__(self, stale_entry_sec: float = 60, stale_exit_sec: float = 120):
        self.stale_entry_sec = stale_entry_sec    # 이 이상 지연 시 신규 진입 금지
        self.stale_exit_sec = stale_exit_sec      # 이 이상 지연 시 긴급 청산
        self._last_fresh_price: Dict[str, float] = {}  # symbol -> timestamp

    def update(self, symbol: str, ig_price_valid: bool):
        if ig_price_valid:
            self._last_fresh_price[symbol] = time_module.time()

    def check_for_entry(self, symbol: str) -> str:
        last = self._last_fresh_price.get(symbol)
        if last is None:
            return "No fresh price data yet"
        age = time_module.time() - last
        if age > self.stale_entry_sec:
            return f"Data stale ({age:.0f}s > {self.stale_entry_sec}s)"
        return ""

    def should_emergency_exit(self, symbol: str) -> bool:
        last = self._last_fresh_price.get(symbol)
        if last is None:
            return False  # 처음이면 강제 종료하지 않음
        return (time_module.time() - last) > self.stale_exit_sec

    def get_age(self, symbol: str) -> float:
        last = self._last_fresh_price.get(symbol)
        if last is None:
            return 999
        return time_module.time() - last


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. AI QUALITY MONITOR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class AIQualityMonitor:
    """
    AI 판단 품질을 추적. 연속 실패 시 최소 신뢰도를 올림.

    Phase 4 수정 (2026-04-28): 페널티 catch-22 해소.
      - 04-25 수정 후 04-27 GAP 손실로 페널티 0.15 발동 → min_conf 0.85
      - 페널티 발동되면 거래가 거의 안 일어남 → 회복 불가
      - 새로운 회복 메커니즘:
        * record_trade마다 last_record_time 갱신
        * confidence_penalty 호출 시점에 시간 기반 decay 계산
        * 마지막 거래로부터 N시간 경과하면 페널티 점진 감소
    """

    DECAY_HALFLIFE_HOURS = 24   # 24시간마다 페널티가 절반으로 감소
    DECAY_START_HOURS = 8       # 마지막 거래 후 8시간까지는 decay 없음
    PENALTY_FLOOR = 0.0

    def __init__(self, lookback: int = 5, bad_threshold: int = 4):
        self.lookback = lookback
        self.bad_threshold = bad_threshold
        self._results: List[float] = []
        self._raw_penalty: float = 0.0
        self._last_record_time: float = 0.0

    def record_trade(self, pnl: float):
        self._results.append(pnl)
        if len(self._results) > self.lookback * 2:
            self._results = self._results[-self.lookback * 2:]
        self._last_record_time = time_module.time()

        recent = self._results[-self.lookback:]
        losses = sum(1 for r in recent if r < 0)

        if losses >= self.bad_threshold:
            self._raw_penalty = 0.15
            logger.warning("AI QUALITY WARNING: %d/%d recent trades were losses. "
                          "Confidence penalty +15%%", losses, len(recent))
        elif losses >= self.bad_threshold - 1:
            self._raw_penalty = 0.08
        else:
            self._raw_penalty = 0.0

    @property
    def confidence_penalty(self) -> float:
        """현재 적용되는 페널티. raw에 시간 decay 적용."""
        if self._raw_penalty <= self.PENALTY_FLOOR:
            return self.PENALTY_FLOOR
        if self._last_record_time <= 0:
            return self._raw_penalty
        elapsed_h = (time_module.time() - self._last_record_time) / 3600.0
        if elapsed_h <= self.DECAY_START_HOURS:
            return self._raw_penalty
        # 8시간 이후부터 24시간 반감기로 감쇠
        decay_h = elapsed_h - self.DECAY_START_HOURS
        factor = 0.5 ** (decay_h / self.DECAY_HALFLIFE_HOURS)
        decayed = self._raw_penalty * factor
        return max(self.PENALTY_FLOOR, round(decayed, 4))

    @property
    def is_degraded(self) -> bool:
        return self.confidence_penalty > 0

    def get_status(self) -> str:
        recent = self._results[-self.lookback:] if self._results else []
        if not recent:
            return "no trades yet"
        wins = sum(1 for r in recent if r > 0)
        losses = sum(1 for r in recent if r < 0)
        cur = self.confidence_penalty
        raw = self._raw_penalty
        decay_note = f" (raw {raw:.0%}, decayed)" if cur < raw else ""
        return (f"recent {self.lookback}: {wins}W/{losses}L "
                f"penalty:{cur:.1%}{decay_note}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 6 & 9. SYSTEM HEALTH REPORTER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class HealthReporter:
    """시스템 건강 상태를 주기적으로 텔레그램에 보고.

    본장(NYSE CORE)에서는 1시간, 그 외 세션(프리/애프터/야간/주말)에서는 3시간 간격.
    알람(트레이드 알림)과 시각적으로 구분되도록 비본장 시간엔 빈도를 낮춘다.
    """

    def __init__(self, report_interval_sec: int = 3600,
                 off_interval_sec: int | None = None):
        self.report_interval = report_interval_sec  # 본장 기본 1시간
        self.off_interval = off_interval_sec if off_interval_sec is not None else report_interval_sec * 3
        self._last_report: float = 0
        self._start_time: float = time_module.time()

    def should_report(self, is_core_session: bool = True) -> bool:
        interval = self.report_interval if is_core_session else self.off_interval
        return (time_module.time() - self._last_report) > interval

    def mark_reported(self):
        self._last_report = time_module.time()

    def build_report(self, positions: dict, ai_usage: dict, ai_quality: str,
                     data_ages: Dict[str, float], drawdown_tripped: bool,
                     narrative: str, cum_pnl_by_asset: Dict[str, float]) -> str:
        """텔레그램 상태 보고 메시지 생성. 사용자 대면이므로 KST 시각 표시."""
        uptime_sec = time_module.time() - self._start_time
        uptime_h = uptime_sec / 3600
        import pytz
        _kst_now = datetime.now(pytz.timezone("Asia/Seoul")).strftime("%m-%d %H:%M KST")

        # 포지션
        pos_lines = []
        for sym, pos in positions.items():
            if pos.is_active():
                side = "LONG" if pos.is_long() else "SHORT"
                pos_lines.append(f"  {sym}: {side}@{pos.entry:.1f} TP:{pos.tp:.1f} SL:{pos.soft_sl:.1f}")
            else:
                pos_lines.append(f"  {sym}: flat")
        pos_str = "\n".join(pos_lines)

        # P&L
        pnl_lines = []
        for sym, pnl in cum_pnl_by_asset.items():
            tag = f"+${pnl:.0f}" if pnl >= 0 else f"-${abs(pnl):.0f}"
            pnl_lines.append(f"  {sym}: {tag}")
        pnl_str = "\n".join(pnl_lines) if pnl_lines else "  no trades"

        # Data freshness
        data_lines = []
        for sym, age in data_ages.items():
            status = "FRESH" if age < 30 else "STALE" if age < 120 else "DEAD"
            data_lines.append(f"  {sym}: {age:.0f}s ({status})")
        data_str = "\n".join(data_lines)

        # AI usage
        ai_str = (f"  calls: {ai_usage.get('calls', 0)}, "
                  f"fallback: {ai_usage.get('fallback_calls', 0)}, "
                  f"in: {ai_usage.get('input', 0):,} tok")

        circuit = "TRIPPED!" if drawdown_tripped else "OK"

        return (
            f"<b>System Status Report</b>\n"
            f"🕒 {_kst_now} | Uptime: {uptime_h:.1f}h\n"
            f"━━━━━━━━━━━━━━━\n"
            f"<b>Positions:</b>\n{pos_str}\n"
            f"<b>Day P&L:</b>\n{pnl_str}\n"
            f"<b>Circuit Breaker:</b> {circuit}\n"
            f"<b>Data:</b>\n{data_str}\n"
            f"<b>AI:</b>\n{ai_str}\n"
            f"  quality: {ai_quality}\n"
            f"<b>Narrative:</b> {narrative}\n"
            f"━━━━━━━━━━━━━━━"
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 7. ROLLOVER AWARENESS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def check_rollover_risk(today: date) -> str:
    """
    CME 선물 분기 만기 주간 체크 (3,6,9,12월 셋째 금요일).
    만기 2일 전부터 경고.
    """
    # 분기 만기월: 3,6,9,12
    expiry_months = {3, 6, 9, 12}
    m = today.month
    if m not in expiry_months:
        return ""

    # 셋째 금요일 계산
    first_day = date(today.year, m, 1)
    # 첫 금요일 찾기
    days_until_friday = (4 - first_day.weekday()) % 7
    first_friday = first_day + timedelta(days=days_until_friday)
    third_friday = first_friday + timedelta(weeks=2)

    days_until = (third_friday - today).days

    if days_until < 0:
        return ""  # 이미 지남
    if days_until <= 2:
        return f"ROLLOVER WARNING: futures expiry in {days_until} days ({third_friday}). Consider closing positions."
    if days_until <= 5:
        return f"Rollover week: expiry on {third_friday} ({days_until} days)"

    return ""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 10. DYNAMIC SCAN INTERVAL — 뉴스 강도+변동성 반영
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def dynamic_scan_interval(now_et_time, has_active_position: bool,
                          market_session: str, cme_session: str = "OPEN",
                          breaking_count: int = 0, vix: float = 0,
                          is_weekend: bool = False,
                          trading_blocked: bool = False) -> int:
    """
    다중 요소 동적 스캔 간격.

    trading_blocked: 일일 한도 도달, circuit breaker 등으로 거래 불가 시
    → 포지션 없으면 장시간 대기 (다음 거래 기회까지 토큰 절약)
    """
    from datetime import time

    # 주말: 6시간마다, 속보 시 10분
    # 단, 일요일 17:00 ET 이후(CME 개장 1시간 전)부터는 10분으로 전환
    if is_weekend:
        h = now_et_time.hour
        if h >= 17:  # CME 개장 준비 (일요일 저녁)
            return 600 if breaking_count == 0 else 120
        return 21600 if breaking_count == 0 else 600

    # CME 휴장: 2시간마다, 속보 시 5분
    if cme_session != "OPEN":
        return 7200 if breaking_count == 0 else 300

    # 거래 불가 + 포지션 없음: 매우 느리게 (거래 안 되니 토큰 절약)
    if trading_blocked and not has_active_position:
        return 3600 if breaking_count == 0 else 600

    # 뉴스 폭주: 최우선 (그래도 예전 10초→20초로 완화)
    if breaking_count >= 3:
        return 20

    h, m = now_et_time.hour, now_et_time.minute

    # Phase 5: 전체 base를 ~2x로. 기존 실속없는 수천 건 스캔을 절반으로 줄이고,
    # 절감된 토큰을 daily_plan + shadow + narrative에 재배분.
    if h == 9 and m >= 30:          base = 30
    elif 10 <= h < 11:              base = 40
    elif h == 11 and m < 30:        base = 50
    elif (h == 11 and m >= 30) or h == 12: base = 90
    elif 13 <= h < 15:              base = 50
    elif h == 15 and m >= 30:       base = 30
    elif 4 <= h < 9:                base = 120
    elif 16 <= h < 20:              base = 120
    else:                           base = 180

    # 포지션 보유 중엔 여전히 밀접 관찰, 단 과도한 polling 방지로 0.5→0.6
    pos_mult = 0.6 if has_active_position else 1.0

    if breaking_count >= 2:     news_mult = 0.5
    elif breaking_count >= 1:   news_mult = 0.7
    else:                       news_mult = 1.0

    if vix > 30:                vol_mult = 0.7
    elif vix > 25:              vol_mult = 0.85
    elif vix < 13:              vol_mult = 1.3
    else:                       vol_mult = 1.0

    result = int(base * pos_mult * news_mult * vol_mult)
    # 최소 15초(속보 시), 최대 600초. 기존 8초→15초로 상향해 과도 호출 방지.
    return max(15, min(result, 600))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 11. INDICATOR HEALTH MONITOR — VIX 건전성 등 지표 신뢰도
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class IndicatorHealthMonitor:
    """
    지표 자체가 망가질 수 있다. VIX가 실제 변동성을 반영하지 못하는 시기,
    거래량 데이터가 0으로 오는 시기 등.

    핵심: VIX와 실현 변동성(ATR)을 교차 검증.
    정상: VIX=20이면 NQ 일간 ATR도 약 1% 수준
    비정상: VIX=15인데 NQ가 매일 3%씩 움직임 = VIX가 거짓말
    """

    def __init__(self):
        self._vix_health: str = "OK"  # OK, SUSPECT, BROKEN
        self._vix_health_reason: str = ""
        self._volume_health: Dict[str, str] = {}

    def check_vix_health(self, vix: Optional[float], realized_vol_pct: float,
                         atr_daily_pct: float) -> dict:
        """
        VIX vs 실현 변동성 비교.

        vix: 현재 VIX 값
        realized_vol_pct: 최근 5일 NQ 일간 변동폭의 표준편차 (연율화 전)
        atr_daily_pct: 최근 ATR / 가격 (%)
        """
        if vix is None or vix <= 0:
            self._vix_health = "UNAVAILABLE"
            self._vix_health_reason = "VIX data unavailable"
            return {"health": "UNAVAILABLE", "reason": self._vix_health_reason, "trust": 0.5}

        # VIX는 연율화 변동성(%). 일간으로 환산: VIX / sqrt(252)
        implied_daily_vol = vix / (252 ** 0.5)  # VIX 20 → 일간 ~1.26%

        # 실현 변동성과 비교
        # 선물은 prepost 포함 ATR이 장중만의 ATR보다 크므로 관대한 임계치 사용
        ratio = atr_daily_pct / implied_daily_vol if implied_daily_vol > 0 else 1.0

        if 0.3 <= ratio <= 4.0:
            # 선물 ATR은 야간 세션 포함으로 VIX 대비 2-3배가 정상 범위
            self._vix_health = "OK"
            self._vix_health_reason = f"VIX({vix:.1f}) vs realized({atr_daily_pct:.2f}%), ratio={ratio:.1f}"
            trust = 1.0
        elif 0.15 <= ratio < 0.3 or 4.0 < ratio <= 6.0:
            self._vix_health = "SUSPECT"
            self._vix_health_reason = (f"VIX({vix:.1f}) vs realized({atr_daily_pct:.2f}%) "
                                        f"divergence ratio={ratio:.1f}")
            trust = 0.6
            logger.warning("VIX HEALTH SUSPECT: %s", self._vix_health_reason)
        else:
            self._vix_health = "BROKEN"
            self._vix_health_reason = (f"VIX({vix:.1f}) DISCONNECTED from reality "
                                        f"(realized={atr_daily_pct:.2f}%, ratio={ratio:.1f})")
            trust = 0.3
            logger.warning("VIX HEALTH BROKEN: %s", self._vix_health_reason)

        return {"health": self._vix_health, "reason": self._vix_health_reason, "trust": trust}

    def check_volume_health(self, symbol: str, volumes: list) -> str:
        """거래량 데이터 건전성. 0이 너무 많으면 의심."""
        if not volumes or len(volumes) < 10:
            return "OK"
        zero_ratio = sum(1 for v in volumes[-20:] if v == 0) / min(len(volumes), 20)
        if zero_ratio > 0.5:
            self._volume_health[symbol] = "BROKEN"
            return "BROKEN"
        elif zero_ratio > 0.2:
            self._volume_health[symbol] = "SUSPECT"
            return "SUSPECT"
        self._volume_health[symbol] = "OK"
        return "OK"

    def format_for_ai(self) -> str:
        parts = [f"VIX_health:{self._vix_health}"]
        if self._vix_health != "OK":
            parts.append(f"({self._vix_health_reason[:50]})")
        for sym, h in self._volume_health.items():
            if h != "OK":
                parts.append(f"vol_{sym}:{h}")
        return " ".join(parts)

    @property
    def vix_trust(self) -> float:
        """VIX 신뢰도 0-1. regime에서 VIX 가중치에 사용."""
        return {"OK": 1.0, "SUSPECT": 0.6, "BROKEN": 0.3, "UNAVAILABLE": 0.5}.get(
            self._vix_health, 0.5)
