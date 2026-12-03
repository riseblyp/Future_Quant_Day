"""
Shadow Trade Tracker — 체결되지 않은 AI 판단을 사후 평가.

문제 배경:
  시스템은 하루 수백 번 AI에게 "진입할지" 묻고 99%+ WAIT 응답을 받음.
  하지만 WAIT가 옳았는지(시장 조용함) 틀렸는지(큰 움직임 놓침) 평가할
  메커니즘이 없어서 AI의 관망 성향이 교정될 피드백 고리가 부재.

동작:
  1. Tier 2 AI 호출 시점마다 (symbol, price, action, confidence) 기록
  2. EVAL_AFTER_SEC(기본 30분) 경과 후 실현 이동과 비교
  3. 분류:
     - CORRECT_WAIT : WAIT + |이동| < QUIET_THRESHOLD
     - MISSED_LONG  : WAIT + 이동 > +MOVE_THRESHOLD
     - MISSED_SHORT : WAIT + 이동 < -MOVE_THRESHOLD
     - GOOD_ENTRY   : LONG/SHORT + 방향 일치 & |이동| > MOVE_THRESHOLD
     - WRONG_ENTRY  : LONG/SHORT + 방향 어긋남
     - NEUTRAL_ENTRY: LONG/SHORT + 조용함
  4. 24h 집계를 AI 프롬프트에 주입 → "당신의 WAIT 65%는 맞았고 20%는 큰 움직임
     놓침" 같은 자기 교정용 피드백

자산별 threshold:
  MNQ: 0.2% (quiet), 0.4% (move)
  CL : 0.3% (quiet), 0.7% (move)
"""
import datetime as _dt
import json
import logging
import os
import threading
import time as time_module
from collections import Counter, deque
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional

from engine.observability import current_trace_id, log_event

try:
    from zoneinfo import ZoneInfo
    _ET_TZ = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover
    _ET_TZ = None

logger = logging.getLogger("Shadow")

EVAL_AFTER_SEC = 30 * 60      # 30분 후 평가
MAX_PENDING_SEC = 90 * 60      # 90분 넘으면 버림 (자산 가격 받지 못한 경우)
MAX_HISTORY = 500              # 디스크/메모리 최대 기록

# 자산별 임계값 (%)
THRESHOLDS = {
    "MNQ": {"quiet": 0.2, "move": 0.4},
    "CL":  {"quiet": 0.3, "move": 0.7},
    "DEFAULT": {"quiet": 0.25, "move": 0.5},
}

# ── 맥락별 confidence 보정(calibration) 설정 (2026-06-12) ──
# 진단: AI conf는 거의 일정(~72%)이라 무의미한데, 맥락별 실제 방향승률은 34~59%로
# 크게 갈림. 봇 자신의 shadow 실적으로 (자산×방향×세션) 보정맵을 만들어, 진입 허들을
# AI의 거짓 확신이 아니라 그 맥락의 실제 실적에 묶는다(차단 아닌 연속 조정).
CALIB_WINDOW_DAYS = 30        # 보정 표본 롤링 창
CALIB_PSEUDO = 25.0           # 베이지안 수축 강도(가상 표본수) — 표본 적으면 prior로
CALIB_REFRESH_SEC = 1800      # 보정맵 재계산 주기(파일 재독 비용 절감)
CALIB_MIN_N = 15              # 게이트 조정에 필요한 최소 버킷 표본
CAL_REF_HIT = 0.50            # 방향 베팅 손익분기(이 이상이면 보너스, 미만이면 패널티)
CAL_SCALE = 0.6              # (ref-hit)→허들조정 환산 계수
CAL_MAX_PEN = 0.10            # 허들 상향 최대(+10%)
CAL_MAX_BONUS = 0.05          # 허들 하향 최대(−5%)


def et_session(hour: int) -> str:
    """ET 시각(시) → 세션 버킷. liquidity-grab 연구의 시간대 구분과 동일."""
    if hour >= 19 or hour < 2:
        return "ASIA"
    if hour < 7:
        return "LONDON"
    if hour < 9:
        return "NYPRE"
    if hour < 12:
        return "NYAM"
    if hour < 16:
        return "NYPM"
    return "OFF"


def _epoch_to_et_hour(ts: float) -> int:
    if _ET_TZ is not None:
        return _dt.datetime.fromtimestamp(ts, _ET_TZ).hour
    return int((_dt.datetime.utcfromtimestamp(ts).hour - 4) % 24)  # EDT 폴백


@dataclass
class PendingVerdict:
    ts: float
    symbol: str
    price_at_call: float
    action: str          # WAIT / LONG / SHORT / EXIT
    confidence: float    # float로 통일 (AI가 68.3, 74.8 등 출력)
    tier: int            # 1 or 2
    reason: str          # 짧은 요약 (로그·디버그용)
    trace_id: str = ""   # 이 판단을 낳은 trace (intent → outcome 추적용)


@dataclass
class ResolvedVerdict:
    ts: float
    symbol: str
    price_at_call: float
    price_after: float
    move_pct: float      # (price_after - price_at_call) / price_at_call * 100
    action: str
    confidence: float
    tier: int
    verdict_type: str    # CORRECT_WAIT / MISSED_LONG / ... etc
    reason: str
    trace_id: str = ""   # 판단 시점의 trace id — 로그/트레이스의 의도와 결과를 연결


class ShadowTracker:
    def __init__(self, memory_root: str):
        self.path = os.path.join(memory_root, "shadow_trades.jsonl")
        self.lock = threading.Lock()
        self._pending: List[PendingVerdict] = []
        self._recent: deque = deque(maxlen=MAX_HISTORY)  # resolved 기록
        self._latest_prices: Dict[str, float] = {}
        # 보정맵 캐시: (sym,dir,session)->[n,hits,sumfav], (sym,dir)->prior, global
        self._calib: Dict[tuple, list] = {}
        self._calib_sd: Dict[tuple, list] = {}
        self._calib_global = (0.45, 0)
        self._calib_at = 0.0
        self._load_recent()

    # ── persistence ─────────────────────────────────────────
    def _load_recent(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                        self._recent.append(d)
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            logger.warning("shadow_trades load failed: %s", e)

    def _append_resolved(self, r: ResolvedVerdict):
        self._recent.append(asdict(r))
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(r), separators=(",", ":")) + "\n")
        except Exception as e:
            logger.warning("shadow_trades save failed: %s", e)

    # ── public API ──────────────────────────────────────────
    def update_price(self, symbol: str, price: float):
        """Tick 반영. 각 스캔마다 core.py에서 호출."""
        if price and price > 0:
            self._latest_prices[symbol] = price

    def record_verdict(self, symbol: str, price: float, action: str,
                       confidence: int, tier: int, reason: str = ""):
        """Tier 2(또는 Tier 1 with action) AI 응답 후 호출."""
        if not price or price <= 0:
            return
        # 액션이 EXIT이거나 None이면 스킵 (WAIT/LONG/SHORT만 평가 대상)
        if action not in ("WAIT", "LONG", "SHORT"):
            return
        with self.lock:
            try:
                conf_f = float(confidence)
            except (TypeError, ValueError):
                conf_f = 0.0
            self._pending.append(PendingVerdict(
                ts=time_module.time(), symbol=symbol,
                price_at_call=float(price), action=action,
                confidence=round(conf_f, 2), tier=int(tier),
                reason=(reason or "")[:80],
                trace_id=current_trace_id(),
            ))

    def resolve_due(self):
        """30분 경과한 pending을 평가해서 _recent로 이동."""
        now = time_module.time()
        still_pending: List[PendingVerdict] = []
        resolved_count = 0
        with self.lock:
            for p in self._pending:
                age = now - p.ts
                if age < EVAL_AFTER_SEC:
                    still_pending.append(p)
                    continue
                if age > MAX_PENDING_SEC:
                    continue  # 포기
                cur = self._latest_prices.get(p.symbol)
                if not cur or cur <= 0:
                    # 아직 가격 없음 → keep pending short while
                    still_pending.append(p)
                    continue
                move_pct = (cur - p.price_at_call) / p.price_at_call * 100.0
                vtype = self._classify(p.symbol, p.action, move_pct)
                r = ResolvedVerdict(
                    ts=p.ts, symbol=p.symbol,
                    price_at_call=p.price_at_call, price_after=cur,
                    move_pct=round(move_pct, 3),
                    action=p.action, confidence=p.confidence, tier=p.tier,
                    verdict_type=vtype, reason=p.reason,
                    trace_id=p.trace_id,
                )
                self._append_resolved(r)
                log_event(logger, "decision_outcome", symbol=p.symbol, action=p.action,
                          confidence=p.confidence, tier=p.tier, verdict=vtype,
                          move_pct=round(move_pct, 3), decision_trace_id=p.trace_id)
                resolved_count += 1
            self._pending = still_pending
        if resolved_count:
            logger.info("Shadow: resolved %d verdicts, pending=%d",
                        resolved_count, len(still_pending))

    @staticmethod
    def _classify(symbol: str, action: str, move_pct: float) -> str:
        # "#" 접미 태그(예: MNQ#EDGE)는 베이스 자산 임계를 그대로 사용 →
        # edge shadow와 AI 판정이 동일 기준으로 분류되어 apples-to-apples A/B.
        base = symbol.split("#", 1)[0]
        th = THRESHOLDS.get(base, THRESHOLDS["DEFAULT"])
        abs_mv = abs(move_pct)
        if action == "WAIT":
            if abs_mv < th["quiet"]:
                return "CORRECT_WAIT"
            if abs_mv < th["move"]:
                return "SMALL_MOVE_MISSED"
            return "MISSED_LONG" if move_pct > 0 else "MISSED_SHORT"
        # LONG / SHORT
        expected = 1 if action == "LONG" else -1
        aligned = (move_pct * expected) > 0
        if abs_mv < th["quiet"]:
            return "NEUTRAL_ENTRY"
        if aligned and abs_mv >= th["move"]:
            return "GOOD_ENTRY"
        if aligned:
            return "WEAK_ENTRY"
        return "WRONG_ENTRY"

    # ── aggregation for AI ──────────────────────────────────
    def summary_24h(self, symbol: Optional[str] = None) -> Dict:
        """지난 24h shadow verdicts 집계. symbol 지정 시 해당 자산만."""
        cutoff = time_module.time() - 24 * 3600
        recent = [r for r in self._recent if r.get("ts", 0) >= cutoff]
        if symbol:
            recent = [r for r in recent if r.get("symbol") == symbol]
        total = len(recent)
        if total == 0:
            return {"total": 0, "summary": ""}
        types = Counter(r.get("verdict_type", "?") for r in recent)
        wait_total = sum(1 for r in recent if r.get("action") == "WAIT")
        wait_correct = types.get("CORRECT_WAIT", 0)
        wait_missed = types.get("MISSED_LONG", 0) + types.get("MISSED_SHORT", 0)
        entry_total = sum(1 for r in recent if r.get("action") in ("LONG", "SHORT"))
        entry_good = types.get("GOOD_ENTRY", 0)
        entry_wrong = types.get("WRONG_ENTRY", 0)

        parts = [f"24h:{total}"]
        if wait_total > 0:
            wc_pct = wait_correct / wait_total * 100
            wm_pct = wait_missed / wait_total * 100
            parts.append(f"WAIT {wait_total}(correct:{wc_pct:.0f}% missed:{wm_pct:.0f}%)")
        if entry_total > 0:
            ge_pct = entry_good / entry_total * 100
            we_pct = entry_wrong / entry_total * 100
            parts.append(f"ENTRY {entry_total}(good:{ge_pct:.0f}% wrong:{we_pct:.0f}%)")

        return {
            "total": total,
            "wait_total": wait_total,
            "wait_correct": wait_correct,
            "wait_missed": wait_missed,
            "entry_total": entry_total,
            "entry_good": entry_good,
            "entry_wrong": entry_wrong,
            "types": dict(types),
            "summary": " ".join(parts),
        }

    def compute_machine_grade(self, trades_today: List[dict],
                              symbol: Optional[str] = None) -> Dict:
        """
        엔진이 자체 계산하는 기계 등급. AI self_grade와 병기하여 저장.

        AI가 "0거래=A"로 자가채점하는 루프를 깨는 데 목적. 오늘의 trade 리스트와
        shadow 24h 요약을 대조해 다음 기준으로 등급을 매김:

          A: GOOD_ENTRY가 있고, WRONG_ENTRY 적고, 큰 놓침 드문 경우
          B: 거래 소수지만 놓친 큰 움직임도 드문 경우(=실제로 방향성 없는 날)
          C: 놓친 큰 움직임 다수(>=5) 또는 entry_rate < 0.5%
          D: 놓친 큰 움직임 10+건
          F: 완전 under-trading (수백 스캔에 진입 0건 + 놓친 움직임 수십건)
        """
        s = self.summary_24h(symbol)
        total = s.get("total", 0)
        if total < 20:
            return {"grade": "N/A", "reason": "insufficient shadow data",
                    "missed_big": 0, "missed_small": 0}

        missed_big = s.get("wait_missed", 0)
        missed_small = s.get("types", {}).get("SMALL_MOVE_MISSED", 0)
        entry_total = s.get("entry_total", 0)
        entry_good = s.get("entry_good", 0)
        entry_wrong = s.get("entry_wrong", 0)
        trade_count = len(trades_today)
        real_wins = sum(1 for t in trades_today
                        if t.get("pnl", 0) > 0 and "EXIT" in t.get("action", ""))
        real_losses = sum(1 for t in trades_today
                          if t.get("pnl", 0) < 0 and "EXIT" in t.get("action", ""))

        # 실제 체결 성과 우선 반영 — 체결이 있으면 P&L 중심.
        if real_wins + real_losses >= 2:
            if real_wins >= real_losses and real_wins >= 2 and entry_wrong <= 1:
                return {"grade": "A", "reason": "체결 실적 양호, 기회 포착",
                        "missed_big": missed_big, "missed_small": missed_small}
            if real_wins >= real_losses:
                return {"grade": "B", "reason": "체결 기록 중립·약간 긍정",
                        "missed_big": missed_big, "missed_small": missed_small}
            return {"grade": "C", "reason": "체결 손실 우위",
                    "missed_big": missed_big, "missed_small": missed_small}

        # 체결이 거의 없음 — 시장이 조용했는지, 기회를 놓쳤는지로 판단.
        if missed_big >= 10:
            return {"grade": "F", "reason": f"{missed_big}개 큰 움직임 놓침(진입 {trade_count}건)",
                    "missed_big": missed_big, "missed_small": missed_small}
        if missed_big >= 5 or (trade_count == 0 and missed_big >= 3):
            return {"grade": "D", "reason": f"놓친 큰 움직임 {missed_big}건 / 진입 {trade_count}",
                    "missed_big": missed_big, "missed_small": missed_small}
        if missed_big >= 2:
            return {"grade": "C", "reason": f"놓친 기회 {missed_big}건",
                    "missed_big": missed_big, "missed_small": missed_small}
        # 진입 없고 놓친 것도 없음 = 실제로 방향성 없던 날
        return {"grade": "B", "reason": "방향성 부재(관망 합리적)",
                "missed_big": missed_big, "missed_small": missed_small}

    def compute_wait_discount(self, symbol: Optional[str] = None) -> float:
        """
        관망 패널티를 min_conf 허들 할인으로 환산.

        텍스트 힌트 ("too cautious") 만으로는 AI가 행동 바꾸지 않음 — 실제
        entry gate의 허들을 낮춰서 "놓친 기회가 많다 → 동일 conf에서도 진입"
        되도록 수치화한다.

        Returns: 0.00 ~ 0.10 (0% ~ 10% 허들 감소)

        기준: 24h 창에서 (MISSED_LONG + MISSED_SHORT + 0.5 * SMALL_MOVE_MISSED) / WAIT_total
          - ≥ 30% : 0.08 할인 (매우 심각한 under-trading)
          - ≥ 20% : 0.05 할인
          - ≥ 10% : 0.03 할인
          - < 10% : 0.0

        샘플 < 30이면 0 반환 (데이터 불충분).
        """
        s = self.summary_24h(symbol)
        if s.get("total", 0) < 30 or s.get("wait_total", 0) < 20:
            return 0.0
        types = s.get("types", {})
        small_missed = types.get("SMALL_MOVE_MISSED", 0)
        big_missed = s.get("wait_missed", 0)
        opp_cost_rate = (big_missed + 0.5 * small_missed) / s["wait_total"] * 100.0
        if opp_cost_rate >= 30:
            return 0.08
        if opp_cost_rate >= 20:
            return 0.05
        if opp_cost_rate >= 10:
            return 0.03
        return 0.0

    # ── 맥락별 confidence 보정 (calibration) ────────────────
    def _refresh_calibration(self, force: bool = False):
        """shadow 파일에서 최근 CALIB_WINDOW_DAYS 진입(LONG/SHORT) 판정을 읽어
        (자산×방향×세션) 버킷별 방향승률·기대이동을 집계. 30분마다만 재계산."""
        now = time_module.time()
        if not force and self._calib and (now - self._calib_at) < CALIB_REFRESH_SEC:
            return
        cutoff = now - CALIB_WINDOW_DAYS * 86400
        buckets: Dict[tuple, list] = {}
        sd: Dict[tuple, list] = {}
        g = [0, 0, 0.0]
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        act = r.get("action")
                        if act not in ("LONG", "SHORT"):
                            continue
                        if r.get("ts", 0) < cutoff:
                            continue
                        mv = r.get("move_pct")
                        if mv is None:
                            continue
                        fav = mv if act == "LONG" else -mv
                        hit = 1 if fav > 0 else 0
                        sym = r.get("symbol", "?")
                        sess = et_session(_epoch_to_et_hour(r["ts"]))
                        for store, key in ((buckets, (sym, act, sess)), (sd, (sym, act))):
                            b = store.setdefault(key, [0, 0, 0.0])
                            b[0] += 1; b[1] += hit; b[2] += fav
                        g[0] += 1; g[1] += hit; g[2] += fav
            except Exception as e:  # pragma: no cover
                logger.warning("calibration refresh failed: %s", e)
        self._calib = buckets
        self._calib_sd = sd
        self._calib_global = (g[1] / g[0] if g[0] else 0.45, g[0])
        self._calib_at = now

    def get_calibration(self, symbol: str, direction: str, et_hour: int) -> dict:
        """현재 맥락의 보정 통계. shrunk=표본부족 시 prior로 수축한 방향승률."""
        self._refresh_calibration()
        sess = et_session(et_hour)
        g_hit = self._calib_global[0]
        sdv = self._calib_sd.get((symbol, direction))
        prior = (sdv[1] / sdv[0]) if sdv and sdv[0] > 0 else g_hit
        b = self._calib.get((symbol, direction, sess))
        n = b[0] if b else 0
        raw = (b[1] / b[0]) if n > 0 else None
        exp_move = (b[2] / b[0]) if n > 0 else None
        shrunk = ((b[1] + CALIB_PSEUDO * prior) / (b[0] + CALIB_PSEUDO)) if b else prior
        return {"n": n, "raw": raw, "shrunk": shrunk, "exp_move": exp_move,
                "prior": prior, "session": sess}

    def calibration_adjust(self, symbol: str, direction: str, et_hour: int) -> float:
        """진입 허들(min_conf) 가산 항. 맥락 실적이 손익분기 미만이면 +(상향),
        초과면 −(하향). 연속값·클램프 → 강한 셋업은 여전히 통과(차단 아님).
        표본 < CALIB_MIN_N이면 0(데이터 불충분)."""
        if direction not in ("LONG", "SHORT"):
            return 0.0
        c = self.get_calibration(symbol, direction, et_hour)
        if c["n"] < CALIB_MIN_N:
            return 0.0
        adj = (CAL_REF_HIT - c["shrunk"]) * CAL_SCALE
        return max(-CAL_MAX_BONUS, min(CAL_MAX_PEN, adj))

    def format_calibration_for_ai(self, symbol: str, et_hour: int) -> str:
        """프롬프트용: 현재 맥락에서 자산의 양방향 실제 적중률을 구체적으로 제시."""
        self._refresh_calibration()
        sess = et_session(et_hour)
        out = []
        for d in ("LONG", "SHORT"):
            b = self._calib.get((symbol, d, sess))
            if b and b[0] >= 8:
                out.append(f"{d} {b[1]/b[0]*100:.0f}%(n={b[0]}, move{b[2]/b[0]:+.2f}%)")
        if not out:
            return ""
        return (f"calib[{symbol} {sess}]: " + " ".join(out)
                + " — 이 맥락에서 너의 30분 방향 적중률(과거 실적). 너는 보통 conf~72%를 "
                  "일정하게 매기지만 실제 결과는 맥락마다 크게 다르다. 진입하려면 이 기록을 "
                  "이길 구체적 근거를 대라('이번엔 다르다'는 불충분).")

    def format_for_ai(self, symbol: Optional[str] = None) -> str:
        """AI 프롬프트 삽입용 한 줄 요약. 의사결정에 쓸 수 있는 수준의 정보."""
        s = self.summary_24h(symbol)
        if s["total"] < 5:
            return ""
        sym_tag = f"[{symbol}]" if symbol else "[all]"
        hint = ""
        # 실질적 교훈 힌트:
        # 기존 missed_rate(MISSED_LONG+SHORT만)는 24h에 5.7% 수준으로 threshold 30% 미발동.
        # 하지만 진입은 0.1%밖에 안 되는 극단적 under-trading 상황이었음.
        # SMALL_MOVE_MISSED를 0.5 weight로 포함 + threshold 15%로 완화.
        types = s.get("types", {})
        small_missed = types.get("SMALL_MOVE_MISSED", 0)
        if s["wait_total"] >= 10:
            opp_cost_rate = (s["wait_missed"] + 0.5 * small_missed) / s["wait_total"] * 100
            # 추가 지표: 전체 verdict 중 실제 진입 비율
            entry_rate = s["entry_total"] / s["total"] * 100 if s["total"] > 0 else 0
            if entry_rate < 1 and opp_cost_rate > 10:
                hint = (f" hint: you entered only {entry_rate:.1f}% of {s['total']} chances "
                        f"while {opp_cost_rate:.0f}% had moves — you are MUCH too cautious")
            elif opp_cost_rate > 20:
                hint = " hint: too cautious, raise conviction on clear setups"
            elif s["wait_missed"] >= 3 and (s["wait_missed"] / s["wait_total"]) > 0.05:
                hint = f" hint: missed {s['wait_missed']} big moves in 24h"
            elif opp_cost_rate < 5 and s["wait_total"] >= 20:
                hint = " hint: WAITs well-calibrated"
        if s["entry_total"] >= 3:
            wrong_rate = (s["entry_wrong"] / s["entry_total"]) * 100
            if wrong_rate > 50:
                hint = " hint: entries often wrong-way — tighten criteria"
        return f"shadow_24h {sym_tag} {s['summary']}{hint}"
