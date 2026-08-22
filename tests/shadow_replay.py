"""
shadow_trades.jsonl을 새 min_conf 공식으로 다시 돌려서, 새 로직이라면
몇 건의 기회를 잡았을지 추정한다.

기존 로직:
  - min_conf = (0.70 + ai_pen + bias_pen - plan_bonus) * 100
  - plan 게이트 통과 전제. dead 플래그로 대부분 BLOCKED
  - T1 직접 진입 ai_conf >= 80

신 로직:
  - min_conf = clamp(0.55, 0.85, 0.70 + ai_pen + bias_pen - plan_bonus - wait_disc) * 100
  - plan depleted fallback
  - T1 직접 진입 ai_conf >= 75

이 스크립트는 shadow 기록의 record_verdict 시점에 min_conf를 다시 계산해서,
"AI가 제안한 conf가 신 min_conf를 통과했을 것인가" 를 집계한다.

실제 체결이나 plan 매칭까지는 시뮬하지 않음 — 허들 체크만.
"""
import json
import os
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SHADOW_PATH = os.path.join(ROOT, "memory_store", "shadow_trades.jsonl")


def load_shadow():
    rows = []
    with open(SHADOW_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def compute_wait_discount_rolling(wait_total, missed_big, small_missed):
    """core.py에 포팅된 공식 그대로."""
    if wait_total < 20:
        return 0.0
    opp_cost_rate = (missed_big + 0.5 * small_missed) / wait_total * 100.0
    if opp_cost_rate >= 30:
        return 0.08
    if opp_cost_rate >= 20:
        return 0.05
    if opp_cost_rate >= 10:
        return 0.03
    return 0.0


def replay():
    rows = load_shadow()
    rows.sort(key=lambda r: r.get("ts", 0))

    # 각 시점마다 직전 24h 창으로 wait_discount 계산하려면 너무 무거움.
    # 대신 전체 기간의 평균 wait_discount를 근사값으로 사용.
    total = len(rows)
    wait_total = sum(1 for r in rows if r.get("action") == "WAIT")
    types = Counter(r.get("verdict_type", "?") for r in rows)
    missed_big = types.get("MISSED_LONG", 0) + types.get("MISSED_SHORT", 0)
    small_missed = types.get("SMALL_MOVE_MISSED", 0)
    wait_disc_avg = compute_wait_discount_rolling(wait_total, missed_big, small_missed)

    print(f"=== Shadow replay over {total} records ===")
    print(f"WAIT: {wait_total}, MISSED_BIG: {missed_big}, SMALL_MOVE: {small_missed}")
    print(f"Estimated wait_discount (24h rolling avg): {wait_disc_avg:.2%}")
    print()

    # 실제 진입 후보로 올라간 케이스만 필터
    candidates = [r for r in rows if r.get("action") in ("LONG", "SHORT")]
    print(f"LONG/SHORT candidates: {len(candidates)}")
    if not candidates:
        return

    # 기존 min_conf: 0.70 + 평균 bias_pen 추정 + 0 ai_pen - 0 bonus
    # 신 min_conf:  위 - wait_disc (상한 0.85 하한 0.55)
    # bias_pen 추정: CL SHORT만 HIGH 10%(구), 7%(신) 기타 0 가정
    def bias_pen_legacy(sym, action):
        if sym == "CL" and action == "SHORT":
            return 0.10
        return 0.0

    def bias_pen_new(sym, action):
        if sym == "CL" and action == "SHORT":
            return 0.07
        return 0.0

    passed_old = 0
    passed_new = 0
    passed_new_with_plan_bonus = 0
    verdict_breakdown_old = Counter()
    verdict_breakdown_new = Counter()

    for r in candidates:
        sym = r.get("symbol", "?")
        act = r.get("action", "?")
        conf = float(r.get("confidence", 0))

        old_min = (0.70 + bias_pen_legacy(sym, act)) * 100
        new_raw = 0.70 + bias_pen_new(sym, act) - wait_disc_avg
        new_min = max(0.55, min(0.85, new_raw)) * 100

        # plan primary 보너스까지 포함된 케이스(진입이 실제로 성사됐을 시나리오)
        new_raw_primary = new_raw - 0.08
        new_min_primary = max(0.55, min(0.85, new_raw_primary)) * 100

        if conf >= old_min:
            passed_old += 1
            verdict_breakdown_old[r.get("verdict_type", "?")] += 1
        if conf >= new_min:
            passed_new += 1
            verdict_breakdown_new[r.get("verdict_type", "?")] += 1
        if conf >= new_min_primary:
            passed_new_with_plan_bonus += 1

    print(f"conf passing OLD min_conf (no plan bonus): {passed_old}")
    print(f"conf passing NEW min_conf (no plan bonus): {passed_new}")
    print(f"conf passing NEW min_conf (with primary plan bonus): {passed_new_with_plan_bonus}")
    print()
    print("Verdict breakdown for candidates that would pass NEW hurdle:")
    for k, v in verdict_breakdown_new.most_common():
        print(f"  {k}: {v}")
    print()

    # 'action 있는 상태'로 proposal 올라간 비율 — 관망 bias가 완화되면 더 많은
    # LONG/SHORT가 나올 것. 지금은 과거 분포만 볼 뿐이지만 참고로 기록.
    print("NOTE: 이 replay는 허들만 평가한다. 플랜 게이트·BLOCKED·ai_pen 등은 "
          "포함 안 됨. 실제 체결 수는 plan 게이트 fallback 유무가 관건.")


if __name__ == "__main__":
    replay()
