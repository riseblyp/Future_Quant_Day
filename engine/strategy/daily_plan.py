"""
Daily Plan Engine — 장전 1회 AI가 오늘의 거래 플랜을 작성하고, 장중에는
그 플랜 안에서만 진입. 매 스캔 제로베이스 판단을 멈추고 '계획 → 실행'
구조로 전환.

흐름:
  1. 장전(09:00 ET 전후) 1회: AI가 오늘의 bias/key_levels/scenarios를 작성 →
     memory_store/daily_plan/YYYY-MM-DD.json 저장
  2. 장중 매 Tier 2 진입 판단: AI 제안이 플랜의 어떤 scenario와 매칭되는지 확인
     - 매칭 시: 허용 (보너스 confidence +5%)
     - 미매칭 시: 거절 (플랜과 무관한 즉흥 진입 차단)
     - bias가 NEUTRAL이고 scenarios 없음: 플랜 미가동 (fallback 기존 로직)
  3. 2시간마다: 플랜 vs 실제 진행 평가, narrative 근본적으로 깨졌으면 플랜 갱신
  4. 장 마감: 플랜-실행 alignment를 daily_compress에 포함

플랜 구조:
{
  "date": "2026-04-23",
  "created_at": "...",
  "assets": {
    "CL": {
      "bias": "LONG" | "SHORT" | "NEUTRAL",
      "bias_reason": "...",
      "key_levels": {"support": 84.5, "resistance": 87.8, ...},
      "scenarios": [
        {
          "id": "S1",
          "trigger": "CL breaks above 87.8 with vol > 1.5x",
          "direction": "LONG",
          "target": 89.5,
          "invalidation": 87.2,
          "priority": "primary" | "secondary"
        },
        ...
      ],
      "avoid_conditions": ["mid-range chop 85-87", "VIX > 25"],
      "max_trades_today": 3
    }
  }
}
"""
import json
import logging
import os
import time as time_module
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

logger = logging.getLogger("DailyPlan")


@dataclass
class PlanMatchResult:
    matched: bool
    scenario_id: Optional[str]
    scenario_direction: Optional[str]
    is_primary: bool
    match_reason: str


class DailyPlanStore:
    def __init__(self, memory_root: str):
        self.dir = os.path.join(memory_root, "daily_plan")
        os.makedirs(self.dir, exist_ok=True)

    def path_for(self, date_str: str) -> str:
        return os.path.join(self.dir, f"{date_str}.json")

    def load(self, date_str: str) -> Optional[dict]:
        p = self.path_for(date_str)
        if not os.path.exists(p):
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("daily_plan load failed: %s", e)
            return None

    def save(self, date_str: str, plan: dict):
        try:
            with open(self.path_for(date_str), "w", encoding="utf-8") as f:
                json.dump(plan, f, indent=2, ensure_ascii=False)
            logger.info("daily_plan saved: %s", date_str)
        except Exception as e:
            logger.warning("daily_plan save failed: %s", e)

    def has_plan_for(self, date_str: str) -> bool:
        return os.path.exists(self.path_for(date_str))


def scenario_alive(sc: dict, current_price: float,
                   day_high: Optional[float] = None,
                   day_low: Optional[float] = None) -> bool:
    """
    시나리오가 여전히 진입 가능한지 판단. 죽음 조건:
      1) sc.dead 마킹
      2) invalidation 너머로 가격 이동 (LONG: cur <= inv, SHORT: cur >= inv)
      3) NEW: 미참여 트리거 — 오늘 가격이 target까지 갔다 와 트리거가 이미 발화하고
         지나간 상태. day_high/day_low 사용. 우리가 그 시점에 부재했으면 그 시나리오는
         죽음. (예: SHORT @ trigger 103, target 101.1, day_low 88 → target 도달
         → 시나리오 끝났음, 미체결 상태로는 못 살림.)
    """
    if sc.get("dead"):
        return False
    direction = sc.get("direction", "")
    inv = sc.get("invalidation")
    target = sc.get("target")

    try:
        if inv is not None:
            inv_f = float(inv)
            if direction == "LONG" and current_price <= inv_f:
                return False
            if direction == "SHORT" and current_price >= inv_f:
                return False
    except (TypeError, ValueError):
        pass

    # 미참여 트리거 검사 — 오늘 target 이미 닿았으면 끝.
    if target is not None:
        try:
            tgt_f = float(target)
            if direction == "LONG" and day_high is not None and day_high >= tgt_f:
                return False
            if direction == "SHORT" and day_low is not None and day_low <= tgt_f:
                return False
        except (TypeError, ValueError):
            pass
    return True


class PlanMatcher:
    """AI가 제안한 진입(direction, price)이 오늘 플랜의 어떤 scenario에 매칭되는지 판단."""

    @staticmethod
    def match(plan: dict, asset_symbol: str, direction: str,
              current_price: float, ind_snapshot) -> PlanMatchResult:
        if not plan:
            return PlanMatchResult(False, None, None, False, "no plan")
        assets = plan.get("assets", {})
        asset_plan = assets.get(asset_symbol)
        if not asset_plan:
            return PlanMatchResult(False, None, None, False, f"no {asset_symbol} in plan")

        bias = asset_plan.get("bias", "NEUTRAL")
        scenarios = asset_plan.get("scenarios", [])

        # NEUTRAL bias + 시나리오 없음 → 플랜 미가동, fallback
        if bias == "NEUTRAL" and not scenarios:
            return PlanMatchResult(True, "NEUTRAL", direction, False,
                                   "plan inactive (NEUTRAL, no scenarios)")

        # day_high/day_low 추출 (ind_snapshot이 있으면)
        dh = getattr(ind_snapshot, "day_high", None) if ind_snapshot else None
        dl = getattr(ind_snapshot, "day_low", None) if ind_snapshot else None

        def _alive(sc) -> bool:
            return scenario_alive(sc, current_price, dh, dl)

        alive = [sc for sc in scenarios if _alive(sc)]

        # 살아있는 시나리오가 하나도 없음 → plan depleted. AI 판단 기반 fallback.
        # 진입은 허용하되 is_primary=False로 plan_bonus는 주지 않음.
        if not alive:
            return PlanMatchResult(
                True, "DEPLETED", direction, False,
                "plan depleted (all scenarios dead/invalidated) — AI fallback",
            )

        # bias가 정반대 방향이면 먼저 차단 (NEUTRAL은 통과)
        if bias in ("LONG", "SHORT") and bias != direction:
            # 단, 해당 반대 방향 alive scenario가 있으면 허용
            for sc in alive:
                if sc.get("direction") == direction:
                    return PlanMatchResult(
                        True, sc.get("id", "?"), direction,
                        sc.get("priority") == "primary",
                        f"matches scenario {sc.get('id')} (counter-bias allowed)",
                    )
            return PlanMatchResult(
                False, None, None, False,
                f"direction {direction} contradicts bias {bias} with no covering scenario",
            )

        # 매칭되는 alive scenario 탐색
        for sc in alive:
            if sc.get("direction") != direction:
                continue
            return PlanMatchResult(
                True, sc.get("id", "?"), direction,
                sc.get("priority") == "primary",
                f"matches scenario {sc.get('id')}",
            )

        return PlanMatchResult(
            False, None, None, False,
            f"no scenario for {direction} in {asset_symbol} plan",
        )


def format_plan_for_ai(plan: dict, asset_symbol: str,
                       current_price: Optional[float] = None,
                       atr_daily: Optional[float] = None,
                       day_high: Optional[float] = None,
                       day_low: Optional[float] = None) -> str:
    """
    AI 프롬프트용 한 줄 요약 — 오늘의 bias·주요 시나리오·상태.

    상태 태그:
      [DEPLETED]: 모든 시나리오가 dead/invalidation 너머/타깃 이미 닿음 (트리거 미참여)
      [STALE]: 현재가가 vwap_reference에서 1.0×ATR 이상 표류 (플랜 가격대 밖)
    이 태그가 붙은 플랜의 트리거는 더 이상 권위 없음 — AI는 freeform 판단으로 fallback.
    """
    if not plan:
        return "no_plan"
    asset_plan = plan.get("assets", {}).get(asset_symbol)
    if not asset_plan:
        return f"no_plan_{asset_symbol}"
    bias = asset_plan.get("bias", "?")
    scenarios = asset_plan.get("scenarios", [])

    # 상태 평가 — scenario_alive 헬퍼 (PlanMatcher와 동일 로직)
    status_tags: List[str] = []
    if scenarios and current_price is not None and current_price > 0:
        alive = sum(1 for sc in scenarios
                    if scenario_alive(sc, current_price, day_high, day_low))
        if alive == 0:
            status_tags.append("DEPLETED")

    # STALE 체크 — vwap_reference 대비 가격 표류 (1.0×ATR 임계)
    if current_price is not None and current_price > 0 and atr_daily and atr_daily > 0:
        levels = asset_plan.get("key_levels", {})
        ref = (levels.get("vwap_reference")
               or levels.get("support") or levels.get("resistance"))
        if ref:
            try:
                drift_atr = abs(current_price - float(ref)) / atr_daily
                if drift_atr > 1.0:
                    status_tags.append(f"STALE({drift_atr:.1f}xATR)")
            except (TypeError, ValueError):
                pass

    sc_summary = ""
    if scenarios:
        parts = []
        for sc in scenarios[:2]:
            did = sc.get("direction", "?")
            trg = str(sc.get("trigger", ""))[:40]
            prio = sc.get("priority", "")
            tag = ""
            if sc.get("dead"):
                tag = " DEAD"
            elif current_price is not None and not scenario_alive(
                    sc, current_price, day_high, day_low):
                tag = " MISSED"  # invalidation 또는 target 이미 닿음
            parts.append(f"[{sc.get('id','?')}{'*' if prio=='primary' else ''}:{did}]{trg}{tag}")
        sc_summary = " ".join(parts)
    levels = asset_plan.get("key_levels", {})
    lv = " ".join(f"{k}:{v}" for k, v in list(levels.items())[:4])
    status_str = " ".join(f"[{t}]" for t in status_tags)
    return f"plan_{asset_symbol} bias:{bias} {status_str} {sc_summary} levels:{lv}".strip()


# ───────────────────────────────────────────────────────────
# AI 호출 래퍼 — compressor 패턴 차용
# ───────────────────────────────────────────────────────────

async def generate_daily_plan(ai_client, *, date_str: str,
                              narrative: str, attention: str,
                              yesterday_lessons: str,
                              self_stats_str: str,
                              overnight_news: str,
                              prices: Dict[str, float],
                              day_ranges: Dict[str, dict]) -> dict:
    """
    장전 AI 호출. TieredAI._call을 직접 사용.
    prices: {symbol: last_price}
    day_ranges: {symbol: {high_yesterday, low_yesterday, atr_daily}}
    """
    if not ai_client.available:
        return {"date": date_str, "assets": {}, "error": "ai offline"}

    price_str = " ".join(f"{s}:{p:.2f}" for s, p in prices.items() if p)
    # 일일 변동률 (어제 close 대비) — narrative-price 부정합 검출에 결정적
    chg_parts = []
    for s, p in prices.items():
        r = day_ranges.get(s, {})
        prev_close = r.get("close_yesterday") or r.get("low_yesterday")
        # close_yesterday가 없으면 high+low 중간값으로 근사
        if not prev_close:
            hy = r.get("high_yesterday")
            ly = r.get("low_yesterday")
            if hy and ly:
                prev_close = (float(hy) + float(ly)) / 2
        if p and prev_close:
            try:
                chg = (p - float(prev_close)) / float(prev_close) * 100
                chg_parts.append(f"{s}:{chg:+.1f}%")
            except (TypeError, ValueError):
                pass
    chg_str = " ".join(chg_parts) if chg_parts else "n/a"

    range_str = " ".join(
        f"{s}:DH{r.get('high_yesterday','?')}/DL{r.get('low_yesterday','?')}/ATR{r.get('atr_daily','?'):.2f}"
        for s, r in day_ranges.items() if r
    )

    prompt = f"""Build today's trading plan. This plan will GATE all entries today.

[date] {date_str}
[yesterday narrative] {narrative[:200]}
[yesterday attention] {attention[:120]}
[yesterday lessons] {yesterday_lessons[:300]}
[self stats] {self_stats_str[:200]}
[overnight news] {overnight_news[:500]}
[current prices] {price_str}
[daily change vs prev close] {chg_str}
[yesterday ranges] {range_str}

NARRATIVE-PRICE CONFLICT RULE:
If [yesterday narrative] suggests one direction but [daily change] already shows the
opposite move (e.g., narrative says 'risk-off → tech down' but MNQ is +1.5% today),
THE PRICE WINS. The market has already moved past or rejected the narrative. Set bias
according to actual price action direction, not the stale story. Past failure
(2026-05-08): plan was MNQ=SHORT/CL=LONG based on yesterday's Iran-conflict narrative
while real market was MNQ +1% / CL -4% — plan was perfectly inverse, AI flailed for
24 hours with 91% WAIT verdicts.

Build a plan for MNQ and CL. For each asset:
- bias: LONG/SHORT/NEUTRAL with 1 sentence reason
- key_levels: concrete numbers (support, resistance, day_high_yesterday, vwap_reference)
- scenarios: 2-4 scenarios total. Aim for enough coverage that BOTH directions
  have at least one actionable path — not because we force symmetry, but because
  plans with only one direction turn into full lockouts when the market goes the
  other way (past sessions show this killed entries entirely). If you genuinely
  believe only one direction is valid, output one scenario — but understand the
  cost. Each scenario:
    * id (S1, S2, S3, S4)
    * trigger: specific price/condition
    * direction: LONG/SHORT
    * target: price number
    * invalidation: price number where this idea dies
    * priority: "primary" or "secondary"  (max 2 primaries)
- avoid_conditions: when NOT to trade this asset today
- max_trades_today: 2-4

Scenarios should be CONCRETE and EXECUTABLE. No vague "wait for opportunity" — specify levels.
Triggers should be reachable from current price in today's expected range, not moonshots.

JSON:
{{
  "date": "{date_str}",
  "assets": {{
    "MNQ": {{
      "bias": "LONG/SHORT/NEUTRAL",
      "bias_reason": "Korean 1 sentence",
      "key_levels": {{"support": 0, "resistance": 0, "day_high_yesterday": 0, "vwap_reference": 0}},
      "scenarios": [
        {{"id":"S1","trigger":"Korean","direction":"LONG/SHORT","target":0,"invalidation":0,"priority":"primary"}}
      ],
      "avoid_conditions": ["Korean"],
      "max_trades_today": 3
    }},
    "CL": {{ ... same structure ... }}
  }}
}}"""

    result = await ai_client._call(prompt, {
        "date": date_str, "assets": {}, "error": "timeout",
    }, max_tokens=2000)
    result["created_at"] = datetime.now(timezone.utc).isoformat()

    # Phase 4.2: invalidation sanity 검증.
    # AI가 LONG 시나리오를 만들면서 invalidation을 현재가보다 위에 잡는 경우,
    # 시작부터 alive=False가 되어 플랜이 즉시 봉쇄됨. 04-28 MNQ 케이스가 그것.
    # 검증 후 비합리적 시나리오엔 sanity_warning 기록 + dead=True로 자동 제외.
    warnings: List[str] = []
    for sym, asset_plan in (result.get("assets") or {}).items():
        cur = prices.get(sym)
        if cur is None or cur <= 0:
            continue
        for sc in asset_plan.get("scenarios", []) or []:
            d = sc.get("direction", "")
            try:
                inv = float(sc.get("invalidation"))
            except (TypeError, ValueError):
                continue
            try:
                trg = float(sc.get("target"))
            except (TypeError, ValueError):
                trg = None
            broken = False
            why = ""
            if d == "LONG":
                if cur <= inv:
                    broken = True
                    why = f"LONG inv {inv} >= cur {cur:.2f} (시작부터 사망)"
                if trg is not None and trg <= cur:
                    broken = True
                    why = (why + "; " if why else "") + f"target {trg} <= cur {cur:.2f}"
            elif d == "SHORT":
                if cur >= inv:
                    broken = True
                    why = f"SHORT inv {inv} <= cur {cur:.2f} (시작부터 사망)"
                if trg is not None and trg >= cur:
                    broken = True
                    why = (why + "; " if why else "") + f"target {trg} >= cur {cur:.2f}"
            if broken:
                sc["dead"] = True
                sc["sanity_killed"] = why
                warnings.append(f"{sym}:{sc.get('id','?')} {why}")
    if warnings:
        result["sanity_warnings"] = warnings
        logger.warning("daily_plan sanity: %s", "; ".join(warnings))

    return result


async def evaluate_plan_progress(ai_client, *, plan: dict,
                                 current_prices: Dict[str, float],
                                 trades_so_far: List[dict],
                                 current_narrative: str) -> dict:
    """
    장중 2시간마다 호출. 플랜 유효성 확인 → 필요 시 narrative 조정 힌트.
    전체 플랜 교체는 하지 않고, 의견만 받음 (너무 자주 바꾸면 역효과).
    """
    if not ai_client.available:
        return {"still_valid": True, "notes": "ai offline"}

    price_str = " ".join(f"{s}:{p:.2f}" for s, p in current_prices.items())
    trades_str = "; ".join(
        f"{t.get('symbol')} {t.get('action')} pnl:{t.get('pnl',0):+.0f}"
        for t in trades_so_far[-5:]
    ) or "no trades yet"

    plan_str = json.dumps(plan.get("assets", {}), ensure_ascii=False)[:500]

    prompt = f"""Mid-day plan check (every 2h).

[today plan] {plan_str}
[current prices] {price_str}
[trades today] {trades_str}
[narrative] {current_narrative[:200]}

Is today's plan still valid? Review scenarios conservatively.

DEAD SCENARIO RULES — mark a scenario ID as dead ONLY IF both are true:
  (1) The narrative has fundamentally changed (e.g., geopolitical pivot, big data surprise
      reversed the thesis) OR the price has actually crossed the scenario's invalidation
      level OR the price has already reached the scenario's target.
  (2) There is no plausible path back to that setup in the remaining session.

Do NOT mark a scenario dead just because:
  - Price briefly dipped toward trigger but did not cross invalidation
  - Trigger condition is pending (waiting is fine)
  - The scanner was slow and "missed" the trigger — the scenario is still valid on retest
  - You feel bearish/bullish now but the scenario itself is still mechanically available

When in doubt, leave it alive. The system is stricter than you; if the thesis still holds,
keep it. Output empty dead_scenario_ids list unless you are certain.

Do NOT rewrite the plan. Just report status.

JSON: {{"still_valid":true/false,"dead_scenario_ids":["S1"],"notes":"Korean 1-2 sentences"}}"""

    return await ai_client._call(prompt, {
        "still_valid": True, "dead_scenario_ids": [], "notes": "timeout",
    }, max_tokens=600)
