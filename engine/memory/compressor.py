"""
AI-driven memory compression.

Daily:   L0 raw → L1 daily summary (AI 압축, ~200 토큰)
Weekly:  L1 × 7 → L2 weekly summary (AI 압축, ~150 토큰)
Monthly: L2 × 4 → L3 monthly summary + pattern extraction (AI, ~100 토큰)

핵심: AI가 "무엇이 중요했는지" 판단하여 압축.
시간순 절삭이 아니라 의미 기반 요약.
"""
import json
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional

from engine.ai import tools as ai_tools
from engine.ai.routing import AITask
from engine.ai.tools import ToolSession
from engine.memory.store import (
    get_session_trades, save_daily_summary, load_daily_summaries,
    save_weekly_summary, load_weekly_summaries, save_monthly_summary,
    add_pattern, cleanup_old_dailies, load_corr_regime,
    load_macro_state, compute_self_stats, save_narrative, save_attention,
    load_narrative, load_attention,
)

logger = logging.getLogger("Compressor")


class MemoryCompressor:
    def __init__(self, ai_client):
        """ai_client: TieredAI instance (for _call method)."""
        self.ai = ai_client

    async def daily_compress(self, news_summary: str, corr_summary: str,
                             price_summary: str,
                             shadow_summary: Optional[str] = None,
                             machine_grade: Optional[dict] = None) -> dict:
        """
        장 마감 후 호출. L0 → L1 압축.
        오늘 원본 데이터를 AI가 ~200 토큰 요약으로 압축.

        shadow_summary: 오늘 AI 판단 vs 실현 이동 요약 (놓친 기회 수치 포함).
        machine_grade: 엔진이 계산한 기계 등급 {grade: A/B/C/D/F, reason: ..., missed: N}.
          AI self_grade와 함께 저장되어, AI가 "0거래=A"로 자가채점하는 루프를 깸.
        """
        trades = get_session_trades()
        macro = load_macro_state()

        trade_lines = []
        for t in trades[-10:]:
            trade_lines.append(
                f"{t.get('action','')}@{t.get('price',0):.0f} "
                f"pnl:{t.get('pnl',0):+.0f} \"{t.get('reason','')[:40]}\"")
        trade_str = "\n".join(trade_lines) if trade_lines else "No trades"

        shadow_block = f"[shadow_24h] {shadow_summary}" if shadow_summary else ""
        machine_block = ""
        if machine_grade:
            machine_block = (f"[machine_grade] {machine_grade.get('grade','?')} — "
                             f"{machine_grade.get('reason','')} "
                             f"(missed_big:{machine_grade.get('missed_big',0)} "
                             f"missed_small:{machine_grade.get('missed_small',0)})")

        prompt = f"""Compress today's trading session into a daily summary.
Focus on: what moved markets, correlation changes, what worked/failed, lessons.

[trades]
{trade_str}

[market] {price_summary}
[news] {news_summary}
[correlations] {corr_summary}
[macro state] geopolitics:{macro.get('geopolitical_stage','?')} theme:{macro.get('dominant_theme','?')} sell_the_news:{macro.get('sell_the_news_regime',False)}
[current narrative] {load_narrative()[:100]}
{shadow_block}
{machine_block}

Grading rules (IMPORTANT — do NOT default to A for zero trades):
  - Zero trades is NOT automatically good. Check [shadow_24h] and [machine_grade].
  - If there were MISSED_LONG/SHORT opportunities and you did not enter, that is a
    miss, not discipline. Grade C or worse.
  - Grade A only when trades captured real moves with proper risk OR when the market
    was genuinely directionless (confirmed by shadow showing mostly CORRECT_WAIT).

Submit the record by calling `submit_daily_memory_summary`. Field guide:
{{
  "summary": "200 char max daily summary (Korean). Include: key events, market reaction, correlation changes, P&L.",
  "tags": ["tag1", "tag2", "tag3"],
  "narrative_update": "Updated narrative if changed, else current (Korean, 2 sentences)",
  "attention_update": "Tomorrow's watch list (Korean, comma-separated)",
  "macro_update": {{
    "geopolitical_stage": "calm/tension/sanctions/military/war/ceasefire",
    "rate_expectation": "cuts_3/cuts_1/hold/hike",
    "dominant_theme": "war/tariff/ai_bubble/rate_cut/earnings/mixed",
    "sell_the_news_regime": true/false
  }},
  "lessons": "What worked/failed. Include missed opportunities. Be specific. (Korean, 2 sentences)",
  "self_grade": "A/B/C/F overall trading grade with reason. Factor in missed opportunities.",
  "patterns_discovered": ["Any new reusable pattern discovered today (Korean, 1 sentence each)"]
}}"""

        result = await self.ai._call(prompt, {
            "summary": "compression failed",
            "tags": [], "narrative_update": load_narrative(),
            "attention_update": load_attention(),
            "macro_update": macro, "lessons": "N/A", "self_grade": "N/A",
            "patterns_discovered": [],
        }, max_tokens=2000, task=AITask.MEMORY_COMPRESSION,
            tools=ToolSession(submit=ai_tools.SUBMIT_DAILY_MEMORY_SUMMARY, max_turns=3))

        # Save L1 — machine_grade도 함께 저장
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        save_daily_summary(today, {
            "summary": result.get("summary", ""),
            "tags": result.get("tags", []),
            "trades_count": len(trades),
            "total_pnl": sum(t.get("pnl", 0) for t in trades),
            "lessons": result.get("lessons", ""),
            "self_grade": result.get("self_grade", ""),
            "machine_grade": machine_grade or {},
            "shadow_summary": shadow_summary or "",
            "corr_snapshot": corr_summary[:100],
            "trades_raw": trades[-10:],
        })

        # Update narrative
        if result.get("narrative_update"):
            save_narrative(result["narrative_update"])
        if result.get("attention_update"):
            save_attention(result["attention_update"])

        # Update macro
        macro_update = result.get("macro_update", {})
        if macro_update and isinstance(macro_update, dict):
            from engine.memory.store import save_macro_state
            merged = {**macro, **macro_update}
            save_macro_state(merged)

        # Extract patterns to L3
        for p in result.get("patterns_discovered", []):
            if p and len(p) > 10:
                add_pattern({
                    "pattern": p,
                    "tags": result.get("tags", []),
                    "discovered": today,
                    "confirmed_count": 1,
                })

        # Recompute self stats
        compute_self_stats()

        # Cleanup old L1
        cleanup_old_dailies(keep_days=7)

        logger.info("Daily compression done: %s", result.get("summary", "")[:60])
        return result

    async def weekly_compress(self) -> Optional[dict]:
        """
        매주 일요일 호출. L1 × 7 → L2 주간 요약.
        """
        dailies = load_daily_summaries(7)
        if len(dailies) < 3:
            return None

        daily_str = "\n".join(
            f"{d.get('date','')}: {d.get('summary','')[:100]} "
            f"(pnl:{d.get('total_pnl',0):+.0f}, {d.get('self_grade','?')})"
            for d in dailies
        )

        prompt = f"""Compress this week's daily summaries into a weekly summary.
Focus on: dominant theme, correlation regime evolution, best/worst patterns.

[daily summaries]
{daily_str}

[current narrative] {load_narrative()[:100]}

Submit the record by calling `submit_weekly_memory_summary`. Field guide:
{{
  "summary": "150 char max weekly summary (Korean). Theme, performance, key shifts.",
  "tags": ["weekly", "tag1", "tag2"],
  "correlation_trend": "How correlations evolved this week (Korean, 1 sentence)",
  "best_pattern": "What setup worked best (Korean, 1 sentence)",
  "worst_pattern": "What to avoid next week (Korean, 1 sentence)"
}}"""

        result = await self.ai._call(prompt, {
            "summary": "weekly compression failed",
            "tags": ["weekly"], "correlation_trend": "", "best_pattern": "", "worst_pattern": "",
        }, max_tokens=1500, task=AITask.MEMORY_COMPRESSION,
            tools=ToolSession(submit=ai_tools.SUBMIT_WEEKLY_MEMORY_SUMMARY, max_turns=3))

        week_str = datetime.now(timezone.utc).strftime("%Y-W%W")
        save_weekly_summary(week_str, {
            "summary": result.get("summary", ""),
            "tags": result.get("tags", []),
            "correlation_trend": result.get("correlation_trend", ""),
            "best_pattern": result.get("best_pattern", ""),
            "worst_pattern": result.get("worst_pattern", ""),
            "daily_count": len(dailies),
            "total_pnl": sum(d.get("total_pnl", 0) for d in dailies),
        })

        logger.info("Weekly compression done: %s", result.get("summary", "")[:60])
        return result

    async def monthly_compress(self) -> Optional[dict]:
        """
        매월 말 호출. L2 × 4 → L3 월간 요약 + 패턴 정리.
        """
        weeklies = load_weekly_summaries(4)
        if len(weeklies) < 2:
            return None

        weekly_str = "\n".join(
            f"{w.get('week','')}: {w.get('summary','')[:80]} pnl:{w.get('total_pnl',0):+.0f}"
            for w in weeklies
        )

        prompt = f"""Compress this month's weekly summaries into a permanent monthly record.
Extract durable lessons that will be useful months from now.

[weekly summaries]
{weekly_str}

Submit the record by calling `submit_monthly_memory_summary`. Field guide:
{{
  "summary": "100 char max monthly summary (Korean)",
  "tags": ["monthly", "tag1"],
  "durable_lessons": ["Lessons that will be true next month too (Korean, max 3)"],
  "patterns_to_keep": ["Validated patterns to promote to permanent (Korean, max 2)"],
  "patterns_to_discard": ["Pattern names that didn't work this month"]
}}"""

        result = await self.ai._call(prompt, {
            "summary": "monthly compression failed",
            "tags": ["monthly"], "durable_lessons": [], "patterns_to_keep": [], "patterns_to_discard": [],
        }, max_tokens=1500, task=AITask.MEMORY_COMPRESSION,
            tools=ToolSession(submit=ai_tools.SUBMIT_MONTHLY_MEMORY_SUMMARY, max_turns=3))

        month_str = datetime.now(timezone.utc).strftime("%Y-%m")
        save_monthly_summary({
            "month": month_str,
            "summary": result.get("summary", ""),
            "tags": result.get("tags", []),
            "durable_lessons": result.get("durable_lessons", []),
            "total_pnl": sum(w.get("total_pnl", 0) for w in weeklies),
        })

        # Promote validated patterns
        for p in result.get("patterns_to_keep", []):
            if p: add_pattern({"pattern": p, "tags": result.get("tags", []),
                               "discovered": month_str, "confirmed_count": 4, "promoted": True})

        logger.info("Monthly compression done: %s", result.get("summary", "")[:60])
        return result
