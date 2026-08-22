"""
Context builder: AI 프롬프트에 적절한 기억 컨텍스트 조립.

Tier 1: ~200 토큰 (세션 + 내러티브 + 상관관계 + 뉴스반응모드)
Tier 2: +~200 토큰 (L1 + 유사반응 + 매크로 + 패턴 + 자기통계)
Tier 3: +~80 토큰 (L2 주간)
"""
from typing import Optional, Set

from engine.memory.store import (
    load_narrative, load_attention, load_macro_state, load_topics,
    format_corr_for_ai, get_session_summary, get_key_levels,
    format_daily_for_ai, format_weekly_for_ai,
    format_reactions_for_ai, find_reactions,
    format_patterns_for_ai, format_self_stats_for_ai,
    format_recent_cases_for_ai,
    auto_tags,
)


def build_tier1_context(corr_regime: dict, news_reaction_str: str = "",
                        shadow_str: str = "", bias_warning: str = "",
                        plan_str: str = "", rumor_str: str = "",
                        calibration_str: str = "") -> dict:
    """
    T1 context. 이전엔 shadow/bias/plan을 news_reaction_str에 모두 이어붙였는데,
    그러면 AI 프롬프트에 전부 [news_reaction] 라벨로 찍혀서 AI가 "참고자료" 수준으로
    취급. 이제 각 필드 독립 분리 + format_context_block에서 명시적 라벨.
    """
    topics = load_topics()
    return {
        "narrative": load_narrative()[:100],
        "attention": load_attention()[:60],
        "session": get_session_summary(),
        "correlation": format_corr_for_ai(corr_regime),
        "news_reaction": news_reaction_str or "measuring...",
        "rumor_mode": rumor_str or "",
        "shadow_review": shadow_str or "",
        "bias_warning": bias_warning or "",
        "calibration": calibration_str or "",
        "today_plan": plan_str or "",
        "known_topics": topics[:120] if topics else "none yet",
    }


def build_tier2_context(corr_regime: dict, event_name: str = "",
                        asset_symbol: str = "", news_reaction_str: str = "",
                        shadow_str: str = "", bias_warning: str = "",
                        plan_str: str = "", rumor_str: str = "",
                        calibration_str: str = "", et_hour: Optional[int] = None) -> dict:
    base = build_tier1_context(corr_regime, news_reaction_str,
                               shadow_str, bias_warning, plan_str, rumor_str,
                               calibration_str)
    # 구성4: 같은 자산·세션의 구체적 최근 거래 사례 (집계 self_stats 대용)
    base["recent_cases"] = (format_recent_cases_for_ai(asset_symbol, et_hour)
                            if (asset_symbol and et_hour is not None) else "")

    narrative = load_narrative()
    tags = auto_tags(narrative, event_name)

    base["recent_days"] = format_daily_for_ai(3)

    if event_name:
        similar = find_reactions(event_name.lower().replace(" ", "_")[:20], tags, limit=2)
        base["similar_past"] = format_reactions_for_ai(similar)
    else:
        base["similar_past"] = "N/A"

    macro = load_macro_state()
    base["macro"] = (f"geo:{macro.get('geopolitical_stage','?')} "
                     f"rates:{macro.get('rate_expectation','?')} "
                     f"theme:{macro.get('dominant_theme','?')} "
                     f"sell_news:{macro.get('sell_the_news_regime', False)} "
                     f"opex:{macro.get('opex_week', False)} "
                     f"month_end:{macro.get('month_end_near', False)}")

    base["patterns"] = format_patterns_for_ai(tags)
    base["self_stats"] = format_self_stats_for_ai()

    levels = get_key_levels(asset_symbol)
    if levels:
        base["key_levels"] = " ".join(f"{k}:{v:.1f}" for k, v in levels.items())
    else:
        base["key_levels"] = "N/A"

    return base


def build_tier3_context(corr_regime: dict, event_name: str = "",
                        asset_symbol: str = "", news_reaction_str: str = "",
                        shadow_str: str = "", bias_warning: str = "",
                        plan_str: str = "", rumor_str: str = "",
                        calibration_str: str = "", et_hour: Optional[int] = None) -> dict:
    base = build_tier2_context(corr_regime, event_name, asset_symbol,
                               news_reaction_str, shadow_str, bias_warning,
                               plan_str, rumor_str, calibration_str, et_hour)
    base["weekly"] = format_weekly_for_ai(2)
    return base


def format_context_block(ctx: dict, tier: int) -> str:
    lines = []
    # ── URGENT 층: AI가 반드시 먼저 읽어야 할 자기 피드백 ──
    shadow = ctx.get("shadow_review", "")
    if shadow and ("too cautious" in shadow or "MUCH too" in shadow or "wrong-way" in shadow):
        lines.append(f"[URGENT FEEDBACK] {shadow}")
    elif shadow:
        lines.append(f"[self_review] {shadow}")
    bias_w = ctx.get("bias_warning", "")
    if bias_w:
        lines.append(f"[WARNING] {bias_w}")
    calib = ctx.get("calibration", "")
    if calib:
        lines.append(f"[calibration] {calib}")
    plan = ctx.get("today_plan", "")
    if plan:
        lines.append(f"[today_plan] {plan}")
    rumor = ctx.get("rumor_mode", "")
    if rumor:
        lines.append(f"[rumor] {rumor}")

    # ── 기본 컨텍스트 ──
    lines.append(f"[narrative] {ctx.get('narrative', '')}")
    lines.append(f"[watch] {ctx.get('attention', '')}")
    lines.append(f"[session] {ctx.get('session', '')}")
    lines.append(f"[correlation] {ctx.get('correlation', '')}")
    lines.append(f"[news_reaction] {ctx.get('news_reaction', '')}")
    topics = ctx.get("known_topics", "")
    if topics:
        lines.append(f"[known_topics] {topics}")

    if tier >= 2:
        lines.append(f"[recent_days] {ctx.get('recent_days', '')}")
        lines.append(f"[similar_past] {ctx.get('similar_past', '')}")
        lines.append(f"[macro] {ctx.get('macro', '')}")
        lines.append(f"[patterns] {ctx.get('patterns', '')}")
        # 구성4: 구체적 사례를 우선 노출, 없을 때만 집계 self_stats 폴백
        cases = ctx.get("recent_cases", "")
        if cases:
            lines.append(f"[recent_cases] {cases}")
        else:
            lines.append(f"[self_stats] {ctx.get('self_stats', '')}")
        if ctx.get("key_levels", "N/A") != "N/A":
            lines.append(f"[key_levels] {ctx.get('key_levels', '')}")

    if tier >= 3:
        lines.append(f"[weekly] {ctx.get('weekly', '')}")

    return "\n".join(lines)
