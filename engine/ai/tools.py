"""
LLM tool layer (function calling).

The model no longer answers by typing JSON that a prompt asked for. It acts
through declared tools:

* READ tools let it pull exactly the extra data it wants (more candles, more
  headlines, the open position, similar past events, validated patterns).
* SUBMIT tools are how it delivers a result. Each one has an explicit schema
  (pydantic -> JSON Schema), sent to the provider as the function declaration
  and enforced again locally before the engine trusts a single field.

Design rules followed by every tool in this file:

* Name      verb_noun, unambiguous, states the effect (`get_*` reads, `recall_*`
            searches memory, `submit_*` ends the turn with a result).
* Docstring what it does, when to use it, when NOT to use it, what comes back.
* Schema    every argument typed, bounded and described.
* Errors    a bad call is never dropped silently and never crashes the scan: the
            model receives a structured error saying which field was wrong, what
            was received, what is accepted, and how to retry — and gets another turn.

`ToolSession` holds the tools available for one LLM call and turns each function
call into a `ToolOutcome`. It has no dependency on the provider SDK, so the whole
contract is unit-testable offline.
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Type

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from engine.observability import log_event, span

logger = logging.getLogger("AI_Tools")

MAX_VALIDATION_RETRIES = 2     # corrective turns allowed per call before giving up
MAX_TOOL_TURNS = 5             # hard cap on model<->tool round trips per call


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Argument schemas
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class _Args(BaseModel):
    """Base for tool arguments: unknown fields are rejected, strings are trimmed."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _upper(value: Any) -> Any:
    return value.strip().upper() if isinstance(value, str) else value


# ---- READ tools -------------------------------------------------------

class GetRecentCandlesArgs(_Args):
    timeframe: Literal["1m", "5m"] = Field(
        description="Bar size. '1m' for micro-structure and wicks, '5m' for trend.")
    bars: int = Field(default=20, ge=1, le=60,
                      description="How many of the most recent bars to return (1-60).")


class GetNewsHeadlinesArgs(_Args):
    limit: int = Field(default=8, ge=1, le=15,
                       description="Maximum number of headlines to return (1-15).")
    breaking_only: bool = Field(
        default=False, description="If true, return only headlines flagged as breaking.")


class GetPositionStateArgs(_Args):
    pass


class RecallSimilarEventsArgs(_Args):
    event_type: str = Field(
        min_length=2, max_length=40,
        description="Event key in snake_case, e.g. 'cpi', 'fomc', 'nfp', 'oil_inventory'.")
    tags: List[str] = Field(
        default_factory=list, max_length=8,
        description="Optional context tags to rank matches, e.g. ['war', 'risk_off'].")
    limit: int = Field(default=3, ge=1, le=5, description="Maximum records (1-5).")


class RecallValidatedPatternsArgs(_Args):
    tags: List[str] = Field(
        min_length=1, max_length=8,
        description="Context tags to match, e.g. ['tariff', 'vix_spike']. At least one.")
    limit: int = Field(default=3, ge=1, le=5, description="Maximum patterns (1-5).")


# ---- SUBMIT tools -----------------------------------------------------

class ScanDecision(_Args):
    action: Literal["WAIT", "LONG", "SHORT", "EXIT"] = Field(
        description="WAIT = no trade. LONG/SHORT = an entry looks worth a full analysis. "
                    "EXIT = close the currently open position.")
    confidence: float = Field(
        ge=0.0, le=100.0,
        description="Conviction 0-100 as a float (e.g. 67.3). Irrelevant for WAIT (use 0).")
    reason: str = Field(min_length=1, max_length=400,
                        description="Korean, about 15 words: the structural reason.")
    escalate: bool = Field(
        default=False,
        description="True to request the deeper tier-2 analysis for this asset.")

    _norm_action = field_validator("action", mode="before")(_upper)


class TradeDecision(_Args):
    action: Literal["LONG", "SHORT", "EXIT", "WAIT"] = Field(
        description="LONG/SHORT = open that position now. EXIT = close the open "
                    "position. WAIT = do nothing.")
    confidence: float = Field(
        ge=0.0, le=100.0,
        description="Conviction 0-100 as a float. Entries are only taken above the "
                    "regime's minimum; do not round to a familiar template value.")
    reason: str = Field(min_length=1, max_length=600,
                        description="Korean, 1-2 sentences: why this action, now.")
    tp_r: float = Field(default=1.2, ge=0.5, le=3.0,
                        description="Take-profit distance in R multiples (0.5-3.0).")
    invalidation: str = Field(
        default="", max_length=300,
        description="Korean: the concrete condition/level at which this idea is dead.")

    _norm_action = field_validator("action", mode="before")(_upper)


class ExitDecision(_Args):
    action: Literal["HOLD", "EXIT"] = Field(
        description="HOLD = keep the profitable position. EXIT = close it now.")
    reason: str = Field(min_length=1, max_length=300, description="Korean, 1 sentence.")

    _norm_action = field_validator("action", mode="before")(_upper)


class NewsSentiments(_Args):
    sentiments: List[Literal["BULLISH", "BEARISH", "NEUTRAL"]] = Field(
        description="One label per headline, in the same order as the numbered input.")

    @field_validator("sentiments", mode="before")
    @classmethod
    def _norm(cls, value: Any) -> Any:
        return [_upper(v) for v in value] if isinstance(value, list) else value


class NarrativeUpdate(_Args):
    narrative: str = Field(min_length=1, max_length=600,
                           description="Korean, 2 sentences. Must agree with today's price action.")
    attention: str = Field(default="", max_length=400,
                           description="Korean, comma-separated things to watch.")
    topics: str = Field(default="", max_length=600,
                        description="Slash-separated list of today's market topics.")
    changed: bool = Field(description="True if the narrative changed versus the current one.")


class DailyReview(_Args):
    narrative: str = Field(min_length=1, max_length=800,
                           description="Korean, 2-3 sentences: narrative for tomorrow.")
    attention: str = Field(default="", max_length=500,
                           description="Korean, comma-separated: top 3-5 things to watch.")
    lessons: str = Field(default="", max_length=800,
                         description="Korean, 2-3 sentences: what worked / failed, specific.")
    self_review: str = Field(default="", max_length=1500,
                             description="Korean: grade each trade A/B/C/F with a brief reason.")


class MacroUpdate(_Args):
    geopolitical_stage: Literal["calm", "tension", "sanctions", "military", "war",
                                "ceasefire"] = Field(description="Current geopolitical stage.")
    rate_expectation: Literal["cuts_3", "cuts_1", "hold", "hike"] = Field(
        description="Market-implied policy-rate path.")
    dominant_theme: Literal["war", "tariff", "ai_bubble", "rate_cut", "earnings",
                            "mixed"] = Field(description="Dominant market theme.")
    sell_the_news_regime: bool = Field(
        description="True if good news is currently being sold.")


class DailyMemorySummary(_Args):
    summary: str = Field(min_length=1, max_length=400,
                         description="Korean, max 200 chars: events, reaction, correlations, P&L.")
    tags: List[str] = Field(default_factory=list, max_length=8,
                            description="3 or so lowercase retrieval tags.")
    narrative_update: str = Field(default="", max_length=600,
                                  description="Korean, 2 sentences (current one if unchanged).")
    attention_update: str = Field(default="", max_length=400,
                                  description="Korean, comma-separated watch list for tomorrow.")
    macro_update: MacroUpdate = Field(description="Macro state after today.")
    lessons: str = Field(default="", max_length=600,
                         description="Korean, 2 sentences, including missed opportunities.")
    self_grade: str = Field(default="", max_length=300,
                            description="A/B/C/F with the reason; factor in missed moves.")
    patterns_discovered: List[str] = Field(
        default_factory=list, max_length=5,
        description="Korean, one sentence each: reusable patterns found today.")


class WeeklyMemorySummary(_Args):
    summary: str = Field(min_length=1, max_length=300,
                         description="Korean, max 150 chars: theme, performance, key shifts.")
    tags: List[str] = Field(default_factory=list, max_length=8,
                            description="Retrieval tags; include 'weekly'.")
    correlation_trend: str = Field(default="", max_length=300,
                                   description="Korean, 1 sentence.")
    best_pattern: str = Field(default="", max_length=300, description="Korean, 1 sentence.")
    worst_pattern: str = Field(default="", max_length=300, description="Korean, 1 sentence.")


class MonthlyMemorySummary(_Args):
    summary: str = Field(min_length=1, max_length=200, description="Korean, max 100 chars.")
    tags: List[str] = Field(default_factory=list, max_length=8,
                            description="Retrieval tags; include 'monthly'.")
    durable_lessons: List[str] = Field(default_factory=list, max_length=3,
                                       description="Korean: lessons still true next month.")
    patterns_to_keep: List[str] = Field(default_factory=list, max_length=2,
                                        description="Korean: validated patterns to make permanent.")
    patterns_to_discard: List[str] = Field(default_factory=list, max_length=10,
                                           description="Pattern names that did not work.")


class PlanKeyLevels(_Args):
    support: float = Field(default=0, description="Nearest support price.")
    resistance: float = Field(default=0, description="Nearest resistance price.")
    day_high_yesterday: float = Field(default=0, description="Yesterday's session high.")
    vwap_reference: float = Field(default=0, description="Reference VWAP price.")


class PlanScenario(_Args):
    id: str = Field(min_length=1, max_length=4, description="S1, S2, S3 or S4.")
    trigger: str = Field(min_length=1, max_length=300,
                         description="Korean: the specific price/condition that triggers it.")
    direction: Literal["LONG", "SHORT"] = Field(description="Trade direction.")
    target: float = Field(description="Target price.")
    invalidation: float = Field(description="Price at which the scenario is dead.")
    priority: Literal["primary", "secondary"] = Field(description="At most 2 primaries.")

    _norm_direction = field_validator("direction", mode="before")(_upper)


class AssetPlan(_Args):
    symbol: str = Field(min_length=1, max_length=8, description="Asset symbol, e.g. MNQ.")
    bias: Literal["LONG", "SHORT", "NEUTRAL"] = Field(description="Directional bias today.")
    bias_reason: str = Field(default="", max_length=300, description="Korean, 1 sentence.")
    key_levels: PlanKeyLevels = Field(description="Concrete reference prices.")
    scenarios: List[PlanScenario] = Field(
        min_length=1, max_length=4, description="1-4 concrete, executable scenarios.")
    avoid_conditions: List[str] = Field(default_factory=list, max_length=6,
                                        description="Korean: when NOT to trade this asset.")
    max_trades_today: int = Field(default=3, ge=1, le=6,
                                  description="Entry budget for this asset today.")

    _norm_bias = field_validator("bias", mode="before")(_upper)


class DailyPlan(_Args):
    date: str = Field(min_length=8, max_length=10, description="Plan date, YYYY-MM-DD.")
    assets: List[AssetPlan] = Field(min_length=1, max_length=6,
                                    description="One plan per traded asset.")


class PlanReview(_Args):
    still_valid: bool = Field(description="True if today's plan still holds overall.")
    dead_scenario_ids: List[str] = Field(
        default_factory=list, max_length=8,
        description="Scenario ids that are certainly dead. Empty unless you are sure.")
    notes: str = Field(default="", max_length=500, description="Korean, 1-2 sentences.")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Tool definitions
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class ToolContext:
    """Data a READ tool may serve during one LLM call (bound by the caller)."""
    symbol: str = ""
    df_1m: Any = None
    df_5m: Any = None
    news_ctx: Optional[dict] = None
    position: Any = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: Type[BaseModel]
    handler: Optional[Callable[[BaseModel, ToolContext], dict]] = None
    terminal: bool = False          # True for submit_* tools: a valid call ends the turn
    to_result: Optional[Callable[[BaseModel], dict]] = None

    def json_schema(self) -> dict:
        """Self-contained JSON Schema for the arguments (no $ref / $defs)."""
        return _inline_schema(self.args_model.model_json_schema())

    def declaration(self) -> dict:
        """Provider-neutral function declaration."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters_json_schema": self.json_schema(),
        }


def _inline_schema(schema: dict) -> dict:
    """Resolve local $ref pointers and drop noise keys so any provider accepts it."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                target = defs[node["$ref"].split("/")[-1]]
                merged = {**copy.deepcopy(target),
                          **{k: v for k, v in node.items() if k != "$ref"}}
                return walk(merged)
            return {k: walk(v) for k, v in node.items() if k not in ("$defs", "title")}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


# ---- READ handlers ----------------------------------------------------

def _get_recent_candles(args: GetRecentCandlesArgs, ctx: ToolContext) -> dict:
    df = ctx.df_1m if args.timeframe == "1m" else ctx.df_5m
    if df is None or getattr(df, "empty", True):
        return {"timeframe": args.timeframe, "bars": [],
                "note": "no bars available for this timeframe right now"}
    recent = df.tail(args.bars)
    total = len(recent)
    rows = []
    for i, (_, row) in enumerate(recent.iterrows()):
        offset = total - 1 - i
        rows.append({
            "t": "NOW" if offset == 0 else f"T-{offset}",
            "o": round(float(row["Open"]), 4), "h": round(float(row["High"]), 4),
            "l": round(float(row["Low"]), 4), "c": round(float(row["Close"]), 4),
            "v": float(row["Volume"]) if "Volume" in row else 0.0,
        })
    return {"symbol": ctx.symbol, "timeframe": args.timeframe,
            "count": len(rows), "bars": rows}


def _get_news_headlines(args: GetNewsHeadlinesArgs, ctx: ToolContext) -> dict:
    news = ctx.news_ctx or {}
    headlines = list(news.get("news_headlines") or [])
    if args.breaking_only:
        headlines = [h for h in headlines if h.get("is_breaking")]
    out = [{
        "headline": str(h.get("headline", ""))[:200],
        "sentiment": h.get("sentiment", "?"),
        "minutes_ago": h.get("minutes_ago"),
        "source": h.get("source", ""),
        "is_breaking": bool(h.get("is_breaking")),
    } for h in headlines[:args.limit]]
    return {"count": len(out), "news_bias": news.get("news_bias", "N/A"), "headlines": out}


def _get_position_state(args: GetPositionStateArgs, ctx: ToolContext) -> dict:
    pos = ctx.position
    if pos is None or not pos.is_active():
        return {"symbol": ctx.symbol, "state": "flat"}
    return {
        "symbol": ctx.symbol,
        "state": "LONG" if pos.is_long() else "SHORT",
        "entry": pos.entry, "take_profit": pos.tp,
        "soft_stop": pos.soft_sl, "hard_stop": pos.hard_sl,
        "max_r": round(float(pos.max_r), 3),
    }


def _recall_similar_events(args: RecallSimilarEventsArgs, ctx: ToolContext) -> dict:
    from engine.memory.store import find_reactions
    key = args.event_type.lower().replace(" ", "_")[:20]
    found = find_reactions(key, set(args.tags) or None, limit=args.limit)
    return {"event_type": key, "count": len(found), "records": found}


def _recall_validated_patterns(args: RecallValidatedPatternsArgs, ctx: ToolContext) -> dict:
    from engine.memory.store import find_patterns_by_tags
    found = find_patterns_by_tags(set(args.tags), limit=args.limit)
    return {"count": len(found), "patterns": found}


def _plan_to_result(model: BaseModel) -> dict:
    """The engine keys the plan by symbol; the tool takes a list (schema-friendly)."""
    data = model.model_dump()
    assets = {}
    for asset in data["assets"]:
        symbol = asset.pop("symbol")
        assets[symbol] = asset
    return {"date": data["date"], "assets": assets}


# ---- Registry ---------------------------------------------------------

GET_RECENT_CANDLES = ToolSpec(
    name="get_recent_candles",
    description=(
        "Return the most recent OHLCV bars for the asset under analysis, newest last "
        "(the bar labelled NOW is still forming). Use this when the summarised candles "
        "in the prompt are not enough to judge wick rejections, momentum or volume. "
        "Do not call it repeatedly for the same timeframe; ask once for enough bars."),
    args_model=GetRecentCandlesArgs, handler=_get_recent_candles)

GET_NEWS_HEADLINES = ToolSpec(
    name="get_news_headlines",
    description=(
        "Return recent news headlines with sentiment and age in minutes. Use it when the "
        "prompt's headlines are truncated or you need to check whether a catalyst is new "
        "or already known. Not a search engine: it only returns what the feed already has."),
    args_model=GetNewsHeadlinesArgs, handler=_get_news_headlines)

GET_POSITION_STATE = ToolSpec(
    name="get_position_state",
    description=(
        "Return the current position in the asset under analysis: flat, or side, entry, "
        "take-profit and stop levels. Use it before recommending EXIT or an opposite-side "
        "entry. Takes no arguments. Read-only: it never opens or closes anything."),
    args_model=GetPositionStateArgs, handler=_get_position_state)

RECALL_SIMILAR_EVENTS = ToolSpec(
    name="recall_similar_events",
    description=(
        "Search long-term memory for how the market reacted to past events of the same "
        "type (e.g. previous CPI releases), ranked by tag overlap. Use it when a scheduled "
        "release or headline is driving price and you want the historical reaction. "
        "Returns an empty list when nothing is on record — that is not an error."),
    args_model=RecallSimilarEventsArgs, handler=_recall_similar_events)

RECALL_VALIDATED_PATTERNS = ToolSpec(
    name="recall_validated_patterns",
    description=(
        "Search long-term memory for lessons that past daily/weekly reviews promoted to "
        "validated patterns, matched by context tags. Use it to check whether the setup "
        "you are considering has a known track record. Returns an empty list when none match."),
    args_model=RecallValidatedPatternsArgs, handler=_recall_validated_patterns)

SUBMIT_SCAN_DECISION = ToolSpec(
    name="submit_scan_decision",
    description=(
        "Submit the result of the quick tier-1 scan and end your turn. Call exactly once, "
        "after any data look-ups. This does NOT place a trade: LONG/SHORT only flags the "
        "asset for the deeper tier-2 analysis."),
    args_model=ScanDecision, terminal=True)

SUBMIT_TRADE_DECISION = ToolSpec(
    name="submit_trade_decision",
    description=(
        "Submit the final tier-2 trading decision and end your turn. Call exactly once. "
        "LONG/SHORT is a request to open a position: it still has to pass the hard risk "
        "limits and a human approval before anything is executed. Use WAIT when no setup "
        "offers at least 2R for 1R of risk."),
    args_model=TradeDecision, terminal=True)

SUBMIT_EXIT_DECISION = ToolSpec(
    name="submit_exit_decision",
    description=(
        "Submit whether to HOLD or EXIT the currently profitable position and end your "
        "turn. Call exactly once. Mechanical stop-loss and take-profit run independently "
        "of this decision."),
    args_model=ExitDecision, terminal=True)

SUBMIT_NEWS_SENTIMENTS = ToolSpec(
    name="submit_news_sentiments",
    description=(
        "Submit one sentiment label per numbered headline, in input order, and end your "
        "turn. The list length must equal the number of headlines given."),
    args_model=NewsSentiments, terminal=True)

SUBMIT_NARRATIVE_UPDATE = ToolSpec(
    name="submit_narrative_update",
    description=(
        "Submit the hourly market narrative, watch list and topic list, and end your turn. "
        "Call exactly once. The narrative must not contradict today's actual price action."),
    args_model=NarrativeUpdate, terminal=True)

SUBMIT_DAILY_REVIEW = ToolSpec(
    name="submit_daily_review",
    description=(
        "Submit the end-of-day journal entry (narrative, watch list, lessons, per-trade "
        "grades) and end your turn. Call exactly once."),
    args_model=DailyReview, terminal=True)

SUBMIT_DAILY_MEMORY_SUMMARY = ToolSpec(
    name="submit_daily_memory_summary",
    description=(
        "Submit the compressed daily memory record (summary, tags, macro state, lessons, "
        "grade, discovered patterns) and end your turn. Call exactly once. This record is "
        "stored and shown to you on later days, so be specific and honest."),
    args_model=DailyMemorySummary, terminal=True)

SUBMIT_WEEKLY_MEMORY_SUMMARY = ToolSpec(
    name="submit_weekly_memory_summary",
    description=(
        "Submit the weekly memory roll-up built from the daily summaries and end your "
        "turn. Call exactly once."),
    args_model=WeeklyMemorySummary, terminal=True)

SUBMIT_MONTHLY_MEMORY_SUMMARY = ToolSpec(
    name="submit_monthly_memory_summary",
    description=(
        "Submit the permanent monthly memory record (durable lessons, patterns to keep or "
        "discard) and end your turn. Call exactly once."),
    args_model=MonthlyMemorySummary, terminal=True)

SUBMIT_DAILY_PLAN = ToolSpec(
    name="submit_daily_plan",
    description=(
        "Submit today's trading plan — bias, key levels and 1-4 concrete scenarios per "
        "asset — and end your turn. Call exactly once. This plan gates every entry today, "
        "so every trigger, target and invalidation must be a real, reachable price."),
    args_model=DailyPlan, terminal=True, to_result=_plan_to_result)

SUBMIT_PLAN_REVIEW = ToolSpec(
    name="submit_plan_review",
    description=(
        "Submit the mid-day status of today's plan (still valid? which scenarios are "
        "certainly dead?) and end your turn. Call exactly once. This does not rewrite the plan."),
    args_model=PlanReview, terminal=True)

ALL_TOOLS: Dict[str, ToolSpec] = {t.name: t for t in (
    GET_RECENT_CANDLES, GET_NEWS_HEADLINES, GET_POSITION_STATE,
    RECALL_SIMILAR_EVENTS, RECALL_VALIDATED_PATTERNS,
    SUBMIT_SCAN_DECISION, SUBMIT_TRADE_DECISION, SUBMIT_EXIT_DECISION,
    SUBMIT_NEWS_SENTIMENTS, SUBMIT_NARRATIVE_UPDATE, SUBMIT_DAILY_REVIEW,
    SUBMIT_DAILY_MEMORY_SUMMARY, SUBMIT_WEEKLY_MEMORY_SUMMARY,
    SUBMIT_MONTHLY_MEMORY_SUMMARY, SUBMIT_DAILY_PLAN, SUBMIT_PLAN_REVIEW,
)}

# READ tools offered alongside the entry decisions.
MARKET_READ_TOOLS: Sequence[ToolSpec] = (
    GET_RECENT_CANDLES, GET_NEWS_HEADLINES, GET_POSITION_STATE,
    RECALL_SIMILAR_EVENTS, RECALL_VALIDATED_PATTERNS,
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Session: dispatch + guided error recovery
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class ToolLoopError(RuntimeError):
    """The model did not produce a valid submission within the allowed turns."""


@dataclass
class ToolOutcome:
    final: bool                  # True -> `payload` is the validated result
    payload: dict                # result (final) or the function response to send back
    error: bool = False


@dataclass
class ToolSession:
    """Tools available for one LLM call, plus the retry budget."""
    submit: ToolSpec
    read_tools: Sequence[ToolSpec] = ()
    context: ToolContext = field(default_factory=ToolContext)
    extra_check: Optional[Callable[[BaseModel], Optional[str]]] = None
    max_validation_retries: int = MAX_VALIDATION_RETRIES
    max_turns: int = MAX_TOOL_TURNS
    validation_errors: int = 0
    calls: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {t.name: t for t in self.read_tools}
        self._tools[self.submit.name] = self.submit

    def reset(self) -> None:
        """Start a fresh exchange (e.g. when retrying on the fallback model)."""
        self.validation_errors = 0
        self.calls = []

    # -- what the provider is told --
    def declarations(self) -> List[dict]:
        return [t.declaration() for t in self._tools.values()]

    def allowed_names(self, final_turn: bool = False) -> List[str]:
        """On the last turn only the submit tool is offered, forcing an answer."""
        return [self.submit.name] if final_turn else list(self._tools)

    # -- dispatch --
    def dispatch(self, name: str, args: Optional[dict]) -> ToolOutcome:
        """Validate and run one function call requested by the model."""
        self.calls.append(name)
        args = dict(args or {})
        with span("ai.tool", **{"tool.name": name}) as sp:
            spec = self._tools.get(name)
            if spec is None:
                sp.set_attribute("tool.outcome", "unknown_tool")
                return self._error(name, "unknown_tool",
                                   message=f"There is no tool named '{name}'.",
                                   how_to_fix=("Call one of the available tools; finish with "
                                               f"`{self.submit.name}`."),
                                   available_tools=list(self._tools))
            try:
                parsed = spec.args_model.model_validate(args)
            except ValidationError as exc:
                sp.set_attribute("tool.outcome", "validation_error")
                return self._validation_error(spec, exc)

            if spec.terminal:
                problem = self.extra_check(parsed) if self.extra_check else None
                if problem:
                    sp.set_attribute("tool.outcome", "validation_error")
                    return self._semantic_error(spec, problem)
                sp.set_attribute("tool.outcome", "submitted")
                result = spec.to_result(parsed) if spec.to_result else parsed.model_dump()
                log_event(logger, "ai_tool_call", tool=name, outcome="submitted")
                return ToolOutcome(final=True, payload=result)

            try:
                data = spec.handler(parsed, self.context)   # type: ignore[misc]
            except Exception as exc:
                sp.set_attribute("tool.outcome", "execution_error")
                logger.warning("tool %s failed: %s", name, exc)
                return self._error(
                    name, "tool_execution_error",
                    message=f"{type(exc).__name__}: {str(exc)[:200]}",
                    how_to_fix=("This data source is unavailable right now. Do not retry "
                                "it; decide with the information you already have and call "
                                f"`{self.submit.name}`."))
            sp.set_attribute("tool.outcome", "ok")
            log_event(logger, "ai_tool_call", tool=name, outcome="ok")
            return ToolOutcome(final=False, payload={"status": "ok", "data": data})

    # -- guided error recovery --
    def _validation_error(self, spec: ToolSpec, exc: ValidationError) -> ToolOutcome:
        problems = []
        for err in exc.errors():
            location = ".".join(str(p) for p in err.get("loc", ())) or "(arguments)"
            problems.append({
                "field": location,
                "problem": err.get("msg", "invalid value"),
                "received": _preview(err.get("input")),
            })
        return self._error(
            spec.name, "validation_error",
            message=f"{len(problems)} argument problem(s) in `{spec.name}`.",
            problems=problems,
            how_to_fix=(f"Call `{spec.name}` again with every listed field corrected. "
                        "Keep the fields that were already valid. Use only the argument "
                        "names and value ranges in expected_schema."),
            expected_schema=spec.json_schema(),
            count_as_retry=True)

    def _semantic_error(self, spec: ToolSpec, problem: str) -> ToolOutcome:
        return self._error(
            spec.name, "validation_error",
            message=problem,
            problems=[{"field": "(arguments)", "problem": problem}],
            how_to_fix=f"Call `{spec.name}` again with that corrected.",
            expected_schema=spec.json_schema(),
            count_as_retry=True)

    def _error(self, tool: str, error_type: str, *, message: str, how_to_fix: str,
               count_as_retry: bool = False, **extra: Any) -> ToolOutcome:
        if count_as_retry:
            self.validation_errors += 1
        retries_left = max(0, self.max_validation_retries - self.validation_errors)
        log_event(logger, "ai_tool_call", level=logging.WARNING, tool=tool,
                  outcome=error_type, retries_left=retries_left, detail=message)
        if count_as_retry and self.validation_errors > self.max_validation_retries:
            raise ToolLoopError(
                f"{tool}: still invalid after {self.max_validation_retries} corrective "
                f"retries ({message})")
        payload = {"status": "error", "error_type": error_type, "tool": tool,
                   "message": message, "how_to_fix": how_to_fix,
                   "retries_left": retries_left, **extra}
        return ToolOutcome(final=False, payload=payload, error=True)


def _preview(value: Any, limit: int = 80) -> Any:
    """Echo the offending input back, bounded, so the model can see what it sent."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[:limit] + "..."
