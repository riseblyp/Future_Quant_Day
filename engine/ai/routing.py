"""
Task-based model routing.

Each kind of LLM work is matched to the model that suits it, instead of sending
everything to one primary model and using the second only when the first fails.

    high-frequency, latency-sensitive, small output  -> FAST model first
    low-frequency, reasoning-heavy, large output     -> DEEP model first

The other model is always kept as the fallback for that task, so an outage or a
rate limit on one model degrades quality/latency rather than stopping decisions.

Routes can be overridden per task without code changes:

    AI_MODEL_FAST=...                       # replace the fast model everywhere
    AI_MODEL_DEEP=...                       # replace the deep model everywhere
    AI_ROUTE_TIER2_ANALYSIS=modelA,modelB   # explicit chain for one task
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Mapping, Optional, Tuple

FAST_MODEL_DEFAULT = "gemini-3.1-flash-lite"
DEEP_MODEL_DEFAULT = "gemini-3.5-flash"


class AITask(str, Enum):
    """Every distinct job the engine asks an LLM to do."""
    TIER1_SCAN = "tier1_scan"                    # every scan, per asset
    EXIT_CHECK = "exit_check"                    # open profitable position
    NEWS_CLASSIFICATION = "news_classification"  # batch headline sentiment
    TIER2_ANALYSIS = "tier2_analysis"            # entry decision that commits risk
    NARRATIVE = "narrative"                      # hourly market narrative
    DAILY_PLAN = "daily_plan"                    # plan that gates the whole day
    PLAN_REVIEW = "plan_review"                  # 2-hourly plan validity check
    DAILY_REVIEW = "daily_review"                # end-of-day journal
    MEMORY_COMPRESSION = "memory_compression"    # daily/weekly/monthly memory roll-up


class ModelClass(str, Enum):
    FAST = "fast"
    DEEP = "deep"


@dataclass(frozen=True)
class Route:
    task: AITask
    model_class: ModelClass
    rationale: str


# The routing table: one row per task, with the reason for the choice.
ROUTING_TABLE: Tuple[Route, ...] = (
    Route(AITask.TIER1_SCAN, ModelClass.FAST,
          "Runs on every scan for every asset; needs low latency and low cost. "
          "It only screens — anything actionable is escalated to tier 2."),
    Route(AITask.EXIT_CHECK, ModelClass.FAST,
          "Time-critical hold/exit call on an open position; small prompt, binary output."),
    Route(AITask.NEWS_CLASSIFICATION, ModelClass.FAST,
          "Bulk three-way classification of headlines; simple and high volume."),
    Route(AITask.TIER2_ANALYSIS, ModelClass.DEEP,
          "The decision that actually commits risk: weighs memory, calibration, "
          "correlations and the daily plan. Quality matters more than latency."),
    Route(AITask.NARRATIVE, ModelClass.DEEP,
          "Hourly synthesis of news against price action; low frequency, feeds every "
          "later prompt, so errors are expensive."),
    Route(AITask.DAILY_PLAN, ModelClass.DEEP,
          "Built once per day and gates every entry; long structured output."),
    Route(AITask.PLAN_REVIEW, ModelClass.FAST,
          "Conservative status check of an existing plan; short output."),
    Route(AITask.DAILY_REVIEW, ModelClass.DEEP,
          "End-of-day self-critique that is written into long-term memory."),
    Route(AITask.MEMORY_COMPRESSION, ModelClass.DEEP,
          "Lossy compression of memory tiers; mistakes persist for weeks."),
)


class ModelRouter:
    """Resolve an `AITask` to an ordered model chain: [preferred, fallback, ...]."""

    def __init__(self, fast_model: Optional[str] = None, deep_model: Optional[str] = None,
                 env: Optional[Mapping[str, str]] = None):
        env = os.environ if env is None else env
        self.fast_model = fast_model or env.get("AI_MODEL_FAST") or FAST_MODEL_DEFAULT
        self.deep_model = deep_model or env.get("AI_MODEL_DEEP") or DEEP_MODEL_DEFAULT
        self._routes: Dict[AITask, Route] = {r.task: r for r in ROUTING_TABLE}
        self._overrides: Dict[AITask, List[str]] = {}
        for task in AITask:
            raw = env.get(f"AI_ROUTE_{task.name}", "")
            chain = [m.strip() for m in raw.split(",") if m.strip()]
            if chain:
                self._overrides[task] = chain

    def route(self, task: AITask) -> Route:
        return self._routes[task]

    def plan_for(self, task: Optional[AITask]) -> List[str]:
        """Ordered models to try for `task`. Unknown/None -> fast first (cheapest)."""
        if task is None:
            return self._dedupe([self.fast_model, self.deep_model])
        task = AITask(task)
        if task in self._overrides:
            return list(self._overrides[task])
        if self._routes[task].model_class is ModelClass.DEEP:
            return self._dedupe([self.deep_model, self.fast_model])
        return self._dedupe([self.fast_model, self.deep_model])

    def describe(self) -> Dict[str, dict]:
        """Routing table as plain data (logged at start-up, shown in docs/tests)."""
        return {
            route.task.value: {
                "class": route.model_class.value,
                "models": self.plan_for(route.task),
                "rationale": route.rationale,
            }
            for route in ROUTING_TABLE
        }

    @staticmethod
    def _dedupe(models: List[str]) -> List[str]:
        seen: List[str] = []
        for m in models:
            if m and m not in seen:
                seen.append(m)
        return seen
