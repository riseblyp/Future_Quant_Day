"""TieredAI function-calling loop, model routing and prompt redaction (offline)."""
import asyncio
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google.genai import types

from engine.ai import tools as T
from engine.ai.decision import TieredAI
from engine.ai.routing import AITask, ModelClass, ModelRouter, ROUTING_TABLE
from engine.ai.tools import ToolSession


def _call(name, **args):
    """A model turn that requests one function call."""
    part = types.Part.from_function_call(name=name, args=args)
    return SimpleNamespace(
        function_calls=[SimpleNamespace(name=name, args=args)],
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))],
        usage_metadata=None)


def _text(text):
    part = types.Part.from_text(text=text)
    return SimpleNamespace(
        function_calls=None,
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))],
        usage_metadata=None)


class FakeModels:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    async def generate_content(self, model=None, contents=None, config=None):
        # Snapshot: the engine keeps appending to the same conversation list.
        snapshot = list(contents) if isinstance(contents, list) else contents
        self.requests.append(SimpleNamespace(model=model, contents=snapshot, config=config))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _ai(script):
    ai = TieredAI("test-key")          # real SDK types, no network on construction
    models = FakeModels(script)
    ai.client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return ai, models


FALLBACK = {"action": "WAIT", "confidence": 0, "reason": "timeout",
            "tp_r": 1.2, "invalidation": ""}
GOOD = dict(action="LONG", confidence=72.4, reason="플랜 S1 트리거", tp_r=1.6,
            invalidation="21220 이탈")


def _function_responses(request):
    out = []
    for content in request.contents:
        for part in content.parts or []:
            if part.function_response is not None:
                out.append(part.function_response)
    return out


class ToolLoopTests(unittest.TestCase):
    def _run(self, ai, session, task=AITask.TIER2_ANALYSIS, prompt="analyse"):
        return asyncio.run(ai._call(prompt, FALLBACK, task=task, tools=session))

    def test_single_valid_submission(self):
        ai, models = _ai([_call("submit_trade_decision", **GOOD)])
        res = self._run(ai, ToolSession(submit=T.SUBMIT_TRADE_DECISION))
        self.assertEqual(res["action"], "LONG")
        self.assertEqual(len(models.requests), 1)
        cfg = models.requests[0].config
        self.assertEqual(cfg.tools[0].function_declarations[0].name, "submit_trade_decision")
        self.assertEqual(cfg.tool_config.function_calling_config.mode.value, "ANY")
        self.assertTrue(cfg.automatic_function_calling.disable)
        self.assertIsNone(cfg.response_mime_type)

    def test_invalid_arguments_are_fed_back_and_corrected(self):
        ai, models = _ai([
            _call("submit_trade_decision", action="BUY", confidence=140, reason="x"),
            _call("submit_trade_decision", **GOOD),
        ])
        session = ToolSession(submit=T.SUBMIT_TRADE_DECISION)
        res = self._run(ai, session)
        self.assertEqual(res["action"], "LONG")
        self.assertEqual(session.validation_errors, 1)
        self.assertEqual(len(models.requests), 2)
        # The second request carries the structured error as a function response.
        feedback = _function_responses(models.requests[1])
        self.assertEqual(len(feedback), 1)
        self.assertEqual(feedback[0].name, "submit_trade_decision")
        self.assertEqual(feedback[0].response["error_type"], "validation_error")
        self.assertIn("how_to_fix", feedback[0].response)
        self.assertEqual({p["field"] for p in feedback[0].response["problems"]},
                         {"action", "confidence"})

    def test_read_tool_then_submit(self):
        ai, models = _ai([
            _call("get_position_state"),
            _call("submit_trade_decision", **GOOD),
        ])
        session = ToolSession(submit=T.SUBMIT_TRADE_DECISION,
                              read_tools=T.MARKET_READ_TOOLS)
        res = self._run(ai, session)
        self.assertEqual(res["tp_r"], 1.6)
        self.assertEqual(session.calls, ["get_position_state", "submit_trade_decision"])
        reply = _function_responses(models.requests[1])[0]
        self.assertEqual(reply.response["status"], "ok")
        self.assertEqual(reply.response["data"]["state"], "flat")

    def test_text_answer_is_pushed_back_to_the_tool(self):
        ai, models = _ai([_text("I think LONG"), _call("submit_trade_decision", **GOOD)])
        res = self._run(ai, ToolSession(submit=T.SUBMIT_TRADE_DECISION))
        self.assertEqual(res["action"], "LONG")
        last_user = models.requests[1].contents[-1]
        self.assertIn("submit_trade_decision", last_user.parts[0].text)

    def test_final_turn_restricts_to_submit(self):
        ai, models = _ai([_call("get_position_state"), _call("get_position_state"),
                          _call("submit_trade_decision", **GOOD)])
        session = ToolSession(submit=T.SUBMIT_TRADE_DECISION,
                              read_tools=T.MARKET_READ_TOOLS, max_turns=3)
        self._run(ai, session)
        names = [r.config.tool_config.function_calling_config.allowed_function_names
                 for r in models.requests]
        self.assertGreater(len(names[0]), 1)
        self.assertEqual(names[2], ["submit_trade_decision"])

    def test_unrecoverable_model_falls_back_to_next_model_then_default(self):
        bad = lambda: _call("submit_trade_decision", action="BUY")
        ai, models = _ai([bad(), bad(), bad(), bad(), bad(), bad()])
        session = ToolSession(submit=T.SUBMIT_TRADE_DECISION, max_validation_retries=1)
        res = self._run(ai, session)
        self.assertIs(res, FALLBACK)
        used = [r.model for r in models.requests]
        self.assertEqual(used, [ai.router.deep_model] * 2 + [ai.router.fast_model] * 2)

    def test_second_model_can_rescue_the_call(self):
        ai, models = _ai([RuntimeError("503 UNAVAILABLE"),
                          _call("submit_trade_decision", **GOOD)])
        res = self._run(ai, ToolSession(submit=T.SUBMIT_TRADE_DECISION))
        self.assertEqual(res["action"], "LONG")
        self.assertEqual([r.model for r in models.requests],
                         [ai.router.deep_model, ai.router.fast_model])
        self.assertEqual(ai.get_usage()["fallback_calls"], 1)

    def test_prompt_is_redacted_before_it_is_sent(self):
        ai, models = _ai([_call("submit_trade_decision", **GOOD)])
        self._run(ai, ToolSession(submit=T.SUBMIT_TRADE_DECISION),
                  prompt="contact trader@example.com token=abcdef123456")
        sent = models.requests[0].contents[0].parts[0].text
        self.assertNotIn("trader@example.com", sent)
        self.assertNotIn("abcdef123456", sent)

    def test_news_classification_end_to_end(self):
        ai, models = _ai([
            _call("submit_news_sentiments", sentiments=["BULLISH"]),
            _call("submit_news_sentiments", sentiments=["BULLISH", "bearish"]),
        ])
        out = asyncio.run(ai.classify_news_sentiment_batch(["rate cut", "selloff"]))
        self.assertEqual(out, ["BULLISH", "BEARISH"])
        self.assertEqual(models.requests[0].model, ai.router.fast_model)
        feedback = _function_responses(models.requests[1])[0].response
        self.assertIn("2 headlines", feedback["message"])

    def test_json_mode_still_works_without_tools(self):
        ai, models = _ai([SimpleNamespace(text='{"ok": true}', usage_metadata=None)])
        res = asyncio.run(ai._call("p", {"ok": False}))
        self.assertEqual(res, {"ok": True})
        self.assertEqual(models.requests[0].config.response_mime_type, "application/json")
        self.assertEqual(models.requests[0].model, ai.router.fast_model)


class RoutingTests(unittest.TestCase):
    def test_every_task_has_exactly_one_route(self):
        self.assertEqual(sorted(r.task.value for r in ROUTING_TABLE),
                         sorted(t.value for t in AITask))
        for route in ROUTING_TABLE:
            self.assertGreater(len(route.rationale), 30)

    def test_fast_tasks_prefer_fast_model(self):
        r = ModelRouter(fast_model="fast", deep_model="deep", env={})
        for task in (AITask.TIER1_SCAN, AITask.EXIT_CHECK, AITask.NEWS_CLASSIFICATION,
                     AITask.PLAN_REVIEW):
            self.assertEqual(r.plan_for(task), ["fast", "deep"], task)

    def test_reasoning_tasks_prefer_deep_model(self):
        r = ModelRouter(fast_model="fast", deep_model="deep", env={})
        for task in (AITask.TIER2_ANALYSIS, AITask.NARRATIVE, AITask.DAILY_PLAN,
                     AITask.DAILY_REVIEW, AITask.MEMORY_COMPRESSION):
            self.assertEqual(r.plan_for(task), ["deep", "fast"], task)
            self.assertIs(r.route(task).model_class, ModelClass.DEEP)

    def test_env_overrides(self):
        r = ModelRouter(env={"AI_MODEL_FAST": "f2", "AI_MODEL_DEEP": "d2",
                             "AI_ROUTE_TIER2_ANALYSIS": "x, y ,z"})
        self.assertEqual(r.plan_for(AITask.TIER1_SCAN), ["f2", "d2"])
        self.assertEqual(r.plan_for(AITask.TIER2_ANALYSIS), ["x", "y", "z"])

    def test_same_model_is_not_tried_twice(self):
        r = ModelRouter(fast_model="m", deep_model="m", env={})
        self.assertEqual(r.plan_for(AITask.TIER2_ANALYSIS), ["m"])

    def test_describe_lists_all_tasks(self):
        table = ModelRouter(fast_model="fast", deep_model="deep", env={}).describe()
        self.assertEqual(set(table), {t.value for t in AITask})
        self.assertEqual(table["tier2_analysis"]["models"], ["deep", "fast"])


if __name__ == "__main__":
    unittest.main()
