"""LLM tool layer: declarations, schema validation, guided error recovery."""
import os
import re
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.ai import tools as T
from engine.ai.tools import ToolContext, ToolLoopError, ToolSession


def _bars(n=30):
    idx = pd.date_range("2026-01-05 09:30", periods=n, freq="1min")
    return pd.DataFrame({
        "Open": [100.0 + i for i in range(n)], "High": [101.0 + i for i in range(n)],
        "Low": [99.0 + i for i in range(n)], "Close": [100.5 + i for i in range(n)],
        "Volume": [1000.0] * n,
    }, index=idx)


def _has_ref(node):
    if isinstance(node, dict):
        return "$ref" in node or "$defs" in node or any(_has_ref(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_ref(v) for v in node)
    return False


class ToolDeclarationTests(unittest.TestCase):
    def test_names_are_verb_noun_snake_case(self):
        for name in T.ALL_TOOLS:
            self.assertRegex(name, r"^(get|recall|submit)_[a-z_]+$")

    def test_terminal_flag_matches_submit_prefix(self):
        for name, spec in T.ALL_TOOLS.items():
            self.assertEqual(spec.terminal, name.startswith("submit_"), name)
            self.assertEqual(spec.handler is None, spec.terminal, name)

    def test_every_tool_has_a_real_docstring(self):
        for name, spec in T.ALL_TOOLS.items():
            self.assertGreaterEqual(len(spec.description), 80, name)

    def test_every_argument_is_typed_and_described(self):
        for name, spec in T.ALL_TOOLS.items():
            schema = spec.json_schema()
            self.assertEqual(schema["type"], "object", name)
            self.assertIs(schema.get("additionalProperties"), False, name)
            for arg, prop in schema.get("properties", {}).items():
                self.assertTrue(prop.get("description"), f"{name}.{arg} lacks description")

    def test_schemas_are_self_contained(self):
        for name, spec in T.ALL_TOOLS.items():
            self.assertFalse(_has_ref(spec.json_schema()), f"{name} schema has $ref/$defs")

    def test_declarations_are_accepted_by_the_gemini_sdk(self):
        from google.genai import types
        for name, spec in T.ALL_TOOLS.items():
            decl = types.FunctionDeclaration(**spec.declaration())
            self.assertEqual(decl.name, name)
            self.assertTrue(decl.parameters_json_schema)

    def test_bounds_are_in_the_schema(self):
        props = T.SUBMIT_TRADE_DECISION.json_schema()["properties"]
        self.assertEqual(props["confidence"]["minimum"], 0.0)
        self.assertEqual(props["confidence"]["maximum"], 100.0)
        self.assertEqual(sorted(props["action"]["enum"]), ["EXIT", "LONG", "SHORT", "WAIT"])


class DispatchTests(unittest.TestCase):
    def _session(self, **kw):
        ctx = ToolContext(symbol="MNQ", df_1m=_bars(), df_5m=_bars(),
                          news_ctx={"news_bias": "BULLISH", "news_headlines": [
                              {"headline": "Fed cuts", "sentiment": "BULLISH",
                               "minutes_ago": 3, "is_breaking": True},
                              {"headline": "Old story", "sentiment": "NEUTRAL",
                               "minutes_ago": 90, "is_breaking": False}]})
        return ToolSession(submit=T.SUBMIT_TRADE_DECISION,
                           read_tools=T.MARKET_READ_TOOLS, context=ctx, **kw)

    def test_valid_submission_is_final(self):
        out = self._session().dispatch("submit_trade_decision", {
            "action": "LONG", "confidence": 71.3, "reason": "돌파 확인",
            "tp_r": 1.5, "invalidation": "VWAP 이탈"})
        self.assertTrue(out.final)
        self.assertEqual(out.payload["action"], "LONG")
        self.assertEqual(out.payload["tp_r"], 1.5)

    def test_defaults_and_normalisation(self):
        out = self._session().dispatch("submit_trade_decision", {
            "action": " wait ", "confidence": "0", "reason": "관망"})
        self.assertTrue(out.final)
        self.assertEqual(out.payload["action"], "WAIT")
        self.assertEqual(out.payload["confidence"], 0.0)
        self.assertEqual(out.payload["tp_r"], 1.2)

    def test_validation_error_tells_the_model_how_to_fix_it(self):
        s = self._session()
        out = s.dispatch("submit_trade_decision", {
            "action": "BUY", "confidence": 150, "reason": "x"})
        self.assertFalse(out.final)
        self.assertTrue(out.error)
        p = out.payload
        self.assertEqual(p["status"], "error")
        self.assertEqual(p["error_type"], "validation_error")
        fields = {prob["field"]: prob for prob in p["problems"]}
        self.assertIn("action", fields)
        self.assertIn("confidence", fields)
        self.assertEqual(fields["action"]["received"], "BUY")
        self.assertEqual(fields["confidence"]["received"], 150)
        self.assertIn("submit_trade_decision", p["how_to_fix"])
        self.assertIn("properties", p["expected_schema"])
        self.assertEqual(p["retries_left"], s.max_validation_retries - 1)

    def test_missing_and_unknown_arguments_are_reported(self):
        out = self._session().dispatch("submit_trade_decision", {
            "action": "LONG", "confidence": 70, "size": 3})
        fields = {p["field"] for p in out.payload["problems"]}
        self.assertEqual(fields, {"reason", "size"})

    def test_recovery_after_one_bad_call(self):
        s = self._session()
        self.assertFalse(s.dispatch("submit_trade_decision", {"action": "BUY"}).final)
        out = s.dispatch("submit_trade_decision", {
            "action": "SHORT", "confidence": 66.6, "reason": "되돌림 실패"})
        self.assertTrue(out.final)
        self.assertEqual(s.validation_errors, 1)

    def test_retry_budget_is_enforced(self):
        s = self._session(max_validation_retries=2)
        s.dispatch("submit_trade_decision", {"action": "BUY"})
        s.dispatch("submit_trade_decision", {"action": "BUY"})
        with self.assertRaises(ToolLoopError):
            s.dispatch("submit_trade_decision", {"action": "BUY"})

    def test_unknown_tool_lists_the_available_ones(self):
        out = self._session().dispatch("place_order", {"qty": 1})
        self.assertEqual(out.payload["error_type"], "unknown_tool")
        self.assertIn("submit_trade_decision", out.payload["available_tools"])
        self.assertFalse(out.final)

    def test_read_tool_returns_data(self):
        out = self._session().dispatch("get_recent_candles", {"timeframe": "1m", "bars": 5})
        self.assertFalse(out.final)
        self.assertEqual(out.payload["status"], "ok")
        data = out.payload["data"]
        self.assertEqual(data["count"], 5)
        self.assertEqual(data["bars"][-1]["t"], "NOW")
        self.assertEqual(data["bars"][0]["t"], "T-4")

    def test_read_tool_argument_bounds(self):
        out = self._session().dispatch("get_recent_candles", {"timeframe": "1h", "bars": 500})
        self.assertEqual(out.payload["error_type"], "validation_error")
        self.assertEqual({p["field"] for p in out.payload["problems"]}, {"timeframe", "bars"})

    def test_news_tool_filters_breaking(self):
        out = self._session().dispatch("get_news_headlines", {"breaking_only": True})
        self.assertEqual(out.payload["data"]["count"], 1)
        self.assertEqual(out.payload["data"]["headlines"][0]["headline"], "Fed cuts")

    def test_position_tool_reports_flat(self):
        out = self._session().dispatch("get_position_state", {})
        self.assertEqual(out.payload["data"]["state"], "flat")

    def test_failing_read_tool_becomes_guidance_not_a_crash(self):
        s = self._session()
        s.context.df_1m = object()      # .tail() will raise
        s.context.df_1m_empty = False
        class Boom:
            empty = False
            def tail(self, n):
                raise RuntimeError("feed down")
        s.context.df_1m = Boom()
        out = s.dispatch("get_recent_candles", {"timeframe": "1m", "bars": 5})
        self.assertEqual(out.payload["error_type"], "tool_execution_error")
        self.assertIn("submit_trade_decision", out.payload["how_to_fix"])
        self.assertEqual(s.validation_errors, 0)   # not the model's fault

    def test_last_turn_only_offers_the_submit_tool(self):
        s = self._session()
        self.assertGreater(len(s.allowed_names()), 1)
        self.assertEqual(s.allowed_names(final_turn=True), ["submit_trade_decision"])

    def test_semantic_check_feeds_back(self):
        def need_three(parsed):
            return None if len(parsed.sentiments) == 3 else "need exactly 3 labels"
        s = ToolSession(submit=T.SUBMIT_NEWS_SENTIMENTS, extra_check=need_three)
        bad = s.dispatch("submit_news_sentiments", {"sentiments": ["BULLISH"]})
        self.assertEqual(bad.payload["message"], "need exactly 3 labels")
        good = s.dispatch("submit_news_sentiments",
                          {"sentiments": ["bullish", "BEARISH", "neutral"]})
        self.assertEqual(good.payload["sentiments"], ["BULLISH", "BEARISH", "NEUTRAL"])

    def test_daily_plan_is_keyed_by_symbol_for_the_engine(self):
        s = ToolSession(submit=T.SUBMIT_DAILY_PLAN)
        out = s.dispatch("submit_daily_plan", {"date": "2026-01-05", "assets": [{
            "symbol": "MNQ", "bias": "long", "bias_reason": "추세",
            "key_levels": {"support": 21000, "resistance": 21300},
            "scenarios": [{"id": "S1", "trigger": "21300 돌파", "direction": "LONG",
                           "target": 21450, "invalidation": 21220, "priority": "primary"}],
        }]})
        self.assertTrue(out.final)
        plan = out.payload
        self.assertEqual(list(plan["assets"]), ["MNQ"])
        self.assertEqual(plan["assets"]["MNQ"]["bias"], "LONG")
        self.assertEqual(plan["assets"]["MNQ"]["scenarios"][0]["invalidation"], 21220)
        self.assertNotIn("symbol", plan["assets"]["MNQ"])


if __name__ == "__main__":
    unittest.main()
