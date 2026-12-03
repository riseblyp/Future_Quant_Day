"""Structured JSON logging, OpenTelemetry tracing and secret/PII redaction."""
import asyncio
import io
import json
import logging
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from engine import observability as obs
from engine.observability import redaction, tracing
from engine.observability.logging_setup import _HANDLER_NAME

# One in-memory exporter for the whole test process (the provider is global).
_EXPORTER = InMemorySpanExporter()
obs.configure_tracing(span_exporter=_EXPORTER, synchronous=True)

FAKE_GOOGLE_KEY = "AIza" + "Sy" + "D" * 33
FAKE_BOT_TOKEN = "1234567890:" + "AA" + "h" * 33


class RedactionTests(unittest.TestCase):
    def tearDown(self):
        redaction.clear_registered_secrets()

    def test_credential_shapes_are_masked(self):
        text = f"key {FAKE_GOOGLE_KEY} bot {FAKE_BOT_TOKEN} Authorization: Bearer abc.def.ghi-123456"
        out = obs.redact(text)
        self.assertNotIn(FAKE_GOOGLE_KEY, out)
        self.assertNotIn(FAKE_BOT_TOKEN, out)
        self.assertNotIn("abc.def.ghi-123456", out)
        self.assertIn("[REDACTED:GOOGLE_API_KEY]", out)
        self.assertIn("[REDACTED:TELEGRAM_TOKEN]", out)

    def test_pii_is_masked(self):
        out = obs.redact("mail jane.doe@example.co.kr or call +82 10-1234-5678 now")
        self.assertNotIn("jane.doe@example.co.kr", out)
        self.assertNotIn("1234-5678", out)
        self.assertIn("[REDACTED:EMAIL]", out)
        self.assertIn("[REDACTED:PHONE]", out)

    def test_key_value_secrets_keep_the_key(self):
        out = obs.redact("login password=hunter2 chat_id=987654321 api_key: 'zzz'")
        self.assertEqual(out, "login password=[REDACTED] chat_id=[REDACTED] api_key: [REDACTED]")

    def test_market_data_is_left_alone(self):
        text = ("[MNQ] 21345.50(IG) T2 | conf=72% | ADX:31 vol 1500000 "
                "ts 1767623400 +1.25% max_tokens=300 tokens: 1200")
        self.assertEqual(obs.redact(text), text)

    def test_registered_secret_values_are_masked_anywhere(self):
        obs.register_secret("s3cr3t-broker-pass", "IG_PASSWORD")
        out = obs.redact("retrying with s3cr3t-broker-pass again")
        self.assertEqual(out, "retrying with [REDACTED:IG_PASSWORD] again")

    def test_env_secrets_are_registered(self):
        os.environ["TELEGRAM_CHAT_ID"] = "55501234567"
        try:
            self.assertGreaterEqual(obs.register_env_secrets(), 1)
            self.assertEqual(obs.redact("sending to 55501234567"),
                             "sending to [REDACTED:TELEGRAM_CHAT_ID]")
        finally:
            del os.environ["TELEGRAM_CHAT_ID"]

    def test_structured_payloads(self):
        out = obs.redact_mapping({
            "api_key": "abc", "bot_token": "t", "telegram_chat_id": 42,
            "input_tokens": 1200, "max_tokens": 300, "symbol": "MNQ",
            "nested": {"password": "p", "note": "write to a@b.io"},
            "list": ["x@y.com", 3],
        })
        self.assertEqual(out["api_key"], obs.REDACTED)
        self.assertEqual(out["bot_token"], obs.REDACTED)
        self.assertEqual(out["telegram_chat_id"], obs.REDACTED)
        self.assertEqual(out["input_tokens"], 1200)       # usage counters are not secrets
        self.assertEqual(out["max_tokens"], 300)
        self.assertEqual(out["symbol"], "MNQ")
        self.assertEqual(out["nested"]["password"], obs.REDACTED)
        self.assertEqual(out["nested"]["note"], "write to [REDACTED:EMAIL]")
        self.assertEqual(out["list"], ["[REDACTED:EMAIL]", 3])

    def test_non_strings_pass_through(self):
        self.assertEqual(obs.redact(12.5), 12.5)
        self.assertIsNone(obs.redact(None))


class JsonLoggingTests(unittest.TestCase):
    def setUp(self):
        self.stream = io.StringIO()
        self.handler = obs.configure_logging(level="INFO", fmt="json", stream=self.stream)
        self.log = logging.getLogger("ObsTest")

    def tearDown(self):
        logging.getLogger().removeHandler(self.handler)
        redaction.clear_registered_secrets()

    def _lines(self):
        return [json.loads(line) for line in self.stream.getvalue().splitlines() if line]

    def test_one_json_object_per_record_with_stable_fields(self):
        self.log.info("scan %s done in %dms", "MNQ", 42)
        rec = self._lines()[-1]
        self.assertEqual(rec["message"], "scan MNQ done in 42ms")
        self.assertEqual(rec["level"], "INFO")
        self.assertEqual(rec["logger"], "ObsTest")
        self.assertEqual(rec["service"], "future-quant-day")
        self.assertRegex(rec["timestamp"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")
        self.assertNotIn("trace_id", rec)          # no active span

    def test_structured_event_fields(self):
        obs.log_event(self.log, "ai_call", task="tier1_scan", latency_ms=812.5,
                      tool_calls=["get_recent_candles", "submit_scan_decision"])
        rec = self._lines()[-1]
        self.assertEqual(rec["event"], "ai_call")
        self.assertEqual(rec["message"], "ai_call")
        self.assertEqual(rec["task"], "tier1_scan")
        self.assertEqual(rec["latency_ms"], 812.5)
        self.assertEqual(rec["tool_calls"], ["get_recent_candles", "submit_scan_decision"])

    def test_secrets_never_reach_the_log(self):
        obs.register_secret("live-chat-777777", "TELEGRAM_CHAT_ID")
        self.log.warning("telegram start (chat_id=%s) key=%s", "live-chat-777777",
                         FAKE_GOOGLE_KEY)
        obs.log_event(self.log, "notify", api_key=FAKE_GOOGLE_KEY,
                      detail="owner is owner@example.com")
        raw = self.stream.getvalue()
        self.assertNotIn("live-chat-777777", raw)
        self.assertNotIn(FAKE_GOOGLE_KEY, raw)
        self.assertNotIn("owner@example.com", raw)
        self.assertEqual(self._lines()[-1]["api_key"], obs.REDACTED)

    def test_redaction_reaches_every_handler(self):
        """The dashboard bridge reads record.getMessage(); it must be masked too."""
        seen = []

        class Capture(logging.Handler):
            def emit(self, record):
                seen.append(record.getMessage())

        cap = Capture()
        logging.getLogger().addHandler(cap)
        try:
            self.log.info("contact %s", "ops@example.com")
        finally:
            logging.getLogger().removeHandler(cap)
        self.assertEqual(seen, ["contact [REDACTED:EMAIL]"])

    def test_log_lines_carry_the_active_trace(self):
        with obs.span("unit.parent") as sp:
            self.log.info("inside")
            trace_id = obs.current_trace_id()
        rec = self._lines()[-1]
        self.assertEqual(rec["trace_id"], trace_id)
        self.assertEqual(rec["span_id"], format(sp.get_span_context().span_id, "016x"))
        self.assertEqual(len(rec["trace_id"]), 32)

    def test_reconfigure_does_not_duplicate_handlers(self):
        again = obs.configure_logging(level="INFO", fmt="json", stream=self.stream)
        named = [h for h in logging.getLogger().handlers if h.get_name() == _HANDLER_NAME]
        self.assertEqual(named, [again])
        self.handler = again

    def test_unencodable_characters_do_not_break_logging(self):
        """Korean Windows consoles are cp949; an em dash must not raise."""
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding="cp949", errors="strict")
        handler = obs.configure_logging(level="INFO", fmt="json", stream=stream)
        errors = []
        old_raise, logging.raiseExceptions = logging.raiseExceptions, True
        handler.handleError = lambda record: errors.append(record)
        try:
            self.log.info("키 미설정 — 확인 필요")
            stream.flush()
        finally:
            logging.raiseExceptions = old_raise
            logging.getLogger().removeHandler(handler)
        self.assertEqual(errors, [])
        text = raw.getvalue().decode("cp949")
        self.assertIn("키 미설정", text)
        self.assertIn("\\u2014", text)

    def test_text_format_is_available(self):
        stream = io.StringIO()
        handler = obs.configure_logging(level="INFO", fmt="text", stream=stream)
        try:
            self.log.info("plain %s", "x@y.io")
            self.assertIn("ObsTest plain [REDACTED:EMAIL]", stream.getvalue())
        finally:
            logging.getLogger().removeHandler(handler)


class TracingTests(unittest.TestCase):
    def setUp(self):
        _EXPORTER.clear()

    def test_nested_spans_share_a_trace(self):
        with obs.span("engine.analyze", **{"asset.symbol": "MNQ"}):
            with obs.span("ai.call", **{"ai.task": "tier2_analysis"}):
                with obs.span("ai.tool", **{"tool.name": "submit_trade_decision"}):
                    pass
        spans = {s.name: s for s in _EXPORTER.get_finished_spans()}
        self.assertEqual(set(spans), {"engine.analyze", "ai.call", "ai.tool"})
        root = spans["engine.analyze"]
        self.assertIsNone(root.parent)
        self.assertEqual(spans["ai.call"].parent.span_id, root.context.span_id)
        self.assertEqual(spans["ai.tool"].parent.span_id, spans["ai.call"].context.span_id)
        self.assertEqual(len({s.context.trace_id for s in spans.values()}), 1)
        self.assertEqual(root.attributes["asset.symbol"], "MNQ")

    def test_span_attributes_are_redacted(self):
        with obs.span("unit.redact", note="mail me a@b.io", payload={"k": FAKE_GOOGLE_KEY},
                      skipped=None, count=3):
            pass
        attrs = _EXPORTER.get_finished_spans()[0].attributes
        self.assertEqual(attrs["note"], "mail me [REDACTED:EMAIL]")
        self.assertNotIn(FAKE_GOOGLE_KEY, attrs["payload"])
        self.assertNotIn("skipped", attrs)
        self.assertEqual(attrs["count"], 3)

    def test_errors_are_recorded_on_the_span(self):
        with self.assertRaises(ValueError):
            with obs.span("unit.fail"):
                raise ValueError("boom")
        s = _EXPORTER.get_finished_spans()[0]
        self.assertEqual(s.status.status_code.name, "ERROR")
        self.assertEqual(s.events[0].name, "exception")

    def test_traced_decorator_async_and_sync(self):
        @obs.traced("unit.async", attributes=lambda x: {"x": x})
        async def work(x):
            return obs.current_trace_id(), x * 2

        @obs.traced()
        def plain():
            return "ok"

        trace_id, doubled = asyncio.run(work(21))
        self.assertEqual(doubled, 42)
        self.assertEqual(plain(), "ok")
        spans = {s.name: s for s in _EXPORTER.get_finished_spans()}
        self.assertEqual(spans["unit.async"].attributes["x"], 21)
        self.assertEqual(format(spans["unit.async"].context.trace_id, "032x"), trace_id)
        self.assertTrue(any(name.endswith("plain") for name in spans))

    def test_no_span_means_empty_ids(self):
        self.assertEqual(obs.current_trace_id(), "")
        self.assertEqual(obs.current_span_id(), "")

    def test_file_exporter_writes_json_lines(self):
        with obs.span("unit.file", who="x@y.io"):
            pass
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "logs", "traces.jsonl")
            exporter = tracing._build_file_exporter(path)
            exporter.export(_EXPORTER.get_finished_spans())
            with open(path, encoding="utf-8") as f:
                row = json.loads(f.readline())
        self.assertEqual(row["name"], "unit.file")
        self.assertEqual(len(row["trace_id"]), 32)
        self.assertEqual(row["status"], "UNSET")
        self.assertEqual(row["attributes"]["who"], "[REDACTED:EMAIL]")
        self.assertGreaterEqual(row["duration_ms"], 0)


class IntentOutcomeLinkTests(unittest.TestCase):
    """A decision and its later market outcome are joined by trace id."""

    def test_shadow_verdict_keeps_the_decision_trace(self):
        from engine.analysis import shadow_tracker as st
        with tempfile.TemporaryDirectory() as tmp:
            tracker = st.ShadowTracker(memory_root=tmp)
            with obs.span("engine.analyze"):
                trace_id = obs.current_trace_id()
                tracker.record_verdict("MNQ", 21000.0, "LONG", 72.5, 2, "돌파")
            self.assertEqual(tracker._pending[0].trace_id, trace_id)

            tracker._pending[0].ts -= st.EVAL_AFTER_SEC + 1     # make it due
            tracker.update_price("MNQ", 21000.0 * 1.01)
            tracker.resolve_due()
            with open(tracker.path, encoding="utf-8") as f:
                row = json.loads(f.readline())
        self.assertEqual(row["trace_id"], trace_id)
        self.assertEqual(row["action"], "LONG")
        self.assertIn("verdict_type", row)

    def test_ai_call_emits_span_and_structured_log(self):
        from types import SimpleNamespace
        from engine.ai.decision import TieredAI
        _EXPORTER.clear()
        stream = io.StringIO()
        handler = obs.configure_logging(level="INFO", fmt="json", stream=stream)
        try:
            ai = TieredAI("test-key")

            class Models:
                async def generate_content(self, **kw):
                    return SimpleNamespace(text='{"action": "WAIT", "confidence": 12.5}',
                                           usage_metadata=None)
            ai.client = SimpleNamespace(aio=SimpleNamespace(models=Models()))
            asyncio.run(ai._call("p", {"action": "WAIT"}))
        finally:
            logging.getLogger().removeHandler(handler)
        call = [s for s in _EXPORTER.get_finished_spans() if s.name == "ai.call"][0]
        self.assertEqual(call.attributes["ai.outcome"], "ok")
        self.assertEqual(call.attributes["ai.action"], "WAIT")
        events = [json.loads(l) for l in stream.getvalue().splitlines()]
        rec = [e for e in events if e.get("event") == "ai_call"][0]
        self.assertEqual(rec["outcome"], "ok")
        self.assertEqual(rec["confidence"], 12.5)
        self.assertEqual(rec["trace_id"], format(call.context.trace_id, "032x"))


if __name__ == "__main__":
    unittest.main()
