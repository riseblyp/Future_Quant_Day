"""
Structured JSON logging.

`configure_logging()` replaces the plain-text `logging.basicConfig` set-up with
one JSON object per line (python-json-logger), e.g.

    {"timestamp": "2026-08-22T13:30:05.123Z", "level": "INFO", "logger": "TieredAI",
     "message": "ai_call", "event": "ai_call", "task": "tier1_scan",
     "model": "gemini-3.1-flash-lite", "trace_id": "4bf9...", "span_id": "00f0..."}

Three things happen to every record, without touching any existing
`logger.info(...)` call site:

* redaction  — the formatted message and all structured fields go through
               `redact()` (secrets + PII), via a LogRecord factory so that every
               handler (stdout, dashboard bridge, files) sees the masked text;
* correlation — the active OpenTelemetry `trace_id` / `span_id` are attached,
               so a log line can be joined to its trace;
* structure  — `log_event(logger, "name", key=value, ...)` emits queryable
               fields instead of values baked into a sentence.

`LOG_FORMAT=text` switches back to a human-readable console format (redaction
and trace correlation stay on). `LOG_LEVEL` sets the root level.
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional, TextIO

from pythonjsonlogger.json import JsonFormatter

from engine.observability.redaction import (
    redact, redact_mapping, register_env_secrets,
)
from engine.observability.tracing import SERVICE_NAME, current_span_id, current_trace_id

_HANDLER_NAME = "fqd-structured"
_factory_installed = False
_original_factory = logging.getLogRecordFactory()


def _redacting_record_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
    """Create the record, then freeze its message in redacted form."""
    record = _original_factory(*args, **kwargs)
    try:
        record.msg = redact(record.getMessage())
        record.args = None
    except Exception:
        # A malformed format string must not take logging down; mask the raw text.
        record.msg = redact(str(record.msg))
        record.args = None
    record.trace_id = current_trace_id()
    record.span_id = current_span_id()
    return record


def install_redaction() -> None:
    """Install the redacting LogRecord factory (idempotent)."""
    global _factory_installed
    if not _factory_installed:
        logging.setLogRecordFactory(_redacting_record_factory)
        _factory_installed = True


class StructuredJsonFormatter(JsonFormatter):
    """JSON formatter with stable field names, trace ids and field redaction."""

    def add_fields(self, log_data: Dict[str, Any], record: logging.LogRecord,
                   message_dict: Dict[str, Any]) -> None:
        super().add_fields(log_data, record, message_dict)
        log_data["timestamp"] = datetime.fromtimestamp(
            record.created, tz=timezone.utc).isoformat(timespec="milliseconds").replace(
                "+00:00", "Z")
        log_data["level"] = record.levelname
        log_data["logger"] = record.name
        log_data["service"] = SERVICE_NAME
        for key in ("trace_id", "span_id"):
            value = getattr(record, key, "") or log_data.get(key, "")
            if value:
                log_data[key] = value
            else:
                log_data.pop(key, None)

    def process_log_record(self, log_data: Dict[str, Any]) -> Dict[str, Any]:
        return super().process_log_record(redact_mapping(log_data))


class _TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        trace_id = getattr(record, "trace_id", "")
        return f"{base} trace={trace_id[:8]}" if trace_id else base


def configure_logging(level: Optional[str] = None, fmt: Optional[str] = None,
                      stream: Optional[TextIO] = None) -> logging.Handler:
    """Configure root logging. Safe to call more than once (handler is replaced)."""
    register_env_secrets()
    install_redaction()

    level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    fmt_name = (fmt or os.getenv("LOG_FORMAT", "json")).lower()

    stream = stream or sys.stdout
    # A console whose code page cannot encode a character (e.g. cp949 and "—")
    # must not make the log call fail: escape what cannot be written.
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(errors="backslashreplace")
        except Exception:
            pass
    handler = logging.StreamHandler(stream)
    handler.set_name(_HANDLER_NAME)
    if fmt_name == "text":
        handler.setFormatter(_TextFormatter(
            "%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S"))
    else:
        handler.setFormatter(StructuredJsonFormatter(
            "%(message)s", json_ensure_ascii=False))

    root = logging.getLogger()
    for existing in list(root.handlers):
        if existing.get_name() == _HANDLER_NAME:
            root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(getattr(logging, level_name, logging.INFO))
    return handler


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO,
              **fields: Any) -> None:
    """Emit a structured event: `message` = event name, the rest as JSON fields."""
    logger.log(level, event, extra={"event": event, **fields})
