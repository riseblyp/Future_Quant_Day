"""
Distributed tracing (OpenTelemetry).

One trace covers one unit of work end to end, e.g. a scan of one asset:

    engine.analyze
      └─ ai.call                 (task, model, tokens, fallback used)
           └─ ai.tool            (one span per tool call, incl. validation errors)
      └─ approval.request        (human-in-the-loop gate, decision + latency)
      └─ position.open

Until `configure_tracing()` is called the OpenTelemetry API hands out no-op
spans, so importing this module (and running the test-suite) has no side effects.

Exporter selection (`OTEL_TRACES_EXPORTER`):
    otlp     OTLP/HTTP to `OTEL_EXPORTER_OTLP_ENDPOINT` (Jaeger, Tempo, Cloud Trace
             via the OpenTelemetry Collector, ...). Default when the endpoint is set.
    file     One JSON object per span appended to `OTEL_TRACES_FILE`
             (default `logs/traces.jsonl`). Default otherwise.
    console  Spans printed to stdout.
    none     Tracing disabled.

All attribute values are passed through `redact()` before they are attached to
a span, so secrets and PII never reach an exporter.
"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import threading
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, Optional, Sequence

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from engine.observability.redaction import redact

logger = logging.getLogger("Tracing")

SERVICE_NAME = "future-quant-day"
_TRACER_NAME = "future_quant_day"
_configured = False
_config_lock = threading.Lock()

_PRIMITIVES = (str, bool, int, float)


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(_TRACER_NAME)


def _clean_attr(value: Any) -> Any:
    """Coerce a value into an OpenTelemetry-legal, redacted attribute value."""
    if value is None:
        return None
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, _PRIMITIVES):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(v, _PRIMITIVES) for v in value):
        return [redact(v) if isinstance(v, str) else v for v in value]
    try:
        return redact(json.dumps(value, ensure_ascii=False, default=str))
    except Exception:
        return redact(str(value))


def set_attributes(span: Span, **attributes: Any) -> None:
    """Attach redacted attributes to `span`. None values are skipped."""
    for key, value in attributes.items():
        cleaned = _clean_attr(value)
        if cleaned is not None:
            span.set_attribute(key, cleaned)


def add_event(name: str, **attributes: Any) -> None:
    """Add a redacted event to the current span (no-op outside a span)."""
    span = trace.get_current_span()
    cleaned = {k: _clean_attr(v) for k, v in attributes.items()}
    span.add_event(name, {k: v for k, v in cleaned.items() if v is not None})


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Span]:
    """Start a child span. Exceptions are recorded and re-raised."""
    with get_tracer().start_as_current_span(name) as current:
        set_attributes(current, **attributes)
        try:
            yield current
        except Exception as exc:
            current.record_exception(exc)
            current.set_status(Status(StatusCode.ERROR, redact(str(exc))[:200]))
            raise


def traced(name: Optional[str] = None,
           attributes: Optional[Callable[..., Dict[str, Any]]] = None) -> Callable:
    """Decorator: run a sync or async function inside a span.

    `attributes(*args, **kwargs)` may return span attributes derived from the call.
    """
    def decorator(func: Callable) -> Callable:
        span_name = name or func.__qualname__

        def _attrs(args: Sequence[Any], kwargs: Dict[str, Any]) -> Dict[str, Any]:
            if attributes is None:
                return {}
            try:
                return attributes(*args, **kwargs) or {}
            except Exception:
                return {}

        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with span(span_name, **_attrs(args, kwargs)):
                    return await func(*args, **kwargs)
            return async_wrapper

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            with span(span_name, **_attrs(args, kwargs)):
                return func(*args, **kwargs)
        return sync_wrapper
    return decorator


def current_trace_id() -> str:
    """32-hex trace id of the active span, or '' when there is none."""
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else ""


def current_span_id() -> str:
    """16-hex span id of the active span, or '' when there is none."""
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.span_id, "016x") if ctx.is_valid else ""


def _build_file_exporter(path: str):
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

    class JsonlFileSpanExporter(SpanExporter):
        """Append finished spans to a JSON-lines file (local, collector-free)."""

        def __init__(self, file_path: str):
            self._path = file_path
            self._lock = threading.Lock()
            directory = os.path.dirname(file_path)
            if directory:
                os.makedirs(directory, exist_ok=True)

        def export(self, spans):  # type: ignore[override]
            try:
                lines = []
                for s in spans:
                    ctx = s.get_span_context()
                    lines.append(json.dumps({
                        "name": s.name,
                        "trace_id": format(ctx.trace_id, "032x"),
                        "span_id": format(ctx.span_id, "016x"),
                        "parent_span_id": (format(s.parent.span_id, "016x")
                                           if s.parent else None),
                        "start_unix_nano": s.start_time,
                        "end_unix_nano": s.end_time,
                        "duration_ms": round((s.end_time - s.start_time) / 1e6, 3),
                        "status": s.status.status_code.name,
                        "attributes": {k: _clean_attr(v) if isinstance(v, str) else
                                       (list(v) if isinstance(v, tuple) else v)
                                       for k, v in (s.attributes or {}).items()},
                        "events": [{"name": e.name,
                                    "attributes": dict(e.attributes or {})}
                                   for e in s.events],
                    }, ensure_ascii=False, default=str))
                with self._lock, open(self._path, "a", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
                return SpanExportResult.SUCCESS
            except Exception as exc:   # never let tracing break the engine
                logger.warning("trace file export failed: %s", exc)
                return SpanExportResult.FAILURE

        def shutdown(self) -> None:
            return None

    return JsonlFileSpanExporter(path)


def configure_tracing(service_name: str = SERVICE_NAME,
                      exporter: Optional[str] = None,
                      span_exporter: Any = None,
                      synchronous: bool = False):
    """Install the global TracerProvider. Idempotent; returns the provider (or None).

    `span_exporter` injects a ready-made exporter (used by tests); otherwise the
    exporter is chosen from `exporter` / `OTEL_TRACES_EXPORTER` as described above.
    """
    global _configured
    with _config_lock:
        if _configured:
            return trace.get_tracer_provider()

        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import (
            BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor,
        )

        endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
        kind = (exporter or os.getenv("OTEL_TRACES_EXPORTER", "")
                or ("otlp" if endpoint else "file")).strip().lower()

        if span_exporter is None:
            if kind == "none":
                logger.info("tracing disabled (OTEL_TRACES_EXPORTER=none)")
                return None
            if kind == "otlp":
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )
                span_exporter = OTLPSpanExporter()   # endpoint/headers from OTEL_* env
            elif kind == "console":
                span_exporter = ConsoleSpanExporter()
            else:
                kind = "file"
                span_exporter = _build_file_exporter(
                    os.getenv("OTEL_TRACES_FILE", os.path.join("logs", "traces.jsonl")))

        provider = TracerProvider(resource=Resource.create({
            "service.name": os.getenv("OTEL_SERVICE_NAME", service_name),
            "deployment.environment": os.getenv("DEPLOY_ENV", "local"),
        }))
        processor = (SimpleSpanProcessor(span_exporter) if synchronous
                     else BatchSpanProcessor(span_exporter))
        provider.add_span_processor(processor)
        trace.set_tracer_provider(provider)
        _configured = True
        logger.info("tracing configured (exporter=%s)", kind)
        return provider
