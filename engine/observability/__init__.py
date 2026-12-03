"""
Observability: structured JSON logging, OpenTelemetry tracing, secret/PII redaction.

    from engine.observability import configure_logging, configure_tracing
    configure_logging()     # JSON logs on stdout, redacted, trace-correlated
    configure_tracing()     # spans to OTLP or logs/traces.jsonl
"""
from engine.observability.logging_setup import (
    StructuredJsonFormatter, configure_logging, install_redaction, log_event,
)
from engine.observability.redaction import (
    REDACTED, redact, redact_mapping, redact_value, register_env_secrets,
    register_secret,
)
from engine.observability.tracing import (
    add_event, configure_tracing, current_span_id, current_trace_id, get_tracer,
    set_attributes, span, traced,
)

__all__ = [
    "REDACTED", "StructuredJsonFormatter", "add_event", "configure_logging",
    "configure_tracing", "current_span_id", "current_trace_id", "get_tracer",
    "install_redaction", "log_event", "redact", "redact_mapping", "redact_value",
    "register_env_secrets", "register_secret", "set_attributes", "span", "traced",
]
