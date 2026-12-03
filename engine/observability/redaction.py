"""
Secret / PII redaction.

Every log line, trace attribute and LLM prompt in this project passes through
`redact()` before it leaves the process. Two layers are applied:

1. Exact-value masking — the real secret values loaded from the environment
   (API keys, bot token, chat id, broker credentials) are registered at start-up
   and replaced wherever they appear, whatever the surrounding text looks like.
2. Pattern masking — well-known credential shapes (Google API keys, Telegram
   bot tokens, bearer tokens, private keys, `key=value` secrets) and personal
   data (e-mail addresses, international phone numbers).

The functions are pure and dependency-free so they can be used from logging,
tracing and the AI layer alike.
"""
from __future__ import annotations

import os
import re
import threading
from typing import Any, Dict, Iterable, List, Mapping, Pattern, Tuple

REDACTED = "[REDACTED]"

# Environment variables whose *values* must never appear in output.
SECRET_ENV_VARS: Tuple[str, ...] = (
    "GEMINI_API_KEY",
    "TELEGRAM_TOKEN",
    "TELEGRAM_CHAT_ID",
    "IG_API_KEY",
    "IG_USERNAME",
    "IG_PASSWORD",
    "IG_ACCOUNT_ID",
    "OTEL_EXPORTER_OTLP_HEADERS",
)

# Mapping keys whose values are masked wholesale in structured payloads.
SENSITIVE_KEYS: Tuple[str, ...] = (
    "api_key", "apikey", "token", "secret", "password", "passwd",
    "authorization", "chat_id", "account_id", "cookie", "cst",
    "x-security-token", "email", "phone",
)

_MIN_SECRET_LEN = 6   # shorter values would mask ordinary words/numbers

_PATTERNS: List[Tuple[str, Pattern[str]]] = [
    ("PRIVATE_KEY", re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        re.DOTALL)),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}")),
    ("TELEGRAM_TOKEN", re.compile(r"\b\d{8,10}:[A-Za-z0-9_\-]{30,}")),
    ("BEARER_TOKEN", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]{12,}=*")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    # International format only (+CC ...). Bare digit runs are left alone so that
    # prices, volumes and timestamps are never mistaken for phone numbers.
    ("PHONE", re.compile(r"(?<![\w.])\+\d{1,3}[\s\-]?\(?\d{1,4}\)?(?:[\s\-]?\d{2,4}){2,3}\b")),
]

# key=value / key: value secrets. The key is kept, the value is masked.
_KV_PATTERN = re.compile(
    r"(?i)\b(api[_\-]?key|access[_\-]?token|bot[_\-]?token|token|secret|password|passwd|"
    r"authorization|chat[_\-]?id)\b(\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s\"',;)]+)"
)

_lock = threading.Lock()
_exact_secrets: Dict[str, str] = {}   # value -> label


def register_secret(value: str, label: str = "SECRET") -> None:
    """Register a literal secret value to be masked everywhere it appears."""
    if not value:
        return
    value = str(value)
    if len(value) < _MIN_SECRET_LEN:
        return
    with _lock:
        _exact_secrets[value] = label


def register_env_secrets(names: Iterable[str] = SECRET_ENV_VARS) -> int:
    """Register the current values of secret-bearing environment variables."""
    count = 0
    for name in names:
        value = os.environ.get(name, "")
        if value:
            register_secret(value, name)
            count += 1
    return count


def clear_registered_secrets() -> None:
    """Forget all registered literal secrets (used by tests)."""
    with _lock:
        _exact_secrets.clear()


def redact(text: Any) -> Any:
    """Return `text` with secrets and PII masked. Non-strings are returned as-is."""
    if not isinstance(text, str) or not text:
        return text
    out = text
    with _lock:
        # Longest first so a secret that contains another is masked whole.
        exact = sorted(_exact_secrets.items(), key=lambda kv: len(kv[0]), reverse=True)
    for value, label in exact:
        if value in out:
            out = out.replace(value, f"[REDACTED:{label}]")
    for label, pattern in _PATTERNS:
        out = pattern.sub(f"[REDACTED:{label}]", out)
    out = _KV_PATTERN.sub(_mask_kv, out)
    return out


def _mask_kv(match: "re.Match[str]") -> str:
    value = match.group(3)
    if value.startswith("[REDACTED"):
        return match.group(0)
    return f"{match.group(1)}{match.group(2)}{REDACTED}"


def _is_sensitive_key(key: Any) -> bool:
    # Whole key or trailing segment only: `bot_token` is sensitive, while
    # `input_tokens` / `max_tokens` (usage counters) are not.
    k = str(key).lower()
    return any(k == s or k.endswith("_" + s) or k.endswith("-" + s)
               for s in SENSITIVE_KEYS)


def redact_value(value: Any) -> Any:
    """Recursively redact strings inside dicts / lists / tuples."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, Mapping):
        return redact_mapping(value)
    if isinstance(value, (list, tuple, set)):
        return [redact_value(v) for v in value]
    return value


def redact_mapping(data: Mapping[str, Any]) -> Dict[str, Any]:
    """Redact a structured payload: sensitive keys wholesale, other strings by pattern."""
    out: Dict[str, Any] = {}
    for key, value in data.items():
        if _is_sensitive_key(key) and value not in (None, "", 0, False):
            out[key] = REDACTED
        else:
            out[key] = redact_value(value)
    return out
