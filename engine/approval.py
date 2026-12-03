"""
Human-in-the-loop approval gate.

No position is opened on the say-so of the model (or of a mechanical rule) alone.
Immediately before an entry is executed the engine asks a human:

    AI decision -> hard risk limits -> ApprovalGate.request() -> open_position()

The request is delivered through a notifier (Telegram, with Approve / Reject
buttons and `/approve <id>` / `/reject <id>` commands) and the engine waits.

The gate is strict and fails closed:

* no answer before the deadline            -> rejected (TIMEOUT)
* no channel available to ask a human      -> rejected (NO_CHANNEL)
* the notifier raises                      -> rejected (NO_CHANNEL)
* only an explicit approval from the authorised chat lets the entry through.

Exits are deliberately NOT gated: closing a position reduces risk, and
stop-losses must never wait for a person.

Every request and its outcome is appended to an audit log
(`memory_store/approvals.jsonl`) and traced as an `approval.request` span.

`HITL_APPROVAL_REQUIRED=false` turns the gate off (entries are then auto-approved
and audited as DISABLED) — meant for back-tests and unattended paper runs only.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, List, Optional

from engine.observability import current_trace_id, log_event, set_attributes, span

logger = logging.getLogger("Approval")

DEFAULT_TIMEOUT_SEC = 120.0
DEFAULT_COOLDOWN_SEC = 600.0


class ApprovalStatus(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    TIMEOUT = "TIMEOUT"
    NO_CHANNEL = "NO_CHANNEL"
    COOLDOWN = "COOLDOWN"
    DISABLED = "DISABLED"


@dataclass
class ApprovalRequest:
    request_id: str
    symbol: str
    side: str                 # LONG / SHORT
    price: float
    soft_sl: float            # stop distance in price points
    hard_sl: float
    tp_r: float
    confidence: float
    reason: str
    source: str               # AI_TIER2 / FALLBACK / REVERSAL ...
    created_ts: float
    expires_ts: float
    trace_id: str = ""


@dataclass
class ApprovalResult:
    status: ApprovalStatus
    request_id: str = ""
    decided_by: str = ""
    latency_sec: float = 0.0
    note: str = ""

    @property
    def approved(self) -> bool:
        return self.status in (ApprovalStatus.APPROVED, ApprovalStatus.DISABLED)

    @property
    def summary(self) -> str:
        text = {
            ApprovalStatus.APPROVED: f"approved by {self.decided_by or 'operator'}",
            ApprovalStatus.REJECTED: f"rejected by {self.decided_by or 'operator'}",
            ApprovalStatus.TIMEOUT: f"no human response in {self.latency_sec:.0f}s",
            ApprovalStatus.NO_CHANNEL: "no approval channel available",
            ApprovalStatus.COOLDOWN: "same entry was declined moments ago (cooldown)",
            ApprovalStatus.DISABLED: "approval gate disabled",
        }[self.status]
        return f"{text} [{self.request_id}]" if self.request_id else text


# notifier(request) -> bool: True if a human was actually asked.
Notifier = Callable[[ApprovalRequest], Awaitable[bool]]


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class _Pending:
    request: ApprovalRequest
    future: "asyncio.Future[ApprovalResult]"


class ApprovalGate:
    def __init__(self, notifier: Optional[Notifier] = None,
                 enabled: Optional[bool] = None,
                 timeout_sec: Optional[float] = None,
                 audit_path: Optional[str] = None,
                 cooldown_sec: Optional[float] = None):
        self.notifier = notifier
        self.enabled = (_env_flag("HITL_APPROVAL_REQUIRED", True)
                        if enabled is None else enabled)
        self.timeout_sec = float(
            timeout_sec if timeout_sec is not None
            else os.getenv("HITL_APPROVAL_TIMEOUT_SEC", DEFAULT_TIMEOUT_SEC))
        # After a human declines (or ignores) an entry, the same symbol+side is not
        # asked again for this long — the engine re-evaluates every few seconds and
        # must not turn one "no" into a stream of identical prompts.
        self.cooldown_sec = float(
            cooldown_sec if cooldown_sec is not None
            else os.getenv("HITL_APPROVAL_COOLDOWN_SEC", DEFAULT_COOLDOWN_SEC))
        self.audit_path = audit_path
        self._pending: Dict[str, _Pending] = {}
        self._declined_until: Dict[tuple, float] = {}

    # ── requesting ────────────────────────────────────────
    async def request(self, *, symbol: str, side: str, price: float,
                      soft_sl: float, hard_sl: float, tp_r: float,
                      confidence: float, reason: str, source: str) -> ApprovalResult:
        """Ask a human to approve an entry and wait for the answer (fail-closed)."""
        now = time.time()
        req = ApprovalRequest(
            request_id=secrets.token_hex(3), symbol=symbol, side=side,
            price=float(price), soft_sl=float(soft_sl), hard_sl=float(hard_sl),
            tp_r=float(tp_r), confidence=float(confidence or 0.0),
            reason=(reason or "")[:300], source=source,
            created_ts=now, expires_ts=now + self.timeout_sec,
        )
        with span("approval.request", **{
                "approval.id": req.request_id, "approval.symbol": symbol,
                "approval.side": side, "approval.source": source,
                "approval.required": self.enabled}) as sp:
            req.trace_id = current_trace_id()
            result = await self._decide(req)
            result.request_id = req.request_id
            result.latency_sec = round(time.time() - now, 3)
            set_attributes(sp, **{"approval.status": result.status.value,
                                  "approval.decided_by": result.decided_by,
                                  "approval.latency_sec": result.latency_sec})
            self._audit(req, result)
            log_event(logger, "approval_decision",
                      level=logging.INFO if result.approved else logging.WARNING,
                      request_id=req.request_id, symbol=symbol, side=side,
                      source=source, status=result.status.value,
                      decided_by=result.decided_by, latency_sec=result.latency_sec)
            return result

    async def _decide(self, req: ApprovalRequest) -> ApprovalResult:
        if not self.enabled:
            return ApprovalResult(ApprovalStatus.DISABLED, note="HITL_APPROVAL_REQUIRED=false")
        if self.notifier is None:
            return ApprovalResult(ApprovalStatus.NO_CHANNEL, note="no notifier configured")

        key = (req.symbol, req.side)
        if time.time() < self._declined_until.get(key, 0.0):
            return ApprovalResult(ApprovalStatus.COOLDOWN,
                                  note="declined recently; not asking again yet")

        future: "asyncio.Future[ApprovalResult]" = asyncio.get_running_loop().create_future()
        self._pending[req.request_id] = _Pending(req, future)
        try:
            try:
                delivered = await self.notifier(req)
            except Exception as exc:
                logger.warning("approval notifier failed: %s", exc)
                delivered = False
            if not delivered:
                return ApprovalResult(ApprovalStatus.NO_CHANNEL,
                                      note="approval request could not be delivered")
            try:
                result = await asyncio.wait_for(future, timeout=self.timeout_sec)
            except asyncio.TimeoutError:
                result = ApprovalResult(ApprovalStatus.TIMEOUT)
            if not result.approved:
                self._declined_until[key] = time.time() + self.cooldown_sec
            return result
        finally:
            self._pending.pop(req.request_id, None)

    # ── answering ─────────────────────────────────────────
    def resolve(self, request_id: str, approve: bool, actor: str = "operator") -> str:
        """Record a human decision. Returns a message for the operator."""
        pending = self._pending.get((request_id or "").strip().lower())
        if pending is None:
            return f"승인 요청 {request_id} 없음 (이미 처리됐거나 만료됨)"
        if pending.future.done():
            return f"승인 요청 {request_id} 은 이미 처리됨"
        status = ApprovalStatus.APPROVED if approve else ApprovalStatus.REJECTED
        pending.future.set_result(ApprovalResult(status, decided_by=actor))
        r = pending.request
        verb = "승인" if approve else "거부"
        return f"{verb} 완료: {r.side} {r.symbol} @ {r.price:.2f} [{r.request_id}]"

    def pending(self) -> List[ApprovalRequest]:
        return [p.request for p in self._pending.values()]

    def handle_command(self, text: str, actor: str = "telegram") -> Optional[str]:
        """Parse `/approve <id>`, `/reject <id>`, `/pending`. None if not ours."""
        parts = (text or "").strip().lstrip("/").split()
        if not parts:
            return None
        head = parts[0].lower()
        if head in ("pending", "대기"):
            items = self.pending()
            if not items:
                return "대기 중인 승인 요청 없음"
            return "\n".join(
                f"[{r.request_id}] {r.side} {r.symbol} @ {r.price:.2f} "
                f"({max(0, r.expires_ts - time.time()):.0f}s 남음)" for r in items)
        if head in ("approve", "승인", "reject", "거부"):
            approve = head in ("approve", "승인")
            if len(parts) < 2:
                items = self.pending()
                if len(items) == 1:     # unambiguous: the only open request
                    return self.resolve(items[0].request_id, approve, actor)
                return "사용법: /approve <id> 또는 /reject <id>  (/pending 으로 목록 확인)"
            return self.resolve(parts[1], approve, actor)
        return None

    # ── audit ─────────────────────────────────────────────
    def _audit(self, req: ApprovalRequest, result: ApprovalResult) -> None:
        if not self.audit_path:
            return
        try:
            directory = os.path.dirname(self.audit_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            record: Dict[str, Any] = asdict(req)
            record.update(status=result.status.value, decided_by=result.decided_by,
                          latency_sec=result.latency_sec, note=result.note)
            with open(self.audit_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as exc:
            logger.warning("approval audit write failed: %s", exc)


def format_request_message(req: ApprovalRequest) -> str:
    """Operator-facing approval prompt (Telegram HTML)."""
    import html
    wait = max(0, int(req.expires_ts - req.created_ts))
    return (
        f"🔐 <b>승인 요청 — {req.side} {html.escape(req.symbol)}</b>\n"
        f"ID: <code>{req.request_id}</code> · 출처: {html.escape(req.source)}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"가격: <b>{req.price:.2f}</b>\n"
        f"손절폭: {req.soft_sl:.2f} (하드 {req.hard_sl:.2f}) · 목표: {req.tp_r:.2f}R\n"
        f"확신도: {req.confidence:.1f}%\n"
        f"근거: {html.escape(req.reason)}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"{wait}초 안에 응답이 없으면 <b>진입하지 않습니다</b>.\n"
        f"/approve {req.request_id}  ·  /reject {req.request_id}"
    )
