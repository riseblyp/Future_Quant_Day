"""
Lightweight async event bus for the web dashboard.

Design goals:
- Zero impact on engine logic (publish is non-blocking, fire-and-forget)
- Bounded memory (ring buffer, slow-subscriber drop policy)
- Usable from any thread via `publish_threadsafe`
"""
from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Set

_DEFAULT_BUFFER = 500
_SUBSCRIBER_QUEUE_MAX = 1000


class EventBus:
    def __init__(self, max_buffer: int = _DEFAULT_BUFFER):
        self._buffer: deque = deque(maxlen=max_buffer)
        self._subscribers: Set[asyncio.Queue] = set()
        self._seq: int = 0
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Record the loop that owns subscriber queues (for cross-thread publish)."""
        self._loop = loop

    def publish(self, event_type: str, payload: Dict[str, Any], level: str = "info") -> None:
        with self._lock:
            self._seq += 1
            ev = {
                "seq": self._seq,
                "ts": time.time(),
                "type": event_type,
                "level": level,
                "payload": payload,
            }
            self._buffer.append(ev)
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(ev)
            except asyncio.QueueFull:
                # Slow subscriber — drop newest for this sub; snapshot endpoint
                # still lets them recover missed history.
                pass

    def publish_threadsafe(self, event_type: str, payload: Dict[str, Any], level: str = "info") -> None:
        """Publish from a non-asyncio thread (e.g. logging handler from worker thread)."""
        loop = self._loop
        if loop and loop.is_running():
            try:
                loop.call_soon_threadsafe(self.publish, event_type, payload, level)
                return
            except RuntimeError:
                pass
        # Fallback: still append to ring buffer, just skip live fanout
        with self._lock:
            self._seq += 1
            self._buffer.append({
                "seq": self._seq,
                "ts": time.time(),
                "type": event_type,
                "level": level,
                "payload": payload,
            })

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=_SUBSCRIBER_QUEUE_MAX)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def snapshot(self, limit: int = 200, types: Optional[Iterable[str]] = None) -> List[dict]:
        with self._lock:
            items = list(self._buffer)
        if types:
            tset = set(types)
            items = [e for e in items if e["type"] in tset]
        if limit and len(items) > limit:
            items = items[-limit:]
        return items

    @property
    def last_seq(self) -> int:
        return self._seq


_bus: Optional[EventBus] = None


def get_bus() -> EventBus:
    global _bus
    if _bus is None:
        _bus = EventBus()
    return _bus
