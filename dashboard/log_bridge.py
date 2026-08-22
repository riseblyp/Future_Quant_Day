"""
Logging → EventBus bridge.

Attached to the root logger so every logger.info/warning/error call is
mirrored to the dashboard stream without touching existing code paths.
"""
from __future__ import annotations

import logging

from engine.event_bus import EventBus


class BusLogHandler(logging.Handler):
    def __init__(self, bus: EventBus):
        super().__init__()
        self.bus = bus

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:
            return
        payload = {
            "logger": record.name,
            "message": message,
            "level_no": record.levelno,
        }
        level = record.levelname.lower()
        # Use threadsafe publish — some loggers (yahoo feed, etc.) fire from
        # worker threads.
        self.bus.publish_threadsafe("log", payload, level=level)


def install(bus: EventBus) -> BusLogHandler:
    handler = BusLogHandler(bus)
    handler.setLevel(logging.INFO)
    logging.getLogger().addHandler(handler)
    return handler
