"""
aiohttp-based dashboard server.

- GET  /                  → index.html
- GET  /static/*          → static assets (JS/CSS/fonts/vendor libs)
- GET  /api/snapshot      → full current state + recent event history
- GET  /api/events?since= → replay events since a given seq
- WS   /ws                → live event stream (JSON-line messages)

Runs as an asyncio task alongside the trading engine — no extra threads.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from typing import Any, Optional

from aiohttp import WSMsgType, web

from engine.event_bus import EventBus
from dashboard.state import DashboardState

logger = logging.getLogger("Dashboard")

_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
_INDEX_FILE = os.path.join(_STATIC_DIR, "index.html")

# Each server start gets a fresh version → every /static URL in the HTML
# (and every inter-module import in main.js) gets suffixed with ?v=<ts>.
# Browsers treat this as a brand-new URL so cached bytes can't possibly
# win. Works even against aggressive browser caches that ignore no-cache.
_BOOT_VERSION = str(int(time.time()))


class DashboardServer:
    def __init__(self, bus: EventBus, state: DashboardState, host: str = "127.0.0.1", port: int = 8765):
        self.bus = bus
        self.state = state
        self.host = host
        self.port = port
        self._runner: Optional[web.AppRunner] = None
        self._site: Optional[web.TCPSite] = None

    def _make_app(self) -> web.Application:
        @web.middleware
        async def no_cache_mw(request: web.Request, handler):
            resp = await handler(request)
            if request.path == "/" or request.path.startswith("/static"):
                resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
                resp.headers["Pragma"] = "no-cache"
                resp.headers["Expires"] = "0"
            return resp

        app = web.Application(client_max_size=1024 * 1024, middlewares=[no_cache_mw])
        app.router.add_get("/", self._handle_index)
        app.router.add_get("/api/snapshot", self._handle_snapshot)
        app.router.add_get("/api/events", self._handle_events)
        app.router.add_get("/ws", self._handle_ws)
        # Specific routes for JS files whose internal ES-module imports we
        # need to rewrite with the boot version. Must come BEFORE add_static.
        app.router.add_get("/static/main.js", self._handle_main_js)
        app.router.add_static("/static", _STATIC_DIR, show_index=False)
        return app

    async def start(self) -> None:
        app = self._make_app()
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self.host, self.port)
        await self._site.start()
        logger.info("Dashboard listening on http://%s:%d", self.host, self.port)

    async def stop(self) -> None:
        if self._site:
            await self._site.stop()
        if self._runner:
            await self._runner.cleanup()

    # ── handlers ───────────────────────────────────────────────
    async def _handle_index(self, _req: web.Request) -> web.StreamResponse:
        if not os.path.exists(_INDEX_FILE):
            return web.Response(text="Dashboard index.html missing", status=500)
        with open(_INDEX_FILE, "r", encoding="utf-8") as f:
            html = f.read()
        # Inject ?v=<boot> into every /static/* URL so cached assets die
        # on each server restart, even with an aggressive browser cache.
        html = re.sub(
            r'(/static/[^\s"\'?#]+)',
            lambda m: f'{m.group(1)}?v={_BOOT_VERSION}',
            html,
        )
        return web.Response(
            text=html, content_type="text/html",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate",
                     "Pragma": "no-cache", "Expires": "0",
                     "X-Boot-Version": _BOOT_VERSION},
        )

    async def _handle_main_js(self, _req: web.Request) -> web.StreamResponse:
        path = os.path.join(_STATIC_DIR, "main.js")
        if not os.path.exists(path):
            return web.Response(text="missing", status=404)
        with open(path, "r", encoding="utf-8") as f:
            js = f.read()
        # Rewrite sibling-module imports (e.g. `from "./fancy_text.js"`) so
        # the browser also re-fetches those on every restart.
        js = re.sub(
            r'(from\s+["\'])(\./[^"\']+\.js)(["\'])',
            lambda m: f'{m.group(1)}{m.group(2)}?v={_BOOT_VERSION}{m.group(3)}',
            js,
        )
        js = re.sub(
            r'(import\(\s*["\'])(\./[^"\']+\.js)(["\'])',
            lambda m: f'{m.group(1)}{m.group(2)}?v={_BOOT_VERSION}{m.group(3)}',
            js,
        )
        return web.Response(
            text=js, content_type="application/javascript",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate",
                     "Pragma": "no-cache", "Expires": "0"},
        )

    async def _handle_snapshot(self, _req: web.Request) -> web.Response:
        body = {
            "state": self.state.as_dict(),
            "events": self.bus.snapshot(limit=200),
            "last_seq": self.bus.last_seq,
        }
        return web.json_response(body)

    async def _handle_events(self, req: web.Request) -> web.Response:
        since = int(req.query.get("since", "0"))
        evs = [e for e in self.bus.snapshot(limit=500) if e["seq"] > since]
        return web.json_response({"events": evs, "last_seq": self.bus.last_seq})

    async def _handle_ws(self, req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30.0, max_msg_size=64 * 1024)
        await ws.prepare(req)
        q = self.bus.subscribe()
        try:
            # Send initial snapshot so the client can render immediately
            await ws.send_json({
                "type": "snapshot",
                "state": self.state.as_dict(),
                "events": self.bus.snapshot(limit=200),
                "last_seq": self.bus.last_seq,
            })

            sender_task = asyncio.create_task(self._ws_sender(ws, q))
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    # Clients can send pings; we just echo pongs.
                    try:
                        data = json.loads(msg.data)
                        if data.get("op") == "ping":
                            await ws.send_json({"type": "pong", "ts": data.get("ts")})
                    except Exception:
                        pass
                elif msg.type == WSMsgType.ERROR:
                    break
            sender_task.cancel()
            try:
                await sender_task
            except asyncio.CancelledError:
                pass
        finally:
            self.bus.unsubscribe(q)
        return ws

    async def _ws_sender(self, ws: web.WebSocketResponse, q: asyncio.Queue) -> None:
        try:
            while not ws.closed:
                ev = await q.get()
                try:
                    # Piggyback full state on tick + loop_end so countdown/globals
                    # stay fresh. Log events don't need state (too chatty).
                    include_state = ev["type"] in ("tick", "loop_end", "trade")
                    await ws.send_json({"type": "event", "event": ev,
                                        "state": self.state.as_dict() if include_state else None})
                except ConnectionResetError:
                    break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning("ws sender error: %s", e)
