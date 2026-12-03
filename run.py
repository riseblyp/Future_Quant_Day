"""
PRO Quant v3.1 — 5-Mode Dynamic Operation

MODE A: Active Trading (본장 9:30-16:00)
MODE B: Extended Hours (프리/애프터)
MODE C: Overnight (야간 CME)
MODE D: Weekend (주말 뉴스 감시)
MODE E: News Surge (속보 폭주 시 자동 발동)
"""
import asyncio
import logging
import os
import socket
import time as _time
import warnings
from datetime import datetime, time

warnings.filterwarnings("ignore")

# Observability: 구조화 JSON 로그(비밀값/PII 마스킹 + trace_id 상관) + OpenTelemetry 트레이싱.
# LOG_FORMAT=text 로 사람용 콘솔 포맷, OTEL_TRACES_EXPORTER=none 으로 트레이싱 끔.
from engine.observability import configure_logging, configure_tracing

configure_logging()      # config import 중 나오는 경고도 구조화·마스킹되도록 먼저 설정
import engine.config  # noqa: E402,F401  (.env 로드)
configure_logging()      # .env 의 LOG_FORMAT/LOG_LEVEL 반영 + 방금 로드된 비밀값 마스킹 등록
configure_tracing()
logger = logging.getLogger("Main")

# 로그 소음 억제: 텔레그램 명령 리스너의 getUpdates 롱폴링이 30초마다 httpx INFO
# 로그를 남겨 로그를 도배함. WARNING으로 올려 정상 폴링은 숨기고 에러만 노출.
for _noisy in ("httpx", "httpcore", "telegram.ext", "hpack"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# 2026-05-02 hardening: 글로벌 socket 타임아웃. yfinance·websockets 등 동기 라이브
# 러리가 DNS 실패 시 무한 hang하던 문제 (05-01 02:39 인시던트로 38h 다운).
# 15초면 정상 호출엔 충분, 네트워크 outage 시 빠르게 raise → 메인 루프 catch.
socket.setdefaulttimeout(15)

import pandas as pd

HEARTBEAT_PATH = os.path.join(os.path.dirname(__file__), "memory_store", "heartbeat.txt")


def _write_heartbeat(label: str = "ok"):
    """메인 루프가 살아 있다는 외부 신호. 파일 mtime으로 점검 가능."""
    try:
        os.makedirs(os.path.dirname(HEARTBEAT_PATH), exist_ok=True)
        with open(HEARTBEAT_PATH, "w", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}|{label}\n")
    except Exception:
        pass


def save_csv(row: dict):
    path = os.path.join(os.path.dirname(__file__), "trading_indicators_history.csv")
    df_new = pd.DataFrame([row])
    if os.path.exists(path):
        try:
            df_old = pd.read_csv(path)
            df = pd.concat([df_old, df_new], ignore_index=True)
            if len(df) > 10000: df = df.iloc[-10000:]
            df.to_csv(path, index=False)
        except Exception:
            df_new.to_csv(path, index=False)
    else:
        df_new.to_csv(path, index=False)


def detect_mode(ms, breaking_count: int) -> str:
    """현재 시장 상태 → 운영 모드."""
    if breaking_count >= 3:
        return "E"  # News surge
    if ms.is_weekend:
        return "D"  # Weekend
    if not ms.futures_open:
        return "D"  # Market closed (treat like weekend)
    if ms.equity_core_open:
        return "A"  # Active trading
    if ms.equity_live_expected:
        return "B"  # Extended hours
    return "C"       # Overnight


MODE_NAMES = {
    "A": "ACTIVE", "B": "EXTENDED", "C": "OVERNIGHT",
    "D": "WEEKEND", "E": "NEWS_SURGE",
}


async def main():
    from engine.config import ASSETS, CONFIG
    from engine.core import TradingEngine
    from engine.alerts.telegram import TelegramAlert
    from engine.safeguards import dynamic_scan_interval
    from engine.event_bus import get_bus
    from dashboard.state import DashboardState
    from dashboard.server import DashboardServer
    from dashboard import log_bridge
    from market_schedule import USMarketCalendar

    # Dashboard plumbing (zero impact if unused)
    bus = get_bus()
    bus.bind_loop(asyncio.get_running_loop())
    log_bridge.install(bus)
    dash_state = DashboardState(os.path.dirname(os.path.abspath(__file__)))
    dash_server = DashboardServer(bus, dash_state,
                                  host=os.getenv("DASHBOARD_HOST", "127.0.0.1"),
                                  port=int(os.getenv("DASHBOARD_PORT", "8765")))
    try:
        await dash_server.start()
    except Exception as e:
        logger.warning("Dashboard server failed to start: %s", e)

    engine = TradingEngine()
    telegram = TelegramAlert()
    calendar = USMarketCalendar()

    # Reversal 알림/대시보드 분리 표기를 위해 telegram + dash_state + bus 주입.
    # AI 전략과 *완전 독립*: drawdown breaker, plan DEPLETED, trend filter, correlation,
    # rumor mode 등 어떤 AI 게이트도 reversal_check_entry/exits에 영향 없음.
    engine.telegram = telegram
    engine.dash_state = dash_state
    engine.bus = bus
    # Human-in-the-loop: 진입 승인 요청을 텔레그램(버튼 + /approve·/reject)으로 보낸다.
    # 응답은 아래 poll_commands → engine.handle_command 로 들어와 게이트를 푼다.
    engine.approval.notifier = telegram.send_approval_request
    logger.info("HITL approval gate: required=%s timeout=%.0fs channel=%s",
                engine.approval.enabled, engine.approval.timeout_sec,
                "telegram" if telegram.bot else "none(entries will be rejected)")

    ai_tag = "AI-First" if engine.ai.available else "Rules-Only"
    await telegram.send_startup(list(ASSETS.keys()), ai_tag, "5-Mode Dynamic")
    logger.info("=== v3.1 %s | 5-Mode ===", ai_tag)

    # Reversal scalp 빠른 모니터 루프 (별도 asyncio task).
    # 청산: 7초마다 (TP/SL/BE 즉시성 필요).
    # 진입: 28초마다 (새 5분봉 닫힘 감지에 충분, detector 중복 차단으로 안전).
    # 메인 analyze 루프와 *독립*: 주말 모드 6시간 인터벌이 reversal에 영향 안 줌.
    async def _reversal_monitor():
        await asyncio.sleep(15)
        entry_counter = 0
        while True:
            try:
                await engine.reversal_check_exits()
                # Phase B 정량 엣지 페이퍼 청산(플래그 off면 즉시 return). 가상·격리.
                try:
                    await engine.edge_check_exits()
                except Exception as e:
                    logger.warning("edge exits error: %s", e)
                entry_counter += 1
                if entry_counter >= 4:  # 4 × 7s ≈ 28s마다 entry 체크
                    entry_counter = 0
                    for asset_name, asset in ASSETS.items():
                        try:
                            await engine.reversal_check_entry(asset)
                        except Exception as e:
                            logger.warning("reversal entry %s: %s", asset_name, e)
            except Exception as e:
                logger.warning("reversal monitor error: %s", e)
            await asyncio.sleep(7)
    _reversal_task = asyncio.create_task(_reversal_monitor())

    # 텔레그램 on-demand 명령 수신 (/status, /현황 …) — 매매 루프와 독립.
    _telegram_cmd_task = asyncio.create_task(
        telegram.poll_commands(engine.handle_command))

    # 5분봉 디스크 영구화 (write-only, 분석/백테스트용).
    # 라이브 BB는 IG fresh fetch만 사용하므로 이 archive는 라이브 결정에 영향 없음.
    from engine.data.bar_archive import BarArchive, points_needed
    _bar_archive = BarArchive(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "memory_store", "ig_bars_5m"))
    # 1분봉 아카이브(2026-08-07). IG 1/MINUTE는 최대 2만봉(~17일) 롤링이라 받아두지 않으면
    # 영구 소멸한다. 30분마다 '비어 있는 만큼만' 증분 요청 — 평시 ~50봉이면 충분.
    # 분석 전용(write-only), 라이브 결정 경로에서 read 안 함.
    _bar_archive_1m = BarArchive(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "memory_store", "ig_bars_1m"), suffix="1m")
    _ARCHIVE_1M_EVERY = 6      # 루프 5분 × 6 = 30분마다
    # 크로스에셋 5분봉 아카이브(상대가치/상관붕괴 엣지 연구용 — engine/quant/relval).
    # 라이브 매매 무영향(분석 전용). Yahoo 히스토리로 저장. DXY/10Y/VIX + 자산별 변동성지수.
    _xasset_archive = BarArchive(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "memory_store", "xasset_5m"))
    # 자산 yahoo 티커(Gold=GC=F 등)도 포함 → relval 페어(Gold-DXY)를 동일 Yahoo 소스로 정렬.
    _XASSET_TICKERS = sorted({"DX-Y.NYB", "^TNX", "^VIX"}
                             | {a.yahoo_ticker for a in ASSETS.values()}
                             | {a.vol_ticker for a in ASSETS.values() if a.vol_ticker}
                             | {a.proxy_etf for a in ASSETS.values() if a.proxy_etf})

    async def _bar_archive_loop():
        nonlocal_tick = {"n": 0}
        await asyncio.sleep(20)  # 첫 fetch들 후 안착
        while True:
            try:
                for asset_name, asset in ASSETS.items():
                    df = await asyncio.to_thread(
                        engine.ig.get_history_5m, asset.yahoo_ticker, 30)
                    if df is None or df.empty:
                        continue
                    n = _bar_archive.append_bars(asset.yahoo_ticker, df)
                    if n > 0:
                        logger.info("BarArchive %s: +%d bars (last %s)",
                                    asset_name, n, df.index[-2] if len(df) > 1 else "?")

                # 1분봉 증분 아카이브 — 30분마다, 개장 중에만, 없는 봉 수만큼만 요청.
                # 첫 틱에도 실행: 재시작 직후 꺼져 있던 구간을 바로 메운다(_run_loop.bat 자동재시작).
                nonlocal_tick["n"] += 1
                if nonlocal_tick["n"] == 1 or nonlocal_tick["n"] % _ARCHIVE_1M_EVERY == 0:
                    try:
                        if engine.calendar.get_market_state().futures_open:
                            now_ts = pd.Timestamp.now(tz="UTC")
                            for asset_name, asset in ASSETS.items():
                                tkr = asset.yahoo_ticker
                                pts = points_needed(
                                    _bar_archive_1m.last_stored_ts(tkr), now_ts,
                                    bar_minutes=1, margin=20, cap=20000)
                                if pts <= 0:
                                    continue
                                d1 = await asyncio.to_thread(
                                    engine.ig.get_history_1m, tkr, pts, 0.0)
                                if d1 is None or d1.empty:
                                    continue
                                n1 = _bar_archive_1m.append_bars(tkr, d1)
                                if n1 > 0:
                                    logger.info("BarArchive1m %s: +%d bars (req %d, last %s)",
                                                asset_name, n1, pts, d1.index[-2])
                    except Exception as e1:
                        logger.warning("1m archive step failed: %s", e1)
                # 크로스에셋(Yahoo) — 상관붕괴 엣지 데이터 누적. 실패해도 라이브 무관.
                for tkr in _XASSET_TICKERS:
                    try:
                        xdf = await asyncio.to_thread(
                            engine.yahoo.get_history, tkr, "5d", "5m")
                        if xdf is None or xdf.empty:
                            continue
                        nx = _xasset_archive.append_bars(tkr, xdf)
                        if nx > 0:
                            logger.info("XAsset %s: +%d bars", tkr, nx)
                    except Exception as xe:
                        logger.debug("xasset archive %s failed: %s", tkr, xe)
                # KRV(Kalman 상대가치) Phase A shadow — xasset 갱신 후 페어 signal 기록(거래0).
                try:
                    await asyncio.to_thread(engine.relval_shadow_check)
                except Exception as re:
                    logger.debug("relval shadow check error: %s", re)
                # CBOE 옵션 IV/GEX 아카이브 + 정보성 변동성 레짐 알림(거래0).
                try:
                    vol_msgs = await asyncio.to_thread(engine.cboe_archive_check)
                    for _m in (vol_msgs or []):
                        if telegram is not None:
                            await telegram.send(_m)
                        if bus is not None:
                            bus.publish("vol_regime", {"message": _m}, level="info")
                except Exception as ce:
                    logger.debug("cboe archive check error: %s", ce)
            except Exception as e:
                logger.warning("bar archive loop error: %s", e)
            await asyncio.sleep(300)  # 5분
    _bar_archive_task = asyncio.create_task(_bar_archive_loop())

    # Reversal stale 포지션 점검 — 1시간+ 무인 모니터링 후 재시작이면 경고
    try:
        for warn in engine.check_restored_reversal_positions():
            await telegram.send(f"⚠️ <b>[REVERSAL restart check]</b>\n{warn}")
    except Exception as e:
        logger.warning("reversal restart check failed: %s", e)

    # Startup briefing → 텔레그램으로 시장 브리핑 전송
    briefing = await engine.startup_briefing()
    if briefing:
        await telegram.send(briefing)

    review_done_today = None
    weekend_news_alerted = set()

    while True:
        try:
            _write_heartbeat("loop_top")
            ms = calendar.get_market_state()
            today = ms.now_et.strftime("%Y-%m-%d")

            # Daily review at 16:05 ET
            if (ms.now_et.time() >= time(16, 5) and review_done_today != today
                    and ms.nyse_session in ("AFTER_HOURS", "CLOSED")):
                logger.info("Running daily review...")
                await engine.run_daily_review()
                review_done_today = today

            # Detect operating mode
            breaking = engine.news.get_breaking() if hasattr(engine.news, 'get_breaking') else []
            breaking_count = len(breaking)
            mode = detect_mode(ms, breaking_count)
            mode_name = MODE_NAMES[mode]

            # ── MODE D: WEEKEND/CLOSED — 뉴스 감시만 ──────────
            if mode == "D" and breaking_count == 0:
                try:
                    news_ctx = await engine.news.get_market_context()
                    headlines = news_ctx.get("news_headlines", [])
                    new_breaking = [h for h in headlines
                                    if h.get("is_breaking")
                                    and h["headline"][:40] not in weekend_news_alerted]
                    for h in new_breaking:
                        weekend_news_alerted.add(h["headline"][:40])
                        await telegram.send(
                            f"<b>Weekend Alert</b>\n"
                            f"[{h.get('sentiment','?')}] {h['headline'][:100]}\n"
                            f"Source: {h.get('source','')}")
                        logger.info("WEEKEND ALERT: %s", h["headline"][:60])
                except Exception:
                    pass

                # 주말/장 마감 reversal: _reversal_monitor task(28s 주기)가 자동 처리.
                # 메인 루프 6시간 인터벌과 무관하게 작동.

                interval = dynamic_scan_interval(
                    ms.now_et.time(), False, ms.cme_session, ms.cme_session,
                    breaking_count, 0, ms.is_weekend)
                logger.info("--- %s | %ds ---", mode_name, interval)

                # Dashboard globals refresh (weekend/closed branch)
                try:
                    import time as _t
                    nh = []
                    try:
                        nc = await engine.news.get_market_context()
                        for h in (nc.get("news_headlines") or [])[:25]:
                            nh.append({
                                "headline": h.get("headline", "")[:180],
                                "sentiment": h.get("sentiment", "?"),
                                "source": h.get("source", ""),
                                "is_breaking": bool(h.get("is_breaking")),
                                "minutes_ago": h.get("minutes_ago"),
                                "category": h.get("category", ""),
                                "impact": h.get("impact", ""),
                                "impact_score": h.get("impact_score", 0),
                                "asset_relevance": h.get("asset_relevance", {}),
                            })
                    except Exception:
                        pass
                    if nh:
                        dash_state.news_headlines = nh
                    dash_state.update_globals(
                        mode=mode, mode_name=mode_name,
                        scan_interval=interval,
                        next_scan_ts=_t.time() + interval,
                        narrative=engine.memory_store_narrative(),
                    )
                    bus.publish("loop_end", {"mode": mode, "mode_name": mode_name,
                                             "interval": interval, "weekend": True})
                except Exception:
                    pass

                await asyncio.sleep(interval)
                continue

            # ── MODE A/B/C/E: 분석 실행 ──────────────────────
            # 이 스캔의 자산 가격을 누적해서 뉴스 학습기에 공급 (뉴스→10분후
            # 실현 변동 측정용 anchor/resolve).
            scan_prices: dict = {}
            for name, asset in ASSETS.items():
                res = await engine.analyze(asset)
                if not res:
                    continue
                scan_prices[res["symbol"]] = float(res["price"])

                save_csv({
                    "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "sym": res["symbol"], "price": res["price"], "src": res["price_source"],
                    "signal": res["signal"], "conf": res.get("confidence", 0),
                    "regime": res["regime"][:30], "vix": res.get("vix", ""),
                    "adx": res["adx"], "mfi": res["mfi"],
                    "news": res.get("news_bias", ""), "social": res.get("social_bias", ""),
                    "pnl": res.get("pos_this_pnl", 0), "cum": res.get("pos_realized_pnl", 0),
                    "tier": res.get("ai_tier", 0), "mode": mode,
                })

                # Dashboard snapshot (strip non-serializable AssetSpec ref)
                snap = {k: v for k, v in res.items() if k != "asset_ref"}
                snap["mode"] = mode
                snap["mode_name"] = mode_name
                snap["ts"] = datetime.now().isoformat(timespec="seconds")
                dash_state.update_asset(res["symbol"], snap)
                bus.publish("tick", snap, level="info")
                if res.get("state_changed"):
                    bus.publish("trade", {
                        "symbol": res["symbol"],
                        "action": res["signal"],
                        "price": res["price"],
                        "pnl": res.get("pos_this_pnl", 0),
                        "cum_pnl": res.get("pos_realized_pnl", 0),
                        "reason": res.get("reason", "")[:200],
                    }, level="warning" if "EXIT" in res["signal"] or "BLOCKED" in res["signal"] else "info")

                pfx = f"[{name}] {res['price']:.2f}({res['price_source']})"
                pnl_info = ""
                if res["pos_state"] in ("IN_LONG", "IN_SHORT"):
                    pnl_info = f" | R={res.get('pos_current_r',0):+.2f}"

                ctx_parts = []
                if res.get("news_bias", "N/A") != "N/A":
                    ctx_parts.append(f"news:{res['news_bias']}")
                if res.get("crash_soar"):
                    ctx_parts.append(res["crash_soar"])
                ctx_line = " | ".join(ctx_parts) if ctx_parts else ""

                tier = res.get("ai_tier", 0)
                sig = res["signal"]

                if sig == "NEUTRAL":
                    logger.info("%s T%d | %s | %s%s", pfx, tier, res["regime"][:40],
                                res["indicator_log"], pnl_info)
                    if ctx_line:
                        logger.info("  ctx: %s", ctx_line)
                    if res.get("reason", "Observing") != "Observing":
                        logger.info("  AI: %s", res["reason"][:100])
                elif "BLOCKED" in sig:
                    logger.warning("%s | BLOCKED: %s", pfx, res["reason"][:100])
                elif "CANCEL" in sig:
                    logger.info("%s | %s", pfx, res["reason"][:60])
                else:
                    logger.info("%s T%d | %s | conf=%.0f%% | %s%s",
                                pfx, tier, sig, res.get("confidence", 0) * 100,
                                res["reason"][:100], pnl_info)
                    if ctx_line:
                        logger.info("  ctx: %s", ctx_line)
                    if res.get("regime_warnings"):
                        logger.info("  warn: %s", res["regime_warnings"][:80])
                    await telegram.send_signal(res, asset)

                if res.get("news_headlines"):
                    logger.info("  news: %s", res["news_headlines"][:120])
                if res.get("recently_released"):
                    logger.info("  RELEASED: %s", res["recently_released"][:100])
                corr = res.get("corr_summary", "")
                if corr and "N/A" not in corr and "Δ" in corr:
                    # 상관관계 변화가 있을 때만 표시
                    logger.info("  corr: %s", corr[:120])

                await asyncio.sleep(0.3)

            # 뉴스 학습기에 최신 가격 공급 — 다음 fetch_news() 때 anchor/resolve에 사용
            try:
                if scan_prices:
                    engine.news.learner.update_prices(scan_prices)
            except Exception:
                pass

            # News reaction mode log
            nr = engine.news_reaction.get_market_mode()
            if nr["mode"] not in ("UNKNOWN", "BALANCED"):
                logger.info("  NEWS MODE: %s — %s", nr["mode"], nr["description"][:70])

            # Event mode log
            if engine.news.is_event_mode:
                logger.info("  LIVE EVENT: %s (10s polling)", engine.news.event_name)

            # VIX health log
            vh = engine.indicator_health._vix_health
            if vh != "OK":
                logger.warning("  VIX HEALTH: %s — %s", vh, engine.indicator_health._vix_health_reason[:60])

            # Dynamic interval
            has_active = any(engine.positions.get(k).is_active() for k in ASSETS)
            vix_val = 0
            try:
                nc = await engine.news.fetch_sentiment()
                vix_val = nc.vix or 0
            except Exception:
                pass

            # 거래 불가 상태 판정
            trading_blocked = engine.drawdown.is_tripped
            if not trading_blocked:
                all_at_limit = all(
                    engine.positions.get(s).trades_today >= CONFIG.MAX_TRADES_PER_DAY or
                    engine.positions.get(s).stopouts_today >= CONFIG.MAX_STOP_OUTS_PER_DAY
                    for s in ASSETS
                )
                if all_at_limit:
                    trading_blocked = True

            interval = dynamic_scan_interval(
                ms.now_et.time(), has_active, ms.cme_session, ms.cme_session,
                breaking_count, vix_val, ms.is_weekend,
                trading_blocked=trading_blocked)

            usage = engine.ai.get_usage_summary()
            blocked_tag = " BLOCKED" if trading_blocked and not has_active else ""
            logger.info("--- %s(mode %s) | %ds%s | %s ---", mode_name, mode, interval, blocked_tag, usage)

            # Dashboard globals refresh
            try:
                import time as _t
                # Pull latest news headlines from engine's cached market context
                nh = []
                try:
                    nc = await engine.news.get_market_context()
                    for h in (nc.get("news_headlines") or [])[:15]:
                        nh.append({
                            "headline": h.get("headline", "")[:180],
                            "sentiment": h.get("sentiment", "?"),
                            "source": h.get("source", ""),
                            "is_breaking": bool(h.get("is_breaking")),
                            "minutes_ago": h.get("minutes_ago"),
                            "category": h.get("category", ""),
                        })
                except Exception:
                    pass
                if nh:
                    dash_state.news_headlines = nh

                # 학습·전략 상태를 대시보드 STRATEGY 탭으로 노출
                self_stats_obj = {}
                empirical_kws = []
                try:
                    from engine.memory.store import load_self_stats
                    self_stats_obj = load_self_stats() or {}
                except Exception:
                    pass
                try:
                    empirical_kws = engine.news.learner.stats_snapshot(top_n=12)
                except Exception:
                    pass

                # Phase 5 대시보드 추가 필드: 플랜/섀도우/바이어스/소문 상태
                shadow_summary = {}
                bias_warnings = {}
                rumor_mode = {}
                try:
                    for sym in ASSETS:
                        s = engine.shadow.format_for_ai(sym)
                        if s: shadow_summary[sym] = s
                        b = engine.bias_guard.format_for_ai(sym)
                        if b: bias_warnings[sym] = b
                        if engine.whipsaw.is_in_rumor_mode(sym):
                            rumor_mode[sym] = engine.whipsaw.get_rumor_reason(sym)
                except Exception:
                    pass
                try:
                    today_str = ms.now_et.strftime("%Y-%m-%d")
                    today_plan = engine.plan_store.load(today_str)
                except Exception:
                    today_plan = None

                dash_state.update_globals(
                    mode=mode, mode_name=mode_name,
                    scan_interval=interval,
                    next_scan_ts=_t.time() + interval,
                    ai_usage=usage,
                    vix=vix_val or None,
                    trading_blocked=trading_blocked,
                    drawdown_tripped=engine.drawdown.is_tripped,
                    news_reaction_mode=engine.news_reaction.get_market_mode().get("mode"),
                    event_mode=engine.news.event_name if engine.news.is_event_mode else None,
                    narrative=engine.memory_store_narrative(),
                    self_stats=self_stats_obj,
                    empirical_kws=empirical_kws,
                    daily_plan=today_plan,
                    shadow_summary=shadow_summary,
                    bias_warnings=bias_warnings,
                    rumor_mode=rumor_mode,
                )
                bus.publish("loop_end", {
                    "mode": mode, "mode_name": mode_name, "interval": interval,
                    "ai_usage": usage, "blocked": trading_blocked,
                })
            except Exception as _e:
                logger.debug("dashboard refresh skipped: %s", _e)

            # Health report — 본장(NYSE CORE) 1시간, 그 외 3시간
            if engine.health.should_report(is_core_session=ms.equity_core_open):
                data_ages = {s: engine.staleness.get_age(s) for s in ASSETS}
                cum_pnls = {s: engine.positions.get(s).cum_pnl for s in ASSETS}
                msg = engine.health.build_report(
                    engine.positions.positions, engine.ai.get_usage(),
                    engine.ai_quality.get_status(), data_ages,
                    engine.drawdown.is_tripped,
                    engine.memory_store_narrative(), cum_pnls)
                await telegram.send(msg)
                engine.health.mark_reported()

            await asyncio.sleep(interval)

        except KeyboardInterrupt:
            logger.info("Shutting down...")
            try:
                await dash_server.stop()
            except Exception:
                pass
            await engine.shutdown()
            break
        except Exception as e:
            logger.exception("Error: %s", e)
            await asyncio.sleep(30)


if __name__ == "__main__":
    # 2026-05-02: asyncio.run이 reraise하는 unhandled exception이 프로세스를
    # 그대로 종료시키던 문제 (05-01 인시던트). 명시적으로 캐치하여
    # 비정상 exit code(2)로만 종료 — _run_loop.bat이 재시작을 담당.
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — graceful exit (no restart)")
        # exit 0 = clean. _run_loop.bat이 재시작 안 함.
        raise SystemExit(0)
    except Exception as e:
        logger.exception("Top-level crash: %s", e)
        _write_heartbeat(f"crash:{type(e).__name__}")
        raise SystemExit(2)
