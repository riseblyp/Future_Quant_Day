"""
Telegram notification — 메시지를 절대 자르지 않고, 길면 분할 전송.

시간 표시 정책: 내부 로그는 ET 기준, 사용자 대면(텔레그램) 메시지는 KST.
"""
import asyncio
import html
import logging
from datetime import datetime
from typing import Callable, List, Optional

import pytz

from engine.config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, AssetSpec

logger = logging.getLogger("Telegram")

MAX_MSG_LEN = 4000  # 텔레그램 4096 한도에서 여유분
_KST = pytz.timezone("Asia/Seoul")


def _now_kst_str() -> str:
    """사용자 대면용 현재 시각 (KST). 'YYYY-MM-DD HH:MM:SS KST' 포맷."""
    return datetime.now(_KST).strftime("%Y-%m-%d %H:%M:%S KST")


class TelegramAlert:
    def __init__(self, token: str = TELEGRAM_TOKEN, chat_id: str = TELEGRAM_CHAT_ID):
        self.bot = None
        self.chat_id = chat_id
        if token and "YOUR" not in token:
            try:
                from telegram import Bot
                self.bot = Bot(token=token)
            except ImportError:
                pass

    async def send(self, message: str):
        if not self.bot:
            return
        # 긴 메시지는 분할 전송
        parts = self._split_message(message)
        for part in parts:
            try:
                await self.bot.send_message(chat_id=self.chat_id, text=part, parse_mode="HTML")
            except Exception as e:
                # HTML 파싱 에러면 plain text로 재시도
                try:
                    await self.bot.send_message(chat_id=self.chat_id, text=part)
                except Exception:
                    logger.error("Telegram send failed: %s", e)

    async def send_approval_request(self, request) -> bool:
        """
        진입 승인 요청(HITL)을 [승인]/[거부] 인라인 버튼과 함께 전송.
        반환: 실제로 사람에게 전달됐으면 True. 봇 미설정/전송 실패면 False
        (→ ApprovalGate 가 NO_CHANNEL 로 진입을 거부한다).
        """
        if not self.bot:
            return False
        from engine.approval import format_request_message
        text = format_request_message(request)
        markup = None
        try:
            from telegram import InlineKeyboardButton, InlineKeyboardMarkup
            markup = InlineKeyboardMarkup([[
                InlineKeyboardButton("✅ 승인", callback_data=f"/approve {request.request_id}"),
                InlineKeyboardButton("⛔ 거부", callback_data=f"/reject {request.request_id}"),
            ]])
        except ImportError:
            pass   # 버튼 없이도 /approve <id> 명령으로 응답 가능
        try:
            await self.bot.send_message(chat_id=self.chat_id, text=text,
                                        parse_mode="HTML", reply_markup=markup)
            return True
        except Exception as e:
            logger.error("Telegram approval request failed: %s", e)
            return False

    async def poll_commands(self, dispatch: Callable[[str], Optional[str]]):
        """
        롱폴링으로 사용자 명령을 수신 → dispatch(text)가 돌려준 문자열을 응답 전송.
        - 본인 chat_id에서 온 메시지만 처리(보안). 그 외는 무시.
        - dispatch는 동기 함수: 텍스트를 받아 응답 문자열 or None 반환.
        - run.py에서 asyncio.create_task로 백그라운드 기동. 매매 루프와 독립.
        """
        if not self.bot:
            logger.info("telegram bot 미설정 — 명령 수신 비활성")
            return
        offset = None
        # 시작 시 쌓여있던 과거 업데이트는 건너뜀(봇 재시작 시 옛 명령 재실행 방지).
        try:
            backlog = await self.bot.get_updates(timeout=0)
            if backlog:
                offset = backlog[-1].update_id + 1
        except Exception as e:
            logger.warning("telegram getUpdates(backlog) 실패: %s", e)
        logger.info("telegram 명령 수신 시작 (chat_id=%s)", self.chat_id)

        while True:
            try:
                updates = await self.bot.get_updates(offset=offset, timeout=30)
            except Exception as e:
                logger.warning("telegram getUpdates 실패: %s", e)
                await asyncio.sleep(5)
                continue
            for u in updates:
                offset = u.update_id + 1
                # 인라인 버튼(승인/거부) 응답 — 본인 chat 에서 온 것만 처리.
                cq = getattr(u, "callback_query", None)
                if cq is not None:
                    cq_chat = getattr(getattr(cq, "message", None), "chat", None)
                    if cq_chat is None or str(cq_chat.id) != str(self.chat_id):
                        logger.warning("무인가 callback 무시")
                        continue
                    try:
                        reply = dispatch(cq.data or "")
                    except Exception as e:
                        logger.warning("callback 처리 오류: %s", e)
                        reply = f"명령 처리 오류: {e}"
                    try:
                        await cq.answer()
                    except Exception:
                        pass
                    if reply:
                        await self.send(reply)
                    continue
                msg = u.message or getattr(u, "channel_post", None)
                if msg is None or not getattr(msg, "text", None):
                    continue
                if str(msg.chat.id) != str(self.chat_id):
                    logger.warning("무인가 chat %s 메시지 무시", msg.chat.id)
                    continue
                try:
                    reply = dispatch(msg.text)
                except Exception as e:
                    logger.warning("명령 처리 오류: %s", e)
                    reply = f"명령 처리 오류: {e}"
                if reply:
                    await self.send(reply)

    def _split_message(self, msg: str) -> List[str]:
        """4000자 기준으로 줄 단위 분할. 절대 중간에 자르지 않음."""
        if len(msg) <= MAX_MSG_LEN:
            return [msg]
        parts = []
        current = ""
        for line in msg.split("\n"):
            if len(current) + len(line) + 1 > MAX_MSG_LEN:
                if current:
                    parts.append(current)
                current = line
            else:
                current = current + "\n" + line if current else line
        if current:
            parts.append(current)
        return parts if parts else [msg[:MAX_MSG_LEN]]

    async def send_startup(self, assets: list, ai_status: str, news_status: str):
        await self.send(
            f"<b>Quant Engine v3.1</b>\n"
            f"🕒 {_now_kst_str()}\n"
            f"Assets: {', '.join(assets)} | AI: {ai_status}\n"
            f"Mode: {news_status}"
        )

    async def send_signal(self, res: dict, asset: AssetSpec):
        act = res["signal"]
        icon, title = self._icon(act)
        conf = res.get("confidence", 0)

        # ── 1부: 핵심 정보 (항상 전송) ──
        reason = html.escape(res.get("reason", ""))
        pos_block = self._pos_block(res, asset)

        msg1 = (
            f"<b>{icon} {title} — {res['symbol']}</b>\n"
            f"🕒 {_now_kst_str()}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"\n"
            f"{reason}\n"
            f"\n"
            f"Confidence: {self._conf_bar(conf)} {conf:.0%}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"{pos_block}"
            f"Price: <b>{res.get('price', 0):.2f}</b> ({res.get('price_source', '')})\n"
            f"Regime: {res.get('regime', '')}\n"
            f"{res.get('indicator_log', '')}"
        )
        await self.send(msg1)

        # ── 2부: 맥락 정보 (내용이 있을 때만 전송) ──
        ctx_parts = []

        news_bias = res.get("news_bias", "N/A")
        if news_bias != "N/A":
            line = f"News: {news_bias}"
            social = res.get("social_bias", "N/A")
            if social not in ("N/A", "NEUTRAL"):
                line += f" | Social: {social}"
            ctx_parts.append(line)

        headlines = res.get("news_headlines", "")
        if headlines:
            ctx_parts.append(f"Headlines:\n{html.escape(headlines[:300])}")

        released = res.get("recently_released", "")
        if released:
            ctx_parts.append(f"Released: {html.escape(released[:200])}")

        warnings = res.get("regime_warnings", "")
        if warnings:
            ctx_parts.append(f"Warn: {html.escape(warnings[:200])}")

        events = res.get("upcoming_events", "")
        if events:
            ctx_parts.append(f"Next: {events[:150]}")

        if ctx_parts:
            msg2 = "\n".join(ctx_parts)
            await self.send(msg2)

    def _icon(self, action: str):
        m = {
            "PREP_LONG": ("🔍", "Long Watch"),
            "PREP_SHORT": ("🔍", "Short Watch"),
            "CANCEL_LONG": ("❌", "Long Cancelled"),
            "CANCEL_SHORT": ("❌", "Short Cancelled"),
            "CONFIRM_LONG": ("✅", "Long Confirmed"),
            "CONFIRM_SHORT": ("✅", "Short Confirmed"),
            "TREND_LONG": ("🔥", "LONG Entry"),
            "TREND_SHORT": ("🔥", "SHORT Entry"),
            "EXIT_LONG_TP": ("🎯", "Take Profit"),
            "EXIT_SHORT_TP": ("🎯", "Take Profit"),
            "EXIT_LONG_LOCK": ("🛠", "Trailing Stop"),
            "EXIT_SHORT_LOCK": ("🛠", "Trailing Stop"),
            "EXIT_LONG_SL": ("🛑", "Stop Loss"),
            "EXIT_SHORT_SL": ("🛑", "Stop Loss"),
            "EXIT_LONG_TIME": ("⏳", "Time Stop"),
            "EXIT_SHORT_TIME": ("⏳", "Time Stop"),
            "EXIT_LONG_EOD": ("🏁", "EOD Exit"),
            "EXIT_SHORT_EOD": ("🏁", "EOD Exit"),
            "EXIT_AI": ("🤖", "AI Exit"),
            "EXIT_AI_PROFIT": ("🤖", "AI Profit Exit"),
            "EXIT_LLM_EARLY": ("🤖", "AI Early Exit"),
            "EXIT_LONG_DANGER": ("🏃", "Emergency Exit"),
            "EXIT_SHORT_DANGER": ("🏃", "Emergency Exit"),
            "EXIT_LONG_GAP": ("⚡", "Gap Exit"),
            "EXIT_SHORT_GAP": ("⚡", "Gap Exit"),
            "EXIT_STALE_DATA": ("📡", "Stale Data Exit"),
            # Reversal 전용 (마이크로구조 스캘프)
            "REV_LONG": ("🟢", "Reversal LONG"),
            "REV_SHORT": ("🔴", "Reversal SHORT"),
            "EXIT_REV_TP": ("💰", "Rev TP"),
            "EXIT_REV_SL": ("🛑", "Rev SL"),
            "EXIT_REV_BE": ("🟰", "Rev Break-even"),
        }
        return m.get(action, ("💬", action))

    async def send_reversal_alert(self, action: str, symbol: str, price: float,
                                  *, tp: float = 0.0, sl: float = 0.0,
                                  pnl: float = 0.0, cum_pnl: float = 0.0,
                                  reason: str = "", trades_today: int = 0,
                                  weekend: bool = False):
        """Reversal 전략 전용 알림. AI 알림과 시각/PnL 분리.
        weekend=True면 [WEEKEND] 태그 추가 — 사용자가 wide spread 고려해서
        수동 집행 여부 결정할 수 있게."""
        icon, label = self._icon(action)
        is_entry = action in ("REV_LONG", "REV_SHORT")
        ts = _now_kst_str()
        wknd = " [WEEKEND]" if weekend else ""

        if is_entry:
            body = (
                f"<b>{icon} [REVERSAL]{wknd} {label} — {symbol}</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"<b>Entry:</b> {price:.4f}\n"
                f"<b>TP:</b> {tp:.4f}   <b>SL cap:</b> {sl:.4f}\n"
            )
            if reason:
                body += f"<b>Trigger:</b> {html.escape(reason)[:200]}\n"
            body += f"<b>Time:</b> {ts}\n━━━━━━━━━━━━━━━━━━━━"
        else:
            pnl_tag = f"+${pnl:.2f}" if pnl >= 0 else f"-${abs(pnl):.2f}"
            cum_tag = f"+${cum_pnl:.2f}" if cum_pnl >= 0 else f"-${abs(cum_pnl):.2f}"
            body = (
                f"<b>{icon} [REVERSAL]{wknd} {label} — {symbol}</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"<b>Exit:</b> {price:.4f}\n"
                f"<b>P&amp;L:</b> {pnl_tag}   <b>Cum:</b> {cum_tag}   <b>Trades:</b> {trades_today}\n"
            )
            if reason:
                body += f"<b>Reason:</b> {html.escape(reason)[:200]}\n"
            body += f"<b>Time:</b> {ts}\n━━━━━━━━━━━━━━━━━━━━"

        await self.send(body)

    def _pos_block(self, res: dict, asset: AssetSpec) -> str:
        if res.get("state_changed"):
            this_pnl = res.get("pos_this_pnl", 0)
            cum_pnl = res.get("pos_realized_pnl", 0)
            this_s = f"+${this_pnl:,.0f}" if this_pnl >= 0 else f"-${abs(this_pnl):,.0f}"
            cum_s = f"+${cum_pnl:,.0f}" if cum_pnl >= 0 else f"-${abs(cum_pnl):,.0f}"
            return (
                f"<b>Position Closed</b>\n"
                f"This trade: <b>{this_s}</b>\n"
                f"Day total: <b>{cum_s}</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
            )

        if res.get("pos_state") in ("IN_LONG", "IN_SHORT"):
            entry = res.get("pos_entry", 0)
            tp = res.get("pos_tp", 0)
            sl = res.get("pos_soft_sl", 0)
            price = res.get("price", 0)
            is_long = res["pos_state"] == "IN_LONG"

            pnl_pts = (price - entry) if is_long else (entry - price)
            pnl_ticks = abs(pnl_pts) / asset.tick_size
            pnl_usd = pnl_ticks * asset.tick_value * (1 if pnl_pts >= 0 else -1)
            pnl_s = f"+${pnl_usd:,.0f}" if pnl_usd >= 0 else f"-${abs(pnl_usd):,.0f}"

            tp_ticks = abs(tp - entry) / asset.tick_size
            sl_ticks = abs(sl - entry) / asset.tick_size
            cur_r = res.get("pos_current_r", 0)
            max_r = res.get("pos_max_r", 0)

            side = "LONG" if is_long else "SHORT"
            return (
                f"<b>{side} Position</b>\n"
                f"Entry: {entry:.2f} → Now: {price:.2f}\n"
                f"🎯 TP: {tp:.2f} ({tp_ticks:.0f}t)\n"
                f"🛑 SL: {sl:.2f} ({sl_ticks:.0f}t)\n"
                f"P&L: <b>{pnl_s}</b> R:{cur_r:+.2f}(max {max_r:.2f})\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
            )
        return ""

    def _conf_bar(self, conf: float) -> str:
        filled = int(conf * 10)
        return "█" * filled + "░" * (10 - filled)
