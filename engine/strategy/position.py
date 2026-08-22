"""
Position tracking with file-based persistence.
Positions survive program restart.
"""
import json
import logging
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import Optional

from engine.config import AssetSpec, CONFIG

logger = logging.getLogger("Position")

_STATE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "position_state.json")
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))


@dataclass
class Position:
    state: str = "NONE"
    entry: float = 0.0
    tp: float = 0.0
    soft_sl: float = 0.0
    hard_sl: float = 0.0
    risk_points: float = 0.0
    target_r: float = 0.0
    setup: str = ""
    entry_time: Optional[str] = None  # ISO string for JSON serialization
    prep_price: float = 0.0
    bars: int = 0
    high_water: float = 0.0
    low_water: float = 0.0
    max_r: float = 0.0
    this_trade_pnl: float = 0.0
    cum_pnl: float = 0.0
    trades_today: int = 0
    stopouts_today: int = 0
    cooldown_until: Optional[str] = None  # ISO string
    trade_day: Optional[str] = None
    llm_exit_checked: bool = False
    # 손절 후 동일방향 재진입 차단용 (2026-06-13).
    last_stop_dir: Optional[str] = None    # "LONG"/"SHORT" — 마지막 손절 방향
    last_stop_time: Optional[str] = None   # ISO — 마지막 손절 시각
    # Reversal 전용 메타. AI 포지션은 사용 안 함 (기본값으로 무영향).
    rev_tp_distance: float = 0.0
    rev_sl_cap: float = 0.0
    rev_mfe: float = 0.0          # Max Favorable Excursion (가격 단위)
    rev_be_armed: bool = False
    rev_trigger_ts: Optional[str] = None  # 트리거 봉 timestamp ISO

    def is_active(self) -> bool:
        return self.state in ("IN_LONG", "IN_SHORT")

    def is_prep(self) -> bool:
        return self.state in ("PREP_LONG", "PREP_SHORT")

    def is_long(self) -> bool:
        return self.state == "IN_LONG"

    def current_r(self, current_price: float) -> float:
        if self.risk_points <= 0:
            return 0.0
        if self.state == "IN_LONG":
            return (current_price - self.entry) / self.risk_points
        elif self.state == "IN_SHORT":
            return (self.entry - current_price) / self.risk_points
        return 0.0

    def get_entry_time(self) -> Optional[datetime]:
        if self.entry_time:
            try:
                return datetime.fromisoformat(self.entry_time)
            except Exception:
                pass
        return None

    def get_cooldown_until(self) -> Optional[datetime]:
        if self.cooldown_until:
            try:
                return datetime.fromisoformat(self.cooldown_until)
            except Exception:
                pass
        return None


class PositionManager:
    def __init__(self, state_file: Optional[str] = None):
        # state_file=None이면 기본 position_state.json 사용 (AI 전략용).
        # 다른 경로 지정 시 reversal 등 별도 전략과 분리 저장.
        self.state_file = state_file or _STATE_FILE
        self.positions: dict = {}
        self._load_from_disk()

    def get(self, symbol: str) -> Position:
        if symbol not in self.positions:
            self.positions[symbol] = Position()
        return self.positions[symbol]

    def _save_to_disk(self):
        """모든 포지션 상태를 파일에 저장."""
        data = {}
        for sym, pos in self.positions.items():
            data[sym] = asdict(pos)
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1, ensure_ascii=False, default=str)
        except Exception as e:
            logger.error("Position save failed: %s", e)

    def _load_from_disk(self):
        """시작 시 파일에서 포지션 상태 복원."""
        if not os.path.exists(self.state_file):
            return
        try:
            with open(self.state_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            for sym, fields in data.items():
                pos = Position(**{k: v for k, v in fields.items() if k in Position.__dataclass_fields__})
                self.positions[sym] = pos
                if pos.is_active():
                    logger.info("Restored position: %s %s @ %.2f (TP:%.2f SL:%.2f)",
                                sym, pos.state, pos.entry, pos.tp, pos.soft_sl)
            logger.info("Position state restored from disk (%d symbols)", len(data))
        except Exception as e:
            logger.warning("Position restore failed: %s", e)

    def reset_daily(self, symbol: str, today):
        pos = self.get(symbol)
        today_str = str(today)
        if pos.trade_day == today_str:
            return
        pos.trade_day = today_str
        pos.trades_today = 0
        pos.stopouts_today = 0
        pos.cum_pnl = 0.0
        pos.cooldown_until = None
        pos.last_stop_dir = None
        pos.last_stop_time = None
        if pos.is_prep():
            pos.state = "NONE"
            pos.prep_price = 0.0
            pos.bars = 0
        self._save_to_disk()

    def open_position(self, asset: AssetSpec, pos: Position, side: str,
                      entry_price: float, risk_points: float, hard_sl_points: float,
                      target_r: float, now_et: datetime, setup: str):
        pos.state = "IN_LONG" if side == "LONG" else "IN_SHORT"
        pos.entry = pos.high_water = pos.low_water = entry_price
        pos.entry_time = now_et.isoformat()
        pos.risk_points = risk_points
        pos.max_r = 0.0
        pos.bars = 0
        pos.prep_price = 0.0
        pos.this_trade_pnl = 0.0
        pos.setup = setup
        pos.target_r = target_r
        pos.trades_today += 1
        pos.llm_exit_checked = False

        if side == "LONG":
            pos.soft_sl = entry_price - risk_points
            pos.hard_sl = entry_price - hard_sl_points
            pos.tp = entry_price + (risk_points * target_r)
        else:
            pos.soft_sl = entry_price + risk_points
            pos.hard_sl = entry_price + hard_sl_points
            pos.tp = entry_price - (risk_points * target_r)

        self._save_to_disk()
        logger.info("OPEN %s %s @ %.2f | TP:%.2f SL:%.2f hardSL:%.2f",
                     asset.symbol, side, entry_price, pos.tp, pos.soft_sl, pos.hard_sl)

    def close_position(self, asset: AssetSpec, pos: Position, exit_price: float,
                       action: str, now_et: datetime, cooldown_min: int) -> float:
        if pos.state == "IN_LONG":
            pts = exit_price - pos.entry
        else:
            pts = pos.entry - exit_price

        pos.this_trade_pnl = (pts / asset.tick_size) * asset.tick_value
        pos.cum_pnl += pos.this_trade_pnl

        # 손절 카운트 — 이전엔 "SL" 문자열만 봤으나 실제 손실 청산은
        # EXIT_*_LOCK / EXIT_*_GAP (문자열에 "SL" 없음)라 MAX_STOP_OUTS_PER_DAY가
        # 한 번도 작동하지 않던 버그(2026-06-13 진단). LOCK·GAP·SL 전부 손절로 집계.
        if any(tok in action for tok in ("SL", "LOCK", "GAP")):
            pos.stopouts_today += 1
            pos.last_stop_dir = "LONG" if pos.state == "IN_LONG" else "SHORT"
            pos.last_stop_time = now_et.isoformat() if now_et else None

        pos.state = "NONE"
        pos.llm_exit_checked = False
        pos.cooldown_until = (now_et + timedelta(minutes=cooldown_min)).isoformat() if cooldown_min > 0 else None

        self._save_to_disk()
        logger.info("CLOSE %s %s @ %.2f | P&L: %.2f | Day total: %.2f",
                     asset.symbol, action, exit_price, pos.this_trade_pnl, pos.cum_pnl)

        # 매 체결 종료마다 self_stats 재계산 → AI 프롬프트에 최신 승률/방향별 손익이
        # 즉시 반영됨. 기존에는 daily_compress 경유로만 갱신됐는데 그 루프가 토큰
        # 초과로 항상 실패 → self_stats가 수일간 stale 상태였음.
        try:
            from engine.memory.store import compute_self_stats
            compute_self_stats()
        except Exception as e:
            logger.debug("compute_self_stats after close failed: %s", e)

        return pos.this_trade_pnl

    def update_trailing(self, pos: Position, current_price: float, tick_size: float):
        if pos.state == "IN_LONG":
            pos.high_water = max(pos.high_water, current_price)
            if pos.risk_points > 0:
                pos.max_r = max(pos.max_r, (pos.high_water - pos.entry) / pos.risk_points)
            if pos.max_r >= CONFIG.BREAK_EVEN_TRIGGER_R:
                pos.soft_sl = max(pos.soft_sl, pos.entry + tick_size * 2)
            if pos.max_r >= CONFIG.TRAIL_TRIGGER_R:
                pos.soft_sl = max(pos.soft_sl, pos.entry + pos.risk_points * 0.5)

        elif pos.state == "IN_SHORT":
            pos.low_water = min(pos.low_water, current_price)
            if pos.risk_points > 0:
                pos.max_r = max(pos.max_r, (pos.entry - pos.low_water) / pos.risk_points)
            if pos.max_r >= CONFIG.BREAK_EVEN_TRIGGER_R:
                pos.soft_sl = min(pos.soft_sl, pos.entry - tick_size * 2)
            if pos.max_r >= CONFIG.TRAIL_TRIGGER_R:
                pos.soft_sl = min(pos.soft_sl, pos.entry - pos.risk_points * 0.5)

    def get_entry_guard(self, pos: Position, now_et: datetime, futures_open: bool,
                        price_source: str) -> str:
        if not futures_open:
            return "CME closed"
        # US 종가 창(15:45-17:00 ET)엔 신규 진입 금지. 이 창 밖 overnight 진입은 허용.
        # 이전 버그: entry_guard가 시간 체크 없어서 20:21 ET에 진입되고 2분 뒤 EOD 청산.
        from datetime import time as _dtime
        nt = now_et.time() if now_et else None
        if nt and CONFIG.NO_NEW_TRADES_AFTER <= nt < _dtime(17, 0):
            return f"US close window ({nt.strftime('%H:%M')} ET)"
        cd = pos.get_cooldown_until()
        if cd and now_et < cd:
            return "Cooldown active"
        if pos.trades_today >= CONFIG.MAX_TRADES_PER_DAY:
            return "Daily trade limit"
        if pos.stopouts_today >= CONFIG.MAX_STOP_OUTS_PER_DAY:
            return "Daily stop-out limit"
        return ""

    def reentry_blocked(self, pos: Position, side: str, now_et: datetime) -> str:
        """손절 후 STOP_REENTRY_BLOCK_MIN 동안 같은 방향 재진입 차단.
        반대 방향은 허용(진짜 추세 전환일 수 있음). Returns 사유 or ''."""
        if not pos.last_stop_dir or not pos.last_stop_time or side != pos.last_stop_dir:
            return ""
        try:
            t = datetime.fromisoformat(pos.last_stop_time)
        except Exception:
            return ""
        elapsed_min = (now_et - t).total_seconds() / 60.0
        if 0 <= elapsed_min < CONFIG.STOP_REENTRY_BLOCK_MIN:
            return (f"Re-entry block: {side} 손절 {elapsed_min:.0f}분 전 — "
                    f"{CONFIG.STOP_REENTRY_BLOCK_MIN}분간 동일방향 금지")
        return ""
