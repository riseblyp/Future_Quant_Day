"""
Directional Bias Guard — 자산·방향별 연속 실패 감지 → 진입 허들 상향.

배경:
  한 자산의 한 방향(예: CL 숏)에서 손실이 연달아 누적되는 구간이 관측됨.
  그런데 AI는 매 스캔 같은 논거("오버로드니까 숏")로 같은 실수를 반복.
  self_stats에 표시되긴 하지만 dense context block에 묻혀 있어 실효적 교정이 안 됨.

동작:
  1. trade_history.json에서 자산·방향별 최근 rolling 20건 집계
  2. WR, 누적 pnl로 페널티 등급 결정:
     - SEVERE : WR<30% & pnl<-$100 → 필요 confidence +15% (85→100 사실상 차단)
     - HIGH   : WR<40% & pnl<-$50  → 필요 confidence +10%
     - MILD   : WR<50% & pnl<0     → 필요 confidence +5%
     - NONE   : 그 외
  3. AI 프롬프트에 강조된 경고 삽입 (대문자 [WARNING])
  4. core.py 진입 게이트에서 페널티 반영

복구:
  - 같은 방향 최근 3건 이상 승리면 페널티 해제 (AI에게 기회 부여)
"""
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("BiasGuard")

ROLLING_WINDOW = 20           # 최근 N건 기준
RECOVERY_WINS_REQUIRED = 2    # 2연속 이상 win이면 페널티 해제 (3→2 완화)
MIN_SAMPLE_FOR_PENALTY = 8    # 8건 미만은 페널티 유보 (5→8 과민 방지)
DECAY_DAYS = 7                # N일간 해당 방향 신규 체결 없으면 페널티 decay (catch-22 해소)


@dataclass
class BiasState:
    symbol: str
    direction: str           # LONG / SHORT
    n_trades: int
    wins: int
    losses: int
    win_rate: float
    total_pnl: float
    penalty_pct: float       # 0, 5, 10, 15
    penalty_tier: str        # NONE / MILD / HIGH / SEVERE
    recent_streak: List[int]  # 최근 연속 wins/losses (+1/-1)
    warning_text: str        # AI 프롬프트에 그대로 삽입할 한 문장


class BiasGuard:
    def __init__(self, trade_history_path: str):
        self.path = trade_history_path

    def _load_trades(self) -> List[dict]:
        if not os.path.exists(self.path):
            return []
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                return json.load(f) or []
        except Exception as e:
            logger.warning("bias_guard load failed: %s", e)
            return []

    def _direction_of_entry(self, entry_action: str, exit_action: str) -> Optional[str]:
        # TREND_LONG/SHORT가 진입 태그. exit은 방향 확인 보조.
        if "LONG" in entry_action:
            return "LONG"
        if "SHORT" in entry_action:
            return "SHORT"
        return None

    def compute(self, symbol: str, direction: str) -> BiasState:
        """주어진 자산·방향의 최근 rolling trades 분석."""
        trades = self._load_trades()
        # 자산 필터 → 시간순 정렬
        sym_trades = [t for t in trades if t.get("symbol") == symbol]
        sym_trades.sort(key=lambda t: t.get("timestamp", ""))

        # 진입-청산 쌍을 방향 기준으로 추출. exit_ts도 같이 저장(decay 계산용).
        pairs = []
        entry = None
        for t in sym_trades:
            act = t.get("action", "")
            if act.startswith("TREND_") and entry is None:
                entry = t
            elif "EXIT" in act and entry is not None:
                d = self._direction_of_entry(entry.get("action", ""), act)
                if d:
                    pairs.append({
                        "direction": d,
                        "pnl": t.get("pnl", 0.0),
                        "exit_ts": t.get("timestamp", ""),
                    })
                entry = None
        # 지정 방향 rolling window
        dir_pairs = [p for p in pairs if p["direction"] == direction][-ROLLING_WINDOW:]
        n = len(dir_pairs)
        wins = sum(1 for p in dir_pairs if p["pnl"] > 0)
        losses = n - wins
        total_pnl = sum(p["pnl"] for p in dir_pairs)
        wr = (wins / n) if n > 0 else 0.0

        recent_streak = [1 if p["pnl"] > 0 else -1 for p in dir_pairs[-5:]]

        # 회복 조건 1: 최근 N건이 모두 승리 → 페널티 해제
        recent_k = dir_pairs[-RECOVERY_WINS_REQUIRED:]
        recovered = (len(recent_k) >= RECOVERY_WINS_REQUIRED
                     and all(p["pnl"] > 0 for p in recent_k))

        # 회복 조건 2 (decay): 최근 DECAY_DAYS일간 해당 방향 신규 체결 없으면
        # 페널티 절반 감소. catch-22(거래 자체가 막혀 회복 불가) 해소.
        decayed = False
        if not recovered and dir_pairs:
            last_ts = dir_pairs[-1].get("exit_ts", "")
            try:
                last_dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
                if last_dt.tzinfo is None:
                    last_dt = last_dt.replace(tzinfo=timezone.utc)
                days_since = (datetime.now(timezone.utc) - last_dt).total_seconds() / 86400.0
                if days_since >= DECAY_DAYS:
                    decayed = True
            except (ValueError, AttributeError):
                pass

        # 페널티 결정 (완화된 테이블: 3/7/12)
        penalty_pct = 0.0
        tier = "NONE"
        if n < MIN_SAMPLE_FOR_PENALTY or recovered:
            penalty_pct, tier = 0.0, "NONE"
        elif wr < 0.30 and total_pnl < -100:
            penalty_pct, tier = 12.0, "SEVERE"
        elif wr < 0.40 and total_pnl < -50:
            penalty_pct, tier = 7.0, "HIGH"
        elif wr < 0.50 and total_pnl < 0:
            penalty_pct, tier = 3.0, "MILD"

        if decayed and penalty_pct > 0:
            penalty_pct = round(penalty_pct * 0.5, 1)
            tier = f"{tier}_DECAY"

        warning = ""
        if tier != "NONE":
            warning = (
                f"[WARNING] Your last {n} {symbol} {direction} trades: "
                f"{wins}W/{losses}L, pnl ${total_pnl:+.0f}. "
                f"Required confidence +{penalty_pct:.0f}%. "
                f"Consider reversing your bias or waiting for stronger setup."
            )

        return BiasState(
            symbol=symbol, direction=direction,
            n_trades=n, wins=wins, losses=losses,
            win_rate=wr, total_pnl=total_pnl,
            penalty_pct=penalty_pct, penalty_tier=tier,
            recent_streak=recent_streak, warning_text=warning,
        )

    def penalty_for(self, symbol: str, direction: str) -> float:
        """core.py 진입 게이트에서 호출. 필요 confidence에 더할 % 반환 (0-15)."""
        if direction not in ("LONG", "SHORT"):
            return 0.0
        return self.compute(symbol, direction).penalty_pct

    def format_for_ai(self, symbol: str) -> str:
        """양방향 현재 상태를 AI 프롬프트용 요약으로 반환."""
        long_state = self.compute(symbol, "LONG")
        short_state = self.compute(symbol, "SHORT")
        parts = []
        # 경고가 있으면 우선 노출
        for s in (long_state, short_state):
            if s.warning_text:
                parts.append(s.warning_text)
        # 경고 없으면 간단한 히스토리 요약
        if not parts:
            if long_state.n_trades >= 2 or short_state.n_trades >= 2:
                l = f"L:{long_state.wins}/{long_state.wins+long_state.losses}(${long_state.total_pnl:+.0f})"
                s = f"S:{short_state.wins}/{short_state.wins+short_state.losses}(${short_state.total_pnl:+.0f})"
                parts.append(f"recent_{symbol}: {l} {s}")
        return " ".join(parts)
