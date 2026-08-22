"""
Dashboard state holder — a single mutable object the engine fills on each tick
and the web layer serves to clients.

Never imported by the engine core; run.py owns it.
"""
from __future__ import annotations

import json
import os
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional


class DashboardState:
    def __init__(self, project_root: str):
        self.project_root = project_root
        self.started_at: float = time.time()
        self.per_asset: Dict[str, Dict[str, Any]] = {}
        self.globals: Dict[str, Any] = {
            "mode": None,
            "mode_name": None,
            "scan_interval": None,
            "next_scan_ts": None,
            "ai_usage": "",
            "vix": None,
            "fear_greed": None,
            "news_reaction_mode": None,
            "event_mode": None,
            "trading_blocked": False,
            "drawdown_tripped": False,
            "narrative": "",
            "attention": "",
            "topics": "",
            # Phase 5 추가 — 개선된 시스템의 관찰성
            "daily_plan": None,        # {date, assets: {...}}
            "shadow_summary": {},      # {MNQ: "...", CL: "..."}
            "bias_warnings": {},       # {MNQ: "...", CL: "..."}
            "rumor_mode": {},          # {MNQ: False, CL: "reason"}
            "last_review": None,       # {date, status: "ok"/"failed", summary}
            # Correlation panel — 24h rolling correlations + CORRELATES latest prices
            "corr_matrix": {},         # {"NQ-GC": -0.31, "NQ-CL": 0.18, "CL-GC": 0.42, ...}
            "corr_prices": {},         # {"DXY": {"value": 102.4, "chg_pct": -0.2}, "10Y": ..., "VIX": ...}
            "corr_updated_at": None,   # ISO timestamp of last calc
        }
        self.news_headlines: List[Dict[str, Any]] = []
        self.recent_trades: Deque[Dict[str, Any]] = deque(maxlen=100)

        # Reversal scalp 전략 — AI와 완전 분리된 슬롯.
        # per-asset 활성 포지션, 최근 거래, 누적 PnL을 모두 별도 보관.
        self.reversal_per_asset: Dict[str, Dict[str, Any]] = {}
        self.reversal_trades: Deque[Dict[str, Any]] = deque(maxlen=100)

        # 정량 엣지(edge OU/jump 페이퍼) — reversal과 동일 패턴의 별도 슬롯.
        self.edge_per_asset: Dict[str, Dict[str, Any]] = {}
        self.edge_trades: Deque[Dict[str, Any]] = deque(maxlen=100)
        # relval KRV shadow — 페어별 최신 신호(거래 없음, 신호만).
        self.relval_signals: Dict[str, Dict[str, Any]] = {}

        self._load_initial_trades()
        self._load_initial_reversal_trades()
        self._load_initial_edge_trades()

    def _load_initial_trades(self) -> None:
        path = os.path.join(self.project_root, "trade_history.json")
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    for t in data[-100:]:
                        self.recent_trades.append(t)
            except Exception:
                pass

    def _load_initial_reversal_trades(self) -> None:
        path = os.path.join(self.project_root, "trade_history_reversal.json")
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    for t in data[-100:]:
                        self.reversal_trades.append(t)
            except Exception:
                pass

    def _load_initial_edge_trades(self) -> None:
        path = os.path.join(self.project_root, "trade_history_edge.json")
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    for t in data[-100:]:
                        self.edge_trades.append(t)
            except Exception:
                pass

    def update_asset(self, symbol: str, snapshot: Dict[str, Any]) -> None:
        self.per_asset[symbol] = snapshot

    def update_reversal_asset(self, symbol: str, snapshot: Dict[str, Any]) -> None:
        """reversal 활성 포지션 상태 (없으면 빈 dict로 표시)."""
        self.reversal_per_asset[symbol] = snapshot

    def update_globals(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            self.globals[k] = v

    def add_trade(self, trade: Dict[str, Any]) -> None:
        self.recent_trades.append(trade)

    def add_reversal_trade(self, trade: Dict[str, Any]) -> None:
        self.reversal_trades.append(trade)

    def update_edge_asset(self, symbol: str, snapshot: Dict[str, Any]) -> None:
        self.edge_per_asset[symbol] = snapshot

    def add_edge_trade(self, trade: Dict[str, Any]) -> None:
        self.edge_trades.append(trade)

    def update_relval_signal(self, pair_key: str, sig: Dict[str, Any]) -> None:
        self.relval_signals[pair_key] = sig

    def edge_pnl_today(self) -> Dict[str, float]:
        """오늘 edge 페이퍼 PnL 집계(EXIT_EDGE_* 기준). reversal_pnl_today와 동일 패턴."""
        result = {"total": 0.0, "trades": 0, "wins": 0, "losses": 0}
        from datetime import datetime
        import pytz
        et_today = datetime.now(pytz.timezone("US/Eastern")).strftime("%Y-%m-%d")
        for t in self.edge_trades:
            ts = t.get("timestamp", "")
            if not ts.startswith(et_today):
                continue
            if str(t.get("action", "")).startswith("EXIT_EDGE"):
                pnl = float(t.get("pnl", 0) or 0)
                result["total"] += pnl
                result["trades"] += 1
                if pnl > 0:
                    result["wins"] += 1
                elif pnl < 0:
                    result["losses"] += 1
        return result

    def reversal_pnl_today(self) -> Dict[str, float]:
        """오늘 reversal 전략 PnL 집계 (자산별 + 합계).
        ET 자정 기준이 아니라 마지막 trade의 cum_pnl 기반 (close_position에서 일일 reset).
        """
        result = {"total": 0.0, "trades": 0, "wins": 0, "losses": 0}
        from datetime import datetime
        import pytz
        et_today = datetime.now(pytz.timezone("US/Eastern")).strftime("%Y-%m-%d")
        for t in self.reversal_trades:
            ts = t.get("timestamp", "")
            if not ts.startswith(et_today):
                continue
            pnl = float(t.get("pnl", 0) or 0)
            action = t.get("action", "")
            if action.startswith("EXIT_REV"):
                result["total"] += pnl
                result["trades"] += 1
                if pnl > 0:
                    result["wins"] += 1
                elif pnl < 0:
                    result["losses"] += 1
        return result

    def as_dict(self) -> Dict[str, Any]:
        return {
            "started_at": self.started_at,
            "now": time.time(),
            "per_asset": self.per_asset,
            "globals": self.globals,
            "news": self.news_headlines[:30],
            "trades": list(self.recent_trades)[-50:],
            # Reversal — AI와 완전 분리된 슬롯
            "reversal_per_asset": self.reversal_per_asset,
            "reversal_trades": list(self.reversal_trades)[-50:],
            "reversal_pnl_today": self.reversal_pnl_today(),
            # 정량 엣지(edge 페이퍼) + relval 신호
            "edge_per_asset": self.edge_per_asset,
            "edge_trades": list(self.edge_trades)[-50:],
            "edge_pnl_today": self.edge_pnl_today(),
            "relval_signals": self.relval_signals,
        }
