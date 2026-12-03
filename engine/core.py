"""
Core engine v3 — AI-first, no fixed entry rules.

Entry decisions: 100% AI (standard scan → elevated → commit)
Exit decisions: Hard mechanical exits (TP/SL touch) + AI exit check for profits
Safety: Hard-coded limits that AI cannot override

Token budget: ~1.25M input/day
"""
import asyncio
import json
import logging
import os
import time as time_module
from datetime import datetime, time, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pytz

from engine.config import ASSETS, CONFIG, AssetSpec, GEMINI_API_KEY, TIMEZONE_KST
from engine.data.ig_feed import IGRealtimeTracker
from engine.data.yahoo_feed import YahooFeed
from engine.data.bar_fusion import splice_realtime_bars
from engine.data.news_feed import NewsFeed
from engine.data.social_feed import SocialFeed
from engine.data.cboe_feed import CBOEFeed
from engine.analysis.indicators import IndicatorSnapshot, compute_all
from engine.analysis.regime import RegimeState, RegimeType, detect_regime
from engine.analysis.gex import GEXEstimator
from engine.analysis.prefilter import prefilter, FilterResult
from engine.strategy.position import Position, PositionManager
from engine.strategy.signal_engine import evaluate_exit
from engine.ai.decision import TieredAI
from engine.approval import ApprovalGate, ApprovalResult
from engine.observability import log_event, traced
from engine.memory.store import (
    load_narrative, save_narrative, load_attention, save_attention,
    load_topics, save_topics,
    get_session_summary, add_session_trade, get_session_trades,
    compute_correlations, load_corr_regime, save_corr_regime,
    save_corr_snapshot, format_corr_for_ai, update_key_levels,
    load_macro_state, save_macro_state, compute_self_stats,
    save_reaction, auto_tags,
)
from engine.memory.context import build_tier1_context, build_tier2_context, format_context_block
from engine.memory.compressor import MemoryCompressor
from engine.safeguards import (
    DrawdownBreaker, check_portfolio_risk, check_gap, check_trend_filter,
    check_correlation_coherence, DataStalenessGuard, AIQualityMonitor,
    HealthReporter, check_rollover_risk, dynamic_scan_interval,
    IndicatorHealthMonitor,
)
from engine.analysis.news_reaction import NewsReactionTracker
from engine.analysis.rumor import WhipsawDetector
from engine.analysis.shadow_tracker import ShadowTracker
from engine.analysis.bias_guard import BiasGuard
from engine.analysis.streak_alert import (
    StreakAlertManager, decide_bet, detect_streak, detect_dominance,
)
from engine.analysis.squeeze_alert import SqueezeAlertManager
from engine.analysis.vol_regime_alert import VolRegimeAlerter
from engine.quant import edge_engine
from engine.quant import relval as quant_relval
from engine.strategy.daily_plan import (
    DailyPlanStore, PlanMatcher, format_plan_for_ai,
    generate_daily_plan, evaluate_plan_progress, scenario_alive,
)
from engine.strategy.reversal_strategy import (
    ReversalDetector, ReversalSignal, DetectVerdict, compute_bb_live,
    decide_exit, update_mfe_and_be, effective_sl_price, capped_exit_price,
    detect_extension_fade, htf_upside_stretched,
)

logger = logging.getLogger("Core")

CORRELATED = ["DX-Y.NYB", "^TNX", "^VIX"]
_CORR_LABELS = {"DX-Y.NYB": "DXY", "^TNX": "10Y", "^VIX": "VIX"}


class TradingEngine:
    def __init__(self):
        all_sym = list(set(
            [a.yahoo_ticker for a in ASSETS.values()] +
            [a.proxy_etf for a in ASSETS.values()] + CORRELATED))
        self.yahoo = YahooFeed(all_sym)
        self.yahoo.start()
        self.ig = IGRealtimeTracker()
        self.news = NewsFeed()
        self.social = SocialFeed()
        self.gex = GEXEstimator()
        self.cboe = CBOEFeed()       # 옵션 IV/GEX 피드(데이터축 확장 2026-06-23)
        self.latest_cboe: Dict[str, object] = {}   # {symbol: CBOESnapshot} 최신 캐시
        self.positions = PositionManager()
        self.ai = TieredAI(GEMINI_API_KEY)
        self.compressor = MemoryCompressor(self.ai)

        # Safeguards
        self.drawdown = DrawdownBreaker(CONFIG.MAX_DAILY_LOSS_USD)
        self.staleness = DataStalenessGuard(CONFIG.DATA_STALE_ENTRY_SEC, CONFIG.DATA_STALE_EXIT_SEC)
        self.ai_quality = AIQualityMonitor()
        self.health = HealthReporter(
            CONFIG.HEALTH_REPORT_INTERVAL_SEC,
            CONFIG.HEALTH_REPORT_OFF_INTERVAL_SEC,
        )
        self.news_reaction = NewsReactionTracker()
        self.whipsaw = WhipsawDetector()
        self.indicator_health = IndicatorHealthMonitor()
        _mem_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "memory_store")
        self.shadow = ShadowTracker(memory_root=_mem_root)
        # Human-in-the-loop: 모든 진입은 open 직전에 사람 승인을 거친다(fail-closed).
        # notifier 는 run.py 가 텔레그램을 붙일 때 주입. 없으면 승인 불가 → 진입 거부.
        self.approval = ApprovalGate(audit_path=os.path.join(_mem_root, "approvals.jsonl"))
        _trade_hist = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "trade_history.json")
        self.bias_guard = BiasGuard(trade_history_path=_trade_hist)
        # 5분봉 8연속 알림 (AI 파이프라인과 완전 분리)
        self.streak_alert = StreakAlertManager(
            state_path=os.path.join(_mem_root, "streak_state.json"),
            asset_symbols=list(ASSETS.keys()),
        )
        # BB 스퀴즈 해소 '강돌파 페이드' 알림 (AI 미연동, NQ·CL만)
        self.squeeze_alert = SqueezeAlertManager(
            state_path=os.path.join(_mem_root, "squeeze_state.json"),
            asset_symbols=list(ASSETS.keys()),
        )
        # 텔레그램 on-demand 조회용 자산별 최신 스냅샷 (analyze 매 사이클 갱신).
        self.latest_status: Dict[str, dict] = {}
        self._news_reclassify_inflight: bool = False
        self._billing_alerted: bool = False   # 결제 소진 알림 1회 디바운스
        self.plan_store = DailyPlanStore(memory_root=_mem_root)
        self._plan_gen_attempt: Dict[str, float] = {}      # date_str -> last attempt ts (실패 재시도 쿨다운)
        self._plan_last_eval: float = 0.0
        self._startup_done = False
        self._consecutive_waits: Dict[str, int] = {}
        self._first_wait_price: Dict[str, float] = {}
        self._recent_ai_reasons: Dict[str, list] = {}  # 최근 3개 AI 판단 이유

        self.ig_offset: Dict[str, float] = {}
        self.ig_bar_mem: Dict[str, dict] = {}
        self._last_ai_price: Dict[str, float] = {}
        self._last_ai_time: Dict[str, float] = {}
        self._last_news_hash = ""
        self._last_narrative_check: float = 0
        self._last_corr_check: float = 0
        self._daily_review_done: Optional[str] = None

        # Reversal scalp (마이크로구조 전략) — AI와 완전 분리.
        _project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.reversal_positions = PositionManager(
            state_file=os.path.join(_project_root, "position_state_reversal.json")
        )
        self._reversal_history_path = os.path.join(_project_root, "trade_history_reversal.json")
        self._reversal_verdict_path = os.path.join(
            _project_root, "memory_store", "reversal_verdicts.jsonl")
        self.reversal_detector = ReversalDetector()
        # 정량 엣지모델 Phase A SHADOW (engine/quant) — 거래 0, AI/매매 미연동.
        # 같은 closed 5m 봉에 verdict 1회만 기록(스캔 스팸 방지). 상세는 edge_verdicts.jsonl.
        self._edge_verdict_path = os.path.join(
            _project_root, "memory_store", "edge_verdicts.jsonl")
        self._edge_logged_bar_ts: Dict[str, str] = {}
        # Phase B 격리 페이퍼 트레이딩 — AI/리버설과 완전 독립(reversal 패턴 차용).
        self.edge_positions = PositionManager(
            state_file=os.path.join(_project_root, "position_state_edge.json"))
        self._edge_history_path = os.path.join(_project_root, "trade_history_edge.json")
        # 페이퍼 포지션 사이드 메타(size/source) — Position dataclass는 안 건드림.
        self._edge_meta: Dict[str, dict] = {}
        # KRV(Kalman 상대가치) Phase A SHADOW — Gold-DXY 페어, xasset_5m에서 읽어 거래0 기록.
        self._xasset_dir = os.path.join(_project_root, "memory_store", "xasset_5m")
        self._relval_verdict_path = os.path.join(_project_root, "memory_store", "relval_verdicts.jsonl")
        # (y_ticker, x_ticker, 거래자산 심볼). 검증된 Gold-DXY 페어. 추가 페어는 여기에.
        self._relval_pairs = [("GC=F", "DX-Y.NYB", "GC")]
        self._relval_last_bar: Dict[str, str] = {}
        # CBOE 옵션 IV/GEX 아카이브 — VRP/GEX 시계열 축적(거래0, 분석용)
        self._cboe_archive_path = os.path.join(_project_root, "memory_store", "cboe_iv_gex.jsonl")
        self._cboe_last_ts: Dict[str, str] = {}
        # 실시간 VIX 텀구조(VIX1D=0DTE IV 등, 12초지연) — 자산무관 시장축
        self._volterm_path = os.path.join(_project_root, "memory_store", "cboe_volterm.jsonl")
        self._volterm_last_ts: Optional[str] = None
        self.latest_vol_term = None
        self.vol_alerter = VolRegimeAlerter()   # 정보성 변동성 레짐 알림(거래신호 아님)
        # 같은 봉 verdict가 한 번 fire되면 그 봉에 대해선 추가 verdict 로깅 안 함
        # (signal 또는 첫 reject 사유 한 줄만 의미 있음)
        self._reversal_logged_bar_ts: Dict[str, str] = {}
        # 모니터 루프용 캐시: 닫힌 5분봉 close 시리즈 (BB live 계산에 사용)
        self._reversal_5m_closes: Dict[str, "pd.Series"] = {}
        # alerter / 대시보드 핸들 외부에서 주입 (run.py에서 setattr)
        self.telegram = None
        self.dash_state = None    # DashboardState
        self.bus = None           # EventBus

        from market_schedule import USMarketCalendar
        self.calendar = USMarketCalendar()

    def _plan_is_stale(self, plan: dict) -> str:
        """
        STALE 판정. 다음 중 하나라도 만족:
          (a) 가격이 vwap_reference에서 1.0×ATR 이상 표류
          (b) 모든 시나리오의 target이 오늘 가격 범위(day_high~day_low) 안에
              들어와 트리거가 이미 발화하고 지나감 (미참여)
          (c) NEW: plan bias가 실제 일일 가격 방향과 정반대 (bias=SHORT인데
              daily_change > +1.5%, 또는 bias=LONG인데 daily_change < -1.5%)
              — 어제 narrative 따라 만든 plan이 오늘 시장과 거꾸로인 케이스.
              2026-05-08 사고: MNQ bias=SHORT인데 +1.0% 랠리, CL bias=LONG인데
              -4% 폭락. AI가 plan 따라 잘못된 방향 시도하다 trend filter에
              계속 막혀 91% WAIT.

        어느 자산 하나라도 STALE이면 플랜 통째로 갱신.
        Returns: stale 사유 문자열 (없으면 "")
        """
        if not plan or not plan.get("assets"):
            return ""
        for sym, asset in ASSETS.items():
            ap = plan.get("assets", {}).get(sym, {})
            levels = ap.get("key_levels", {}) or {}
            ref = (levels.get("vwap_reference")
                   or levels.get("support") or levels.get("resistance"))
            q = self.yahoo.get_latest_quote(asset.yahoo_ticker)
            cur = float(q["price"]) if q and "price" in q else None
            if not cur or cur <= 0:
                continue

            # 오늘 5분봉으로 day_high/low 계산
            df_5m = self.yahoo.get_history(asset.yahoo_ticker, "1d", "5m")
            day_high, day_low = None, None
            if df_5m is not None and not df_5m.empty:
                today = df_5m.index[-1].date()
                today_df = df_5m[df_5m.index.date == today]
                if not today_df.empty:
                    day_high = float(today_df["High"].max())
                    day_low = float(today_df["Low"].min())

            df_daily = self.yahoo.get_history(asset.yahoo_ticker, "5d", "1d", prepost=False)
            if df_daily is None or df_daily.empty or len(df_daily) < 2:
                continue
            atr = float((df_daily["High"] - df_daily["Low"]).tail(5).mean())
            if atr <= 0:
                continue

            # (a) drift 검사
            if ref:
                try:
                    drift_atr = abs(cur - float(ref)) / atr
                    if drift_atr > 1.0:
                        return (f"{sym} drift {drift_atr:.1f}xATR "
                                f"(cur {cur:.1f} vs ref {ref})")
                except (TypeError, ValueError):
                    pass

            # (b) 모든 시나리오 target이 이미 닿았으면 미참여 → STALE
            scenarios = ap.get("scenarios", []) or []
            if scenarios and (day_high is not None or day_low is not None):
                missed_count = 0
                for sc in scenarios:
                    target = sc.get("target")
                    direction = sc.get("direction", "")
                    if target is None:
                        continue
                    try:
                        tgt_f = float(target)
                        if direction == "LONG" and day_high is not None and day_high >= tgt_f:
                            missed_count += 1
                        elif direction == "SHORT" and day_low is not None and day_low <= tgt_f:
                            missed_count += 1
                    except (TypeError, ValueError):
                        pass
                if missed_count == len(scenarios) and missed_count > 0:
                    return (f"{sym} all {missed_count} scenario targets reached today "
                            f"(missed entry, dh={day_high} dl={day_low})")

            # (c) plan bias vs 실제 일일 가격 방향 부정합 (±1.5%)
            bias = ap.get("bias", "NEUTRAL")
            if bias in ("LONG", "SHORT") and len(df_daily) >= 2:
                try:
                    prev_close = float(df_daily["Close"].iloc[-2])
                    daily_chg = (cur - prev_close) / prev_close if prev_close > 0 else 0
                except (TypeError, ValueError, IndexError):
                    daily_chg = 0
                if bias == "SHORT" and daily_chg > 0.015:
                    return (f"{sym} bias=SHORT but daily {daily_chg*100:+.1f}% "
                            f"(narrative-price conflict)")
                if bias == "LONG" and daily_chg < -0.015:
                    return (f"{sym} bias=LONG but daily {daily_chg*100:+.1f}% "
                            f"(narrative-price conflict)")
        return ""

    async def _ensure_daily_plan(self, now_et: datetime, news_ctx: dict) -> Optional[dict]:
        """
        장전 1회 오늘의 플랜을 AI로 생성·저장. 이미 있으면 로드만.
        실패 시 20분 쿨다운 후 재시도.

        2026-05-07 추가: 기존 플랜이 STALE(가격이 vwap_ref에서 1.5×ATR 이상 표류)이면
        4시간 쿨다운 후 재생성. 트리거 영원히 못 닿는 죽은 플랜으로 인한 무한 WAIT
        루프 차단. 토큰 비용은 하루 6회 추가 (~12k tok)로 미미.
        """
        date_str = now_et.strftime("%Y-%m-%d")
        existing = self.plan_store.load(date_str)
        if existing and existing.get("assets"):
            stale_reason = self._plan_is_stale(existing)
            if not stale_reason:
                return existing
            # STALE 감지 — 4시간 쿨다운 검사
            regen_key = f"{date_str}_regen"
            last_regen = self._plan_gen_attempt.get(regen_key, 0)
            if time_module.time() - last_regen < 14400:
                return existing  # 너무 자주 regen하면 ping-pong, 일단 그대로 쓰기
            self._plan_gen_attempt[regen_key] = time_module.time()
            logger.warning("Daily plan STALE: %s — regenerating", stale_reason)
            existing = None  # fall through to regeneration

        # 재시도 쿨다운
        last_try = self._plan_gen_attempt.get(date_str, 0)
        if time_module.time() - last_try < 1200:  # 20분
            return existing  # 이전 시도 실패, 쿨다운 중

        if not self.ai.available:
            return None

        # 생성 시도
        self._plan_gen_attempt[date_str] = time_module.time()

        # self_stats, narrative, attention 수집
        from engine.memory.store import (
            load_narrative, load_attention, load_daily_summaries, format_self_stats_for_ai,
        )
        narrative = load_narrative() or ""
        attention = load_attention() or ""
        ss_str = format_self_stats_for_ai()
        # 어제 lessons
        yesterday_lessons = ""
        try:
            dailies = load_daily_summaries(2)
            if dailies:
                yesterday_lessons = dailies[0].get("lessons", "") or ""
        except Exception:
            pass
        # overnight news 요약
        news_str = ""
        if news_ctx:
            heads = news_ctx.get("news_headlines", [])[:8]
            news_str = " | ".join(f"[{h.get('sentiment','?')[0]}]{h.get('headline','')[:60]}" for h in heads)

        prices = {}
        day_ranges = {}
        for sym, asset in ASSETS.items():
            q = self.yahoo.get_latest_quote(asset.yahoo_ticker)
            if q and "price" in q:
                prices[sym] = q["price"]
            df_daily = self.yahoo.get_history(asset.yahoo_ticker, "5d", "1d", prepost=False)
            if df_daily is not None and not df_daily.empty and len(df_daily) >= 2:
                prev = df_daily.iloc[-2]
                ranges_ = df_daily.iloc[-5:]
                atr = float((ranges_["High"] - ranges_["Low"]).mean())
                day_ranges[sym] = {
                    "high_yesterday": round(float(prev["High"]), 2),
                    "low_yesterday":  round(float(prev["Low"]),  2),
                    "close_yesterday": round(float(prev["Close"]), 2),
                    "atr_daily":      atr,
                }

        try:
            plan = await generate_daily_plan(
                self.ai, date_str=date_str,
                narrative=narrative, attention=attention,
                yesterday_lessons=yesterday_lessons,
                self_stats_str=ss_str,
                overnight_news=news_str,
                prices=prices, day_ranges=day_ranges,
            )
        except Exception as e:
            logger.warning("daily_plan generation failed: %s", e)
            return existing

        if plan and plan.get("assets"):
            self.plan_store.save(date_str, plan)
            logger.info("Daily plan generated for %s: %s",
                        date_str, list(plan.get("assets", {}).keys()))
            return plan
        return existing

    def _corr_str(self) -> str:
        parts = []
        for sym, label in _CORR_LABELS.items():
            q = self.yahoo.get_latest_quote(sym)
            if q and "price" in q:
                parts.append(f"{label}:{q['price']:.1f}")
        return " ".join(parts) if parts else "N/A"

    def _peer_daily_changes(self) -> Dict[str, float]:
        """
        상관 게이트용 peer 일일 변동률. 자산(NQ, CL) + CORRELATED(DXY, 10Y, Gold, VIX).
        df_daily 마지막-1 행을 어제 종가, 마지막 행 종가를 오늘 종가로 사용.
        오늘 일봉이 아직 없으면 latest quote vs 마지막 행을 사용.
        """
        out: Dict[str, float] = {}
        peers = {
            "NQ": "NQ=F", "CL": "CL=F",
            "DXY": "DX-Y.NYB", "10Y": "^TNX", "Gold": "GC=F", "VIX": "^VIX",
        }
        for label, ticker in peers.items():
            try:
                df = self.yahoo.get_history(ticker, "5d", "1d", prepost=False)
                if df is None or df.empty or len(df) < 2:
                    continue
                prev_close = float(df["Close"].iloc[-2])
                latest = self.yahoo.get_latest_quote(ticker)
                cur = (float(latest["price"]) if latest and "price" in latest
                       else float(df["Close"].iloc[-1]))
                if prev_close > 0:
                    out[label] = (cur - prev_close) / prev_close
            except Exception:
                continue
        return out


    # ──────────────────────────────────────────────────────────
    # 텔레그램 on-demand 상태 조회 (/status, /현황 …)
    # ──────────────────────────────────────────────────────────
    _ASSET_KOR = {"MNQ": "나스닥", "CL": "원유", "GC": "금"}
    _CMD_ALIASES = {
        "MNQ": ("mnq", "nq", "나스닥", "나스닥선물", "엔큐"),
        "CL": ("cl", "oil", "원유", "오일", "크루드"),
        "GC": ("gc", "gold", "금", "골드"),
    }
    _BET_LABEL = {
        "continuation": "추세 지속", "mean_reversion": "평균 회귀",
        "no_edge": "베팅 없음", "skip": "베팅 보류",
    }
    # ── AI 다운 시 기계적 폴백 진입 게이트 (P0) ──
    _FALLBACK_ADX_MIN = 35.0    # 강한 추세 최소 ADX
    _FALLBACK_STREAK_MIN = 8    # 최소 연속 봉(또는 dominance)
    _FALLBACK_TP_R = 1.5        # 보수적 목표 R
    # Stream4 실증(scratch_entry_mae_study): 진입후 중앙 MAE 1.5·75%분위 2.7 ATR.
    # SL×2면 1h내 37%가 노이즈로 손절. 엣지 진입이 노이즈에 안 죽도록 SL을 노이즈
    # 75분위(≈2.5 ATR) 위로. (ATR기반 SL은 이미 변동성 적응적 — 스케일링 불요.)
    _FALLBACK_SL_ATR = 2.5

    # ── 추격(chase) 게이트 C (2026-06-11 손실진단·백테스트) ──
    # 세션 평균에서 _CHASE_GATE_ATR ATR 이상 벌어진 '쪽으로' 진입(아래서 SHORT/위서 LONG)
    # = 과확장 추격 → 스퀴즈로 즉시 손절되는 패턴. 차단하면 실거래 78건 백테스트에서
    # PnL −580→+177(거래 45/78 유지). KC=2.0이 최적(1.5↓는 좋은 눌림목까지 차단).
    _CHASE_GATE_ATR = 2.0

    @classmethod
    def _is_chase_entry(cls, direction: str, sess_mean_dev: float) -> bool:
        """세션평균에서 과확장된 '쪽으로' 추격하는 진입인가 (게이트 C).
        SHORT인데 평균보다 한참 아래 / LONG인데 한참 위 → True(차단 대상)."""
        if direction == "SHORT":
            return sess_mean_dev <= -cls._CHASE_GATE_ATR
        if direction == "LONG":
            return sess_mean_dev >= cls._CHASE_GATE_ATR
        return False

    # ── 진입 타이밍 게이트 D (2026-06-13 봉데이터 백테스트) ──
    # "AI 진입 후 5분 내 −$100"의 원인 두 코호트를 기계적으로 차단:
    #  (1) 변동성 버스트: 현재 5m ATR이 평소(롤링중앙값)의 ENTRY_VOL_RATIO_MAX배 초과 →
    #      한 봉이 스탑을 통째로 먹는 구간. 방향 무관 freeze (고변동 코호트 −609/승31%).
    #  (2) 역행 모멘텀: 직전 15분이 진입 반대로 ENTRY_ADVERSE_MOM_ATR ATR 이상 →
    #      칼받기 (역행 코호트 −612/승28%). LONG은 급락중, SHORT는 급등중 차단.
    @staticmethod
    def _entry_timing_block(direction: str, ind) -> str:
        # chop 우선 설계(2026-06-17 백테스트). 손실은 강추세가 아니라 추세구조 없는
        # 횡보에 집중(70 AI거래 중 무추세 37건 −808, 강추세 33건 +229).
        # (1) chop(추세구조 부재)은 방향 무관 항상 차단 — 주력 게이트.
        # (2) vol버스트·역행모멘텀 게이트는 '강추세 아닐 때만' 적용 — 강추세는 고변동·
        #     되돌림을 정당화하므로 면제(면제 안 하면 흑자 추세거래까지 잘려 과차단).
        slope = abs(ind.ema13_slope_atr)
        stacked = ind.ema_stack_bullish or ind.ema_stack_bearish
        if not (stacked and slope >= CONFIG.ENTRY_MIN_TREND_SLOPE):
            return (f"Chop gate: 추세구조 부재(EMA정렬={stacked}, "
                    f"기울기 {ind.ema13_slope_atr:+.2f}ATR<{CONFIG.ENTRY_MIN_TREND_SLOPE}) "
                    f"— 횡보장 무엣지 진입 차단")
        strong_trend = slope >= CONFIG.ENTRY_STRONG_TREND_SLOPE
        if not strong_trend:
            if ind.vol_ratio > CONFIG.ENTRY_VOL_RATIO_MAX:
                return (f"Vol gate: 현재 변동성 평소 {ind.vol_ratio:.1f}배"
                        f"(>{CONFIG.ENTRY_VOL_RATIO_MAX}) — 버스트 한가운데 진입 보류")
            adverse = -ind.mom_15m_atr if direction == "LONG" else ind.mom_15m_atr
            if adverse > CONFIG.ENTRY_ADVERSE_MOM_ATR:
                _mv = "급락" if direction == "LONG" else "급등"
                return (f"Momentum gate: 직전15분 {_mv} {adverse:.1f}ATR 역행"
                        f"(>{CONFIG.ENTRY_ADVERSE_MOM_ATR}) — {direction} 칼받기 차단")
        return ""

    @staticmethod
    def _fmt_px(v) -> str:
        try:
            v = float(v)
        except (TypeError, ValueError):
            return "—"
        av = abs(v)
        if av >= 1000:
            return f"{v:,.2f}"
        if av >= 100:
            return f"{v:.2f}"
        return f"{v:.3f}"

    def _status_block(self, symbol: str) -> str:
        """단일 자산 현재 스냅샷 + 룰 기반 요약(추세지속/평균회귀)."""
        kor = self._ASSET_KOR.get(symbol, "")
        head = f"━━ <b>{symbol}</b>{f' ({kor})' if kor else ''} ━━"
        snap = self.latest_status.get(symbol)
        if not snap:
            return f"{head}\n아직 분석 전 (잠시 후 다시)"

        regime = snap["regime"]
        ind = snap["ind"]
        price = snap["price"]
        age_s = max(0, int((datetime.now(TIMEZONE_KST) - snap["ts"]).total_seconds()))

        # 현재 단기 방향 추정(EMA5 vs EMA21, 폴백 drift) → decide_bet 입력
        e5, e21 = float(getattr(ind, "ema5", 0) or 0), float(getattr(ind, "ema21", 0) or 0)
        if e5 > 0 and e21 > 0:
            direction = "BULL" if e5 >= e21 else "BEAR"
        else:
            direction = "BULL" if float(getattr(ind, "drift_5m_pct", 0) or 0) >= 0 else "BEAR"

        try:
            dec = decide_bet(direction, regime, ind, price, symbol)
        except Exception:
            dec = None

        gex_v = float(regime.gex_value or 0.0)
        gex_str = ("0" if gex_v == 0 else
                   (f"+{gex_v/1e9:.2f}B" if abs(gex_v) >= 1e9 else f"{gex_v:+.0f}"))
        gex_note = f" [{regime.gex_status}]" if (regime.gex_status or "").upper() not in ("", "NORMAL") else ""
        zg = self._fmt_px(regime.gex_zg) if regime.gex_zg else "—"
        zone = "✅" if regime.in_gamma_zone else "—"

        lines = [
            head,
            f"💲 {self._fmt_px(price)} | {regime.regime.value} (ADX {regime.adx:.1f})",
            f"GEX {gex_str}{gex_note} | ZG {zg} | zone {zone}",
            f"ATR {self._fmt_px(getattr(ind,'atr_5m',0))} | RSI {float(getattr(ind,'rsi',0) or 0):.0f}"
            f" | VWAP {self._fmt_px(getattr(ind,'vwap',0))}",
        ]
        if dec is not None:
            icon = {"LONG": "📈", "SHORT": "📉", "SKIP": "⏸️"}.get(dec.bias, "⚪")
            label = self._BET_LABEL.get(dec.logic, dec.logic)
            line = f"{icon} 판단: <b>{dec.bias}</b> ({label}) — {dec.rationale}"
            if dec.target is not None:
                tm = f" {dec.target_method}" if dec.target_method else ""
                line += f"\n🎯 {self._fmt_px(dec.target)}{tm}"
            lines.append(line)

        # 포지션
        try:
            pos = self.positions.get(symbol)
            if pos and pos.is_active():
                side = "LONG" if pos.is_long() else "SHORT"
                r = pos.current_r(price)
                lines.append(f"📍 포지션: {side} @ {self._fmt_px(pos.entry)} ({r:+.2f}R)")
            else:
                lines.append("📍 포지션: 없음")
        except Exception:
            pass

        lines.append(f"<i>({age_s}초 전 분석)</i>")
        return "\n".join(lines)

    def build_status_message(self, symbol: Optional[str] = None) -> str:
        """symbol 지정 시 해당 자산, 없으면 3자산 전체 현재 상황."""
        now = datetime.now(TIMEZONE_KST).strftime("%Y-%m-%d %H:%M KST")
        if symbol:
            syms = [symbol]
        else:
            syms = list(ASSETS.keys())
        blocks = [self._status_block(s) for s in syms]
        return f"📊 <b>현재 상황</b>\n🕒 {now}\n\n" + "\n\n".join(blocks)

    def _resolve_symbol(self, token: str) -> Optional[str]:
        t = token.strip().lower().lstrip("/")
        for sym, aliases in self._CMD_ALIASES.items():
            if t == sym.lower() or t in aliases:
                return sym
        return None

    def _approval_gate(self) -> ApprovalGate:
        gate = getattr(self, "approval", None)
        if gate is None:
            gate = self.approval = ApprovalGate()
        return gate

    async def _approve_entry(self, asset: AssetSpec, side: str, price: float,
                             soft_sl: float, hard_sl: float, tp_r: float,
                             confidence: float, reason: str,
                             source: str) -> ApprovalResult:
        """진입 직전 사람 승인(HITL). 승인 없이는 어떤 경로로도 포지션을 열지 않는다."""
        return await self._approval_gate().request(
            symbol=asset.symbol, side=side, price=price, soft_sl=soft_sl,
            hard_sl=hard_sl, tp_r=tp_r, confidence=confidence, reason=reason,
            source=source)

    def handle_command(self, text: str) -> Optional[str]:
        """텔레그램 수신 텍스트 → 응답 문자열(없으면 None). 동기 함수."""
        if not text:
            return None
        raw = text.strip()
        low = raw.lower().lstrip("/")
        parts = low.split()
        head = parts[0] if parts else ""

        # 진입 승인/거부 (/approve <id>, /reject <id>, /pending)
        approval_reply = self._approval_gate().handle_command(raw)
        if approval_reply is not None:
            return approval_reply

        # 도움말
        if head in ("help", "도움말", "도움", "?", "start"):
            return (
                "<b>명령어</b>\n"
                "/status · /현황 — 3자산 전체 현재 상황\n"
                "/status MNQ · /나스닥 · /원유 · /금 — 특정 자산\n"
                "/approve &lt;id&gt; · /reject &lt;id&gt; · /pending — 진입 승인\n"
                "/help — 이 도움말"
            )
        # 전체 상황
        if head in ("status", "현황", "상황", "all", "전체"):
            arg = parts[1] if len(parts) > 1 else None
            if arg:
                sym = self._resolve_symbol(arg)
                return self.build_status_message(sym) if sym else \
                    f"알 수 없는 자산: {arg}\n(MNQ/CL/GC 또는 나스닥/원유/금)"
            return self.build_status_message(None)
        # 자산 직접 호출 (/나스닥, /mnq …)
        sym = self._resolve_symbol(head)
        if sym:
            return self.build_status_message(sym)
        return None   # 모르는 명령은 무시(채팅 잡음 방지)

    def _eval_mechanical_fallback(self, asset, ind, regime, df_5m, pos, cur_price,
                                  ms, price_source, today_plan, event_imminent,
                                  total_pnl_today):
        """
        AI 다운 시 진입할 만한 고확신 기계 신호 + 하드가드 평가.
        진입 후보면 {bias, basis, adx, gex, guard} 반환(guard 있으면 차단), 아니면 None.
        조건: TREND & tradeable & ADX≥35 & (8연속 streak 또는 dominance) & 양감마핀닝 아님.
        """
        if pos.is_active():
            return None
        if not (regime.regime == RegimeType.TREND and regime.tradeable):
            return None
        if event_imminent:
            return None
        if float(regime.adx or 0) < self._FALLBACK_ADX_MIN:
            return None

        s_dir, s_count = detect_streak(df_5m)
        d_dir, d_count, d_total, _s, _e = detect_dominance(df_5m)
        direction, basis = None, ""
        if s_dir in ("BULL", "BEAR") and s_count >= self._FALLBACK_STREAK_MIN:
            direction = s_dir
            basis = f"{'음봉' if s_dir == 'BEAR' else '양봉'} {s_count}연속"
        elif d_dir in ("BULL", "BEAR"):
            direction = d_dir
            basis = f"dominance {d_count}/{d_total}"
        if not direction:
            return None

        # 양감마 ZG 핀닝 구간이면 추세 추격 위험 → 보류
        gex_normal = (regime.gex_status or "").upper() in ("", "NORMAL")
        if gex_normal and float(regime.gex_value or 0) > 0 and regime.in_gamma_zone:
            return None

        bias = "LONG" if direction == "BULL" else "SHORT"

        # ── 하드 가드 (Tier2 진입과 동일 안전장치) ──
        guard = self.positions.get_entry_guard(
            pos, ms.now_et, ms.futures_open, price_source)
        if not guard:
            cb = self.drawdown.check(total_pnl_today, ms.now_et.strftime("%Y-%m-%d"))
            if cb:
                guard = cb
        if not guard:
            st = self.staleness.check_for_entry(asset.symbol)
            if st:
                guard = f"Data: {st}"
        if not guard:
            ro = check_rollover_risk(ms.now_et.date())
            if ro and "WARNING" in ro:
                guard = ro
        if not guard and self.whipsaw.is_in_rumor_mode(asset.symbol):
            guard = "Rumor mode"
        if not guard:
            nt_h = ms.now_et.hour if ms.now_et else 12
            if (nt_h >= 17 or nt_h < 7) and not today_plan:
                guard = "Overnight without plan"

        return {"bias": bias, "basis": basis, "adx": float(regime.adx or 0),
                "gex": float(regime.gex_value or 0), "guard": guard}

    # ──────────────────────────────────────────────────────────
    # P1: 가격액션 앵커 — narrative/macro가 현실과 따로 놀지 않게
    # ──────────────────────────────────────────────────────────
    def _price_summary_str(self) -> str:
        """캐시된 자산별 일일 변동률 한 줄. 예: 'MNQ -4.6% / CL +0.3% / GC +1.2%'."""
        parts = []
        for s in ASSETS.keys():
            snap = self.latest_status.get(s)
            if snap and snap.get("ind") is not None:
                pct = float(getattr(snap["ind"], "daily_change_pct", 0) or 0) * 100
                parts.append(f"{s} {pct:+.1f}%")
        return " / ".join(parts)

    def _price_risk_state(self):
        """나스닥(MNQ) 일일% 기준 risk 상태. (RISK_OFF/RISK_ON/NORMAL, mnq_frac)."""
        snap = self.latest_status.get("MNQ")
        if not snap or snap.get("ind") is None:
            return "NORMAL", 0.0
        nq = float(getattr(snap["ind"], "daily_change_pct", 0) or 0)
        if nq <= -0.02:
            return "RISK_OFF", nq
        if nq >= 0.02:
            return "RISK_ON", nq
        return "NORMAL", nq

    def _price_action_narrative_guard(self, news_ctx: dict):
        """
        가격액션이 극단(±2%)일 때 narrative/macro를 현실에 앵커.
        - AI 다운/불가: 사실 기반 폴백 narrative 작성(stale-bullish 방지) + macro risk-off 플립.
        - AI 가능: 큰 변동인데 갱신이 오래됐으면 즉시 narrative 갱신 트리거.
        2026-06-05 폭락 중 narrative가 "AI 모멘텀이 시장 지지"로 정체된 문제 대응.
        """
        state, nq = self._price_risk_state()
        if state == "NORMAL":
            return
        now_ts = time_module.time()
        if now_ts - getattr(self, "_last_risk_guard", 0) < 300:   # 5분 디바운스
            return
        self._last_risk_guard = now_ts
        psum = self._price_summary_str()

        # macro risk 상태 플립
        try:
            macro = load_macro_state()
            macro["sell_the_news_regime"] = (state == "RISK_OFF")
            macro["risk_state"] = state.lower()
            save_macro_state(macro)
        except Exception:
            pass

        if not self.ai.available or self.ai.ai_down:
            dirw = "급락(risk-off)" if state == "RISK_OFF" else "급등(risk-on)"
            trend = "하락" if state == "RISK_OFF" else "상승"
            fact = (f"가격액션 우선: 나스닥(MNQ) {nq*100:+.1f}% {dirw}. {psum}. "
                    f"강한 {trend} 추세 — 뉴스 테마보다 추세 추종 우선. "
                    f"(AI 다운 중 사실 기반 자동 narrative)")
            try:
                if fact != load_narrative():
                    save_narrative(fact)
                    save_topics(f"{psum} / {'risk-off 매도' if state=='RISK_OFF' else 'risk-on 매수'}")
                    logger.warning("[P1] AI다운+극단변동 → 사실기반 narrative: %s", fact[:50])
            except Exception:
                pass
        else:
            if now_ts - self._last_narrative_check > 900:   # 15분 지났으면 즉시 갱신
                self._last_narrative_check = now_ts
                asyncio.create_task(self._update_narrative(news_ctx))

    async def _reclassify_high_impact_news(self, pending):
        """고임팩트 헤드라인 배치 LLM 분류 → news_feed override 캐시에 반영."""
        try:
            keys = [k for k, _ in pending]
            heads = [h for _, h in pending]
            verdicts = await self.ai.classify_news_sentiment_batch(heads)
            self.news.apply_llm_sentiment(dict(zip(keys, verdicts)))
            logger.info("news LLM 재분류 %d건: %s", len(heads),
                        ", ".join(f"{h[:20]}→{v}" for h, v in zip(heads, verdicts))[:200])
        except Exception as e:
            logger.warning("news reclassify failed: %s", e)
        finally:
            self._news_reclassify_inflight = False

    @traced("engine.analyze",
            attributes=lambda self, asset: {"asset.symbol": asset.symbol})
    async def analyze(self, asset: AssetSpec) -> Optional[dict]:
        try:
            ms = self.calendar.get_market_state()
            pos = self.positions.get(asset.symbol)
            self.positions.reset_daily(asset.symbol, ms.now_et.date())

            # AI의 현재 계획 (Tier 2 elevated_analysis에서 채워짐, 아니면 None)
            ai_plan = None

            # ── DATA ──────────────────────────────────────────────
            df_5m = self.yahoo.get_history(asset.yahoo_ticker, "5d", "5m").copy()
            df_1m = self.yahoo.get_history(asset.yahoo_ticker, "5d", "1m").copy()
            df_daily = self.yahoo.get_history(asset.yahoo_ticker, "1mo", "1d", prepost=False).copy()
            etf_hist = self.yahoo.get_history(asset.proxy_etf, "5d", "1m")
            if df_5m.empty or df_1m.empty or len(df_5m) < 20:
                return None

            # ── IG FUSION ─────────────────────────────────────────
            ig_p = await asyncio.to_thread(self.ig.get_mid_price, asset.yahoo_ticker)
            yf_last = float(df_1m["Close"].iloc[-1])
            if ig_p and ig_p > 0 and yf_last > 0:
                if asset.symbol == "CL":
                    while ig_p > yf_last * 5: ig_p /= 10.0
                    while ig_p < yf_last / 5: ig_p *= 10.0
                offset = ig_p - yf_last
                self.ig_offset[asset.symbol] = offset
                price_source = "IG"
                cur_price = float(ig_p)
            else:
                offset = self.ig_offset.get(asset.symbol, 0.0)
                cur_price = yf_last + offset
                price_source = "YF" if offset == 0 else "YF+"

            # #4 Data staleness tracking
            self.staleness.update(asset.symbol, ig_p is not None and ig_p > 0)

            # df_1m: IG 실시간 1분봉을 최근 구간에 스플라이스 (실시간=IG 기준).
            # IG 미가용/비정상 시 splice None → 기존 동작(yahoo+스칼라 오프셋)으로 폴백.
            ig_1m = None
            try:
                ig_1m = await asyncio.to_thread(
                    self.ig.get_history_1m, asset.yahoo_ticker, 90)
            except Exception as _ig1_err:
                logger.debug("IG 1m fetch for splice failed %s: %s",
                             asset.symbol, _ig1_err)
            spliced_1m = splice_realtime_bars(df_1m, ig_1m, freq="1min")  # df_1m=raw yahoo
            if spliced_1m is not None and len(spliced_1m) >= 20:
                df_1m = spliced_1m
            else:
                for c in ["Open", "High", "Low", "Close"]:
                    df_1m[c] += offset

            # df_5m: IG 실시간 5분봉을 최근 구간에 스플라이스 (실시간=IG 기준).
            # Yahoo 인트라데이 지연으로 streak·지표가 과거를 현재로 오인하던 문제 해소.
            # IG 봉 미가용/비정상 시 splice가 None → 기존 동작(yahoo+스칼라 오프셋)으로 폴백.
            ig_5m = None
            try:
                ig_5m = await asyncio.to_thread(
                    self.ig.get_history_5m, asset.yahoo_ticker, 60)
            except Exception as _ig5_err:
                logger.debug("IG 5m fetch for splice failed %s: %s",
                             asset.symbol, _ig5_err)
            spliced = splice_realtime_bars(df_5m, ig_5m)  # df_5m=raw yahoo
            if spliced is not None and len(spliced) >= 20:
                df_5m = spliced
                if price_source == "IG":
                    price_source = "IG+rt"  # 실시간 1m·5m 봉 사용 중
            else:
                for c in ["Open", "High", "Low", "Close"]:
                    df_5m[c] += offset

            # 형성봉 = 실시간 현재가(IG mid)로 갱신
            df_5m.iloc[-1, df_5m.columns.get_loc("Close")] = cur_price
            df_5m.iloc[-1, df_5m.columns.get_loc("High")] = max(float(df_5m.iloc[-1]["High"]), cur_price)
            df_5m.iloc[-1, df_5m.columns.get_loc("Low")] = min(float(df_5m.iloc[-1]["Low"]), cur_price)

            now_utc = datetime.now(pytz.utc)
            mk = pd.Timestamp(now_utc).floor("1min")
            mem = self.ig_bar_mem.setdefault(asset.symbol, {})
            if "ts" not in mem or mem["ts"] != mk:
                mem.clear(); mem["ts"] = mk; mem["High"] = cur_price; mem["Low"] = cur_price
            else:
                mem["High"] = max(mem["High"], cur_price); mem["Low"] = min(mem["Low"], cur_price)
            if not df_1m.empty:
                df_1m.iloc[-1, df_1m.columns.get_loc("Close")] = cur_price
                df_1m.iloc[-1, df_1m.columns.get_loc("High")] = mem["High"]
                df_1m.iloc[-1, df_1m.columns.get_loc("Low")] = mem["Low"]

            # ── INDICATORS ────────────────────────────────────────
            base_vol = 0.015 if asset.symbol == "MNQ" else 0.020
            ind = compute_all(df_5m, df_1m, df_daily, asset.tick_size, base_vol)
            ind.current_price = cur_price
            ind.high_1m = mem.get("High", cur_price)
            ind.low_1m = mem.get("Low", cur_price)

            # ── REVERSAL SCALP ENTRY (AI 우회) ─────────────────────
            # 매 분석 사이클마다 5분봉 패턴 검사. 신호면 즉시 진입.
            # 청산은 별도 빠른 모니터 루프(5~10s)가 담당.
            try:
                await self.reversal_check_entry(asset)
            except Exception as e:
                logger.warning("reversal entry check failed %s: %s", asset.symbol, e)

            if not etf_hist.empty and len(etf_hist) > 16:
                en = float(etf_hist["Close"].iloc[-1])
                e15 = float(etf_hist["Close"].iloc[-16])
                e5 = float(etf_hist["Close"].iloc[-6]) if len(etf_hist) > 6 else en
                ind.drift_15m_pct = (en / e15 - 1) if e15 > 0 else 0
                ind.drift_5m_pct = (en / e5 - 1) if e5 > 0 else 0
                if ind.drift_15m_pct < -0.0035 or ind.drift_5m_pct < -0.002:
                    ind.is_crashing = True; ind.crash_reasons.append("ETF drop")

                # ETF 프록시 거래량 (선물 거래량보다 신뢰도 높음)
                if len(etf_hist) > 20:
                    etf_vol_now = float(etf_hist["Volume"].iloc[-1])
                    etf_vol_avg = float(etf_hist["Volume"].iloc[-21:-1].mean())
                    if etf_vol_avg > 0:
                        ind.etf_rvol = round(etf_vol_now / etf_vol_avg, 2)
                        ind.volume_quality = "HIGH"
                if ind.drift_15m_pct > 0.0035 or ind.drift_5m_pct > 0.002:
                    ind.is_soaring = True; ind.soar_reasons.append("ETF surge")

            # ── CONTEXT ───────────────────────────────────────────
            try:
                news_ctx = await self.news.get_market_context()
                await self.social.fetch_all()
                social_ctx = self.social.get_aggregate_sentiment()
            except Exception:
                news_ctx, social_ctx = {}, {}

            # 결제 크레딧 소진 시 큰소리 알림 (1회). 충전 전엔 AI 전면 다운 →
            # 기계적 폴백(P0)만 동작. 사용자가 즉시 충전하도록 유도.
            if self.ai.billing_depleted:
                if not self._billing_alerted and self.telegram is not None:
                    self._billing_alerted = True
                    asyncio.create_task(self.telegram.send(
                        "🛑 <b>AI 크레딧 소진 (결제)</b>\n"
                        "Gemini API 선불 크레딧이 모두 소진됐습니다 — 모든 AI 호출 거부 중.\n"
                        "👉 AI Studio에서 충전 필요: https://ai.studio/projects (Billing)\n"
                        "그동안 AI 판단 중단, 기계적 폴백(P0)만 동작. 매매는 안전(중립).\n"
                        "ℹ️ 충전되면 자동 복구."))
            else:
                self._billing_alerted = False

            # 고임팩트 헤드라인 LLM 재분류 (사전 분류 override). 유니크 헤드라인당
            # 1회만, 한 번의 배치 호출로. AI 가용 + 진행중 아닐 때만, 백그라운드.
            if (self.ai.available and not self.ai.ai_down
                    and not getattr(self, "_news_reclassify_inflight", False)):
                pending = self.news.high_impact_uncached(limit=8)
                if pending:
                    self._news_reclassify_inflight = True
                    asyncio.create_task(self._reclassify_high_impact_news(pending))

            # ── DAILY PLAN (CME 개장 중 언제든 1회 생성, 이후 재사용) ───
            # 2026-05-06 변경: 기존 7~16 ET 게이트 제거. 야간(00:11~03:24 ET)에
            # 플랜 부재로 AI freeform fallback이 추세 반대 진입을 반복하던 문제
            # (CL 96 LONG 도배). _ensure_daily_plan은 이미 existing 체크 + 20분
            # 재시도 쿨다운이 있어 시간대 게이트는 불필요.
            today_plan = None
            if ms.futures_open:
                today_plan = await self._ensure_daily_plan(ms.now_et, news_ctx)
            else:
                today_plan = self.plan_store.load(ms.now_et.strftime("%Y-%m-%d"))

            nh = str(len(news_ctx.get("news_headlines", [])))
            has_new_news = nh != self._last_news_hash
            self._last_news_hash = nh

            # ── NEWS REACTION TRACKING ────────────────────────────
            # 새 뉴스가 들어오면 등록 (5분 후 가격 반응 측정)
            if has_new_news and news_ctx:
                for h in news_ctx.get("news_headlines", [])[:5]:
                    if h.get("is_breaking") or h.get("minutes_ago", 99) < 5:
                        self.news_reaction.register_news(
                            h["headline"], h["sentiment"], "HIGH",
                            h.get("category", "MARKET"), cur_price, asset.symbol)

            # 등록된 뉴스의 5분 후 반응 측정
            self.news_reaction.measure_reactions(cur_price, asset.symbol)

            # ── WHIPSAW / RUMOR MODE ──────────────────────────────
            # Tick 기록 → 급변+되돌림 패턴 자동 탐지 (B). UNVERIFIED breaking이
            # 이 자산 관련도 있으면 rumor mode 수동 트리거 (A→D 연결).
            self.whipsaw.record_tick(asset.symbol, cur_price)

            # ── SHADOW TRACKER ────────────────────────────────────
            # 현재가 갱신 + 30분 지난 pending verdict 평가
            self.shadow.update_price(asset.symbol, cur_price)
            self.shadow.resolve_due()
            if news_ctx:
                for h in news_ctx.get("news_headlines", []):
                    if not (h.get("is_unverified") and h.get("is_breaking")):
                        continue
                    rel = h.get("asset_relevance", {}) or {}
                    if rel.get(asset.symbol, 0) >= 3:
                        self.whipsaw.force_trigger(
                            asset.symbol,
                            reason=f"unverified-breaking:{h.get('source','?')}",
                        )
                        break

            event_imminent = False
            try:
                imm, _ = await self.news.is_high_impact_imminent(
                    CONFIG.NEWS_BLACKOUT_BEFORE_MIN, CONFIG.NEWS_BLACKOUT_AFTER_MIN)
                event_imminent = imm
            except Exception:
                pass

            # ── INDICATOR HEALTH ──────────────────────────────────
            vix_val = news_ctx.get("vix") if news_ctx else None
            # 일봉 ATR을 %로 변환. 선물은 prepost 포함이라 과대할 수 있으므로
            # 5분봉 ATR × √(78 bars/day)로 추정하는 것이 더 안정적
            intraday_vol_pct = (ind.atr_5m / cur_price * 100 * (78 ** 0.5)) if ind.atr_5m > 0 and cur_price > 0 else 1.0
            vix_health = self.indicator_health.check_vix_health(vix_val, intraday_vol_pct, intraday_vol_pct)
            vix_trust = vix_health.get("trust", 1.0)

            # ── REGIME ────────────────────────────────────────────
            etf_p = float(etf_hist["Close"].iloc[-1]) if not etf_hist.empty else cur_price
            gex = self.gex.get_gex_data(asset, etf_p, ms.options_open)
            if gex.get("zg", 0) > 0 and etf_p > 0:
                sc = cur_price / etf_p
                gex["zg_adjusted"] = gex["zg"] * sc
                gex["in_watch_zone"] = (
                    gex["zg_adjusted"] * (1 - asset.gamma_buffer) <= cur_price
                    <= gex["zg_adjusted"] * (1 + asset.gamma_buffer))

            regime = detect_regime(ind, gex, news_ctx, social_ctx,
                                   ms.options_open, ms.equity_core_open,
                                   vix_trust=vix_trust)

            # ── 5분봉 8연속 STREAK 알림 (AI/매매 미연동, 정보성) ──
            # 새 closed 5m bar가 발생했을 때만 평가. 같은 바엔 idempotent.
            try:
                streak_evt = self.streak_alert.update(
                    asset.symbol, df_5m, regime, ind, now_utc=now_utc,
                )
                if streak_evt:
                    if self.telegram is not None:
                        asyncio.create_task(self.telegram.send(streak_evt["message"]))
                    if self.bus is not None:
                        self.bus.publish("streak_alert", streak_evt)
                    # 다중 이벤트(streak_8, dominance_20, streak_broken) 통합 로깅
                    ev_summary = []
                    for ev in streak_evt.get("events", []):
                        bias = (ev.get("decision") or {}).get("bias", "-")
                        ev_summary.append(
                            f"{ev.get('kind')}:{ev.get('direction')}"
                            f"({ev.get('count')})→{bias}"
                        )
                    logger.info(
                        "[%s] streak_alert kind=%s events=[%s]",
                        asset.symbol,
                        streak_evt.get("kind"),
                        " | ".join(ev_summary) or "-",
                    )
            except Exception as _streak_err:
                logger.warning("streak_alert update failed: %s", _streak_err)

            # ── BB 스퀴즈 해소 '강돌파 페이드' 알림 (AI/매매 미연동) ──
            try:
                sq_evt = self.squeeze_alert.update(asset.symbol, df_5m, ind)
                if sq_evt:
                    if self.telegram is not None:
                        asyncio.create_task(self.telegram.send(sq_evt["message"]))
                    if self.bus is not None:
                        self.bus.publish("squeeze_alert", sq_evt)
                    logger.info(
                        "[%s] squeeze_alert %s poke=%s body=%.2fATR pierces=%d",
                        asset.symbol, sq_evt.get("fade_bias"),
                        sq_evt.get("poke_dir"), sq_evt.get("body_atr", 0.0),
                        sq_evt.get("pierces", 0),
                    )
            except Exception as _sq_err:
                logger.warning("squeeze_alert update failed: %s", _sq_err)

            # ── 정량 엣지모델 (engine/quant) — Phase A SHADOW + Phase B PAPER ──
            # 통계모델 주도 개편: edge_engine을 라이브 AI와 *완전 독립*으로 실행.
            #   A) SHADOW: ShadowTracker(#EDGE 태그)로 AI와 나란히 +30분 결과 A/B (거래0).
            #   B) PAPER : 격리 PositionManager로 가상 페이퍼 트레이딩(실주문 없음).
            # 둘 다 라이브 AI/리버설 포지션에 무영향. 플래그로 각각 on/off.
            if (getattr(CONFIG, "EDGE_SHADOW_ENABLED", False)
                    or getattr(CONFIG, "EDGE_PAPER_ENABLED", False)):
                try:
                    bar_ts = str(df_5m.index[-1])
                    decision = edge_engine.evaluate(
                        asset, df_5m, df_1m, df_daily, regime, ind,
                        ou_params=None, prob=None, seasonality=None)
                    # ── Phase A: shadow 기록 (거래 0) ──
                    if getattr(CONFIG, "EDGE_SHADOW_ENABLED", False):
                        edge_tag = f"{asset.symbol}#EDGE"
                        # pending resolve용 가격 갱신(미발화여도 필요)
                        self.shadow.update_price(edge_tag, cur_price)
                        if (decision.actionable
                                and self._edge_logged_bar_ts.get(asset.symbol) != bar_ts):
                            self._edge_logged_bar_ts[asset.symbol] = bar_ts
                            conf_proxy = round(min(95.0, 50.0 + abs(decision.ou_z) * 10.0), 1)
                            self.shadow.record_verdict(
                                edge_tag, cur_price, decision.direction,
                                conf_proxy, tier=2,
                                reason=f"{decision.source} z={decision.ou_z:.1f} ev={decision.ev_r:.2f}")
                            self._log_edge_verdict(asset.symbol, cur_price, decision, bar_ts)
                            logger.info("[%s] EDGE shadow %s src=%s z=%.1f ev=%.2f sl=%.3f tp=%.3f",
                                        asset.symbol, decision.direction, decision.source,
                                        decision.ou_z, decision.ev_r,
                                        decision.sl_points, decision.tp_points)
                    # ── Phase B: 격리 페이퍼 진입 (가상) ──
                    if getattr(CONFIG, "EDGE_PAPER_ENABLED", False) and decision.actionable:
                        await self._edge_paper_entry(asset, decision, cur_price, bar_ts, ms)
                except Exception as _edge_err:
                    logger.warning("edge eval failed %s: %s", asset.symbol, _edge_err)

            # ── 텔레그램 on-demand 조회용 최신 시장 스냅샷 캐시 ──
            try:
                self.latest_status[asset.symbol] = {
                    "ts": datetime.now(TIMEZONE_KST),
                    "price": float(cur_price),
                    "regime": regime,   # RegimeState
                    "ind": ind,         # IndicatorSnapshot
                }
            except Exception:
                pass

            # ── HARD EXITS (mechanical, no AI) ────────────────────
            action, reason = "NEUTRAL", "Observing"
            state_changed = False
            confidence = 0.0
            force_exit = time(CONFIG.FORCE_EXIT_AFTER.hour, CONFIG.FORCE_EXIT_AFTER.minute)

            if pos.is_active():
                # #3 Gap protection — 가격이 하드SL 너머에서 시작 시 즉시 청산
                # Phase 4.5: cur_price 대신 hard_sl 가격으로 청산해 손실을
                # 사전 정의된 hard_sl 한도로 캡. 갭이 깊을수록 cur_price < hard_sl
                # 라 추가 손실이 누적되던 문제(04-27 -85달러 케이스).
                gap_exit = check_gap(pos, cur_price)
                if gap_exit:
                    capped_exit_price = pos.hard_sl
                    pnl = self.positions.close_position(
                        asset, pos, capped_exit_price, gap_exit,
                        ms.now_et, CONFIG.COOLDOWN_AFTER_STOP_MIN)
                    extra = abs(cur_price - capped_exit_price)
                    action, reason, state_changed = gap_exit, (
                        f"GAP: price {cur_price:.2f} beyond hard SL {pos.hard_sl:.2f} "
                        f"(capped, saved {extra:.2f}pts)"), True
                    self._log(asset, pos, action, reason, capped_exit_price, pnl)
                    self.ai_quality.record_trade(pnl)

                # #4 Data staleness emergency exit
                if not state_changed and self.staleness.should_emergency_exit(asset.symbol):
                    age = self.staleness.get_age(asset.symbol)
                    pnl = self.positions.close_position(
                        asset, pos, cur_price, "EXIT_STALE_DATA", ms.now_et, CONFIG.COOLDOWN_AFTER_STOP_MIN)
                    action, reason, state_changed = "EXIT_STALE_DATA", f"Data stale {age:.0f}s - emergency exit", True
                    self._log(asset, pos, action, reason, cur_price, pnl)

                if not state_changed:
                    self.positions.update_trailing(pos, cur_price, asset.tick_size)

                ex = None if state_changed else evaluate_exit(asset, pos, ind, regime, ms.now_et, force_exit)
                if ex:
                    ea, er, ep = ex
                    cd = CONFIG.COOLDOWN_AFTER_TP_MIN if "TP" in ea else CONFIG.COOLDOWN_AFTER_STOP_MIN
                    pnl = self.positions.close_position(asset, pos, ep, ea, ms.now_et, cd)
                    action, reason, state_changed = ea, er, True
                    self._log(asset, pos, action, reason, ep, pnl)
                    self.ai_quality.record_trade(pnl)  # #5 AI quality tracking

            # ── PRE-FILTER ────────────────────────────────────────
            filt = FilterResult(0, "init")
            if not state_changed:
                last_p = self._last_ai_price.get(asset.symbol, 0)
                last_t = self._last_ai_time.get(asset.symbol, 0)
                # 오늘 해당 자산 플랜이 전부 dead/invalidated/missed 상태인지 — 플랜
                # 고갈이면 대부분 진입 불가이므로 주기 스캔 간격을 늘려 토큰 절약.
                plan_depleted = False
                if today_plan:
                    asset_plan = today_plan.get("assets", {}).get(asset.symbol, {})
                    scenarios = asset_plan.get("scenarios", [])
                    if scenarios:
                        plan_depleted = not any(
                            scenario_alive(sc, cur_price, ind.day_high, ind.day_low)
                            for sc in scenarios
                        )
                filt = prefilter(ind, regime, pos, last_p, last_t,
                                 has_new_news, event_imminent, time_module.time(),
                                 plan_depleted=plan_depleted)

            # ── KEY LEVELS + CORRELATION UPDATE ──────────────────
            if not state_changed:
                update_key_levels(asset.symbol, {
                    "day_high": ind.day_high, "day_low": ind.day_low,
                    "vwap": ind.vwap, "bb_upper": ind.bb_upper, "bb_lower": ind.bb_lower,
                })
                corr_regime = self._update_correlations_if_needed()

            # ── AI 다운 시 기계적 폴백 진입 (P0) ──────────────────
            # AI 의사결정 레이어가 다운(레이트리밋/연속 실패)이면 진입이 전면 중단됨.
            # 2026-06-05 폭락(-4.6%)을 0거래로 놓친 직접 원인. 고확신 기계 신호
            # (TREND+ADX+streak/dominance)가 있으면 보수적 룰 진입으로 안전망 제공.
            if (not state_changed and not pos.is_active()
                    and (not self.ai.available or self.ai.ai_down)):
                total_pnl_today = sum(self.positions.get(s).cum_pnl for s in ASSETS)
                fb = self._eval_mechanical_fallback(
                    asset, ind, regime, df_5m, pos, cur_price, ms,
                    price_source, today_plan, event_imminent, total_pnl_today)
                if fb and fb["guard"]:
                    logger.info("[%s] AI다운 폴백 신호(%s)지만 가드: %s",
                                asset.symbol, fb["bias"], fb["guard"])
                elif fb:
                    bias = fb["bias"]
                    vm = ind.vol_multiplier
                    sm = regime.sl_multiplier
                    # 노이즈 인지 SL (Stream4): 엣지 진입이 노이즈에 즉시 손절되지 않게.
                    atr_sl = max(ind.atr_5m * self._FALLBACK_SL_ATR * sm,
                                 ind.atr_1m * 3.5 * sm)
                    f_sl = max(asset.min_sl_ticks * asset.tick_size,
                               min(atr_sl, asset.max_sl_ticks * vm * sm * asset.tick_size))
                    h_sl = max(f_sl * 1.35, f_sl + asset.tick_size * 10)
                    fb_reason = (f"AI다운({self.ai.consecutive_failures}회 실패) 폴백: "
                                 f"TREND ADX{fb['adx']:.0f} + {fb['basis']}")
                    # HITL: 기계적 폴백 진입도 사람 승인 없이는 열지 않는다.
                    approval = await self._approve_entry(
                        asset, bias, cur_price, f_sl, h_sl,
                        self._FALLBACK_TP_R * regime.tp_multiplier, 0.0,
                        fb_reason, "MECHANICAL_FALLBACK")
                    if not approval.approved:
                        logger.info("[%s] AI다운 폴백 신호(%s) 미승인: %s",
                                    asset.symbol, bias, approval.summary)
                    else:
                        self.positions.open_position(
                            asset, pos, bias, cur_price, f_sl, h_sl,
                            self._FALLBACK_TP_R * regime.tp_multiplier, ms.now_et,
                            f"FALLBACK_{bias}")
                        action = f"FALLBACK_{bias}"
                        reason = fb_reason
                        state_changed = True
                        confidence = 0.0
                        self._log(asset, pos, action, reason, cur_price, 0)
                        if self.telegram is not None:
                            icon = "📉" if bias == "SHORT" else "📈"
                            asyncio.create_task(self.telegram.send(
                                f"⚠️ <b>[{asset.symbol}] AI 다운 — 기계적 폴백 진입</b>\n"
                                f"AI 레이어 다운(연속 {self.ai.consecutive_failures}회 실패) 중 "
                                f"고확신 추세 신호 감지.\n"
                                f"{icon} <b>{bias}</b> @ {self._fmt_px(cur_price)}\n"
                                f"근거: TREND ADX {fb['adx']:.0f} · {fb['basis']} · GEX {fb['gex']:+.0f}\n"
                                f"SL {self._fmt_px(f_sl)} · TP {self._FALLBACK_TP_R}R\n"
                                f"ℹ️ 룰 기반 폴백 — AI 복구 시 정상 전환. 수동 점검 권장."))

            # ── TIER 1: STANDARD SCAN ─────────────────────────────
            if not state_changed and filt.tier >= 1:
                self._last_ai_price[asset.symbol] = cur_price
                self._last_ai_time[asset.symbol] = time_module.time()

                corr_str = self._corr_str()
                nr_str = self.news_reaction.format_for_ai()
                rumor_str = self.whipsaw.format_for_ai(asset.symbol)
                shadow_str = self.shadow.format_for_ai(asset.symbol)
                bias_w = self.bias_guard.format_for_ai(asset.symbol)
                plan_str = (format_plan_for_ai(today_plan, asset.symbol,
                                               current_price=cur_price,
                                               atr_daily=ind.atr_daily,
                                               day_high=ind.day_high,
                                               day_low=ind.day_low)
                            if today_plan else "")
                ctx = build_tier1_context(
                    corr_regime if 'corr_regime' in dir() else {},
                    news_reaction_str=nr_str,
                    shadow_str=shadow_str,
                    bias_warning=bias_w,
                    plan_str=plan_str,
                    rumor_str=rumor_str,
                )
                mem_block = format_context_block(ctx, tier=1)

                cw = self._consecutive_waits.get(asset.symbol, 0)
                fwp = self._first_wait_price.get(asset.symbol, cur_price)
                price_delta = cur_price - fwp
                recent_reasons = self._recent_ai_reasons.get(asset.symbol, [])

                scan = await self.ai.standard_scan(
                    asset.symbol, ind, regime, news_ctx, corr_str,
                    mem_block, df_5m, df_1m, pos,
                    consecutive_waits=cw, price_since_first_wait=price_delta,
                    recent_reasons=recent_reasons)

                ai_action = scan.get("action", "WAIT")
                ai_conf = scan.get("confidence", 0)
                escalate = scan.get("escalate", False)

                # Shadow tracker에 Tier 1 AI verdict 기록 (30분 후 실현 이동과 비교)
                self.shadow.record_verdict(
                    symbol=asset.symbol, price=cur_price,
                    action=ai_action, confidence=ai_conf, tier=1,
                    reason=scan.get("reason", ""))

                # AI wants to exit active position
                if ai_action == "EXIT" and pos.is_active():
                    # Phase 4: EXIT_AI 쿨다운 — 진입 후 N분 이내엔 AI 자진 청산 금지.
                    # 기계적 TP/SL, gap, staleness, DANGER는 이미 앞에서 처리됨(예외).
                    et = pos.get_entry_time()
                    age_min = 999.0
                    if et:
                        age_min = (ms.now_et - et).total_seconds() / 60.0
                    if age_min < CONFIG.EXIT_AI_COOLDOWN_MIN:
                        reason = f"AI exit suppressed (pos age {age_min:.1f}min < {CONFIG.EXIT_AI_COOLDOWN_MIN}min cooldown): {scan.get('reason','')}"
                    else:
                        pnl = self.positions.close_position(
                            asset, pos, cur_price, "EXIT_AI",
                            ms.now_et, CONFIG.COOLDOWN_AFTER_TP_MIN)
                        action = "EXIT_AI"
                        reason = f"AI exit: {scan.get('reason', '')}"
                        state_changed = True
                        confidence = ai_conf / 100.0
                        self._log(asset, pos, action, reason, cur_price, pnl)

                # Escalate to Tier 2 for entry decision
                elif ai_action in ("LONG", "SHORT") and escalate:
                    filt = FilterResult(
                        2,
                        f"AI escalate {ai_action}: {scan.get('reason','')}",
                        "ai_escalate")

                # High-confidence T1 entry (no escalation needed).
                # 75로 낮춤 (기존 80). 실제 min_conf가 55~85로 동적이라 80은 너무 높음.
                elif ai_action in ("LONG", "SHORT") and ai_conf >= 75 and not escalate:
                    filt = FilterResult(
                        2,
                        f"AI high-conf T1: {ai_action} {ai_conf}%",
                        "ai_direct")

                # AI says wait, or low confidence
                elif ai_action == "WAIT":
                    if scan.get("reason"):
                        reason = f"AI: {scan['reason']}"

                # 연속 관망 카운터 + 최근 판단 이유 저장 (최대 3개)
                reasons = self._recent_ai_reasons.get(asset.symbol, [])
                new_reason = scan.get("reason", "")
                if new_reason and (not reasons or reasons[-1] != new_reason):
                    reasons.append(new_reason)
                    if len(reasons) > 3:
                        reasons = reasons[-3:]
                self._recent_ai_reasons[asset.symbol] = reasons
                if ai_action == "WAIT":
                    self._consecutive_waits[asset.symbol] = cw + 1
                    if cw == 0:
                        self._first_wait_price[asset.symbol] = cur_price
                else:
                    self._consecutive_waits[asset.symbol] = 0
                    self._first_wait_price.pop(asset.symbol, None)

            # ── TIER 2+: ELEVATED / CRITICAL ENTRY ────────────────
            if not state_changed and filt.tier >= 2 and not pos.is_active():
                guard = self.positions.get_entry_guard(
                    pos, ms.now_et, ms.futures_open, price_source)

                # #1 Circuit breaker
                total_pnl = sum(self.positions.get(s).cum_pnl for s in ASSETS)
                today_str = ms.now_et.strftime("%Y-%m-%d")
                cb = self.drawdown.check(total_pnl, today_str)
                if cb:
                    guard = cb

                # #4 Data staleness
                if not guard:
                    stale = self.staleness.check_for_entry(asset.symbol)
                    if stale:
                        guard = f"Data: {stale}"

                # #7 Rollover
                if not guard:
                    rollover = check_rollover_risk(ms.now_et.date())
                    if rollover and "WARNING" in rollover:
                        guard = rollover

                # Rumor mode (A+B): 카더라 whipsaw 감지 or UNVERIFIED 속보 동안 진입 freeze
                if not guard and self.whipsaw.is_in_rumor_mode(asset.symbol):
                    guard = f"Rumor mode: {self.whipsaw.get_rumor_reason(asset.symbol)}"

                # 야간 세션(17:00~07:00 ET, NYSE CLOSED 기준) + 플랜 부재 시 진입 차단.
                # 2026-05-06 추가: 저유동성 야간장에 플랜 없는 채로 AI freeform이
                # 추세 반대 진입을 반복하던 패턴 차단. 플랜 생성 자체는 위에서
                # CME 개장 중 언제든 시도되므로, 여기 가드가 발동하는 건 AI offline /
                # plan 생성 실패 / 쿨다운 중인 경우뿐.
                if not guard:
                    nt_h = ms.now_et.hour if ms.now_et else 12
                    is_overnight = (nt_h >= 17 or nt_h < 7)
                    if is_overnight and not today_plan:
                        guard = "Overnight without plan"

                # #5 AI quality penalty → raise min confidence
                ai_penalty = self.ai_quality.confidence_penalty

                # P0-D: T1에서 방향이 제안됐다면 Tier 2 호출 전 플랜 매칭 예비 체크.
                # 확실히 mismatch면 T2 호출 자체를 스킵해 토큰 절약. (하드 guard가
                # 이미 걸린 경우에도 실행되어 BLOCKED 사유 일관성 유지.)
                # 추가: 일일 ±3% 추세 필터도 같은 시점에 적용하여 추세 반대 진입은
                # AI 호출 전에 차단 (2026-05-06 CL -7% LONG 도배 방지).
                skip_t2 = False
                if not guard and not event_imminent and regime.tradeable:
                    t1_hint_dir = None
                    fr = filt.reason or ""
                    if filt.tier == 2 and ("T1: LONG" in fr or "escalate LONG" in fr):
                        t1_hint_dir = "LONG"
                    elif filt.tier == 2 and ("T1: SHORT" in fr or "escalate SHORT" in fr):
                        t1_hint_dir = "SHORT"
                    if t1_hint_dir:
                        tf_msg = check_trend_filter(
                            asset.symbol, t1_hint_dir, ind.daily_change_pct)
                        if tf_msg:
                            action = "BLOCKED"
                            reason = tf_msg
                            self._log(asset, pos, action, reason, cur_price, 0)
                            skip_t2 = True
                        else:
                            # 상관 coherence 게이트: peer 자산 움직임 + 상관계수가
                            # 이 자산의 현재 방향을 확증하는데 반대 방향 진입이면 차단.
                            peer_chg = self._peer_daily_changes()
                            cc_corrs = (corr_regime.get("correlations", {})
                                        if 'corr_regime' in dir() and corr_regime else {})
                            cc_msg = check_correlation_coherence(
                                asset.symbol, t1_hint_dir, ind.daily_change_pct,
                                peer_chg, cc_corrs)
                            if cc_msg:
                                action = "BLOCKED"
                                reason = cc_msg
                                self._log(asset, pos, action, reason, cur_price, 0)
                                skip_t2 = True
                    if not skip_t2 and t1_hint_dir and today_plan:
                        pre_m = PlanMatcher.match(today_plan, asset.symbol,
                                                  t1_hint_dir, cur_price, ind)
                        if not pre_m.matched:
                            action = "BLOCKED"
                            reason = f"Plan precheck mismatch: {pre_m.match_reason}"
                            self._log(asset, pos, action, reason, cur_price, 0)
                            skip_t2 = True

                if guard:
                    action, reason = "BLOCKED", f"Guard: {guard}"
                elif event_imminent:
                    action, reason = "BLOCKED", "Event blackout"
                elif not regime.tradeable:
                    action, reason = "BLOCKED", f"No edge: {regime.description}"
                elif not skip_t2:
                    corr_str = self._corr_str()
                    evs = news_ctx.get("upcoming_economic_events", [])
                    ev_name = evs[0].get("name", "") if evs else ""
                    nr_str = self.news_reaction.format_for_ai()
                    rumor_str = self.whipsaw.format_for_ai(asset.symbol)
                    shadow_str = self.shadow.format_for_ai(asset.symbol)
                    bias_str = self.bias_guard.format_for_ai(asset.symbol)
                    et_hour = ms.now_et.hour
                    calib_str = self.shadow.format_calibration_for_ai(asset.symbol, et_hour)
                    plan_str = (format_plan_for_ai(today_plan, asset.symbol,
                                                   current_price=cur_price,
                                                   atr_daily=ind.atr_daily,
                                                   day_high=ind.day_high,
                                                   day_low=ind.day_low)
                                if today_plan else "")
                    ctx2 = build_tier2_context(
                        corr_regime if 'corr_regime' in dir() else {},
                        event_name=ev_name, asset_symbol=asset.symbol,
                        news_reaction_str=nr_str,
                        shadow_str=shadow_str,
                        bias_warning=bias_str,
                        plan_str=plan_str,
                        rumor_str=rumor_str,
                        calibration_str=calib_str,
                        et_hour=et_hour,
                    )
                    mem_block2 = format_context_block(ctx2, tier=2)

                    decision = await self.ai.elevated_analysis(
                        asset.symbol, ind, regime, pos, news_ctx, social_ctx,
                        mem_block2, df_5m, df_1m, corr_str)

                    da = decision.get("action", "WAIT")
                    dc = decision.get("confidence", 0)
                    confidence = dc / 100.0

                    # Shadow tracker에 Tier 2 verdict 기록 (가장 중요한 표본)
                    self.shadow.record_verdict(
                        symbol=asset.symbol, price=cur_price,
                        action=da, confidence=dc, tier=2,
                        reason=decision.get("reason", ""))

                    # 대시보드로 AI의 전체 계획을 노출
                    ai_plan = {
                        "action": da,
                        "confidence": round(float(dc), 1),
                        "tp_r": round(float(decision.get("tp_r", 1.2) or 1.2), 2),
                        "invalidation": (decision.get("invalidation") or "")[:160],
                        "reason": (decision.get("reason") or "")[:240],
                    }
                    # 허들 구성:
                    #   base (regime.required_confidence, 현재 0.70)
                    #   + ai_penalty (AIQualityMonitor, 0~0.15)
                    #   + bias_pen (자산·방향별 최근 실적, 0~0.15)
                    #   − plan_bonus (primary 매칭 시 0.08, secondary 0.03)
                    #   − wait_discount (shadow tracker 기반 관망 패널티, 0~0.08)
                    #   + cal_adj (맥락별 보정: 이 자산·방향·세션의 실제 실적이
                    #     손익분기 미만이면 +상향, 초과면 −하향. −0.05~+0.10)
                    # 합산 후 0.55~0.85 클램프. 스태킹으로 이론적 허들만 올라가고 실제
                    # 진입은 불가능해지는 문제 제거.
                    bias_pen = (self.bias_guard.penalty_for(asset.symbol, da) / 100.0
                                if da in ("LONG", "SHORT") else 0.0)
                    cal_adj = self.shadow.calibration_adjust(asset.symbol, da, et_hour)
                    plan_bonus = 0.0
                    plan_match = None
                    if da in ("LONG", "SHORT") and today_plan:
                        plan_match = PlanMatcher.match(
                            today_plan, asset.symbol, da, cur_price, ind)
                        if plan_match.matched and plan_match.is_primary:
                            plan_bonus = 0.08
                        elif plan_match.matched and plan_match.scenario_id == "DEPLETED":
                            # Phase 4.4: 플랜이 무효화된 환경에선 시스템 잘못이지
                            # AI 잘못이 아니므로 작은 보너스. 완전 봉쇄 방지.
                            plan_bonus = 0.02
                        elif plan_match.matched:
                            plan_bonus = 0.03
                    wait_discount = self.shadow.compute_wait_discount(asset.symbol)
                    raw_min_conf = (regime.required_confidence + ai_penalty
                                    + bias_pen - plan_bonus - wait_discount + cal_adj)
                    min_conf = min(0.85, max(0.55, raw_min_conf)) * 100

                    # 추세 필터 + 상관 coherence 최종 체크 (T1 hint 미경유 케이스 대비).
                    final_tf = ""
                    final_cc = ""
                    if da in ("LONG", "SHORT"):
                        final_tf = check_trend_filter(
                            asset.symbol, da, ind.daily_change_pct)
                        if not final_tf:
                            peer_chg2 = self._peer_daily_changes()
                            cc_corrs2 = (corr_regime.get("correlations", {})
                                         if 'corr_regime' in dir() and corr_regime else {})
                            final_cc = check_correlation_coherence(
                                asset.symbol, da, ind.daily_change_pct,
                                peer_chg2, cc_corrs2)

                    # Plan 게이트: 플랜이 있는데 매칭 안 되면 진입 불가.
                    # DEPLETED(모든 시나리오 dead/invalidated)는 matched=True로 리턴되어
                    # 여기를 통과, plan_bonus=0으로 AI 판단 기반 진입 가능.
                    if final_tf:
                        action = "BLOCKED"
                        reason = final_tf
                        self._log(asset, pos, action, reason, cur_price, 0)
                    elif final_cc:
                        action = "BLOCKED"
                        reason = final_cc
                        self._log(asset, pos, action, reason, cur_price, 0)
                    elif (da in ("LONG", "SHORT") and today_plan and plan_match
                            and not plan_match.matched):
                        action = "BLOCKED"
                        reason = f"Plan mismatch: {plan_match.match_reason}"
                        self._log(asset, pos, action, reason, cur_price, 0)
                    elif da in ("LONG", "SHORT") and self._is_chase_entry(da, ind.sess_mean_dev):
                        # 게이트 C: 세션평균에서 과확장된 쪽으로 추격 진입 차단(스퀴즈 회피)
                        action = "BLOCKED"
                        _side = "아래" if da == "SHORT" else "위"
                        reason = (f"Chase gate: {da} but price {ind.sess_mean_dev:+.1f}ATR "
                                  f"{_side} 세션평균(과확장 추격 — 스퀴즈 위험)")
                        self._log(asset, pos, action, reason, cur_price, 0)
                    elif da in ("LONG", "SHORT") and (
                            _reblock := self.positions.reentry_blocked(pos, da, ms.now_et)):
                        # 손절 후 동일방향 재진입 차단 (휩소 페어 방지)
                        action = "BLOCKED"
                        reason = _reblock
                        self._log(asset, pos, action, reason, cur_price, 0)
                    elif da in ("LONG", "SHORT") and (
                            _tblock := self._entry_timing_block(da, ind)):
                        # 게이트 D: 변동성 버스트 / 역행 모멘텀 진입 차단 (5분내 −$100 방지)
                        action = "BLOCKED"
                        reason = _tblock
                        self._log(asset, pos, action, reason, cur_price, 0)
                    elif da in ("LONG", "SHORT") and dc >= min_conf:
                        # #2 Portfolio risk check
                        port_risk = check_portfolio_risk(
                            self.positions.positions, asset.symbol, da,
                            corr_regime if 'corr_regime' in dir() else {})
                        if port_risk:
                            action = "BLOCKED"
                            reason = port_risk
                            self._log(asset, pos, action, reason, cur_price, 0)
                        else:
                            vm = ind.vol_multiplier
                            sm = regime.sl_multiplier
                            # SL: 5분봉 ATR × 2를 기본으로 하되,
                            # "지금 이 순간"의 변동성을 반영하기 위해
                            # 최근 1분봉 ATR도 참조하여 큰 쪽을 택함
                            sl_from_5m = ind.atr_5m * 2.0 * sm
                            sl_from_1m = ind.atr_1m * 3.0 * sm  # 1분봉은 3배
                            atr_based_sl = max(sl_from_5m, sl_from_1m)
                            # 하드 한도 내에서 (무한대 SL 방지)
                            f_sl = max(asset.min_sl_ticks * asset.tick_size,
                                       min(atr_based_sl,
                                           asset.max_sl_ticks * vm * sm * asset.tick_size))
                            h_sl = max(f_sl * 1.35, f_sl + asset.tick_size * 10)

                            # ── 동적 트레이드당 리스크 캡 (2026-06-13) ──
                            # 하드SL $리스크를 (남은 일일예산)×fraction 으로 제한.
                            # 잃을수록 캡↓ → 일일 한도를 한 방에 관통하는 대형 스탑 차단.
                            dollar_per_pt = asset.tick_value / asset.tick_size
                            remaining_budget = max(
                                0.0, abs(CONFIG.MAX_DAILY_LOSS_USD) + total_pnl)
                            cap_usd = min(CONFIG.MAX_TRADE_RISK_USD,
                                          remaining_budget * CONFIG.PER_TRADE_RISK_FRACTION)
                            cap_pts = cap_usd / dollar_per_pt
                            min_stop_pts = asset.min_sl_ticks * asset.tick_size
                            if cap_pts < min_stop_pts:
                                # 남은 예산으로는 자산 최소스탑조차 못 감당 → 진입 차단
                                action = "BLOCKED"
                                reason = (f"Risk budget: 남은예산 ${remaining_budget:.0f} → "
                                          f"캡 ${cap_usd:.0f}<최소스탑 ${min_stop_pts*dollar_per_pt:.0f} "
                                          f"({asset.symbol} 금일 추가진입 정지)")
                                self._log(asset, pos, action, reason, cur_price, 0)
                            else:
                                if h_sl > cap_pts:
                                    # 하드SL을 캡에 맞춰 축소, soft는 그 아래로
                                    h_sl = cap_pts
                                    f_sl = min(f_sl, h_sl / 1.35)
                                tp_r = decision.get("tp_r", 1.2) * regime.tp_multiplier

                                # HITL: AI 결정 + 하드 리스크 한도 통과 후에도, 사람이
                                # 승인해야만 진입. 무응답/채널 없음 = 거부(fail-closed).
                                approval = await self._approve_entry(
                                    asset, da, cur_price, f_sl, h_sl, tp_r, dc,
                                    decision.get("reason", ""), "AI_TIER2")
                                if not approval.approved:
                                    action = "BLOCKED"
                                    reason = f"HITL 미승인: {approval.summary}"
                                    self._log(asset, pos, action, reason, cur_price, 0)
                                else:
                                    # #8 Crash-safe: save BEFORE opening
                                    self.positions.open_position(
                                        asset, pos, da, cur_price, f_sl, h_sl,
                                        tp_r, ms.now_et, f"AI_{da}")
                                    action = f"TREND_{da}"
                                    reason = f"AI({dc}%): {decision.get('reason', '')}"
                                    if decision.get("invalidation"):
                                        reason += f" [무효화: {decision['invalidation'][:40]}]"
                                    self._log(asset, pos, action, reason, cur_price, 0)
                                    log_event(logger, "position_opened", symbol=asset.symbol,
                                              side=da, price=cur_price, confidence=dc,
                                              approval_id=approval.request_id,
                                              approved_by=approval.decided_by)

                    elif da in ("LONG", "SHORT"):
                        action = "BLOCKED"
                        reason = f"AI {dc}% < 필요 {min_conf:.0f}%: {decision.get('reason','')}"
                    else:
                        if decision.get("reason"):
                            reason = f"AI: {decision['reason']}"

            # ── TIER 2: AI EXIT CHECK (profitable position) ───────
            if not state_changed and filt.tier >= 2 and pos.is_active() and pos.max_r >= 1.0 and not pos.llm_exit_checked:
                news_str = self.ai.format_news(news_ctx, 3)
                c1m_sum = self.ai.format_candles_summary(df_1m, 6)
                session = get_session_summary()
                ex_res = await self.ai.exit_check(asset.symbol, pos, ind, news_str, c1m_sum, session)
                pos.llm_exit_checked = True
                if ex_res.get("action") == "EXIT":
                    pnl = self.positions.close_position(
                        asset, pos, cur_price, "EXIT_AI_PROFIT",
                        ms.now_et, CONFIG.COOLDOWN_AFTER_TP_MIN)
                    action = "EXIT_AI_PROFIT"
                    reason = f"AI profit exit: {ex_res.get('reason','')}"
                    state_changed = True
                    self._log(asset, pos, action, reason, cur_price, pnl)
                else:
                    if pos.is_long(): pos.tp += pos.risk_points * 0.3
                    else: pos.tp -= pos.risk_points * 0.3

            # ── EVENT REACTION RECORDING ──────────────────────────
            # 최근 발표된 지표가 있으면 시장 반응을 기억에 기록
            released = news_ctx.get("recently_released", []) if news_ctx else []
            if released:
                from engine.memory.store import save_reaction
                for rel in released[:2]:
                    if rel.get("minutes_ago", 99) <= 10:  # 10분 이내 발표만
                        ev_type = rel["name"].lower().replace(" ", "_")[:25]
                        save_reaction(ev_type, {
                            "date": ms.now_et.strftime("%Y-%m-%d"),
                            "event": rel["name"],
                            "actual": rel.get("actual"),
                            "forecast": rel.get("forecast"),
                            "surprise": rel.get("surprise"),
                            "narrative": load_narrative()[:30],
                            "moves": {
                                asset.symbol: {
                                    "price_at_release": cur_price,
                                    "note": f"recorded {rel.get('minutes_ago',0)}min after release"
                                }
                            },
                            "correlation_at_event": (corr_regime or {}).get("correlations", {}),
                            "lesson": "",  # AI 일일복기에서 채워짐
                            "tags": list(auto_tags(load_narrative(), rel["name"])),
                        })
                        logger.info("EVENT RECORDED: %s actual=%s surprise=%s",
                                    rel["name"], rel.get("actual"), rel.get("surprise"))

            # ── HOURLY NARRATIVE CHECK ────────────────────────────
            now_ts = time_module.time()
            # 사용자 피드백 (04-28): "AI 브리핑이 전 날 뉴스 같이 느껴진다,
            # 몇 시간 후에야 당일 반영". 2시간 주기는 장 시작부터 11시까지
            # yesterday's narrative 그대로 사용 → 지금은 60분으로 단축.
            # P1: 가격액션 risk-off 가드 (AI 다운/극단변동 시 narrative·macro 보정).
            # AI 가용성과 무관하게 매 사이클 평가(내부 5분 디바운스).
            try:
                self._price_action_narrative_guard(news_ctx)
            except Exception as _pg_err:
                logger.warning("price-action guard failed: %s", _pg_err)

            if now_ts - self._last_narrative_check > 3600 and self.ai.available:
                self._last_narrative_check = now_ts
                asyncio.create_task(self._update_narrative(news_ctx))

            # ── MID-DAY PLAN EVALUATION (2h마다) ──────────────────
            # 플랜이 여전히 유효한지 AI에게 짧게 확인. dead scenario 식별.
            if (today_plan and self.ai.available
                    and now_ts - self._plan_last_eval > 7200):
                self._plan_last_eval = now_ts
                asyncio.create_task(self._evaluate_plan(today_plan, ms.now_et))

            # ── RESULT ────────────────────────────────────────────
            # 뉴스/상관관계 요약 (로그 표시용)
            news_headlines_str = ""
            if news_ctx:
                for h in news_ctx.get("news_headlines", [])[:3]:
                    s = h.get("sentiment", "?")[0]
                    news_headlines_str += f"[{s}]{h['headline'][:35]} "

            corr_anomalies = ""
            if 'corr_regime' in dir() and corr_regime:
                corr_anomalies = format_corr_for_ai(corr_regime)

            return {
                "symbol": asset.symbol, "price": cur_price, "price_source": price_source,
                "signal": action, "reason": reason, "confidence": confidence,
                "regime": regime.description,
                "mfi": ind.mfi, "rsi": ind.rsi, "adx": ind.adx,
                "indicator_log": f"[ADX:{ind.adx:.0f} MFI:{ind.mfi:.0f} RSI:{ind.rsi:.0f} Vol:{ind.vol_multiplier:.1f}x VIX:{regime.vix}]",
                "news_headlines": news_headlines_str.strip(),
                "corr_summary": corr_anomalies,
                "crash_soar": ("CRASH:"+",".join(ind.crash_reasons) if ind.is_crashing
                               else "SOAR:"+",".join(ind.soar_reasons) if ind.is_soaring else ""),
                "pos_state": pos.state, "pos_entry": pos.entry,
                "pos_tp": pos.tp, "pos_soft_sl": pos.soft_sl, "pos_hard_sl": pos.hard_sl,
                "pos_this_pnl": pos.this_trade_pnl, "pos_realized_pnl": pos.cum_pnl,
                "pos_current_r": pos.current_r(cur_price) if pos.is_active() else 0,
                "pos_max_r": pos.max_r, "state_changed": state_changed,
                "asset_ref": asset, "market_label": ms.label,
                "news_bias": news_ctx.get("news_bias", "N/A") if news_ctx else "N/A",
                "social_bias": social_ctx.get("social_sentiment", "N/A") if social_ctx else "N/A",
                "fear_greed": news_ctx.get("fear_greed") if news_ctx else None,
                "vix": news_ctx.get("vix") if news_ctx else None,
                "regime_warnings": " | ".join(regime.warnings[:2]) if regime.warnings else "",
                "upcoming_events": ", ".join(e["name"] for e in news_ctx.get("upcoming_economic_events", [])[:3]) if news_ctx else "",
                "recently_released": ", ".join(
                    f"{r['name']}(act:{r['actual']} surprise:{r['surprise']})"
                    for r in released[:2]) if released else "",
                "ai_tier": filt.tier,
                "ai_plan": ai_plan,  # {action, confidence, tp_r, invalidation, reason} or None
            }
        except Exception as e:
            logger.exception("Analyze failed %s: %s", asset.symbol, e)
            return None

    async def _update_narrative(self, news_ctx: dict):
        try:
            session = get_session_summary()
            trades = get_session_trades()
            trade_sum = " | ".join(f"{t.get('action','')}:{t.get('pnl',0):+.0f}" for t in trades[-5:]) if trades else "none"
            current_topics = load_topics()
            old_narrative = load_narrative()
            result = await self.ai.narrative_check(
                old_narrative, load_attention(),
                news_ctx, self._corr_str(), session, trade_sum,
                current_topics, price_summary=self._price_summary_str())
            new_narrative = result.get("narrative") or ""
            new_attention = result.get("attention") or ""
            new_topics = result.get("topics") or ""
            # changed flag에 의존하지 않음. 새 텍스트가 있고 어제 것과 다르면
            # 무조건 갱신. AI가 "안 변했다"고 단언해도 사용자/시장은 변화를
            # 느낄 수 있고, 갱신 안 되면 narrative가 무한 정체.
            if new_narrative and new_narrative != old_narrative:
                save_narrative(new_narrative)
                logger.info("Narrative updated: %s", new_narrative[:60])
            if new_attention:
                save_attention(new_attention)
            if new_topics:
                save_topics(new_topics)
                logger.info("Topics updated: %s", new_topics[:80])
        except Exception as e:
            logger.warning("Narrative check failed: %s", e)

    def _update_correlations_if_needed(self) -> dict:
        """5분마다 상관관계 재계산."""
        now = time_module.time()
        if now - self._last_corr_check < 300:
            return load_corr_regime()
        self._last_corr_check = now

        price_data = {}
        for sym, label in {"NQ=F": "NQ", "CL=F": "CL", "DX-Y.NYB": "DXY",
                           "^TNX": "TNX", "GC=F": "Gold", "^VIX": "VIX"}.items():
            try:
                df = self.yahoo.get_history(sym, "2d", "5m", prepost=True)
                if not df.empty and len(df) > 10:
                    price_data[label] = df["Close"].dropna().tolist()
            except Exception:
                pass

        if len(price_data) < 3:
            return load_corr_regime()

        corrs = compute_correlations(price_data, window=24)
        prev = load_corr_regime()
        regime = {
            "timestamp": datetime.now(pytz.utc).isoformat(),
            "correlations": corrs,
            "prev_correlations": prev.get("correlations", {}),
            "ai_interpretation": prev.get("ai_interpretation", ""),
        }
        save_corr_regime(regime)
        save_corr_snapshot({"ts": regime["timestamp"], "corr": corrs})

        # 대시보드 상관 패널용 publish — CORRELATES 최신 가격 + 자산간 corr 매트릭스
        if self.dash_state is not None:
            try:
                corr_prices: dict = {}
                for sym, label in (("DX-Y.NYB", "DXY"), ("^TNX", "10Y"), ("^VIX", "VIX")):
                    series = price_data.get(label if label != "10Y" else "TNX") or []
                    if len(series) >= 2:
                        last = float(series[-1])
                        prev_v = float(series[-2])
                        chg_pct = (last - prev_v) / prev_v * 100 if prev_v else 0.0
                        corr_prices[label] = {"value": round(last, 2), "chg_pct": round(chg_pct, 2)}
                # 자산간 페어와이즈 (MNQ=NQ, CL, GC=Gold) — corrs는 dict-of-dict
                pair_keys = [("NQ", "CL"), ("NQ", "Gold"), ("CL", "Gold"),
                             ("NQ", "DXY"), ("CL", "DXY"), ("Gold", "DXY"),
                             ("NQ", "VIX"), ("Gold", "VIX")]
                pretty = {"NQ": "MNQ", "Gold": "GC"}
                matrix: dict = {}
                for a, b in pair_keys:
                    v = None
                    if isinstance(corrs, dict):
                        v = (corrs.get(a, {}) or {}).get(b) if isinstance(corrs.get(a), dict) else None
                        if v is None and isinstance(corrs.get(b), dict):
                            v = corrs.get(b, {}).get(a)
                    if v is not None:
                        key = f"{pretty.get(a, a)}-{pretty.get(b, b)}"
                        matrix[key] = round(float(v), 2)
                self.dash_state.update_globals(
                    corr_prices=corr_prices,
                    corr_matrix=matrix,
                    corr_updated_at=regime["timestamp"],
                )
            except Exception as _corr_pub_err:
                logger.warning("corr publish failed: %s", _corr_pub_err)

        return regime

    async def startup_briefing(self) -> str:
        """프로그램 시작 시 AI 브리핑 + 텔레그램용 요약 반환.

        narrative는 강제 갱신: AI가 changed=false라고 해도 결과 narrative가 비어있지
        않으면 갱신 적용. 04-28 사용자 피드백 — 어제 narrative 그대로 보여서
        "전 날 뉴스 보는 느낌" 이라는 문제 차단.
        """
        if self._startup_done or not self.ai.available:
            return ""
        self._startup_done = True

        try:
            news_ctx = await self.news.get_market_context()
            await self.social.fetch_all()
            social_ctx = self.social.get_aggregate_sentiment()
            old_narrative = load_narrative()
            corr = self._corr_str()

            pos_status = []
            for sym in ASSETS:
                p = self.positions.get(sym)
                if p.is_active():
                    pos_status.append(f"{sym}: {p.state}@{p.entry:.0f}")
                else:
                    pos_status.append(f"{sym}: flat")

            result = await self.ai.narrative_check(
                old_narrative, load_attention(),
                news_ctx, corr, ", ".join(pos_status), "startup")

            new_narrative = result.get("narrative") or ""
            new_attention = result.get("attention") or ""
            new_topics = result.get("topics") or ""
            # 강제 갱신: AI가 changed=false라 해도 새 narrative/attention 텍스트가
            # 있으면 무조건 저장. 결과 비어있으면 그때만 어제 narrative 유지.
            if new_narrative and new_narrative != old_narrative:
                save_narrative(new_narrative)
                logger.info("Narrative refreshed at startup: %s", new_narrative[:80])
            if new_attention:
                save_attention(new_attention)
            if new_topics:
                save_topics(new_topics)
            # 갱신 카운터 업데이트 — 다음 _update_narrative 까지 1시간 대기
            self._last_narrative_check = time_module.time()

            # 텔레그램 시작 메시지용 요약 구성. 헤드라인 신선도 명시.
            news_str = self.ai.format_news(news_ctx, 5)
            retail = social_ctx.get("retail_consensus", [])
            analyst = social_ctx.get("analyst_views", [])
            vix = news_ctx.get("vix")
            fg = news_ctx.get("fear_greed")

            heads = news_ctx.get("news_headlines", [])
            freshest = min((h.get("minutes_ago", 999) for h in heads[:5]), default=999)
            stale_warn = (" ⚠️ news >30min old"
                          if freshest >= 30 and not any(h.get("is_breaking") for h in heads[:5])
                          else "")

            shown_narrative = new_narrative if new_narrative else old_narrative
            briefing = (
                f"<b>Market Briefing</b>{stale_warn}\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"<b>Narrative:</b> {shown_narrative}\n\n"
                f"<b>Watch:</b> {new_attention or load_attention()}\n\n"
                f"<b>News (freshest {freshest}m ago):</b>\n{news_str}\n\n"
                f"<b>Positions:</b> {', '.join(pos_status)}\n"
                f"<b>VIX:</b> {vix} | <b>F&G:</b> {fg}\n"
                f"<b>Correlations:</b> {corr}\n"
            )
            if retail:
                briefing += f"<b>Retail:</b> {retail[0][:80]}\n"
            if analyst:
                briefing += f"<b>Analyst:</b> {analyst[0][:80]}\n"
            if new_topics:
                briefing += f"<b>Topics:</b> {new_topics[:100]}\n"
            briefing += "━━━━━━━━━━━━━━━━━━━━"

            return briefing

        except Exception as e:
            logger.warning("Startup briefing failed: %s", e)
            return ""

    def memory_store_narrative(self) -> str:
        return load_narrative()

    async def _evaluate_plan(self, plan: dict, now_et: datetime):
        """장중 2시간마다 플랜 유효성 점검. AI가 dead 후보를 지목해도 (a) 가격이 실제
        invalidation 레벨을 터치했는지, (b) 오늘 이미 dead 마킹된 수가 상한 이하인지
        검증. AI의 모호한 "played out" 판단으로 primary 전부 dead 되는 일방통행 방지.
        """
        MAX_DEAD_PER_ASSET_PER_DAY = 1
        try:
            prices = {}
            for sym, asset in ASSETS.items():
                p = self.ig.get_cached_price(asset.yahoo_ticker, max_age_sec=120)
                if p is None:
                    q = self.yahoo.get_latest_quote(asset.yahoo_ticker)
                    if q and "price" in q:
                        p = q["price"]
                if p:
                    prices[sym] = p
            from engine.memory.store import load_narrative, get_session_trades
            r = await evaluate_plan_progress(
                self.ai, plan=plan, current_prices=prices,
                trades_so_far=get_session_trades(),
                current_narrative=load_narrative() or "",
            )
            dead_ids = set(r.get("dead_scenario_ids", []) or [])
            if not dead_ids:
                return

            applied: list = []
            skipped: list = []
            for sym, sym_plan in plan.get("assets", {}).items():
                cur_price = prices.get(sym)
                already_dead = sum(1 for sc in sym_plan.get("scenarios", []) if sc.get("dead"))
                for sc in sym_plan.get("scenarios", []):
                    if sc.get("id") not in dead_ids or sc.get("dead"):
                        continue
                    if already_dead >= MAX_DEAD_PER_ASSET_PER_DAY:
                        skipped.append(f"{sym}:{sc.get('id')}(cap)")
                        continue

                    # 실제 invalidation 터치 확인. 가격 없으면 AI 판단 무시.
                    inv = sc.get("invalidation")
                    target = sc.get("target")
                    direction = sc.get("direction", "")
                    touched_invalidation = False
                    hit_target = False
                    if cur_price is not None:
                        try:
                            if inv is not None:
                                inv_f = float(inv)
                                if direction == "LONG" and cur_price <= inv_f:
                                    touched_invalidation = True
                                elif direction == "SHORT" and cur_price >= inv_f:
                                    touched_invalidation = True
                            if target is not None:
                                tgt_f = float(target)
                                if direction == "LONG" and cur_price >= tgt_f:
                                    hit_target = True
                                elif direction == "SHORT" and cur_price <= tgt_f:
                                    hit_target = True
                        except (TypeError, ValueError):
                            pass
                    if not (touched_invalidation or hit_target):
                        skipped.append(f"{sym}:{sc.get('id')}(price_ok)")
                        continue

                    sc["dead"] = True
                    already_dead += 1
                    applied.append(f"{sym}:{sc.get('id')}"
                                   f"({'inv' if touched_invalidation else 'tgt'})")

            if applied:
                date_str = now_et.strftime("%Y-%m-%d")
                self.plan_store.save(date_str, plan)
            logger.info("Plan mid-day eval: applied=%s skipped=%s notes=%s",
                        applied, skipped, (r.get("notes", "") or "")[:80])
        except Exception as e:
            logger.debug("plan mid-day eval failed: %s", e)

    async def run_daily_review(self):
        today = datetime.now(pytz.timezone("US/Eastern")).strftime("%Y-%m-%d")
        if self._daily_review_done == today:
            return
        self._daily_review_done = today

        try:
            news_ctx = await self.news.get_market_context()
            ns = self.ai.format_news(news_ctx, 8)
        except Exception:
            ns = "N/A"

        corr_str = format_corr_for_ai(load_corr_regime())
        price_str = self._corr_str()

        # Shadow 기반 놓친 기회 요약 + 기계 등급 계산. AI self_grade와 병기되어
        # 관망을 맹목적으로 보상하는 루프를 차단한다.
        shadow_sum = self.shadow.format_for_ai()
        session_trades = get_session_trades()
        machine_grade = self.shadow.compute_machine_grade(session_trades)

        result = await self.compressor.daily_compress(
            ns, corr_str, price_str,
            shadow_summary=shadow_sum,
            machine_grade=machine_grade,
        )
        logger.info("Daily review: machine_grade=%s | %s",
                    machine_grade.get("grade", "?"), result.get("lessons", "")[:80])

        # 주간 압축 (일요일)
        weekday = datetime.now(pytz.timezone("US/Eastern")).weekday()
        if weekday == 6:  # Sunday
            await self.compressor.weekly_compress()

        # 월간 압축 (매월 마지막 날)
        tomorrow = datetime.now(pytz.timezone("US/Eastern")) + timedelta(days=1)
        if tomorrow.day == 1:
            await self.compressor.monthly_compress()

    def _log(self, asset, pos, action, reason, price, pnl):
        # timestamp는 ET(timezone-aware)로 통일 저장. 기존 naive datetime.now()는
        # 시스템 로컬(KST로 추정)로 찍혀서 KST ↔ ET 혼동 유발함.
        _et_now = datetime.now(pytz.timezone("US/Eastern"))
        trade = {"timestamp": _et_now.isoformat(), "symbol": asset.symbol,
                 "action": action, "reason": reason[:150], "price": round(price, 4),
                 "entry": round(pos.entry, 4), "pnl": round(pnl, 2),
                 "cum_pnl": round(pos.cum_pnl, 2), "setup": pos.setup}
        add_session_trade(trade)
        lp = os.path.join(os.path.dirname(os.path.dirname(__file__)), "trade_history.json")
        h = []
        if os.path.exists(lp):
            try:
                with open(lp, "r", encoding="utf-8") as f: h = json.load(f)
            except Exception: pass
        h.append(trade)
        if len(h) > 500: h = h[-500:]
        try:
            with open(lp, "w", encoding="utf-8") as f: json.dump(h, f, indent=1, ensure_ascii=False, default=str)
        except Exception: pass

    async def shutdown(self):
        await self.run_daily_review()
        self.yahoo.stop()
        await self.news.close()
        await self.social.close()

    # ────────────────────────────────────────────────────────
    # REVERSAL SCALP — 마이크로구조 전략 (AI 우회)
    # ────────────────────────────────────────────────────────

    def _reversal_log(self, asset: AssetSpec, pos: Position, action: str,
                       reason: str, price: float, pnl: float):
        """trade_history_reversal.json에 기록 + 대시보드 갱신 + bus 이벤트."""
        _et_now = datetime.now(pytz.timezone("US/Eastern"))
        trade = {
            "timestamp": _et_now.isoformat(), "symbol": asset.symbol,
            "action": action, "reason": reason[:200], "price": round(price, 4),
            "entry": round(pos.entry, 4), "pnl": round(pnl, 2),
            "cum_pnl": round(pos.cum_pnl, 2), "setup": "REVERSAL",
            "tp": round(pos.tp, 4), "sl_cap": round(pos.rev_sl_cap, 4),
            "tp_distance": round(pos.rev_tp_distance, 4),
            "be_armed": pos.rev_be_armed, "mfe": round(pos.rev_mfe, 4),
            "trigger_ts": pos.rev_trigger_ts,
        }
        h = []
        if os.path.exists(self._reversal_history_path):
            try:
                with open(self._reversal_history_path, "r", encoding="utf-8") as f:
                    h = json.load(f)
            except Exception:
                pass
        h.append(trade)
        if len(h) > 1000:
            h = h[-1000:]
        try:
            with open(self._reversal_history_path, "w", encoding="utf-8") as f:
                json.dump(h, f, indent=1, ensure_ascii=False, default=str)
        except Exception as e:
            logger.warning("reversal log save failed: %s", e)

        # 대시보드/이벤트 버스 — AI trade와 분리된 채널
        if self.dash_state is not None:
            try:
                self.dash_state.add_reversal_trade(trade)
            except Exception:
                pass
        if self.bus is not None:
            try:
                level = "warning" if "EXIT" in action else "info"
                self.bus.publish("rev_trade", trade, level=level)
            except Exception:
                pass

    def _push_reversal_position_snapshot(self, asset: AssetSpec, pos: Position,
                                          cur_price: float, bb_upper: float,
                                          bb_lower: float):
        """대시보드용 reversal 활성 포지션 스냅샷."""
        if self.dash_state is None:
            return
        side = "LONG" if pos.is_long() else "SHORT" if pos.is_active() else None
        snap = {
            "symbol": asset.symbol,
            "active": pos.is_active(),
            "side": side,
            "entry": round(pos.entry, 4) if pos.is_active() else None,
            "current_price": round(cur_price, 4),
            "tp": round(pos.tp, 4) if pos.is_active() else None,
            "sl_live": round(pos.soft_sl, 4) if pos.is_active() else None,
            "sl_cap": round(pos.rev_sl_cap, 4),
            "tp_distance": round(pos.rev_tp_distance, 4),
            "mfe": round(pos.rev_mfe, 4),
            "be_armed": pos.rev_be_armed,
            "current_r": round(pos.current_r(cur_price), 3) if pos.is_active() else 0,
            "max_r": round(pos.max_r, 3),
            "trades_today": pos.trades_today,
            "cum_pnl": round(pos.cum_pnl, 2),
            "bb_upper": round(bb_upper, 4) if bb_upper else None,
            "bb_lower": round(bb_lower, 4) if bb_lower else None,
            "trigger_ts": pos.rev_trigger_ts,
            "ts": datetime.now(pytz.timezone("US/Eastern")).isoformat(timespec="seconds"),
        }
        try:
            self.dash_state.update_reversal_asset(asset.symbol, snap)
        except Exception:
            pass

    def _log_reversal_verdict(self, symbol: str, v: DetectVerdict):
        """매 새 봉 detect 결과를 jsonl에 한 줄. 운영성 — '왜 신호 안 떴나' 사후 추적."""
        import time as _tm
        entry = {
            "ts": _tm.time(),
            "symbol": symbol,
            "fired": v.fired,
            "reason": v.reason,
            "detail": (v.detail or "")[:200],
            "bar_ts": v.bar_ts,
            "bar_age_sec": round(v.bar_age_sec, 1) if v.bar_age_sec is not None else None,
            "max_gap_sec": round(v.max_gap_sec, 1) if v.max_gap_sec is not None else None,
            "bb_upper": round(v.bb_upper, 4) if v.bb_upper is not None else None,
            "bb_lower": round(v.bb_lower, 4) if v.bb_lower is not None else None,
            "close_ratio": round(v.close_ratio, 3) if v.close_ratio is not None else None,
        }
        if v.signal:
            entry["signal_dir"] = v.signal.direction
            entry["tp_distance"] = round(v.signal.tp_distance, 4)
            entry["sl_cap"] = round(v.signal.sl_cap_distance, 4)
        try:
            os.makedirs(os.path.dirname(self._reversal_verdict_path), exist_ok=True)
            with open(self._reversal_verdict_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        except Exception as e:
            logger.debug("verdict file append failed: %s", e)

    def check_restored_reversal_positions(self) -> list:
        """
        엔진 시작 시 1회 호출. position_state_reversal.json에서 복원된 활성 포지션이
        오래됐으면 경고 (자동 청산은 안 함 — 오작동 위험).
        Returns: 경고 메시지 리스트 (텔레그램 송신용).

        시나리오: 사용자가 1시간 이상 프로그램 끄면, 그동안 reversal 포지션은 모니터
        되지 않음. 다시 켰을 때 그 포지션이 여전히 살아 있다고 가정하면 SL/TP를
        놓쳤을 수 있음. 사용자가 수동 확인 후 처리하도록 알림.
        """
        et_tz = pytz.timezone("US/Eastern")
        et_now = datetime.now(et_tz)
        warnings_out: list = []
        for sym in ASSETS:
            pos = self.reversal_positions.get(sym)
            if not pos.is_active() or not pos.entry_time:
                continue
            try:
                et = datetime.fromisoformat(pos.entry_time)
                if et.tzinfo is None:
                    et = et_tz.localize(et)
                elapsed_h = (et_now - et).total_seconds() / 3600
                if elapsed_h > 1.0:
                    side = "LONG" if pos.is_long() else "SHORT"
                    msg = (f"Reversal {side} {sym} @ {pos.entry:.4f} restored "
                           f"after {elapsed_h:.1f}h gap — TP {pos.tp:.4f} / SL {pos.soft_sl:.4f}. "
                           f"수동 확인 필요 (자동 청산 안 함).")
                    logger.warning(msg)
                    warnings_out.append(msg)
            except Exception as e:
                logger.warning("restored pos check failed %s: %s", sym, e)
        return warnings_out

    def _log_edge_verdict(self, symbol: str, price: float,
                          decision, bar_ts: str) -> None:
        """edge_engine 판정을 edge_verdicts.jsonl에 상세 적재(오프라인 reliability/EV 평가용).
        ShadowTracker(#EDGE)는 +30분 방향분류만, 이 파일은 p/ev/sl/tp/z까지 보존."""
        try:
            hl = decision.half_life
            hl_out = round(hl, 2) if (hl == hl and hl not in (float("inf"), float("-inf"))) else None
            rec = {
                "ts": time_module.time(),
                "bar_ts": bar_ts,
                "symbol": symbol,
                "price": float(price),
                "direction": decision.direction,
                "source": decision.source,
                "p_target": decision.p_target,
                "ev_r": round(decision.ev_r, 4),
                "tp_r": round(decision.tp_r, 4),
                "sl_points": round(decision.sl_points, 5),
                "tp_points": round(decision.tp_points, 5),
                "ou_z": round(decision.ou_z, 3),
                "half_life": hl_out,
                "size_contracts": decision.size_contracts,
                "diag": decision.diagnostics,
            }
            os.makedirs(os.path.dirname(self._edge_verdict_path), exist_ok=True)
            with open(self._edge_verdict_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        except Exception as e:
            logger.debug("edge verdict log failed %s: %s", symbol, e)

    async def _edge_paper_entry(self, asset: AssetSpec, decision, cur_price: float,
                                bar_ts: str, ms) -> None:
        """Phase B 격리 페이퍼 진입(가상). edge_positions 인스턴스만 사용 — 라이브 AI/리버설
        포지션과 완전 독립. 규칙기반은 1계약(켈리 없음), prob_model 학습 시 size_contracts."""
        if not getattr(ms, "futures_open", True):
            return
        pos = self.edge_positions.get(asset.symbol)
        try:
            self.edge_positions.reset_daily(asset.symbol, ms.now_et.date())
        except Exception:
            pass
        if pos.is_active():
            return
        if pos.trades_today >= getattr(CONFIG, "EDGE_PAPER_MAX_TRADES_PER_DAY", 15):
            return
        if decision.sl_points <= 0:
            return
        size = max(int(decision.size_contracts), 1)  # 규칙기반=1, 모델 시 Kelly
        now_et = datetime.now(pytz.timezone("US/Eastern"))
        self.edge_positions.open_position(
            asset, pos, decision.direction, cur_price,
            risk_points=decision.sl_points, hard_sl_points=decision.sl_points,
            target_r=decision.tp_r, now_et=now_et, setup="EDGE_PAPER")
        self._edge_meta[asset.symbol] = {
            "size": size, "source": decision.source, "bar_ts": bar_ts,
            "ou_z": decision.ou_z, "ev_r": decision.ev_r, "p": decision.p_target,
        }
        reason = (f"OU z={decision.ou_z:.1f} {decision.source} ev={decision.ev_r:.2f} "
                  f"sl={decision.sl_points:.3f} tp={decision.tp_points:.3f} x{size}")
        logger.info("EDGE-PAPER OPEN %s %s @ %.4f | TP:%.4f SL:%.4f x%d",
                    asset.symbol, decision.direction, cur_price, pos.tp, pos.soft_sl, size)
        self._edge_log(asset, pos, f"EDGE_{decision.direction}", reason, cur_price, 0.0)
        self._push_edge_snapshot(asset, pos, cur_price)
        if self.telegram:
            try:
                await self.telegram.send(
                    f"🧪 <b>[EDGE-PAPER] {decision.direction} {asset.symbol}</b> (가상·검증중)\n"
                    f"진입 {cur_price:.4f} | TP {pos.tp:.4f} | SL {pos.soft_sl:.4f}\n"
                    f"OU z={decision.ou_z:.1f} ev={decision.ev_r:.2f} ×{size}")
            except Exception as e:
                logger.debug("edge paper open alert failed: %s", e)

    async def edge_check_exits(self) -> None:
        """Phase B 페이퍼 청산 — 빠른 모니터 루프에서 호출. mechanical만(TP/SL/시간).
        SL은 갭캡(체결가를 SL 한도로 제한). edge_positions 인스턴스만 사용."""
        if not getattr(CONFIG, "EDGE_PAPER_ENABLED", False):
            return
        max_hold = getattr(CONFIG, "EDGE_MAX_HOLD_BARS", 10)
        for sym, asset in ASSETS.items():
            pos = self.edge_positions.get(sym)
            if not pos.is_active():
                continue
            cur = await asyncio.to_thread(self.ig.get_mid_price, asset.yahoo_ticker)
            if not cur or cur <= 0:
                cur = self.ig.get_cached_price(asset.yahoo_ticker, max_age_sec=30)
            if not cur or cur <= 0:
                continue

            long = pos.is_long()
            if long:
                pos.high_water = max(pos.high_water, cur)
            else:
                pos.low_water = min(pos.low_water, cur)

            # 시간손절 경과(분)
            age_min = None
            if pos.entry_time:
                try:
                    et = datetime.fromisoformat(pos.entry_time)
                    age_min = (datetime.now(et.tzinfo) - et).total_seconds() / 60.0
                except Exception:
                    age_min = None

            exit_action, exit_px = None, cur
            if long and cur >= pos.tp:
                exit_action, exit_px = "EXIT_EDGE_TP", pos.tp
            elif (not long) and cur <= pos.tp:
                exit_action, exit_px = "EXIT_EDGE_TP", pos.tp
            elif long and cur <= pos.soft_sl:
                # 갭캡: 가격이 SL 한도 아래로 갭해도 체결은 한도가(더 높은 쪽)로 → 손실 1R 제한
                exit_action, exit_px = "EXIT_EDGE_SL", max(cur, pos.soft_sl)
            elif (not long) and cur >= pos.soft_sl:
                exit_action, exit_px = "EXIT_EDGE_SL", min(cur, pos.soft_sl)
            elif age_min is not None and age_min >= max_hold * 5:
                exit_action, exit_px = "EXIT_EDGE_TIME", cur

            if not exit_action:
                self.edge_positions._save_to_disk()
                self._push_edge_snapshot(asset, pos, cur)   # 진행중 R 갱신
                continue

            meta = self._edge_meta.get(sym, {})
            size = max(int(meta.get("size", 1)), 1)
            now_et = datetime.now(pytz.timezone("US/Eastern"))
            pnl1 = self.edge_positions.close_position(
                asset, pos, exit_px, exit_action, now_et, cooldown_min=0)
            # size 스케일(규칙기반은 1이라 무변화; 모델 사이즈 시 반영)
            if size != 1:
                pos.this_trade_pnl *= size
                pos.cum_pnl += pnl1 * (size - 1)
            pnl = pnl1 * size
            cap_note = (" [capped]" if exit_action == "EXIT_EDGE_SL"
                        and abs(exit_px - cur) > 1e-9 else "")
            reason = f"{exit_action} @ {exit_px:.4f}{cap_note} (entry {pos.entry:.4f} ×{size})"
            logger.info("EDGE-PAPER CLOSE %s %s @ %.4f | P&L: %.2f (cum %.2f)",
                        sym, exit_action, exit_px, pnl, pos.cum_pnl)
            self._edge_log(asset, pos, exit_action, reason, exit_px, pnl)
            self._push_edge_snapshot(asset, pos, cur)   # flat 반영
            self._edge_meta.pop(sym, None)
            if self.telegram:
                try:
                    emoji = "✅" if pnl > 0 else "❌"
                    await self.telegram.send(
                        f"🧪 <b>[EDGE-PAPER] {exit_action} {sym}</b> {emoji} (가상)\n"
                        f"청산 {exit_px:.4f} | 이번 ${pnl:+.2f} | 누적 ${pos.cum_pnl:+.2f}")
                except Exception as e:
                    logger.debug("edge paper close alert failed: %s", e)

    def _edge_log(self, asset: AssetSpec, pos: Position, action: str,
                  reason: str, price: float, pnl: float) -> None:
        """trade_history_edge.json에 페이퍼 거래 기록(reversal_log 패턴). 대시보드/AI와 분리."""
        meta = self._edge_meta.get(asset.symbol, {})
        _et_now = datetime.now(pytz.timezone("US/Eastern"))
        trade = {
            "timestamp": _et_now.isoformat(), "symbol": asset.symbol,
            "action": action, "reason": reason[:200], "price": round(price, 4),
            "entry": round(pos.entry, 4), "pnl": round(pnl, 2),
            "cum_pnl": round(pos.cum_pnl, 2), "setup": "EDGE_PAPER",
            "tp": round(pos.tp, 4), "sl": round(pos.soft_sl, 4),
            "size": meta.get("size", 1), "source": meta.get("source"),
            "ou_z": meta.get("ou_z"), "ev_r": meta.get("ev_r"), "p": meta.get("p"),
        }
        h = []
        if os.path.exists(self._edge_history_path):
            try:
                with open(self._edge_history_path, "r", encoding="utf-8") as f:
                    h = json.load(f)
            except Exception:
                pass
        h.append(trade)
        if len(h) > 1000:
            h = h[-1000:]
        try:
            with open(self._edge_history_path, "w", encoding="utf-8") as f:
                json.dump(h, f, indent=1, ensure_ascii=False, default=str)
        except Exception as e:
            logger.warning("edge log save failed: %s", e)
        # 대시보드 — reversal과 동일 패턴(별도 슬롯)
        if self.dash_state is not None:
            try:
                self.dash_state.add_edge_trade(trade)
            except Exception:
                pass
        if self.bus is not None:
            try:
                level = "warning" if "EXIT" in action else "info"
                self.bus.publish("edge_trade", trade, level=level)
            except Exception:
                pass

    def _push_edge_snapshot(self, asset: AssetSpec, pos: Position, cur: float) -> None:
        """edge 페이퍼 포지션 스냅샷을 대시보드에 push(reversal 패턴). 비활성이면 flat."""
        if self.dash_state is None:
            return
        try:
            if pos.is_active():
                direction = "LONG" if pos.is_long() else "SHORT"
                r = pos.current_r(cur) if hasattr(pos, "current_r") else 0.0
                snap = {
                    "active": True, "side": direction, "entry": float(pos.entry),
                    "current_price": float(cur), "tp": float(pos.tp),
                    "sl_live": float(pos.soft_sl), "current_r": float(r),
                    "mfe": 0.0, "be_armed": False,
                    "cum_pnl": float(pos.cum_pnl), "trades_today": int(pos.trades_today),
                }
            else:
                snap = {"active": False, "cum_pnl": float(pos.cum_pnl),
                        "trades_today": int(pos.trades_today)}
            self.dash_state.update_edge_asset(asset.symbol, snap)
        except Exception:
            pass

    def _vol_anchor(self, sym: str) -> Optional[dict]:
        """변동성 알림에 첨부할 현재가 vs 평균(EMA13·세션평균) 갭 정보. latest_status의 ind에서."""
        st = self.latest_status.get(sym)
        if not st:
            return None
        ind = st.get("ind")
        if ind is None:
            return None
        atr = getattr(ind, "atr_5m", 0.0) or 0.0
        price = getattr(ind, "current_price", 0.0)
        ema13 = getattr(ind, "ema13", 0.0)
        if atr <= 0 or not price or not ema13:
            return None
        return {"price": price, "ema13": ema13, "atr": atr,
                "sess_mean": getattr(ind, "sess_mean", None)}

    def _asset_0dte_alerts(self) -> List[str]:
        """자산별 0DTE(model-free 단기 IV) 레짐 알림. CBOE 옵션데이터 15분지연+개장직후 stale 대응:
        ① 옵션장(RTH) 한정 ② 연속 동일값 압축(stale 분포오염 방지) ③ 현재 stale(미갱신) 시 스킵.
        (2026-06-25 진단: stale이 분포 오염→폭락을 '진정' 오발. 근본 지연은 못 고쳐 경고 병행.)"""
        out: List[str] = []
        if not os.path.exists(self._cboe_archive_path):
            return out
        # ① 옵션장(09:30~16:00 ET) 한정 — 그 외엔 옵션데이터 stale이라 알림 금지
        try:
            et = self.calendar.get_market_state().now_et
            rth = ((et.hour > 9 or (et.hour == 9 and et.minute >= 30)) and et.hour < 16)
            if not rth:
                return out
        except Exception:
            pass
        from collections import defaultdict as _dd
        hist = _dd(list)
        last_dte: Dict[str, int] = {}
        try:
            with open(self._cboe_archive_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    v = r.get("mf_iv_short")
                    if v:
                        hist[r.get("symbol")].append(float(v))
                        if r.get("mf_iv_short_dte") is not None:
                            last_dte[r.get("symbol")] = int(r["mf_iv_short_dte"])
        except Exception as e:
            logger.debug("0dte hist load failed: %s", e)
            return out
        for sym, raw in hist.items():
            # ③ 현재 stale(마지막 2개 동일=미갱신) → 알림 스킵(폭락 중 stale 오발 방지)
            if len(raw) >= 2 and abs(raw[-1] - raw[-2]) < 1e-9:
                continue
            # ② 연속 동일값 압축 — stale 구간이 롤링분포를 오염시키지 않게 진짜 갱신값만
            comp = [raw[0]]
            for v in raw[1:]:
                if abs(v - comp[-1]) > 1e-9:
                    comp.append(v)
            if len(comp) >= 30:
                out.extend(self.vol_alerter.update_asset_vol(
                    sym, comp, kind="0DTE", dte=last_dte.get(sym),
                    anchor=self._vol_anchor(sym)))
        return out

    def cboe_archive_check(self) -> List[str]:
        """CBOE 옵션 IV/GEX 스냅샷 주기 저장(거래0, 분석용) + 정보성 변동성 레짐 알림 메시지 반환.
        bar_archive 루프(5분)서 호출. ts 변할 때만 저장(dedup). 반환 메시지는 run.py가 전송."""
        alerts: List[str] = []
        if not getattr(CONFIG, "CBOE_ARCHIVE_ENABLED", False):
            return alerts
        from dataclasses import asdict
        # 실시간 VIX 텀구조(자산무관, 12초지연) — VRP(VIX1D=0DTE IV)·기간구조 축
        try:
            vt = self.cboe.fetch_vol_term()
            if vt is not None:
                self.latest_vol_term = vt
                # 정보성 변동성 레짐 알림(거래신호 아님, 맥락)
                if getattr(CONFIG, "VOL_REGIME_ALERT_ENABLED", False):
                    try:
                        alerts.extend(self.vol_alerter.update(vt))   # SPX 텀(보조)
                        # 메인: 자산별 변동성지수(^VXN/^OVX/^GVZ) 레짐 — 사용자 자산 직접
                        from engine.data.bar_archive import BarArchive
                        _xa = BarArchive(self._xasset_dir)
                        for _s, _a in ASSETS.items():
                            if not _a.vol_ticker:
                                continue
                            _vdf = _xa.load_history(_a.vol_ticker)
                            if _vdf is None or _vdf.empty:
                                continue
                            _vser = _vdf["Close"].dropna().to_numpy(float)
                            alerts.extend(self.vol_alerter.update_asset_vol(
                                _s, _vser, kind="30D", anchor=self._vol_anchor(_s)))
                        # 0DTE: 우리 계산 model-free 단기IV 시계열(cboe_iv_gex.jsonl)로 자산별 알림
                        alerts.extend(self._asset_0dte_alerts())
                    except Exception as e:
                        logger.debug("vol_regime alert failed: %s", e)
                if self._volterm_last_ts != vt.ts:
                    self._volterm_last_ts = vt.ts
                    rec = {**asdict(vt), "slope_1d_30d": round(vt.slope_1d_30d, 3),
                           "slope_9d_3m": round(vt.slope_9d_3m, 3), "saved_at": time_module.time()}
                    os.makedirs(os.path.dirname(self._volterm_path), exist_ok=True)
                    with open(self._volterm_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    logger.info("CBOE volterm VIX1D=%.2f VIX=%.2f slope=%.2f VVIX=%.1f",
                                vt.vix1d, vt.vix, vt.slope_1d_30d, vt.vvix)
        except Exception as e:
            logger.debug("vol_term archive failed: %s", e)
        for sym, asset in ASSETS.items():
            etf = asset.proxy_etf
            if not etf:
                continue
            try:
                snap = self.cboe.snapshot(sym, etf)
            except Exception as e:
                logger.debug("cboe snapshot %s failed: %s", sym, e)
                continue
            if snap is None:
                continue
            self.latest_cboe[sym] = snap
            if self._cboe_last_ts.get(sym) == snap.ts:
                continue  # 새 스냅샷 아님(15분 지연 동일 데이터)
            self._cboe_last_ts[sym] = snap.ts
            try:
                rec = asdict(snap)
                rec["saved_at"] = time_module.time()
                # iv_term 키(int)를 문자열로(json 호환)
                rec["iv_term"] = {str(k): v for k, v in snap.iv_term.items()}
                os.makedirs(os.path.dirname(self._cboe_archive_path), exist_ok=True)
                with open(self._cboe_archive_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                logger.info("[%s] CBOE iv0dte=%.3f gex=%.2e ZG=%s wall=%s",
                            sym, snap.iv_term.get(0, 0.0), snap.gex_total,
                            snap.zero_gamma, snap.gamma_wall)
            except Exception as e:
                logger.debug("cboe archive write %s failed: %s", sym, e)
        return alerts

    def relval_shadow_check(self) -> None:
        """KRV Phase A SHADOW — Gold-DXY 페어의 최신 KRV signal을 거래 없이 기록.
        xasset_5m(Yahoo 동기화 봉)에서 읽어 stateless 재계산(재시작 강건). bar_archive 루프
        (5분 주기)에서 호출. open_position 없음. 데이터 부족/미발화면 조용히 skip."""
        if not getattr(CONFIG, "RELVAL_SHADOW_ENABLED", False):
            return
        try:
            from engine.data.bar_archive import BarArchive
            arch = BarArchive(self._xasset_dir)
            for y_tkr, x_tkr, sym in self._relval_pairs:
                ydf = arch.load_history(y_tkr)
                xdf = arch.load_history(x_tkr)
                if ydf is None or xdf is None or len(ydf) < 400 or len(xdf) < 400:
                    continue
                # 동기화: 공통 timestamp inner join
                j = ydf[["Close"]].rename(columns={"Close": "y"}).join(
                    xdf[["Close"]].rename(columns={"Close": "x"}), how="inner").dropna()
                j = j[(j["y"] > 0) & (j["x"] > 0)]
                if len(j) < 400:
                    continue
                bar_ts = str(j.index[-1])
                if self._relval_last_bar.get(sym) == bar_ts:
                    continue  # 새 봉 없음
                import numpy as _np
                sig = quant_relval.latest_signal(
                    _np.log(j["y"].to_numpy()), _np.log(j["x"].to_numpy()))
                if sig is None:
                    continue
                self._relval_last_bar[sym] = bar_ts
                # 대시보드 신호 패널 — 방향 무관 최신 상태 표시(거래 없음, 신호만)
                price = float(j["y"].iloc[-1])
                if self.dash_state is not None:
                    try:
                        self.dash_state.update_relval_signal(sym, {
                            "pair": f"{y_tkr}/{x_tkr}", "symbol": sym,
                            "direction": sig.direction, "z": round(sig.z, 2),
                            "beta": round(sig.beta, 4),
                            "half_life": (round(sig.half_life, 1)
                                          if sig.half_life == sig.half_life
                                          and sig.half_life not in (float("inf"), float("-inf")) else None),
                            "break_flag": bool(sig.break_flag),
                            "price": round(price, 4), "bar_ts": bar_ts,
                        })
                    except Exception:
                        pass
                if self.bus is not None:
                    try:
                        self.bus.publish("relval_signal",
                                         {"symbol": sym, "direction": sig.direction,
                                          "z": round(sig.z, 2)}, level="info")
                    except Exception:
                        pass
                if sig.direction in ("LONG", "SHORT"):
                    self._log_relval_verdict(sym, y_tkr, x_tkr, sig, bar_ts, price)
                    logger.info("[%s] RELVAL shadow %s z=%.2f beta=%.3f hl=%.1f",
                                sym, sig.direction, sig.z, sig.beta, sig.half_life)
        except Exception as e:
            logger.warning("relval shadow check failed: %s", e)

    def _log_relval_verdict(self, sym, y_tkr, x_tkr, sig, bar_ts, price) -> None:
        try:
            rec = {
                "ts": time_module.time(), "bar_ts": bar_ts, "symbol": sym,
                "pair": f"{y_tkr}/{x_tkr}", "price": round(float(price), 4),
                "direction": sig.direction, "z": round(sig.z, 3),
                "beta": round(sig.beta, 4),
                "half_life": (round(sig.half_life, 2)
                              if sig.half_life == sig.half_life
                              and sig.half_life not in (float("inf"), float("-inf")) else None),
                "live_var_ok": sig.live_var_ok,
            }
            os.makedirs(os.path.dirname(self._relval_verdict_path), exist_ok=True)
            with open(self._relval_verdict_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        except Exception as e:
            logger.debug("relval verdict log failed: %s", e)

    def _reversal_blocked_presignal(self, symbol: str, now_et) -> bool:
        """리버설 진입 사전 차단 (세션·심볼). 근거: 247거래 반사실 백테스트 2026-07-22.

        - CL 이격페이드 정지(REVERSAL_EXT_FADE_ENABLED=False): CL은 BB패턴 제외라 이격
          페이드가 유일 진입경로 → 이 플래그가 CL 리버설 전체를 끔. 라이브 −171, 백테 미재현.
        - ASIA/야간 세션(17:00~02:59 ET) 차단: 그 세션 홀로 −382(PF0.53).
        방향(LONG-only)은 신호 확정 후 별도 차단.
        """
        bb_assets = getattr(CONFIG, "REVERSAL_BB_ASSETS", ("MNQ", "GC"))
        # BB패턴 비대상(=CL 등)은 이격페이드로만 진입 → 이격페이드 꺼지면 진입불가
        if symbol not in bb_assets and not getattr(CONFIG, "REVERSAL_EXT_FADE_ENABLED", True):
            return True
        if getattr(CONFIG, "REVERSAL_BLOCK_ASIA", True) and now_et is not None:
            try:
                h = now_et.hour
                s = getattr(CONFIG, "REVERSAL_ASIA_START_ET", 17)
                e = getattr(CONFIG, "REVERSAL_ASIA_END_ET", 3)
                if h >= s or h < e:   # 좋은세션 = e~(s-1)시 (기본 03~16 ET)
                    return True
            except Exception:
                pass
        return False

    async def reversal_check_entry(self, asset: AssetSpec):
        """
        메인 analyze 사이클에서 호출. 5분봉 패턴이 닫혔으면 즉시 진입.

        ★ AI 전략과 완전 독립 — 다음 모든 상태에 영향 받지 않음:
          - DrawdownBreaker (AI 일일 손실 한도 도달, -$200 등)
          - Daily plan DEPLETED/STALE 상태
          - Trend filter (CL ±3% 일일 변동률 차단)
          - Correlation coherence 게이트
          - Rumor mode / news blackout
          - Trades_today / stopouts_today 한도 (AI PositionManager 별개 인스턴스)
        AI 측 어떤 사고로 거래가 막혀도 reversal은 정상 작동. 반대도 동일.
        """
        rpos = self.reversal_positions.get(asset.symbol)
        # 일일 리셋 (날짜 바뀌면 trades_today 등 0으로)
        try:
            ms = self.calendar.get_market_state()
            self.reversal_positions.reset_daily(asset.symbol, ms.now_et.date())
        except Exception:
            pass
        if rpos.is_active():
            return  # 이미 포지션 있음 → 새 진입 안 함

        # ── 근거기반 리버설 게이트 (2026-07-22, project_reversal_session_fix_0722) ──
        # 세션(ASIA 야간)·심볼(CL 이격페이드 정지)은 신호 감지 전에 차단 → 불필요 연산 방지.
        # 방향(LONG-only)은 신호 확정 후 아래에서 차단. 근거: 247거래 반사실 백테스트.
        try:
            _now_et = self.calendar.get_market_state().now_et
        except Exception:
            _now_et = None
        if self._reversal_blocked_presignal(asset.symbol, _now_et):
            return

        df_5m = await asyncio.to_thread(
            self.ig.get_history_5m, asset.yahoo_ticker, 30)
        if df_5m is None or len(df_5m) < 21:
            return

        # 닫힌 5분봉 close 시리즈 캐시 (모니터 루프 BB live 계산용)
        self._reversal_5m_closes[asset.symbol] = df_5m["Close"].iloc[:-1].copy()

        # BB패턴 리버설은 검증된 자산만(config.REVERSAL_BB_ASSETS). CL은 −EV라 제외 →
        # 아래 detect_extension_fade(dev 이격 페이드)로만 진입. (diag_two 2026-07-11)
        if asset.symbol in getattr(CONFIG, "REVERSAL_BB_ASSETS", ("MNQ", "GC")):
            verdict: DetectVerdict = self.reversal_detector.detect(asset.symbol, df_5m)
        else:
            verdict = DetectVerdict(False, "bb_disabled_for_asset",
                                    f"{asset.symbol} BB-pattern off → ext-fade only")

        # verdict jsonl 로깅 — 새 봉에 대해서만 1회 (같은 봉 'duplicate' 결과는 안 남김).
        # 이 파일이 사용자가 "신호가 안 떴는지 / 가드에서 잘렸는지" 사후 추적하는 단일 소스.
        try:
            if verdict.bar_ts and self._reversal_logged_bar_ts.get(asset.symbol) != verdict.bar_ts:
                self._reversal_logged_bar_ts[asset.symbol] = verdict.bar_ts
                self._log_reversal_verdict(asset.symbol, verdict)
        except Exception as e:
            logger.debug("verdict log failed: %s", e)

        setup_tag = "REVERSAL"
        if verdict.fired and verdict.signal is not None:
            signal = verdict.signal
        else:
            # CL 전용 극단 EMA13 이격 페이드 (별도 엣지, scratch_fade_strategy_backtest 검증).
            # BB 패턴이 안 떴을 때만 시도 — reversal 포지션/갭캡 청산 인프라 재사용.
            ext_sig = detect_extension_fade(asset.symbol, df_5m)
            if ext_sig is None:
                return
            signal = ext_sig
            setup_tag = "REV_EXTFADE"
            logger.info("REV ext-fade %s %s tp=%.4f sl_cap=%.4f",
                        asset.symbol, ext_sig.direction,
                        ext_sig.tp_distance, ext_sig.sl_cap_distance)

        # ── 방향 게이트: LONG-only (SHORT는 전 심볼 −EV, PF0.66. 2026-07-22) ──
        if signal.direction == "SHORT" and getattr(CONFIG, "REVERSAL_LONG_ONLY", True):
            logger.info("REV %s SHORT gated (REVERSAL_LONG_ONLY)", asset.symbol)
            return

        # ── HTF(30분봉) 상방과확장 필터 (2026-07-28) — LONG만 대상 ──
        # 30분봉이 이미 위로 뻗은 상태(dev≥0.5 또는 pctB≥0.8)에서 5분 눌림 LONG은 PF0.42 적자.
        # 30분봉 조회 실패시 fail-open(허용) — 안전게이트가 아니라 증강필터라 base 엣지 보존 우선.
        if (signal.direction == "LONG"
                and getattr(CONFIG, "REVERSAL_HTF_STRETCH_BLOCK", True)):
            try:
                df_30m = await asyncio.to_thread(
                    self.ig.get_history_30m, asset.yahoo_ticker, 60)
                blocked, hdev, hpctb = htf_upside_stretched(
                    df_30m,
                    dev_th=getattr(CONFIG, "REVERSAL_HTF_DEV_TH", 0.5),
                    pctb_th=getattr(CONFIG, "REVERSAL_HTF_PCTB_TH", 0.8))
                if blocked:
                    logger.info("REV %s LONG gated (HTF stretch: dev=%.2f pctB=%.2f)",
                                asset.symbol, hdev if hdev is not None else float("nan"),
                                hpctb if hpctb is not None else float("nan"))
                    return
            except Exception as e:
                logger.debug("HTF stretch check failed %s (fail-open): %s",
                             asset.symbol, e)

        # 진입가: 신호 감지 직후 IG mid-price (없으면 yahoo)
        cur_price = await asyncio.to_thread(self.ig.get_mid_price, asset.yahoo_ticker)
        if not cur_price or cur_price <= 0:
            q = self.yahoo.get_latest_quote(asset.yahoo_ticker)
            cur_price = q.get("price") if q else None
        if not cur_price or cur_price <= 0:
            logger.warning("Reversal entry abort %s: no price", asset.symbol)
            return

        # HITL: 리버설(룰 기반) 진입도 사람 승인 없이는 열지 않는다.
        approval = await self._approve_entry(
            asset, signal.direction, cur_price, signal.sl_cap_distance,
            signal.sl_cap_distance, 1.0, 0.0,
            f"5m reversal ({setup_tag}) tp_d={signal.tp_distance:.3f}", "REVERSAL")
        if not approval.approved:
            logger.info("REV %s %s 미승인: %s", asset.symbol, signal.direction,
                        approval.summary)
            return

        # 포지션 오픈 (open_position 재사용 — risk_points / hard_sl는 reversal 의미로 매핑)
        # risk_points = tp_distance (1R = TP까지), hard_sl_points = sl_cap_distance
        # target_r = 1.0 (TP가 1R로 정의됨)
        rpos.state = "IN_LONG" if signal.direction == "LONG" else "IN_SHORT"
        rpos.entry = cur_price
        rpos.high_water = cur_price
        rpos.low_water = cur_price
        rpos.entry_time = datetime.now(pytz.timezone("US/Eastern")).isoformat()
        rpos.risk_points = signal.tp_distance
        rpos.target_r = 1.0
        rpos.bars = 0
        rpos.this_trade_pnl = 0.0
        rpos.setup = setup_tag
        rpos.trades_today += 1
        rpos.llm_exit_checked = False
        rpos.rev_tp_distance = signal.tp_distance
        rpos.rev_sl_cap = signal.sl_cap_distance
        rpos.rev_mfe = 0.0
        rpos.rev_be_armed = False
        rpos.rev_trigger_ts = signal.trigger_bar.ts.isoformat()
        if signal.direction == "LONG":
            rpos.tp = cur_price + signal.tp_distance
            rpos.soft_sl = cur_price - signal.sl_cap_distance  # 캡 적용 SL (라이브에서 BB로 갱신)
            rpos.hard_sl = cur_price - signal.sl_cap_distance
        else:
            rpos.tp = cur_price - signal.tp_distance
            rpos.soft_sl = cur_price + signal.sl_cap_distance
            rpos.hard_sl = cur_price + signal.sl_cap_distance

        self.reversal_positions._save_to_disk()
        action = f"REV_{signal.direction}"
        tb = signal.trigger_bar
        reason = (f"5m reversal: bar O{tb.open:.2f}/H{tb.high:.2f}/L{tb.low:.2f}/C{tb.close:.2f} "
                  f"BB[{tb.bb_lower:.2f},{tb.bb_upper:.2f}] tp_d={signal.tp_distance:.3f} "
                  f"sl_cap={signal.sl_cap_distance:.3f}")
        logger.info("REV OPEN %s %s @ %.4f | TP:%.4f SL_cap:%.4f",
                    asset.symbol, signal.direction, cur_price, rpos.tp, rpos.soft_sl)
        self._reversal_log(asset, rpos, action, reason, cur_price, 0.0)
        self._push_reversal_position_snapshot(asset, rpos, cur_price,
                                               tb.bb_upper, tb.bb_lower)

        if self.telegram:
            try:
                ms_now = self.calendar.get_market_state()
                await self.telegram.send_reversal_alert(
                    action, asset.symbol, cur_price,
                    tp=rpos.tp, sl=rpos.soft_sl, reason=reason,
                    weekend=ms_now.is_weekend)
            except Exception as e:
                logger.warning("Reversal alert failed: %s", e)

    async def reversal_check_exits(self):
        """
        빠른 모니터 루프(5~10s)에서 호출. mechanical 청산만, AI 호출 없음.
        TP > SL > BE 우선순위.
        """
        for sym, asset in ASSETS.items():
            pos = self.reversal_positions.get(sym)
            if not pos.is_active():
                continue

            # 현재가 (IG 실시간 우선)
            cur = await asyncio.to_thread(self.ig.get_mid_price, asset.yahoo_ticker)
            if not cur or cur <= 0:
                cached = self.ig.get_cached_price(asset.yahoo_ticker, max_age_sec=30)
                if cached:
                    cur = cached
                else:
                    continue

            # BB live 계산 (캐시된 닫힌 5분봉 + 현재가)
            closes = self._reversal_5m_closes.get(sym)
            if closes is None or len(closes) < 19:
                # 캐시가 없으면 새로 받기 (모니터 루프이므로 가끔 발생)
                df_5m = await asyncio.to_thread(
                    self.ig.get_history_5m, asset.yahoo_ticker, 30)
                if df_5m is None or len(df_5m) < 20:
                    continue
                closes = df_5m["Close"].iloc[:-1].copy()
                self._reversal_5m_closes[sym] = closes

            bb_u, _, bb_l = compute_bb_live(closes, cur)

            # MFE 갱신 + BE arm
            direction = "LONG" if pos.is_long() else "SHORT"
            new_mfe, new_be = update_mfe_and_be(
                direction, pos.entry, cur, pos.rev_mfe,
                pos.rev_tp_distance, pos.rev_be_armed)
            pos.rev_mfe = new_mfe
            pos.rev_be_armed = new_be

            # high_water/low_water 갱신 (R 계산용)
            if pos.is_long():
                pos.high_water = max(pos.high_water, cur)
            else:
                pos.low_water = min(pos.low_water, cur)
            if pos.risk_points > 0:
                pos.max_r = max(pos.max_r, new_mfe / pos.risk_points)

            # SL 가격 (라이브 BB + 캡)
            sl_px = effective_sl_price(direction, pos.entry, bb_u, bb_l, pos.rev_sl_cap)
            pos.soft_sl = sl_px  # 표시용 갱신

            # 보유 경과 시간 — BE 청산 최소 보유 시간 검사용
            age_sec = None
            if pos.entry_time:
                try:
                    _et_tz = pytz.timezone("US/Eastern")
                    et = datetime.fromisoformat(pos.entry_time)
                    if et.tzinfo is None:
                        et = _et_tz.localize(et)
                    age_sec = (datetime.now(_et_tz) - et).total_seconds()
                except Exception:
                    age_sec = None

            # 종료 결정 (BE는 age_sec 보호 적용, TP/SL은 무관)
            exit_action = decide_exit(
                direction, pos.entry, pos.tp, sl_px, cur,
                pos.rev_mfe, pos.rev_tp_distance, pos.rev_be_armed,
                age_sec=age_sec)

            if exit_action:
                # SL은 sl_px로 체결가 캡 (갭으로 cur가 한도 너머로 빠져도 손실을
                # 정의된 sl_cap으로 제한 — 리버설 손실의 거의 전부가 이 갭 뚫림이었음).
                exit_px = capped_exit_price(exit_action, cur, sl_px)
                pnl = self.reversal_positions.close_position(
                    asset, pos, exit_px, exit_action,
                    datetime.now(pytz.timezone("US/Eastern")),
                    cooldown_min=0)  # reversal은 쿨다운 없음 (high frequency)
                _cap_note = (f" [capped; live {cur:.4f}]"
                             if exit_action == "EXIT_REV_SL" and abs(exit_px - cur) > 1e-9
                             else "")
                reason_map = {
                    "EXIT_REV_TP": f"TP hit @ {exit_px:.4f} (target {pos.tp:.4f})",
                    "EXIT_REV_SL": f"SL hit @ {exit_px:.4f}{_cap_note} (BB live {bb_l:.4f}/{bb_u:.4f}, cap {pos.rev_sl_cap:.4f})",
                    "EXIT_REV_BE": f"BE exit @ {exit_px:.4f} (mfe {pos.rev_mfe:.4f} ≥ {pos.rev_tp_distance*0.45:.4f})",
                }
                reason = reason_map.get(exit_action, exit_action)
                logger.info("REV CLOSE %s %s @ %.4f | P&L: %.2f",
                            asset.symbol, exit_action, exit_px, pnl)
                self._reversal_log(asset, pos, exit_action, reason, exit_px, pnl)
                if self.telegram:
                    try:
                        ms_now = self.calendar.get_market_state()
                        await self.telegram.send_reversal_alert(
                            exit_action, asset.symbol, exit_px,
                            pnl=pnl, cum_pnl=pos.cum_pnl,
                            trades_today=pos.trades_today, reason=reason,
                            weekend=ms_now.is_weekend)
                    except Exception as e:
                        logger.warning("Reversal exit alert failed: %s", e)
            else:
                # 진행 중 — state 저장 (mfe/be_armed 등 변경 반영) + 대시보드 push
                self.reversal_positions._save_to_disk()
                self._push_reversal_position_snapshot(asset, pos, cur, bb_u, bb_l)
