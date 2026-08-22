"""
Central configuration - API keys from environment variables / .env, asset specs, trading parameters.

비밀값(API 키·토큰)은 코드에 하드코딩하지 않는다. 우선순위:
  1) OS 환경변수
  2) 프로젝트 루트의 .env 파일 (git에 올리지 않음 → .gitignore)
.env 양식은 .env.example 참고. 키 교체 시 .env 만 수정(코드 불변).
"""
import logging
import os
from dataclasses import dataclass, field
from datetime import time
from typing import Dict

import pytz

logger = logging.getLogger("config")


def _load_dotenv(path: str) -> None:
    """무의존성 .env 로더. KEY=VALUE 라인을 os.environ에 주입(기존 환경변수 우선)."""
    if not os.path.exists(path):
        return
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:   # 이미 설정된 OS 환경변수가 우선
                    os.environ[key] = val
    except Exception as e:
        logger.warning(".env load failed: %s", e)


# config.py = <root>/engine/config.py → 루트 = 상위의 상위
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_load_dotenv(os.path.join(_ROOT, ".env"))

# ---------------------------------------------------------------------------
# API Keys (환경변수 / .env 에서만 로드. 하드코딩 금지.)
# ---------------------------------------------------------------------------
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

for _name, _val in (("GEMINI_API_KEY", GEMINI_API_KEY),
                    ("TELEGRAM_TOKEN", TELEGRAM_TOKEN)):
    if not _val:
        logger.warning("%s 미설정 — .env 또는 환경변수에 넣으세요 (.env.example 참고)", _name)

TIMEZONE_ET = pytz.timezone("US/Eastern")
TIMEZONE_KST = pytz.timezone("Asia/Seoul")
TIMEZONE_UTC = pytz.utc


# ---------------------------------------------------------------------------
# Asset specification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AssetSpec:
    symbol: str
    tick_size: float
    tick_value: float
    multiplier: int
    yahoo_ticker: str
    proxy_etf: str
    vol_ticker: str
    ig_epic: str
    gex_weight: float = 1.0
    gamma_buffer: float = 0.015
    min_sl_ticks: int = 10
    max_sl_ticks: int = 30


ASSETS: Dict[str, AssetSpec] = {
    "MNQ": AssetSpec(
        symbol="MNQ", tick_size=0.25, tick_value=0.50, multiplier=2,
        yahoo_ticker="NQ=F", proxy_etf="QQQ", vol_ticker="^VXN",
        ig_epic="IX.D.SUNNAS.BMU.IP",
        gex_weight=1.0, gamma_buffer=0.020, min_sl_ticks=40, max_sl_ticks=100,
    ),
    "CL": AssetSpec(
        symbol="CL", tick_size=0.01, tick_value=1.00, multiplier=100,
        yahoo_ticker="CL=F", proxy_etf="USO", vol_ticker="^OVX",
        ig_epic="EN.D.CL.FBMU1.IP",
        gex_weight=0.3, gamma_buffer=0.015, min_sl_ticks=15, max_sl_ticks=40,
    ),
    # Gold spot — IG weekend perpetual CFD (NQ과 같은 SUN 패턴, 롤오버 없음).
    # 사용자 스펙: tick_size=0.10, $1/tick → MGC(10oz) 사이즈에 해당.
    # 1 point = 10 ticks × $1 = $10/point (multiplier=10).
    "GC": AssetSpec(
        symbol="GC", tick_size=0.10, tick_value=1.00, multiplier=10,
        yahoo_ticker="GC=F", proxy_etf="GLD", vol_ticker="^GVZ",
        ig_epic="IX.D.SUNGOLD.BMU.IP",
        gex_weight=0.4, gamma_buffer=0.015, min_sl_ticks=10, max_sl_ticks=40,
    ),
}


# ---------------------------------------------------------------------------
# Trading parameters
# ---------------------------------------------------------------------------
@dataclass
class TradingConfig:
    # Session boundaries
    OPENING_RANGE_MINUTES: int = 20
    MIDDAY_LULL_START: time = time(11, 30)
    MIDDAY_LULL_END: time = time(13, 0)
    NO_NEW_TRADES_AFTER: time = time(15, 45)
    FORCE_EXIT_AFTER: time = time(15, 55)

    # Risk limits — 하드 안전장치만 (AI가 거래 빈도를 판단)
    MAX_TRADES_PER_DAY: int = 8         # 넉넉하게. AI가 알아서 줄임
    MAX_STOP_OUTS_PER_DAY: int = 3      # 3번 연속 틀리면 멈춤
    COOLDOWN_AFTER_STOP_MIN: int = 15   # 손절 후 15분 냉각 (AI 머리 식히기)
    COOLDOWN_AFTER_TP_MIN: int = 5      # 익절 후 5분
    TIME_STOP_BARS: int = 120           # 2시간 보유 허용 (추세 충분히 먹기)
    PREP_CONFIRM_LOOPS: int = 6

    # Entry thresholds
    TREND_ADX_MIN: float = 18.0
    MEAN_REVERSION_ADX_MAX: float = 20.0

    # Target R-multiples — AI가 tp_r을 동적으로 조정하므로 기본값만
    BREAK_EVEN_TRIGGER_R: float = 1.0   # 1R에서 본전 스탑
    TRAIL_TRIGGER_R: float = 1.5        # 1.5R에서 이익 보전
    TREND_TARGET_R: float = 2.0         # 기본 2:1 (AI가 tp_r로 조정)
    ORB_TARGET_R: float = 2.5           # 개장 돌파
    MEAN_REVERSION_TARGET_R: float = 1.5 # 역추세
    TIME_STOP_MIN_R: float = 0.3        # 2시간 보유 후 최소 0.3R

    # Technical indicator params
    BB_LENGTH: int = 20
    BB_STD: float = 2.0
    MFI_PERIOD: int = 14
    MFI_OVERBOUGHT: float = 75.0
    MFI_OVERSOLD: float = 25.0
    MFI_MOMENTUM_UP: float = 60.0
    MFI_MOMENTUM_DOWN: float = 40.0
    RISK_FREE_RATE: float = 0.045

    # Scan intervals (seconds)
    SCAN_INTERVAL_ACTIVE: int = 15
    SCAN_INTERVAL_IDLE: int = 30
    SCAN_INTERVAL_CLOSED: int = 300

    # News event buffer (minutes before/after high-impact events)
    NEWS_BLACKOUT_BEFORE_MIN: int = 5
    NEWS_BLACKOUT_AFTER_MIN: int = 3

    # Confidence thresholds — 높은 확신만 거래
    MIN_SIGNAL_CONFIDENCE: float = 0.75   # 0.65→0.75: 75% 이상만 진입
    HIGH_CONFIDENCE_THRESHOLD: float = 0.90

    # Safeguards
    MAX_DAILY_LOSS_USD: float = -200.0       # 일일 최대 손실 (circuit breaker)

    # 트레이드당 동적 리스크 캡 (2026-06-13 손실 진단 후 추가).
    # 한 트레이드의 하드SL $리스크 = (남은 일일 손실예산) × PER_TRADE_RISK_FRACTION.
    # 예) 일일예산 $200, 현재 −$120 → 남은 $80 × 0.25 = $20 캡. 잃을수록 캡 축소 →
    # 일일 한도를 한 번에 관통할 만큼 큰 스탑을 구조적으로 차단. 이익 시엔 MAX로 상한.
    # 캡이 자산 최소스탑($)보다 작아지면 신규 진입 자체 차단(브레이커 강화 효과).
    PER_TRADE_RISK_FRACTION: float = 0.25
    MAX_TRADE_RISK_USD: float = 60.0         # 이익일에도 단일 트레이드 $리스크 상한

    # 손절 후 동일 방향 재진입 차단 (휩소 페어 방지).
    # 6/8 LONG −57→−99, 6/11 SHORT −94→−120: 큰 손절 직후 같은 방향 재진입이
    # 또 손절되는 패턴. 손절 후 이 시간 동안 같은 자산·같은 방향 진입 금지(반대는 허용).
    STOP_REENTRY_BLOCK_MIN: int = 30

    # 진입 타이밍 게이트 (2026-06-13 봉데이터 백테스트).
    # "AI가 진입하래서 들어갔는데 5분 내 −$100" = (1) 추세 역행 칼받기 or (2) 변동성 버스트
    # 한가운데 진입. 두 코호트가 손실의 거의 전부(역행 −612/승28%, 고변동 −609/승31%).
    # ENTRY_VOL_RATIO_MAX: 현재 5m ATR이 롤링중앙값의 이 배수를 넘으면 진입 freeze.
    # ENTRY_ADVERSE_MOM_ATR: 직전 15분이 진입 반대로 이 ATR배수 이상 움직였으면 차단.
    ENTRY_VOL_RATIO_MAX: float = 1.5
    ENTRY_ADVERSE_MOM_ATR: float = 0.6

    # 횡보(무추세) 차단 — gate D 확장 (2026-06-17 실거래 백테스트).
    # 손실은 강추세장이 아니라 "추세 구조가 없는 횡보장"에 집중(70 AI거래 중 무추세 37건 −808,
    # 강추세 33건 +229). 방향 무관: EMA가 한 방향으로 정렬+최소 기울기여야 진입 허용.
    # (역추세 되돌림 진입도 추세 구조만 있으면 보존 — 차단 대상은 chop뿐.)
    # 백테스트: 이 게이트 적용 시 남김 −578 → +88(승률 49%). 강추세 흑자(+187 되돌림 포함) 보존.
    ENTRY_MIN_TREND_SLOPE: float = 0.15   # |EMA13 15분 기울기/ATR| 하한. 미만이면 횡보로 차단
    # 강추세 임계 — 이 이상이면 vol/역행 게이트 면제(추세가 고변동·되돌림을 정당화).
    # chop 우선 설계(2026-06-17): chop은 항상 차단, vol/역행은 강추세 아닐 때만 적용.
    # 백테스트: 남김 37/70 +112(승49%) — chop단독(+88)·3게이트전체(+87)보다 우수, 큰블로업 7/11 차단.
    ENTRY_STRONG_TREND_SLOPE: float = 0.40
    DATA_STALE_ENTRY_SEC: float = 60.0       # 이 이상 지연 시 신규 진입 금지
    DATA_STALE_EXIT_SEC: float = 120.0       # 이 이상 지연 시 긴급 청산
    HEALTH_REPORT_INTERVAL_SEC: int = 3600   # 본장(NYSE CORE) 텔레그램 상태 보고 주기 (1시간)
    HEALTH_REPORT_OFF_INTERVAL_SEC: int = 10800  # 본장 외(프리·애프터·야간·주말) 보고 주기 (3시간) — 알람과 구분

    # ── 정량 엣지모델(engine/quant) 단계별 플래그 (2026-06-22) ──
    # Phase A SHADOW: edge_engine.evaluate를 **거래 없이** 병렬 실행, ShadowTracker
    #   (#EDGE 태그)로 AI 판정과 나란히 +30분 결과 기록(head-to-head A/B). #EDGE는
    #   별도 버킷이라 AI 캘리브레이션 오염 없음. → shadow 표본 누적용.
    # Phase B PAPER: 격리 PositionManager(position_state_edge.json)로 **가상** 페이퍼
    #   트레이딩. 규칙기반(OU)은 1계약, prob_model 학습되면 Kelly 사이즈. 실주문 없음
    #   (이 시스템 자체가 가상 P&L 기반 — 사용자가 신호 보고 수동매매). 라이브 AI/리버설
    #   포지션과 완전 격리. trade_history_edge.json에 페이퍼 성적 기록 → AI와 PnL 비교.
    # Phase C(게이트 반전: edge가 트리거, AI 강등)는 검증된 prob_model이 있어야 켬 —
    #   현재 표본 부족으로 미활성(코드 미구현, 의도적).
    EDGE_SHADOW_ENABLED: bool = True
    EDGE_PAPER_ENABLED: bool = True
    EDGE_PAPER_MAX_TRADES_PER_DAY: int = 15   # 페이퍼 폭주 방지 가드(자산별)
    EDGE_MAX_HOLD_BARS: int = 10              # 페이퍼 시간손절(봉, 5m → 50분). labeler max_hold와 정합

    # KRV(Kalman 동적-β 상대가치) Phase A SHADOW (2026-06-23, ultracode 검증·구현).
    # Gold-DXY 페어를 xasset_5m 아카이브에서 읽어 매 5분 최신 signal을 relval_verdicts.jsonl에
    # 기록(거래 0). 데이터 누적용. 본검증(harness DSR)은 충분히 쌓인 뒤. 기본 활성.
    RELVAL_SHADOW_ENABLED: bool = True

    # CBOE 옵션 IV/GEX 아카이빙 (2026-06-23 데이터축 확장). 무료·무로그인·15분지연.
    # QQQ/USO/GLD 프록시 옵션의 0DTE~30DTE ATM IV term + 감마노출(제로감마/감마월)을
    # memory_store/cboe_iv_gex.jsonl에 주기 저장 → VRP(지평정합) + GEX/감마월 시계열 축적.
    # 라이브 매매 무영향(분석/검증 데이터). 기본 활성.
    CBOE_ARCHIVE_ENABLED: bool = True
    # 정보성 변동성 레짐 알림(VIX 텀구조 콘탱고↔백워데이션 전환·VIX1D 스파이크). 거래신호 아님(맥락).
    VOL_REGIME_ALERT_ENABLED: bool = True

    # OU 페이드(edge_engine)를 적용할 자산 — 검증된 곳만. MNQ는 페이드 −EV(study_edge_trend_gate
    # 2026-06-23: avg_r−0.13/PF0.71)라 제외. CL은 +EV(메모리 0618 CL전용 페이드), GC는 잠정(저표본).
    # 사용자 관찰(강한 추세 중 MNQ LONG 페이드 반복손실) 교정의 핵심 게이트.
    EDGE_FADE_ASSETS: tuple = ("CL", "GC")

    # BB(20,2.5σ) 패턴 리버설을 적용할 자산 — 검증된 곳만.
    # diag_two 2026-07-11 + 실거래이력: MNQ(06-18후 +173)/GC(+54)는 유효, CL은 전 구간 −EV
    # (−65/−31/−75). CL의 검증된 엣지는 dev 이격 페이드뿐(edge_engine + ext_fade가 담당)이라
    # CL BB패턴은 중복+손실 → 제외. CL은 detect_extension_fade(dev≥2.3)로만 진입.
    REVERSAL_BB_ASSETS: tuple = ("MNQ", "GC")

    # ── 근거기반 리버설 세션/방향 게이트 (2026-07-22, 247거래 반사실 백테스트) ──
    # 실거래 247건: baseline −276(PF0.88, 승률37%). 아래 세 필터 결합 →
    # +464(PF1.92, 승률51%), 5·6·7월 각 흑자(PF>1.7), 시계열 MDD −68.
    #   REVERSAL_BLOCK_ASIA: ASIA/야간(17:00~02:59 ET) 진입차단. 그 세션 홀로 −382
    #       (PF0.53). 얇은 유동성서 평균회귀가 밟힘. 나머지 두 세션(LON/NY) 합 +107(둘 다 PF>1).
    #   REVERSAL_LONG_ONLY: SHORT 진입차단. 좋은 세션(LON+NY) 안에서도 SHORT −284
    #       (PF0.66) vs LONG +390(PF1.54). MNQ/CL/GC 전부 SHORT<LONG (상방드리프트 역행).
    #   REVERSAL_EXT_FADE_ENABLED=False: CL 이격페이드 정지. 매월·매세션 적자(총 −171,
    #       7월 악화 −78). 백테 엣지(PF1.4~1.8)가 라이브서 재현 실패 → 원인규명 전까지 정지.
    # 셋 다 플래그로 즉시 원복 가능. 근거·수치: project_reversal_session_fix_0722 메모리.
    REVERSAL_BLOCK_ASIA: bool = True
    REVERSAL_ASIA_START_ET: int = 17   # 이 시각 이후 차단 (17,18..23시)
    REVERSAL_ASIA_END_ET: int = 3      # 이 시각 이전 차단 (0,1,2시). 즉 좋은세션=03~16시 ET
    REVERSAL_LONG_ONLY: bool = True
    REVERSAL_EXT_FADE_ENABLED: bool = False   # CL 이격페이드 정지 (라이브 −171, 백테 미재현)

    # ── HTF(30분봉) 상방과확장 필터 (2026-07-28, htf_analyze 검증) ──
    # 5분봉 LONG 리버설 진입 시, 30분봉이 이미 상방으로 뻗어 있으면(dev≥0.5 또는 pctB≥0.8)
    # 스킵. 실거래 LIVE-LONG 셋에서 이 상태 진입만 PF0.42 적자 → 제거 시 셋 PF1.90→2.31
    # (+$470→+$536), 월별 전부 PF>2.2, MNQ2.17/GC3.44. 30분봉 조회 실패시 fail-open(허용).
    # ig_bars_5m 아카이브 리샘플 30분봉 250거래 조건부 분석. project_htf_stretch_filter_0728.
    REVERSAL_HTF_STRETCH_BLOCK: bool = True
    REVERSAL_HTF_DEV_TH: float = 0.5      # 30m (close-EMA13)/ATR14 상한
    REVERSAL_HTF_PCTB_TH: float = 0.8     # 30m BB(20,2.0) %B 상한

    # Phase 4: EXIT_AI 쿨다운 — 진입 후 이 시간 내에는 AI 자진 청산 금지.
    # 예외: 기계적 TP/SL, DANGER(is_crashing/is_soaring), 데이터 stale emergency.
    # 기존 EXIT_AI 중위값 5.5분, 최소 42초 → 분 단위 번복으로 churn. 8분 쿨다운은
    # "맥락이 바뀌었다"고 AI가 주장하기 위해 최소 요구되는 관찰 시간.
    EXIT_AI_COOLDOWN_MIN: int = 8


CONFIG = TradingConfig()
