"""
Rumor & Whipsaw detection — 미확인 전문(轉傳) 속보와 카더라성 가격 위쇼 방어.

A. Citation verification (카더라 탐지):
   "Sky News cites CNN", "per Bloomberg", "Reuters reports" 등 다른 출처를
   인용하는 헤드라인을 찾고, 인용된 출처(CNN/Bloomberg/…)의 피드에서 동일
   토픽이 확인되지 않으면 UNVERIFIED 태그.

B. Whipsaw detection (위쇼 탐지):
   1분 내 >1% 급변 후 5분 내 50%+ 되돌림 = "rumor mode" 15분.
   카더라 whipsaw의 2차·3차 발생을 방어.

두 메커니즘 모두 D(신규 진입 freeze)의 트리거.
"""
import logging
import re
import time as time_module
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger("Rumor")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# A. CITATION / RUMOR DETECTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# 헤드라인에서 "다른 출처 인용" 패턴. 동사·전치사는 case-insensitive(문장 시작
# 대문자 "Per", "According" 포괄), 출처명은 반드시 대문자 시작.
_CITATION_PATTERNS = [
    re.compile(r"\b(?i:cit(?:es|ing|ed))\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)\b"),
    re.compile(r"\b(?i:per)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)\b"),
    re.compile(r"\b(?i:according\s+to)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)\b"),
    re.compile(r"\b([A-Z][A-Za-z]+)\s+(?i:reports)\b"),
    re.compile(r"\b(?i:told|tells)\s+([A-Z][A-Za-z]+)\b"),
    # 후행 어트리뷰션: "...Vance heading to talks — CNN"
    re.compile(r"[—\-]\s*([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)\s*$"),
]

# 인용 대상 → 우리 피드의 source ID 매핑. 키는 소문자 첫 단어.
_CITED_SOURCE_ALIASES: Dict[str, List[str]] = {
    "cnn":         ["CNN_GN"],
    "reuters":     ["Reuters_GN"],
    "bloomberg":   ["Bloomberg_GN"],
    "ap":          ["AP_GN"],
    "ft":          ["FT_GN"],
    "wsj":         ["WSJ_Markets"],
    "bbc":         ["BBC_Business"],
    "nyt":         ["NYT_Business"],
    "abc":         ["ABC_GN"],
    "axios":       ["Axios"],
    "politico":    ["Politico"],
    "marketwatch": ["MarketWatch"],
    "cnbc":        ["CNBC"],
    "fed":         ["Fed_Official", "Fed_Press"],
    "federal":     ["Fed_Official", "Fed_Press"],  # "Federal Reserve"
}

# corroboration 체크 시 토픽 추출용 불용어 (인용 동사·접속사·관사)
_TOPIC_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "over",
    "after", "before", "will", "has", "have", "says", "said", "reports",
    "report", "cites", "citing", "cited", "per", "according", "told",
    "tells", "source", "sources", "news", "breaking", "today", "yesterday",
}


def detect_citation(headline: str) -> Optional[str]:
    """헤드라인이 다른 출처를 인용하면 인용 대상의 정규화된 이름(소문자 첫 단어) 반환."""
    for pat in _CITATION_PATTERNS:
        m = pat.search(headline)
        if not m:
            continue
        cited_raw = m.group(1).strip().lower()
        first = cited_raw.split()[0]
        if first in _CITED_SOURCE_ALIASES:
            return first
    return None


def _topic_terms(text: str) -> set:
    """corroboration 체크용 핵심 단어 집합. 후행 어트리뷰션은 제거."""
    stripped = re.sub(r"[—\-]\s*[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?\s*$", "", text)
    words = re.findall(r"[A-Za-z]{4,}", stripped.lower())
    return {w for w in words if w not in _TOPIC_STOPWORDS}


def _item_timestamp_sec(item) -> float:
    ts = getattr(item, "timestamp", None)
    if ts is None:
        return 0.0
    if isinstance(ts, datetime):
        try:
            return ts.timestamp()
        except (ValueError, OSError):
            return 0.0
    try:
        return float(ts)
    except (TypeError, ValueError):
        return 0.0


def _is_corroborated(cited: str, claim_headline: str, all_news: list,
                     max_age_sec: int = 900) -> bool:
    """인용된 출처의 최근 피드에서 동일 토픽(핵심 단어 2개 이상 일치)이 있는가."""
    source_ids = set(_CITED_SOURCE_ALIASES.get(cited, []))
    if not source_ids:
        return False  # 매핑 없으면 검증 불가 → 의심 유지

    claim_terms = _topic_terms(claim_headline)
    if len(claim_terms) < 2:
        # 헤드라인이 너무 짧거나 구체성 부족 — benefit of the doubt
        return True

    now_ts = time_module.time()
    for n in all_news:
        src = getattr(n, "source", "")
        if src not in source_ids:
            continue
        item_ts = _item_timestamp_sec(n)
        if item_ts > 0 and (now_ts - item_ts) > max_age_sec:
            continue
        item_terms = _topic_terms(getattr(n, "headline", ""))
        if len(claim_terms & item_terms) >= 2:
            return True
    return False


def mark_unverified(news_items: list) -> int:
    """
    다른 출처를 인용하지만 해당 출처의 피드에서 확인되지 않은 헤드라인에
    is_unverified=True 설정. 반환: 마킹된 개수.
    """
    marked = 0
    for item in news_items:
        headline = getattr(item, "headline", "")
        cited = detect_citation(headline)
        if cited is None:
            continue
        # 본인이 그 출처인 경우는 자기 보도니까 skip
        own_source = getattr(item, "source", "")
        if own_source in _CITED_SOURCE_ALIASES.get(cited, []):
            continue
        if not _is_corroborated(cited, headline, news_items):
            if not getattr(item, "is_unverified", False):
                item.is_unverified = True
                marked += 1
                logger.warning(
                    "UNVERIFIED: [%s] cites %s w/o corroboration: %s",
                    own_source, cited.upper(), headline[:90],
                )
    return marked


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# B. WHIPSAW DETECTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class WhipsawEvent:
    symbol: str
    started_ts: float
    direction: int          # +1 up-spike then retrace down, -1 down-spike then retrace up
    spike_pct: float
    retrace_ratio: float
    reason: str


class WhipsawDetector:
    """
    Tick 단위 가격을 관찰해서 급변→되돌림 패턴 탐지. 감지 시 해당 symbol을
    'rumor mode'로 전환 (기본 15분). rumor mode 동안은 core가 신규 진입 차단.

    임계값:
      - spike: 1분(`SPIKE_WINDOW_SEC`) 이내 SPIKE_THRESHOLD% 이상 변동
      - retrace: 5분(`RETRACE_WINDOW_SEC`) 이내 spike의 RETRACE_RATIO(50%) 이상 되돌림
    """
    SPIKE_WINDOW_SEC = 60
    RETRACE_WINDOW_SEC = 300
    RETRACE_RATIO = 0.5
    RUMOR_MODE_DURATION_SEC = 900      # 15분
    BUFFER_SEC = 600                    # 10분치 tick 보관

    # 자산별 spike 임계치 (%) — 원유가 지수보다 변동성 커서 더 높게
    _SPIKE_THRESHOLD_PCT = {
        "MNQ": 0.7,
        "CL":  1.5,
    }
    _DEFAULT_SPIKE = 1.0

    def __init__(self):
        self._ticks: Dict[str, deque] = {}
        self._rumor_until: Dict[str, float] = {}
        self._rumor_reason: Dict[str, str] = {}
        self._recent_events: List[WhipsawEvent] = []

    def _spike_threshold(self, symbol: str) -> float:
        return self._SPIKE_THRESHOLD_PCT.get(symbol, self._DEFAULT_SPIKE)

    def record_tick(self, symbol: str, price: float) -> None:
        if not price or price <= 0:
            return
        now = time_module.time()
        buf = self._ticks.setdefault(symbol, deque())
        buf.append((now, price))
        cutoff = now - self.BUFFER_SEC
        while buf and buf[0][0] < cutoff:
            buf.popleft()

        if self.is_in_rumor_mode(symbol):
            return  # 이미 rumor mode면 재탐지 불필요

        self._check_whipsaw(symbol, now, price)

    def _check_whipsaw(self, symbol: str, now: float, current: float) -> None:
        buf = self._ticks.get(symbol)
        if not buf or len(buf) < 3:
            return

        retrace_start = now - self.RETRACE_WINDOW_SEC
        in_window = [(ts, p) for ts, p in buf if ts >= retrace_start]
        if len(in_window) < 3:
            return

        threshold = self._spike_threshold(symbol)
        high_ts, high_px = max(in_window, key=lambda x: x[1])
        low_ts,  low_px  = min(in_window, key=lambda x: x[1])

        # Scenario 1: up-spike then retrace down
        pre_high = [(ts, p) for ts, p in buf
                    if high_ts - self.SPIKE_WINDOW_SEC <= ts < high_ts]
        if pre_high:
            origin_ts, origin_px = min(pre_high, key=lambda x: x[0])
            if origin_px > 0:
                spike_pct = (high_px - origin_px) / origin_px * 100.0
                if spike_pct >= threshold:
                    spike_amt = high_px - origin_px
                    retrace_amt = high_px - current
                    ratio = retrace_amt / spike_amt if spike_amt > 0 else 0.0
                    if ratio >= self.RETRACE_RATIO:
                        self._trigger(symbol, now, +1, spike_pct, ratio,
                                      f"up-spike {spike_pct:.2f}% then retrace {ratio:.0%}")
                        return

        # Scenario 2: down-spike then retrace up
        pre_low = [(ts, p) for ts, p in buf
                   if low_ts - self.SPIKE_WINDOW_SEC <= ts < low_ts]
        if pre_low:
            origin_ts, origin_px = min(pre_low, key=lambda x: x[0])
            if origin_px > 0:
                spike_pct = (origin_px - low_px) / origin_px * 100.0
                if spike_pct >= threshold:
                    spike_amt = origin_px - low_px
                    retrace_amt = current - low_px
                    ratio = retrace_amt / spike_amt if spike_amt > 0 else 0.0
                    if ratio >= self.RETRACE_RATIO:
                        self._trigger(symbol, now, -1, spike_pct, ratio,
                                      f"down-spike {spike_pct:.2f}% then retrace {ratio:.0%}")

    def _trigger(self, symbol: str, now: float, direction: int,
                 spike_pct: float, retrace_ratio: float, reason: str) -> None:
        self._rumor_until[symbol] = now + self.RUMOR_MODE_DURATION_SEC
        self._rumor_reason[symbol] = reason
        event = WhipsawEvent(symbol=symbol, started_ts=now, direction=direction,
                             spike_pct=spike_pct, retrace_ratio=retrace_ratio,
                             reason=reason)
        self._recent_events.append(event)
        if len(self._recent_events) > 20:
            self._recent_events = self._recent_events[-20:]
        logger.warning("WHIPSAW [%s]: %s → rumor mode %dmin",
                       symbol, reason, self.RUMOR_MODE_DURATION_SEC // 60)

    def is_in_rumor_mode(self, symbol: str) -> bool:
        return time_module.time() < self._rumor_until.get(symbol, 0)

    def get_rumor_reason(self, symbol: str) -> str:
        if not self.is_in_rumor_mode(symbol):
            return ""
        remaining = int(self._rumor_until.get(symbol, 0) - time_module.time())
        base = self._rumor_reason.get(symbol, "?")
        return f"{base} ({remaining}s left)"

    def format_for_ai(self, symbol: str) -> str:
        if self.is_in_rumor_mode(symbol):
            return f"rumor_mode:ACTIVE ({self.get_rumor_reason(symbol)})"
        return ""

    def force_trigger(self, symbol: str, reason: str = "manual",
                      duration_sec: Optional[int] = None) -> None:
        """외부 이벤트(UNVERIFIED breaking 등)로 rumor mode 수동 트리거."""
        dur = duration_sec if duration_sec is not None else self.RUMOR_MODE_DURATION_SEC
        now = time_module.time()
        self._rumor_until[symbol] = max(self._rumor_until.get(symbol, 0), now + dur)
        self._rumor_reason[symbol] = reason
        logger.warning("RUMOR MODE [%s] forced by %s (%dmin)", symbol, reason, dur // 60)
