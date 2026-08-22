"""
Real-time news & economic calendar feed — Bloomberg-speed targeting.

Speed tiers:
  Tier A (실시간, <1min): Finnhub WebSocket, SEC EDGAR
  Tier B (준실시간, 1-3min): ApeWisdom, StockTwits individual
  Tier C (백업, 5-15min): RSS feeds (MarketWatch, CNBC)

Economic calendar: Forex Factory (free JSON)
Sentiment: CNN Fear & Greed, VIX
"""
import asyncio
import json
import logging
import os
import re
import threading
import time as time_module
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional, Tuple

import aiohttp

logger = logging.getLogger("News")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DATA CLASSES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class NewsItem:
    headline: str
    source: str
    timestamp: datetime
    impact: str      # HIGH, MEDIUM, LOW (categorical — AI 의사결정용)
    sentiment: str   # BULLISH, BEARISH, NEUTRAL
    category: str    # FED, EARNINGS, GEOPOLITICAL, ECONOMIC, OIL, MARKET
    summary: str = ""  # 본문 첫 1-2문장 (있으면)
    url: str = ""
    is_breaking: bool = False
    impact_score: float = 0.0   # 0-100 정량 점수 (UI 정렬·표시용)
    # 헤드라인이 다른 출처(CNN/Reuters 등)를 인용하지만 인용된 출처의 피드에서
    # 동일 토픽이 확인되지 않은 경우 True. 진짜 뉴스든 카더라든 확인 전엔
    # 시장 대응이 위쇼로 번질 수 있어 신규 진입을 freeze하는 트리거.
    is_unverified: bool = False


@dataclass
class EconomicEvent:
    name: str
    timestamp: datetime
    impact: str
    currency: str
    actual: Optional[str] = None
    forecast: Optional[str] = None
    previous: Optional[str] = None


@dataclass
class MarketSentiment:
    fear_greed_value: Optional[float] = None
    fear_greed_label: Optional[str] = None
    vix: Optional[float] = None
    vix_change_pct: Optional[float] = None
    timestamp: Optional[float] = None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# KEYWORD CLASSIFICATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

HIGH_IMPACT = [
    "fed", "fomc", "powell", "rate cut", "rate hike", "interest rate",
    "cpi", "inflation", "ppi", "pce", "nonfarm", "payroll", "unemployment",
    "gdp", "recession", "tariff", "trade war", "sanctions",
    "crash", "circuit breaker", "flash crash",
    "nvidia", "apple", "microsoft", "amazon", "google", "meta", "tesla",
    "earnings beat", "earnings miss", "guidance cut",
    "opec", "oil production", "crude inventory",
    "china", "taiwan", "iran", "war", "invasion", "missile",
    "bank failure", "default", "credit crisis",
]

# sentiment 어휘/분류는 finance_lexicon으로 분리(LM 스타일 큐레이션 + negation).
from engine.data.finance_lexicon import classify_sentiment as _lex_classify


def _classify_impact(text: str) -> str:
    t = text.lower()
    hits = sum(1 for kw in HIGH_IMPACT if kw in t)
    return "HIGH" if hits >= 2 else "MEDIUM" if hits >= 1 else "LOW"


def _classify_sentiment(text: str) -> str:
    """LM 스타일 금융 사전 + negation 기반 분류(finance_lexicon)."""
    return _lex_classify(text)


def _headline_key(text: str) -> str:
    """헤드라인 정규화 해시 (LLM 재분류 캐시 키)."""
    import hashlib
    return hashlib.md5((text or "").strip().lower().encode("utf-8")).hexdigest()[:16]


def _classify_category(text: str) -> str:
    t = text.lower()
    # OIL 먼저 — "Iran war oil prices" 같은 헤드라인이 GEOPOLITICAL로 잘못 빠지는 것 방지.
    # 오일/원유 자체가 직접 CL 선물을 움직이는 요인이므로 우선.
    if any(kw in t for kw in ["opec", "crude", "oil", "petroleum", "barrel",
                               "refinery", "pipeline", "gasoline"]):
        return "OIL"
    if any(kw in t for kw in ["fed", "fomc", "powell", "rate", "monetary"]): return "FED"
    if any(kw in t for kw in ["cpi", "ppi", "gdp", "payroll", "unemployment", "pce"]): return "ECONOMIC"
    if any(kw in t for kw in ["earnings", "revenue", "eps", "guidance"]): return "EARNINGS"
    if any(kw in t for kw in ["war", "invasion", "missile", "sanction", "tariff"]): return "GEOPOLITICAL"
    return "MARKET"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MARKET-IMPACT SCORING (0-100)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 단순 키워드 카운트(기존 _classify_impact)는 "Trump announces tariffs"와
# "stock market rally" 차이를 못 잡음. 아래는 과거 시장-이동 이벤트를 토대로
# 4-tier 가중 + 출처 신뢰도 × 최신성 × 속보 보너스로 0-100을 산출.

# Tier 1: 단독으로 시장을 움직임 (40pt)
_SCORE_T1 = [
    "rate cut", "rate hike", "fomc decision", "fomc statement",
    "powell testimony", "powell press conference",
    "circuit breaker", "flash crash", "bank failure",
    "emergency meeting", "emergency rate", "default", "bond default",
    "quantitative easing", "quantitative tightening",
]
# Tier 2: 맥락과 함께 의미 있음 (22pt)
_SCORE_T2 = [
    "cpi", "ppi", "pce", "nonfarm", "payroll", "unemployment", "gdp",
    "fed", "fomc", "powell", "treasury yield", "yield curve",
    "tariff", "sanction", "trade war", "embargo",
    "war", "invasion", "ceasefire", "missile", "strike",
    "opec", "crude inventory", "oil production", "output cut",
    "recession", "inflation", "deflation",
    "credit crisis", "liquidity crisis",
]
# Tier 3: 관련·문맥적 (10pt)
_SCORE_T3 = [
    "earnings beat", "earnings miss", "guidance cut", "guidance raise",
    "nvidia", "apple", "microsoft", "tesla", "google", "meta", "amazon",
    "china", "taiwan", "iran", "russia", "ukraine", "israel", "hamas",
    "s&p", "nasdaq", "dow jones",
    "dovish", "hawkish",
    "executive order", "white house",
]
# Tier 4: 약한 신호 (3pt)
_SCORE_T4 = [
    "market", "stocks", "rally", "selloff", "sell-off", "decline", "surge",
    "upgrade", "downgrade", "merger", "acquisition",
    "bull market", "bear market",
]

# 극대화 단어 (15pt)
_SCORE_SUPERLATIVES = [
    "unprecedented", "historic", "record high", "record low",
    "emergency", "crisis", "collapse", "plunge",
    "breaking", "just in", "urgent",
]

# 출처 가중 (신뢰·속도 × 시장영향 기여도)
# 실사용 확인: InvestingLive(ForexLive 후신)가 가장 밀도 높은 시장영향 속보.
# 정치 RSS(The_Hill/Politico/Axios)는 잡음 비율이 높아 대폭 하향.
_SOURCE_WEIGHT = {
    # 실시간 와이어 (Bloomberg 프록시 수준)
    "InvestingLive": 1.45, "InvestingLive_Central": 1.45, "ForexLive_Legacy": 1.35,
    "ZeroHedge": 0.9,
    # 공식 출처 — SEC 8-K는 delay impact라 Fed/경제지표보다 가중치 낮춤
    "Fed_Official": 1.4, "Fed_Press": 1.4, "SEC_EDGAR": 0.75,
    "Finnhub": 1.1,
    # 통신사·메이저지
    "Reuters_GN": 1.2, "Bloomberg_GN": 1.2, "FT_GN": 1.05, "AP_GN": 1.1,
    "WSJ_Markets": 1.1, "CNBC": 1.0, "NYT_Business": 0.95, "MarketWatch": 0.95,
    "BBC_Business": 0.9, "CNN_GN": 0.85, "ABC_GN": 0.8,
    "BreakingWide": 0.95,
    # 정치 속보 (종종 시장 비영향) — 상당수 잡음이라 하향 조정
    "Axios": 0.6, "Politico": 0.55, "The_Hill": 0.5,
    # 소셜
    "ApeWisdom": 0.5,
    "Trump_TruthSocial": 1.1,
}

# 하드 블랙리스트: 시장 뉴스가 절대 아닌 패턴 (새틀·광고성·쇼핑).
# 헤드라인에 포함되면 impact_score와 무관하게 전 드롭.
_NOISE_PATTERNS = [
    # Satire / gossip
    "the onion", "infowars",
    # Advertorials / feature pieces (not news)
    "champions of business", "ft longitude",
    "mapping the market",
    # Shopping / retail promotional
    "amazon deals", "deals to shop", "way day", "prime day",
    "cyber monday", "black friday",
    "mother's day", "valentine's day", "father's day",
    "gift guide", "you can buy", "products you can", "lowest price",
    "sale of the year", "best deals",
    # Lifestyle
    "recipe", "horoscope", "travel products",
    "hair dryer", "coffee maker", "aluminum foil", "composting",
    "useful travel",
]

def _is_noise(headline: str) -> bool:
    hl = headline.lower()
    return any(p in hl for p in _NOISE_PATTERNS)


# ── 자산-관련도 (MNQ / CL / GC) ───────────────────────────
# 각 키워드별 가중치. 대시보드 뉴스 패널에서 "이 뉴스가 어떤 자산에 영향?" 태깅용.
_ASSET_KW_MNQ = {
    # 금리·연준
    "fed": 3, "fomc": 3, "powell": 3, "rate cut": 4, "rate hike": 4,
    "treasury": 2, "yield": 2, "monetary": 2, "bps": 2,
    # 거시지표
    "cpi": 3, "ppi": 2, "pce": 3, "nonfarm": 3, "payroll": 3,
    "unemployment": 2, "gdp": 2, "inflation": 2,
    # 기술주·지수
    "nasdaq": 4, "s&p 500": 3, "s&p": 2, "dow": 2, "russell": 2,
    "tech": 2, "ai": 2, "semiconductor": 3, "chip": 2,
    "nvidia": 4, "apple": 3, "microsoft": 3, "google": 3, "alphabet": 3,
    "meta": 3, "amazon": 3, "tesla": 3, "broadcom": 2, "amd": 2,
    # 시장 구조
    "earnings": 2, "guidance": 2, "buyback": 1, "ipo": 1,
    "circuit breaker": 4, "flash crash": 4,
}
_ASSET_KW_CL = {
    # 석유 직결
    "oil": 4, "crude": 4, "brent": 3, "wti": 3, "petroleum": 3,
    "opec": 4, "barrel": 2, "refinery": 2, "pipeline": 2,
    "inventory": 2, "production cut": 4, "output cut": 4, "output": 2,
    "gasoline": 2, "diesel": 2, "natural gas": 1,
    # 지정학 (오일 공급에 직접 영향)
    "iran": 3, "iraq": 2, "saudi": 4, "saudi arabia": 4, "uae": 2, "qatar": 2,
    "russia": 3, "venezuela": 2, "libya": 2, "nigeria": 2,
    "middle east": 3, "persian gulf": 3, "strait of hormuz": 4,
    "israel": 2, "hamas": 2, "hezbollah": 2, "yemen": 2, "houthi": 3,
    # 수급·제재
    "embargo": 3, "sanction": 2, "tanker": 2, "shipping": 1,
    "ceasefire": 2, "war": 2, "missile": 2,
}
_ASSET_KW_GC = {
    # 금 직결
    "gold": 5, "bullion": 4, "xau": 4, "precious metal": 3, "precious metals": 3,
    # 실질금리 / 연준 (금 가격의 1차 드라이버)
    "real yield": 4, "real rate": 3, "fed cut": 4, "rate cut": 3, "rate hike": 3,
    "fomc": 2, "powell": 2,
    # 달러 (역상관 ~-0.8)
    "dollar": 3, "dxy": 3, "usd": 2, "strong dollar": 4, "weak dollar": 4,
    "dollar index": 3,
    # 안전자산 선호
    "safe haven": 4, "flight to safety": 4, "risk-off": 3, "risk off": 3,
    "haven demand": 3,
    # 인플레이션 헤지
    "inflation": 3, "inflation expectations": 4, "breakeven": 3, "cpi": 2, "pce": 2,
    # 중앙은행 보유고
    "central bank": 3, "reserve": 2, "pboc": 3, "people's bank": 2,
    "gold reserve": 4, "reserve accumulation": 3,
    # 지정학 (안전자산 수요)
    "geopolitical": 3, "war": 2, "ceasefire": 2, "conflict": 2,
}

def _asset_relevance(headline: str, summary: str) -> Dict[str, int]:
    text = f"{headline} {summary}".lower()
    rel = {}
    for kw, w in _ASSET_KW_MNQ.items():
        if kw in text: rel["MNQ"] = rel.get("MNQ", 0) + w
    for kw, w in _ASSET_KW_CL.items():
        if kw in text: rel["CL"] = rel.get("CL", 0) + w
    for kw, w in _ASSET_KW_GC.items():
        if kw in text: rel["GC"] = rel.get("GC", 0) + w
    return {"MNQ": rel.get("MNQ", 0), "CL": rel.get("CL", 0), "GC": rel.get("GC", 0)}


def _score_market_impact(headline: str, summary: str, source: str,
                          is_breaking: bool, minutes_ago: Optional[float]) -> float:
    text = f"{headline} {summary}".lower()
    score = 0.0
    score += 40 * sum(1 for k in _SCORE_T1 if k in text)
    score += 22 * sum(1 for k in _SCORE_T2 if k in text)
    score += 10 * sum(1 for k in _SCORE_T3 if k in text)
    score += 3  * sum(1 for k in _SCORE_T4 if k in text)
    score += 15 * sum(1 for k in _SCORE_SUPERLATIVES if k in text)

    # 크기 큐: 퍼센트 변동 ("+1.7%", "-3.2%")
    for m in re.finditer(r"([+-]?\d+(?:\.\d+)?)\s*%", text):
        try:
            score += min(12.0, abs(float(m.group(1))) * 1.5)
        except ValueError:
            pass
    # bps
    if "bps" in text or "basis point" in text:
        score += 10

    # 출처 가중
    score *= _SOURCE_WEIGHT.get(source, 0.85)

    # 최신성 보너스
    if minutes_ago is not None:
        if minutes_ago < 3:    score += 18
        elif minutes_ago < 10: score += 10
        elif minutes_ago < 30: score += 4

    # 속보 태그
    if is_breaking:
        score += 15

    return max(0.0, min(100.0, score))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MAIN NEWS FEED
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class NewsFeed:
    # Tier A+: 속보급 RSS (ForexLive/InvestingLive는 Bloomberg 헤드라인을 1-2분 내 텍스트로 게시)
    # ForexLive는 2024년 investinglive.com으로 리브랜드. 구 도메인도 병행 유지
    # (일부 CDN 경로는 아직 forexlive.com에서 재공급됨).
    FAST_RSS = {
        "InvestingLive":        "https://www.investinglive.com/feed/news",
        "InvestingLive_Central":"https://www.investinglive.com/feed/centralbank",
        "ForexLive_Legacy":     "https://www.forexlive.com/feed/news",
        "ZeroHedge":            "https://feeds.feedburner.com/zerohedge/feed",
    }
    # Tier B: 정치/정책 속보 (Axios, Politico — "카더라"의 원천)
    POLITICAL_RSS = {
        "Axios": "https://api.axios.com/feed/",
        "Politico": "https://rss.politico.com/politics-news.xml",
        "The_Hill": "https://thehill.com/feed/",
    }
    # Tier C: 일반 금융/시장 뉴스 (direct RSS — 가장 빠름)
    # NOTE: CNN 직접 RSS (cnn_topstories/cnn_money)는 2024-08 이후 업데이트
    # 중단(zombie). 2023년 쇼핑 기사들이 계속 돌아와서 유해. 제거.
    # CNN 뉴스는 아래 MAINSTREAM_GN_RSS의 Google News 프록시로 접근.
    SLOW_RSS = {
        "MarketWatch":  "https://feeds.marketwatch.com/marketwatch/topstories/",
        "CNBC":         "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",
        "WSJ_Markets":  "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
        "BBC_Business": "https://feeds.bbci.co.uk/news/business/rss.xml",
        "NYT_Business": "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml",
    }

    # Tier C+: 메인스트림 via Google News (Reuters/AP/Bloomberg는 직접 RSS 중단됨)
    # when:1h 필터로 최근 1시간 헤드라인만. 각 사이트별 site: 쿼리로 출처 고정.
    MAINSTREAM_GN_RSS = {
        "Reuters_GN":   "https://news.google.com/rss/search?q=when:1h+site:reuters.com&hl=en-US&gl=US&ceid=US:en",
        "Bloomberg_GN": "https://news.google.com/rss/search?q=when:1h+site:bloomberg.com&hl=en-US&gl=US&ceid=US:en",
        "AP_GN":        "https://news.google.com/rss/search?q=when:1h+site:apnews.com+(market+OR+fed+OR+economy+OR+tariff+OR+oil+OR+war)&hl=en-US&gl=US&ceid=US:en",
        "ABC_GN":       "https://news.google.com/rss/search?q=when:1h+site:abcnews.go.com+(market+OR+fed+OR+stocks+OR+economy+OR+tariff+OR+oil+OR+war)&hl=en-US&gl=US&ceid=US:en",
        "FT_GN":        "https://news.google.com/rss/search?q=when:1h+site:ft.com&hl=en-US&gl=US&ceid=US:en",
        "CNN_GN":       "https://news.google.com/rss/search?q=when:1h+site:cnn.com+(market+OR+fed+OR+stocks+OR+economy+OR+tariff+OR+oil+OR+war+OR+rate)&hl=en-US&gl=US&ceid=US:en",
        "BreakingWide": "https://news.google.com/rss/search?q=when:30m+(breaking+OR+just+in)+(market+OR+fed+OR+stocks+OR+oil+OR+tariff+OR+rate+OR+inflation+OR+war+OR+ceasefire+OR+sanctions)&hl=en-US&gl=US&ceid=US:en",
    }

    def __init__(self):
        self._news_cache: List[NewsItem] = []
        self._breaking_cache: List[NewsItem] = []
        self._econ_cache: List[EconomicEvent] = []
        self._sentiment_cache = MarketSentiment()
        self._last_news_fetch: float = 0
        self._last_econ_fetch: float = 0

        # 뉴스 새로움(novelty) 추적
        self._known_topics: Dict[str, float] = {}  # topic_key → first_seen timestamp
        self._last_sentiment_fetch: float = 0
        self._last_breaking_hash: str = ""
        # 고임팩트 헤드라인 LLM 재분류 결과 캐시 (headline key → sentiment).
        # 사전 분류를 override. 유니크 헤드라인당 1회만 LLM 호출되게 함.
        self._llm_sentiment: Dict[str, str] = {}
        self._session: Optional[aiohttp.ClientSession] = None

        # 이벤트 모드: 라이브 이벤트 진행 중이면 폴링 주기 단축
        self._event_mode: bool = False
        self._event_mode_until: float = 0
        self._event_mode_name: str = ""
        self._fast_poll_cache_sec: float = 10  # 이벤트 중 ForexLive 10초마다

        # 뉴스 → 실현 변동 학습 루프
        from engine.data.news_learning import NewsLearner
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.learner = NewsLearner(memory_root=os.path.join(_root, "memory_store"))

    # ── 고임팩트 LLM 재분류 (sentiment override) ──────────
    def _apply_llm_overrides(self, items) -> None:
        if not self._llm_sentiment:
            return
        for n in items:
            ov = self._llm_sentiment.get(_headline_key(n.headline))
            if ov:
                n.sentiment = ov

    def high_impact_uncached(self, limit: int = 8):
        """고임팩트(HIGH or score≥60)인데 아직 LLM 검증 안 된 헤드라인 [(key, headline)]."""
        out, seen = [], set()
        for n in self._news_cache:
            if n.impact == "HIGH" or n.impact_score >= 60:
                k = _headline_key(n.headline)
                if k not in self._llm_sentiment and k not in seen:
                    seen.add(k)
                    out.append((k, n.headline))
                    if len(out) >= limit:
                        break
        return out

    def apply_llm_sentiment(self, verdicts: dict) -> None:
        """{key: sentiment} 저장 + 캐시 헤드라인 즉시 반영. 캐시 상한 500."""
        for k, v in verdicts.items():
            if v in ("BULLISH", "BEARISH", "NEUTRAL"):
                self._llm_sentiment[k] = v
        if len(self._llm_sentiment) > 500:
            for k in list(self._llm_sentiment)[:len(self._llm_sentiment) - 500]:
                self._llm_sentiment.pop(k, None)
        self._apply_llm_overrides(self._news_cache)

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=8),
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
            )
        return self._session

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    # ── NEWS TOPICS TRACKING (AI 기반) ──────────────────────
    # 뉴스 토픽 추적은 AI에게 위임. 코드는 저장/전달만 담당.
    # AI가 시간별로 "오늘의 핵심 토픽"을 정리하고,
    # 각 뉴스가 새로운 정보인지 판단하는 것도 AI가 함.

    def get_known_topics(self) -> str:
        """현재까지 AI가 정리한 오늘의 핵심 토픽 목록."""
        return self._known_topics.get("summary", "")

    def set_known_topics(self, summary: str):
        """AI가 정리한 토픽 요약을 저장."""
        self._known_topics["summary"] = summary
        self._known_topics["updated"] = time_module.time()

    # ── TRUMP/TRUTH SOCIAL MONITOR ──────────────────────────

    # 트럼프 트루스소셜 포스트를 가장 빨리 텍스트로 보도하는 소스들
    TRUMP_FEEDS = {
        # Google News 실시간 검색 (트럼프 발언/포스트 보도 1-3분)
        "Trump_Google": "https://news.google.com/rss/search?q=%22trump%22+(%22truth+social%22+OR+%22tariff%22+OR+%22executive+order%22)&hl=en-US&gl=US&ceid=US:en",
        # ForexLive는 이미 FAST_RSS에 포함 — 트럼프 발언을 가장 빨리 보도하는 금융 매체 중 하나
    }

    # 트럼프 관련 시장 영향 키워드
    TRUMP_MARKET_KEYWORDS = [
        "tariff", "trade", "china", "deal", "executive order", "truth social",
        "federal reserve", "powell", "interest rate", "stock market", "nasdaq",
        "oil", "opec", "iran", "israel", "war", "peace", "ceasefire",
        "sanctions", "ban", "tax", "regulation", "crypto", "bitcoin",
    ]

    async def _fetch_trump_posts(self) -> List[NewsItem]:
        """
        트럼프 트루스소셜 포스트를 간접 소스에서 수집.
        직접 API 접근 불가 → 뉴스 매체의 보도를 통해 1-3분 내 캡처.
        """
        items = []
        session = await self._get_session()

        for source, url in self.TRUMP_FEEDS.items():
            try:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        continue
                    text = await resp.text()
                    parsed = self._parse_rss(text, source)

                    now = datetime.now(timezone.utc)
                    for item in parsed:
                        # 30분 이내 + 트럼프 관련만
                        age = (now - item.timestamp).total_seconds()
                        if age > 1800:
                            continue
                        hl = item.headline.lower()
                        if "trump" not in hl:
                            continue
                        # 시장 영향 키워드 체크
                        market_relevant = any(kw in hl for kw in self.TRUMP_MARKET_KEYWORDS)
                        if market_relevant:
                            item.impact = "HIGH"
                            item.is_breaking = age < 300  # 5분 이내면 속보
                            item.category = "GEOPOLITICAL"
                            item.source = "Trump_Monitor"
                            items.append(item)

            except Exception as e:
                logger.debug("Trump feed failed: %s", e)

        if items:
            logger.info("TRUMP MONITOR: %d market-relevant posts detected", len(items))

        return items

    # ── DEEP READ: 중요 뉴스 본문 읽기 ─────────────────────

    # 본문을 읽어야 하는 뉴스 키워드 (제목에 이 키워드가 있으면 URL 따라감)
    DEEP_READ_TRIGGERS = [
        "fed", "fomc", "powell", "williams", "waller", "bowman", "barr",
        "goolsbee", "daly", "kashkari", "bostic", "mester", "cook",
        "rate cut", "rate hike", "dot plot", "minutes",
        "trump", "president", "white house", "tariff", "executive order",
        "opec", "oil production cut", "output",
        "cpi", "ppi", "nonfarm", "gdp",
    ]

    async def _deep_read_article(self, url: str) -> str:
        """
        뉴스 URL의 본문에서 핵심 문장 추출 (최대 300자).
        Fed 발언, 대통령 발표 등 헤드라인만으로는 방향을 알 수 없는 경우 사용.
        """
        if not url:
            return ""
        session = await self._get_session()
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
                if resp.status != 200:
                    return ""
                html = await resp.text()

            # HTML에서 텍스트 추출 (간단한 태그 제거)
            text = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL)
            text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL)
            text = re.sub(r'<[^>]+>', ' ', text)
            text = re.sub(r'\s+', ' ', text).strip()

            # 핵심 문구 추출: 인용부호 안의 발언이 가장 중요
            quotes = re.findall(r'["\u201c]([^"\u201d]{20,200})["\u201d]', text)
            if quotes:
                # 가장 긴 인용구 2개 반환 (보통 핵심 발언)
                quotes.sort(key=len, reverse=True)
                return " | ".join(q.strip()[:120] for q in quotes[:2])

            # 인용구가 없으면 기사 본문 앞부분에서 핵심 추출
            # 보통 기사 첫 2-3문장에 핵심이 있음
            sentences = re.split(r'[.!?]\s', text)
            meaningful = [s.strip() for s in sentences
                          if len(s.strip()) > 40 and len(s.strip()) < 300
                          and not any(skip in s.lower() for skip in
                                      ["cookie", "subscribe", "sign up", "newsletter", "advertisement"])]
            if meaningful:
                return ". ".join(meaningful[:2])[:300]

            return text[:300]
        except Exception:
            return ""

    async def _should_deep_read(self, headline: str) -> bool:
        """이 헤드라인은 본문을 읽어야 하는가?"""
        hl = headline.lower()
        return any(kw in hl for kw in self.DEEP_READ_TRIGGERS)

    async def _enrich_with_deep_read(self, items: List[NewsItem]) -> List[NewsItem]:
        """HIGH impact + deep read 트리거 뉴스만 본문 읽기. 최대 3개."""
        deep_candidates = [
            n for n in items
            if n.url and (n.impact == "HIGH" or n.is_breaking)
            and await self._should_deep_read(n.headline)
            and not n.summary  # 이미 summary 있으면 스킵
        ][:3]  # 토큰 + 속도 절약: 최대 3개만

        for n in deep_candidates:
            content = await self._deep_read_article(n.url)
            if content:
                n.summary = content[:200]
                # summary로 sentiment 재분류 (본문이 방향을 바꿀 수 있음)
                full = f"{n.headline} {n.summary}"
                n.sentiment = _classify_sentiment(full)
                n.impact = _classify_impact(full)
                logger.info("DEEP READ: %s → %s", n.headline[:40], n.summary[:60])

        return items

    # ── TIER A+: FED 전용 소스 ────────────────────────────

    async def _fetch_fed_latest(self) -> List[NewsItem]:
        """연준 공식 사이트에서 최근 발언/의사록 체크."""
        items = []
        session = await self._get_session()
        try:
            # Fed speeches RSS
            url = "https://www.federalreserve.gov/feeds/speeches.xml"
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
                if resp.status != 200:
                    return items
                text = await resp.text()
            try:
                root = ET.fromstring(text)
                now = datetime.now(timezone.utc)
                for item in root.iter("item"):
                    title_el = item.find("title")
                    pub_el = item.find("pubDate")
                    link_el = item.find("link")
                    desc_el = item.find("description")
                    if title_el is None or not title_el.text:
                        continue
                    headline = title_el.text.strip()
                    ts = now
                    if pub_el is not None and pub_el.text:
                        ts = self._parse_date(pub_el.text) or now
                    # 24시간 이내만
                    if (now - ts).total_seconds() > 86400:
                        continue
                    desc = ""
                    if desc_el is not None and desc_el.text:
                        desc = re.sub(r"<[^>]+>", "", desc_el.text).strip()[:200]
                    url_str = link_el.text.strip() if link_el is not None and link_el.text else ""
                    items.append(NewsItem(
                        headline=f"[FED] {headline[:150]}",
                        source="Fed_Official", timestamp=ts,
                        impact="HIGH", sentiment=_classify_sentiment(f"{headline} {desc}"),
                        category="FED", summary=desc, url=url_str,
                        is_breaking=(now - ts).total_seconds() < 3600,
                    ))
            except ET.ParseError:
                pass
        except Exception as e:
            logger.debug("Fed RSS failed: %s", e)
        return items

    # ── EVENT MODE: 라이브 이벤트 시 고속 폴링 ────────────

    def enter_event_mode(self, event_name: str, duration_min: int = 60):
        """라이브 이벤트 시작 → ForexLive 10초 폴링 + AI에게 이벤트 컨텍스트."""
        self._event_mode = True
        self._event_mode_until = time_module.time() + duration_min * 60
        self._event_mode_name = event_name
        logger.info("EVENT MODE ON: %s (duration %dmin)", event_name, duration_min)

    def exit_event_mode(self):
        self._event_mode = False
        self._event_mode_name = ""
        logger.info("EVENT MODE OFF")

    @property
    def is_event_mode(self) -> bool:
        if self._event_mode and time_module.time() > self._event_mode_until:
            self.exit_event_mode()
        return self._event_mode

    @property
    def event_name(self) -> str:
        return self._event_mode_name if self.is_event_mode else ""

    async def check_and_enter_event_mode(self):
        """
        경제 캘린더 + Fed 일정을 보고 라이브 이벤트가 진행 중이면 자동 전환.
        "발표 5분 전 ~ 발표 30분 후"를 이벤트 모드로 간주.
        """
        if self.is_event_mode:
            return  # 이미 이벤트 모드

        events = await self.fetch_economic_calendar()
        now = datetime.now(timezone.utc)

        # 라이브 이벤트 키워드 (기자회견, 발언, 의사록 등)
        LIVE_KEYWORDS = ["speaks", "speech", "press conference", "testimony",
                         "minutes", "statement", "rate decision", "conference"]

        for ev in events:
            if ev.currency != "USD":
                continue
            age_min = (now - ev.timestamp).total_seconds() / 60

            # 5분 전 ~ 30분 후 = 이벤트 진행 중
            if -5 <= age_min <= 30:
                is_live_type = (
                    ev.impact == "HIGH" or
                    any(kw in ev.name.lower() for kw in LIVE_KEYWORDS)
                )
                if is_live_type:
                    remaining = max(5, 30 - int(age_min))
                    self.enter_event_mode(ev.name, remaining)
                    return

    # ── TIER A: FINNHUB REAL-TIME NEWS (실시간) ───────────

    async def _fetch_finnhub_realtime(self) -> List[NewsItem]:
        """Finnhub general news — 무료, 인증 불필요, 실시간에 가까움."""
        items = []
        session = await self._get_session()
        try:
            url = "https://finnhub.io/api/v1/news?category=general&minId=0&token=demo"
            async with session.get(url) as resp:
                if resp.status != 200:
                    return items
                data = await resp.json(content_type=None)
            now = datetime.now(timezone.utc)
            for item in (data or [])[:30]:
                headline = item.get("headline", "")
                ts = item.get("datetime", 0)
                if not headline:
                    continue
                dt = datetime.fromtimestamp(ts, tz=timezone.utc) if ts else now
                # 2시간 이내 뉴스만
                if (now - dt).total_seconds() > 7200:
                    continue
                age_min = (now - dt).total_seconds() / 60
                # 중요 뉴스만 summary 포함 (Fed, 대통령, FOMC 등)
                raw_summary = item.get("summary", "")
                hl_lower = headline.lower()
                is_important = any(kw in hl_lower for kw in self.DEEP_READ_TRIGGERS)
                short_summary = raw_summary[:150].strip() if (raw_summary and is_important) else ""
                full_text = f"{headline} {short_summary}" if short_summary else headline
                items.append(NewsItem(
                    headline=headline[:200], source="Finnhub",
                    timestamp=dt,
                    impact=_classify_impact(full_text),
                    sentiment=_classify_sentiment(full_text),
                    category=_classify_category(full_text),
                    summary=short_summary,
                    url=item.get("url", ""),
                    is_breaking=age_min < 5,
                ))
        except Exception as e:
            logger.debug("Finnhub fetch failed: %s", e)
        return items

    # ── TIER A: SEC EDGAR REAL-TIME FILINGS ───────────────

    async def _fetch_sec_filings(self) -> List[NewsItem]:
        """SEC 최근 공시 — 실시간, 완전 무료."""
        items = []
        session = await self._get_session()
        try:
            url = "https://efts.sec.gov/LATEST/search-index?q=%22form-type%22&dateRange=custom&startdt=today&enddt=today"
            # Simpler: recent filings feed
            url = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&dateb=&owner=include&count=10&search_text=&output=atom"
            async with session.get(url, headers={"User-Agent": "TradingBot research@example.com"}) as resp:
                if resp.status != 200:
                    return items
                text = await resp.text()
            # NQ/CL에 영향을 줄 수 있는 대형주만 필터
            BELLWETHER = {"NVIDIA", "APPLE", "MICROSOFT", "AMAZON", "ALPHABET", "GOOGLE",
                          "META", "TESLA", "BROADCOM", "AMD", "EXXON", "CHEVRON",
                          "CONOCOPHILLIPS", "JPMORGAN", "GOLDMAN", "BERKSHIRE", "NETFLIX",
                          "WALMART", "VISA", "MASTERCARD"}
            # 8-K 중에서도 "실제 시장영향" 이벤트만 breaking 대상 (form-type 8-K는
            # 광범위 — 단순 공시도 포함). 헤드라인에 이런 키워드 없으면 파묻히게.
            MATERIAL_KW = ["earnings", "merger", "acquisition", "ceo", "cfo",
                           "guidance", "resignation", "bankruptcy", "dividend",
                           "spin-off", "spinoff", "buyback", "stock split",
                           "class action", "settlement", "investigation"]
            try:
                root = ET.fromstring(text)
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                for entry in root.findall(".//atom:entry", ns)[:10]:
                    title = entry.find("atom:title", ns)
                    if title is None or not title.text:
                        continue
                    headline = title.text.strip()
                    headline_upper = headline.upper()
                    is_major = any(bw in headline_upper for bw in BELLWETHER)
                    if not is_major:
                        continue
                    # 추가 필터: 단순 form-type 공시는 제외. 중요 이벤트 키워드 매칭 필요.
                    hl_lower = headline.lower()
                    is_material = any(kw in hl_lower for kw in MATERIAL_KW)
                    items.append(NewsItem(
                        headline=f"[SEC 8-K] {headline[:150]}", source="SEC_EDGAR",
                        timestamp=datetime.now(timezone.utc),
                        impact="MEDIUM",           # HIGH → MEDIUM로 강등 (SEC 공시는 일반적으로 delay impact)
                        sentiment="NEUTRAL",
                        category="EARNINGS",
                        # breaking은 material한 이벤트일 때만 — 단순 정기공시는 목록에만
                        is_breaking=is_material,
                    ))
            except ET.ParseError:
                pass
        except Exception as e:
            logger.debug("SEC fetch failed: %s", e)
        return items

    # ── TIER B: APEWISDOM (WSB 센티먼트, 실시간) ──────────

    async def _fetch_apewisdom(self) -> List[NewsItem]:
        """r/wallstreetbets 실시간 트렌딩 종목."""
        items = []
        session = await self._get_session()
        try:
            url = "https://apewisdom.io/api/v1.0/filter/all-stocks/page/1"
            async with session.get(url) as resp:
                if resp.status != 200:
                    return items
                data = await resp.json(content_type=None)
            results = data.get("results", [])[:10]
            top_mentions = []
            for r in results:
                ticker = r.get("ticker", "")
                mentions = r.get("mentions", 0)
                upvotes = r.get("upvotes", 0)
                if mentions > 20:
                    top_mentions.append(f"{ticker}({mentions}mentions)")

            if top_mentions:
                items.append(NewsItem(
                    headline=f"[WSB Trending] {', '.join(top_mentions[:5])}",
                    source="ApeWisdom", timestamp=datetime.now(timezone.utc),
                    impact="MEDIUM", sentiment="NEUTRAL", category="MARKET",
                    is_breaking=False,
                ))
        except Exception as e:
            logger.debug("ApeWisdom fetch failed: %s", e)
        return items

    # ── TIER A+: FAST RSS (ForexLive, ZeroHedge — 1-3분) ─

    async def _fetch_fast_rss(self) -> List[NewsItem]:
        """블룸버그 헤드라인을 가장 빨리 텍스트로 게시하는 사이트들."""
        items = []
        session = await self._get_session()
        now = datetime.now(timezone.utc)
        IL_SOURCES = {"InvestingLive", "InvestingLive_Central", "ForexLive_Legacy"}
        for source, url in self.FAST_RSS.items():
            try:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        logger.warning("fast_rss %s → HTTP %d", source, resp.status)
                        continue
                    text = await resp.text()
                    parsed = self._parse_rss(text, source)
                    if not parsed:
                        logger.warning("fast_rss %s → parsed 0 items (empty or bad XML)", source)
                    for item in parsed:
                        age = (now - item.timestamp).total_seconds()
                        # Fast RSS 5분 이내 = 속보
                        if age < 300:
                            item.is_breaking = True
                        # InvestingLive/ForexLive는 Bloomberg 프록시. 키워드 미매칭이라도
                        # 최소 MEDIUM으로 승격 (get_market_context에서 드랍되지 않도록).
                        if source in IL_SOURCES and age < 1800 and item.impact == "LOW":
                            item.impact = "MEDIUM"
                    items.extend(parsed)
            except Exception as e:
                logger.warning("fast_rss %s failed: %s", source, e)
        return items

    # ── TIER B: POLITICAL RSS (Axios, Politico, The Hill) ──

    async def _fetch_political_rss(self) -> List[NewsItem]:
        """
        정치/정책 속보 — 관세, 행정명령, 외교 등 "카더라"의 원천.
        시장 관련 키워드가 있는 기사만 필터.
        """
        MARKET_POLITICAL_KW = [
            "tariff", "trade", "china", "sanction", "iran", "israel",
            "oil", "fed", "rate", "tax", "regulation", "executive order",
            "stock", "market", "wall street", "treasury", "debt",
            "crypto", "bitcoin", "tech", "antitrust", "merger",
            "war", "ceasefire", "peace", "nato", "ukraine", "russia",
        ]
        items = []
        session = await self._get_session()
        for source, url in self.POLITICAL_RSS.items():
            try:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        continue
                    text = await resp.text()
                    parsed = self._parse_rss(text, source)
                    now = datetime.now(timezone.utc)
                    for item in parsed:
                        age = (now - item.timestamp).total_seconds()
                        if age > 3600:  # 1시간 이내만
                            continue
                        hl = item.headline.lower()
                        if any(kw in hl for kw in MARKET_POLITICAL_KW):
                            if age < 300:
                                item.is_breaking = True
                            items.extend([item])
            except Exception:
                pass
        return items

    # ── TIER C: SLOW RSS (mainstream direct, 5-15분) ──────
    # 메인스트림 (Reuters/CNN/BBC/NYT/WSJ/CNBC/MarketWatch/AP/Bloomberg/ABC).
    # 5분 이내 + HIGH_IMPACT 키워드 매칭 시 is_breaking 태그.

    async def _fetch_slow_rss(self) -> List[NewsItem]:
        session = await self._get_session()
        now = datetime.now(timezone.utc)
        urls = {**self.SLOW_RSS, **self.MAINSTREAM_GN_RSS}

        async def _fetch_one(source: str, url: str) -> List[NewsItem]:
            try:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        return []
                    text = await resp.text()
                    parsed = self._parse_rss(text, source)
                    # 메인스트림 <5분 + impact 키워드 = 속보
                    for item in parsed:
                        age = (now - item.timestamp).total_seconds()
                        if age < 300:
                            hl = item.headline.lower()
                            if item.impact == "HIGH" or any(kw in hl for kw in HIGH_IMPACT):
                                item.is_breaking = True
                    return parsed
            except Exception:
                return []

        results = await asyncio.gather(
            *(_fetch_one(s, u) for s, u in urls.items()),
            return_exceptions=True,
        )
        items: List[NewsItem] = []
        for r in results:
            if isinstance(r, list):
                items.extend(r)
        return items

    def _parse_rss(self, xml_text: str, source: str) -> List[NewsItem]:
        items = []
        # 이전 동작: pubDate 파싱 실패 시 "6시간 전"으로 위조 → max_age 필터가
        # 알아서 거를 거라는 가정. 그런데 max_age=240(4시간)에서는 이 가짜 6시간
        # 짜리가 *살아남아* 풀에 들어가서 영구히 "오래된 뉴스"로 누적됨.
        # 새 동작: pubDate 파싱 실패 시 그 아이템 자체를 드랍.
        try:
            root = ET.fromstring(xml_text)
            for item in root.iter("item"):
                title_el = item.find("title")
                pub_el = item.find("pubDate")
                desc_el = item.find("description")
                if title_el is None or not title_el.text: continue
                headline = title_el.text.strip()
                ts = None
                if pub_el is not None and pub_el.text:
                    ts = self._parse_date(pub_el.text)
                if ts is None:
                    # 날짜 없는 RSS 아이템은 폐기. 포함시키면 stale data 오염.
                    continue
                # 중요 뉴스만 본문 첫 줄 포함 (Fed, 대통령, FOMC 등)
                desc = ""
                hl_lower = headline.lower()
                is_important = any(kw in hl_lower for kw in self.DEEP_READ_TRIGGERS)
                if is_important and desc_el is not None and desc_el.text:
                    desc = re.sub(r"<[^>]+>", "", desc_el.text).strip()[:150]
                full_text = f"{headline} {desc}" if desc else headline
                items.append(NewsItem(
                    headline=headline, source=source, timestamp=ts,
                    impact=_classify_impact(full_text),
                    sentiment=_classify_sentiment(full_text),
                    category=_classify_category(full_text),
                    summary=desc,
                ))
        except ET.ParseError:
            pass
        return items

    def _parse_date(self, s: str) -> Optional[datetime]:
        """RFC 822 (RSS pubDate 표준) 우선, 그 외 ISO 8601도 허용."""
        if not s:
            return None
        s = s.strip()
        # 1순위: email.utils.parsedate_to_datetime — "Wed, 19 Apr 2023 12:44:51 GMT",
        # "Tue, 21 Apr 2026 14:50:55 +0000" 등 RSS 전 포맷 처리. locale 독립적.
        try:
            dt = parsedate_to_datetime(s)
            if dt is not None:
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt
        except (TypeError, ValueError):
            pass
        # 2순위: ISO 8601 (Atom feed 등)
        for fmt in ["%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"]:
            try:
                dt = datetime.strptime(s, fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt
            except ValueError:
                continue
        return None

    # ── AGGREGATED FETCH ──────────────────────────────────

    async def fetch_news(self, max_age_min: int = 120) -> List[NewsItem]:
        now = time_module.time()

        # 이벤트 모드 자동 체크 (30초마다)
        if now - self._last_econ_fetch > 30:
            try:
                await self.check_and_enter_event_mode()
            except Exception:
                pass

        # 이벤트 모드: 10초 캐시 / 일반: 15초 캐시
        # (30초는 breaking 탐지가 느려서 단축 — 메인스트림 RSS는 부하 충분히 버팀)
        cache_sec = self._fast_poll_cache_sec if self.is_event_mode else 15
        if now - self._last_news_fetch < cache_sec:
            return self._recent_news(max_age_min)

        # Tier A (실시간) + Tier A+ (속보 RSS) + Tier B + Tier C 병렬
        results = await asyncio.gather(
            self._fetch_finnhub_realtime(),  # Tier A: 실시간 뉴스
            self._fetch_sec_filings(),       # Tier A: SEC 공시 (대형주만)
            self._fetch_fed_latest(),        # Tier A+: Fed 공식 발언/의사록
            self._fetch_trump_posts(),       # Tier A+: 트럼프 트루스소셜 (간접)
            self._fetch_fast_rss(),          # Tier A+: ForexLive/ZH (1-3분)
            self._fetch_political_rss(),     # Tier B: Axios/Politico/The Hill (정치 속보)
            self._fetch_apewisdom(),         # Tier B: WSB 센티먼트
            self._fetch_slow_rss(),          # Tier C: MarketWatch/CNBC/WSJ/BBC/Reuters
            return_exceptions=True,
        )

        items = []
        for r in results:
            if isinstance(r, list): items.extend(r)

        # 중복 제거 (헤드라인 앞 50자 기준)
        seen = set()
        unique = []
        for item in sorted(items, key=lambda x: x.timestamp, reverse=True):
            key = item.headline[:50].lower()
            if key not in seen:
                seen.add(key)
                unique.append(item)

        # DEEP READ: Fed 발언/대통령 발표 등 중요 뉴스만 본문 읽기 (최대 3개)
        try:
            unique = await self._enrich_with_deep_read(unique)
        except Exception as e:
            logger.debug("Deep read failed: %s", e)

        # RUMOR / CITATION 검증: "X cites CNN", "per Bloomberg" 같은 전문 속보에서
        # 인용된 출처가 확인 안 되면 is_unverified=True. 신규 진입 freeze 트리거.
        try:
            from engine.analysis.rumor import mark_unverified
            mark_unverified(unique)
        except Exception as e:
            logger.debug("Rumor marking failed: %s", e)

        self._news_cache = unique[:100]

        # 학습 루프: 신규 아이템을 pending 관찰 대상으로 등록, 시간 지난 것 resolve
        try:
            for it in unique[:30]:
                self.learner.record(it.headline, it.summary or "")
            self.learner.resolve_pending()
        except Exception as e:
            logger.debug("news learner hook failed: %s", e)

        # 속보 감지 — 완화된 조건:
        #   (1) 명시적 is_breaking (fast_rss/political_rss/slow_rss에서 태그된 것) OR
        #   (2) 5분 이내 + HIGH impact (강한 신호) OR
        #   (3) 3분 이내 + MEDIUM impact + 메인스트림 출처 (Reuters/CNN/Bloomberg/AP 등)
        #       — 단일 토픽 속보도 놓치지 않기 위함
        cutoff_5m = datetime.now(timezone.utc) - timedelta(minutes=5)
        cutoff_3m = datetime.now(timezone.utc) - timedelta(minutes=3)
        MAINSTREAM_SOURCES = {
            "Reuters_GN", "Bloomberg_GN", "AP_GN", "ABC_GN", "FT_GN", "CNN_GN", "BreakingWide",
            "NYT_Business", "BBC_Business",
            "MarketWatch", "CNBC", "WSJ_Markets",
        }
        new_breaking = [
            n for n in unique
            if n.is_breaking
               or (n.timestamp >= cutoff_5m and n.impact == "HIGH")
               or (n.timestamp >= cutoff_3m and n.impact == "MEDIUM"
                   and n.source in MAINSTREAM_SOURCES)
        ]
        breaking_hash = str(len(new_breaking)) + str(sum(hash(n.headline[:30]) for n in new_breaking))
        if breaking_hash != self._last_breaking_hash and new_breaking:
            self._breaking_cache = new_breaking
            self._last_breaking_hash = breaking_hash
            for b in new_breaking[:3]:
                logger.info("BREAKING: [%s] %s", b.source, b.headline[:80])

        self._last_news_fetch = now
        return self._recent_news(max_age_min)

    def _recent_news(self, max_age_min: int) -> List[NewsItem]:
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=max_age_min)
        return [n for n in self._news_cache if n.timestamp >= cutoff]

    def has_new_breaking(self) -> bool:
        return len(self._breaking_cache) > 0

    def get_breaking(self) -> List[NewsItem]:
        items = list(self._breaking_cache)
        self._breaking_cache = []
        return items

    # ── ECONOMIC CALENDAR ─────────────────────────────────

    async def fetch_economic_calendar(self) -> List[EconomicEvent]:
        now = time_module.time()
        # 3분 캐시. 30분 캐시는 발표 직후 'actual' 값을 최대 30분 지연 수신 →
        # save_reaction의 '10분 이내 발표만' 조건을 영구히 놓쳐 reactions/ 디렉토리
        # 영영 비는 버그의 주 원인이었음.
        if now - self._last_econ_fetch < 180: return self._econ_cache
        session = await self._get_session()
        events = []
        try:
            url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
            async with session.get(url) as resp:
                if resp.status == 200:
                    data = await resp.json(content_type=None)
                    for ev in data:
                        ev_date = ev.get("date", "")
                        if not ev_date: continue
                        try:
                            ts = datetime.fromisoformat(ev_date.replace("Z", "+00:00"))
                            impact_map = {"High": "HIGH", "Medium": "MEDIUM", "Low": "LOW"}
                            events.append(EconomicEvent(
                                name=ev.get("title", "Unknown"), timestamp=ts,
                                impact=impact_map.get(ev.get("impact", ""), "LOW"),
                                currency=ev.get("country", "USD"),
                                actual=ev.get("actual"), forecast=ev.get("forecast"),
                                previous=ev.get("previous"),
                            ))
                        except Exception: continue
        except Exception as e:
            logger.debug("Econ calendar failed: %s", e)
        self._econ_cache = events
        self._last_econ_fetch = now
        return events

    async def get_upcoming_events(self, within_minutes: int = 60) -> List[EconomicEvent]:
        events = await self.fetch_economic_calendar()
        now = datetime.now(timezone.utc)
        cutoff = now + timedelta(minutes=within_minutes)
        return [e for e in events if now - timedelta(minutes=5) <= e.timestamp <= cutoff and e.currency == "USD"]

    async def get_recently_released(self, within_minutes: int = 30) -> List[dict]:
        """최근 발표된 지표 중 actual 값이 있는 것 (서프라이즈 계산)."""
        events = await self.fetch_economic_calendar()
        now = datetime.now(timezone.utc)
        released = []
        for e in events:
            if e.currency != "USD" or e.impact not in ("HIGH", "MEDIUM"):
                continue
            if not e.actual:
                continue
            age_min = (now - e.timestamp).total_seconds() / 60
            if 0 <= age_min <= within_minutes:
                surprise = ""
                try:
                    a = float(e.actual.replace("%", "").replace("K", "").replace("M", "").replace("B", ""))
                    f = float((e.forecast or "0").replace("%", "").replace("K", "").replace("M", "").replace("B", ""))
                    surprise = f"{a - f:+.1f}"
                except (ValueError, TypeError):
                    surprise = "?"
                released.append({
                    "name": e.name,
                    "actual": e.actual,
                    "forecast": e.forecast,
                    "previous": e.previous,
                    "surprise": surprise,
                    "minutes_ago": int(age_min),
                    "impact": e.impact,
                })
        return released

    async def is_high_impact_imminent(self, before: int = 5, after: int = 3) -> Tuple[bool, Optional[EconomicEvent]]:
        events = await self.fetch_economic_calendar()
        now = datetime.now(timezone.utc)
        for ev in events:
            if ev.impact != "HIGH" or ev.currency != "USD": continue
            if (ev.timestamp - timedelta(minutes=before)) <= now <= (ev.timestamp + timedelta(minutes=after)):
                return True, ev
        return False, None

    # ── SENTIMENT ─────────────────────────────────────────

    async def fetch_sentiment(self) -> MarketSentiment:
        now = time_module.time()
        if now - self._last_sentiment_fetch < 300: return self._sentiment_cache
        session = await self._get_session()
        sentiment = MarketSentiment(timestamp=now)
        try:
            url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
            async with session.get(url) as resp:
                if resp.status == 200:
                    data = await resp.json(content_type=None)
                    fg = data.get("fear_and_greed", {})
                    sentiment.fear_greed_value = fg.get("score")
                    sentiment.fear_greed_label = fg.get("rating")
        except Exception: pass

        # 2026-05-02 hardening: yf.download은 동기 함수라 asyncio loop을 직접 block.
        # 네트워크 outage 시 DNS 실패로 무한 hang 가능 (소켓 기본 timeout None).
        # → asyncio.to_thread로 격리 + asyncio.wait_for로 강제 timeout(10s).
        async def _yf_vix():
            import yfinance as yf
            import pandas as pd
            df = await asyncio.to_thread(
                yf.download, "^VIX",
                period="2d", interval="1d", progress=False, threads=False,
            )
            return df
        try:
            import pandas as pd
            vix = await asyncio.wait_for(_yf_vix(), timeout=10.0)
            if vix is not None and not vix.empty:
                if isinstance(vix.columns, pd.MultiIndex):
                    vix.columns = vix.columns.get_level_values(0)
                sentiment.vix = float(vix["Close"].iloc[-1])
                if len(vix) > 1:
                    prev = float(vix["Close"].iloc[-2])
                    if prev > 0: sentiment.vix_change_pct = (sentiment.vix / prev - 1) * 100
        except (asyncio.TimeoutError, Exception) as e:
            logger.debug("VIX fetch failed: %s", e)
        self._sentiment_cache = sentiment
        self._last_sentiment_fetch = now
        return sentiment

    # ── AGGREGATED CONTEXT FOR AI ─────────────────────────

    async def get_market_context(self) -> dict:
        # max_age_min=90 (1.5시간): 이전 240(4시간)은 너무 길어서 어제 뉴스
        # 같이 보이게 만듦. 90분이면 야간/한산 시간대 일부 지연도 흡수하면서
        # 실시간성 유지. breaking은 어차피 별도 채널.
        news_items, sentiment, upcoming, released = await asyncio.gather(
            self.fetch_news(max_age_min=90),
            self.fetch_sentiment(),
            self.get_upcoming_events(within_minutes=120),
            self.get_recently_released(within_minutes=30),
        )

        # ── 시장영향 스코어 산출 (정적 × 0.7 + 경험적 × 0.3) ──
        now = datetime.now(timezone.utc)
        for n in news_items:
            ma_min = (now - n.timestamp).total_seconds() / 60
            static_pts = _score_market_impact(
                n.headline, n.summary, n.source, n.is_breaking, ma_min,
            )
            try:
                emp_pts = self.learner.empirical_score(n.headline, n.summary or "")
            except Exception:
                emp_pts = 0.0
            # 경험적 블렌드: 학습 데이터가 쌓일수록 empirical이 더 강하게 반영
            # (empirical_score 자체가 confidence로 down-weight 돼 있음)
            n.impact_score = min(100.0, 0.7 * static_pts + emp_pts)

        # ── 필터: 시장영향 관련도 하드컷 ───────────────────
        # 정치 잡음("Biden 2020 election"), 광고성("FT Longitude"), 쇼핑 글이
        # fresh<15min으로 뚫고 들어오던 것을 막음. 실질 신호가 있을 때만 포함.
        fresh_cutoff = now - timedelta(minutes=15)
        def _passes(n: NewsItem) -> bool:
            if _is_noise(n.headline):
                return False
            rel = _asset_relevance(n.headline, n.summary or "")
            has_rel = rel["MNQ"] >= 3 or rel["CL"] >= 3 or rel.get("GC", 0) >= 3
            # (A) 명시적 속보
            if n.is_breaking:
                return True
            # (B) 스코어 기반
            if n.impact_score >= 30:
                return True
            # (C) HIGH impact
            if n.impact == "HIGH":
                return True
            # (D) MEDIUM impact + 자산관련도 — 단순 "fed/powell/trump" 언급만으로는
            #     부족, 실제 MNQ/CL 관련 키워드가 있어야 함
            if n.impact == "MEDIUM" and has_rel:
                return True
            # (E) 최근 15분 + 자산관련도 — 키워드 태깅 못 받은 단일 토픽 속보 커버
            if n.timestamp >= fresh_cutoff and has_rel:
                return True
            return False

        relevant = [n for n in news_items if _passes(n)]
        # 정렬: 시간(최신순) 우선, 동률 시 영향점수.
        # 이전엔 점수 우선이라 3시간 전 HIGH 뉴스가 5분 전 MEDIUM 뉴스보다 위.
        # AI가 위 5개만 보면 옛날 뉴스만 봐서 "전 날 뉴스" 느낌. 사용자 명시 불만.
        # 고임팩트 LLM 재분류 결과를 사전 분류 위에 override.
        self._apply_llm_overrides(news_items)
        # 단 breaking은 강제 우선순위.
        relevant.sort(key=lambda n: (
            0 if n.is_breaking else 1,
            -n.timestamp.timestamp(),
            -n.impact_score,
        ))
        top = relevant[:25]
        news_summary = [
            {"headline": n.headline, "sentiment": n.sentiment, "category": n.category,
             "source": n.source,
             "minutes_ago": int((now - n.timestamp).total_seconds() / 60),
             "is_breaking": n.is_breaking,
             "is_unverified": n.is_unverified,
             "impact": n.impact,
             "impact_score": round(n.impact_score, 1),
             "asset_relevance": _asset_relevance(n.headline, n.summary or ""),
             "summary": n.summary[:100] if n.summary else ""}
            for n in top
        ]

        upcoming_events = [
            {"name": e.name, "impact": e.impact,
             "minutes_until": int((e.timestamp - datetime.now(timezone.utc)).total_seconds() / 60),
             "forecast": e.forecast, "previous": e.previous}
            for e in upcoming if e.impact in ("HIGH", "MEDIUM")
        ]

        bull = sum(1 for n in news_items if n.sentiment == "BULLISH")
        bear = sum(1 for n in news_items if n.sentiment == "BEARISH")
        bias = "BULLISH" if bull > bear + 2 else "BEARISH" if bear > bull + 2 else "MIXED"

        return {
            "news_headlines": news_summary,
            "news_bias": bias,
            "news_bull_count": bull,
            "news_bear_count": bear,
            "has_breaking": any(n.get("is_breaking") for n in news_summary),
            "upcoming_economic_events": upcoming_events,
            "recently_released": released,
            "fear_greed": sentiment.fear_greed_value,
            "fear_greed_label": sentiment.fear_greed_label,
            "vix": sentiment.vix,
            "vix_change_pct": sentiment.vix_change_pct,
            # 이벤트 모드 정보 → AI에게 "지금 라이브 이벤트 중" 전달
            "live_event": self.event_name,
            "event_mode": self.is_event_mode,
        }


try:
    import pandas as pd
except ImportError:
    pd = None
