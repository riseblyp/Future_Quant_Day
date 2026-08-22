"""
Social media & alternative sentiment feeds.
Scrapes real-time market sentiment from free, public sources that often
move markets BEFORE traditional news outlets.

Sources:
  - Finviz: Market internals, sector heatmap, premarket movers
  - StockTwits Trending: Retail sentiment on trending tickers
  - Reddit r/wallstreetbets: Sentiment pulse (via web scrape)
  - Twitter/X via Nitter: Market-moving accounts (limited)
  - Finnhub free news API: Real-time market news with sentiment
"""
import asyncio
import json
import logging
import re
import time as time_module
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
from html.parser import HTMLParser

import aiohttp

logger = logging.getLogger("Social_Feed")


@dataclass
class SocialSignal:
    source: str          # "finviz", "stocktwits", "reddit", "finnhub"
    content: str         # headline or summary
    sentiment: str       # "BULLISH", "BEARISH", "NEUTRAL"
    relevance: str       # "NASDAQ", "OIL", "MACRO", "GENERAL"
    impact_score: float  # 0.0 - 1.0
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class _TextExtractor(HTMLParser):
    """Simple HTML tag stripper."""
    def __init__(self):
        super().__init__()
        self._parts = []
    def handle_data(self, data):
        self._parts.append(data)
    def get_text(self):
        return " ".join(self._parts).strip()


def _strip_html(html_str: str) -> str:
    p = _TextExtractor()
    p.feed(html_str)
    return p.get_text()


# Tickers we care about for relevance scoring
NASDAQ_TICKERS = {"QQQ", "TQQQ", "SQQQ", "NQ", "MNQ", "AAPL", "MSFT", "NVDA",
                  "GOOGL", "GOOG", "AMZN", "META", "TSLA", "AVGO", "AMD", "SMCI"}
OIL_TICKERS = {"USO", "UCO", "SCO", "XLE", "CL", "MCL", "OIL", "XOM", "CVX"}
MACRO_KEYWORDS = {"fed", "fomc", "powell", "cpi", "ppi", "inflation", "gdp",
                  "unemployment", "payroll", "treasury", "bond", "yield",
                  "dollar", "dxy", "recession", "tariff", "trade war"}


class SocialFeed:
    def __init__(self):
        self._signals_cache: List[SocialSignal] = []
        self._finviz_cache: dict = {}
        self._last_fetch: float = 0
        self._session: Optional[aiohttp.ClientSession] = None
        self.finnhub_key = ""  # Free tier: 60 calls/min, no signup required for basic

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=8),
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Accept": "text/html,application/json",
                }
            )
        return self._session

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    async def fetch_all(self) -> List[SocialSignal]:
        """Fetch from all social sources. Cached for 90 seconds."""
        now = time_module.time()
        if now - self._last_fetch < 90:
            return self._signals_cache

        tasks = [
            self._fetch_finviz_news(),
            self._fetch_stocktwits_trending(),
            self._fetch_finnhub_news(),
            self._fetch_tradingview_ideas(),
            self._fetch_seeking_alpha(),
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        signals = []
        for result in results:
            if isinstance(result, list):
                signals.extend(result)

        # Sort by impact and recency
        signals.sort(key=lambda s: (s.impact_score, s.timestamp), reverse=True)
        self._signals_cache = signals[:50]
        self._last_fetch = now
        return self._signals_cache

    # -----------------------------------------------------------------------
    # FINVIZ: Premarket movers, sector performance, breaking news
    # -----------------------------------------------------------------------
    async def _fetch_finviz_news(self) -> List[SocialSignal]:
        signals = []
        session = await self._get_session()
        try:
            async with session.get("https://finviz.com/news.ashx") as resp:
                if resp.status != 200:
                    return signals
                html = await resp.text()

            # Extract news headlines from Finviz HTML
            # Pattern: <a class="nn-tab-link" ...>HEADLINE</a>
            pattern = r'class="nn-tab-link"[^>]*href="([^"]*)"[^>]*>([^<]+)</a>'
            matches = re.findall(pattern, html)

            for url, headline in matches[:15]:
                headline = headline.strip()
                if not headline or len(headline) < 15:
                    continue

                relevance = self._classify_relevance(headline)
                sentiment = self._classify_finviz_sentiment(headline)
                impact = self._score_impact(headline)

                signals.append(SocialSignal(
                    source="finviz",
                    content=headline,
                    sentiment=sentiment,
                    relevance=relevance,
                    impact_score=impact,
                ))

        except Exception as e:
            logger.debug("Finviz fetch failed: %s", e)
        return signals

    # -----------------------------------------------------------------------
    # STOCKTWITS: Trending tickers and sentiment
    # -----------------------------------------------------------------------
    async def _fetch_stocktwits_trending(self) -> List[SocialSignal]:
        signals = []
        session = await self._get_session()
        try:
            # StockTwits API - free, no auth needed for trending
            url = "https://api.stocktwits.com/api/2/trending/symbols.json"
            async with session.get(url) as resp:
                if resp.status != 200:
                    return signals
                data = await resp.json(content_type=None)

            symbols = data.get("symbols", [])
            our_tickers = NASDAQ_TICKERS | OIL_TICKERS

            for sym_data in symbols[:30]:
                ticker = sym_data.get("symbol", "")
                title = sym_data.get("title", "")

                if ticker not in our_tickers:
                    continue

                # Fetch individual ticker stream
                try:
                    stream_url = f"https://api.stocktwits.com/api/2/streams/symbol/{ticker}.json"
                    async with session.get(stream_url) as stream_resp:
                        if stream_resp.status != 200:
                            continue
                        stream_data = await stream_resp.json(content_type=None)

                    messages = stream_data.get("messages", [])
                    bull_count = sum(1 for m in messages if m.get("entities", {}).get("sentiment", {}).get("basic") == "Bullish")
                    bear_count = sum(1 for m in messages if m.get("entities", {}).get("sentiment", {}).get("basic") == "Bearish")
                    total = max(bull_count + bear_count, 1)
                    bull_ratio = bull_count / total

                    sentiment = "BULLISH" if bull_ratio > 0.6 else "BEARISH" if bull_ratio < 0.4 else "NEUTRAL"
                    relevance = "NASDAQ" if ticker in NASDAQ_TICKERS else "OIL"

                    signals.append(SocialSignal(
                        source="stocktwits",
                        content=f"{ticker} trending: {bull_count}B/{bear_count}Be ({bull_ratio:.0%} bullish) from {len(messages)} posts",
                        sentiment=sentiment,
                        relevance=relevance,
                        impact_score=0.5 + (0.3 if total > 20 else 0.0),
                    ))
                except Exception:
                    continue

        except Exception as e:
            logger.debug("StockTwits fetch failed: %s", e)
        return signals

    # -----------------------------------------------------------------------
    # FINNHUB: Real-time market news (free tier: 60 calls/min)
    # -----------------------------------------------------------------------
    async def _fetch_finnhub_news(self) -> List[SocialSignal]:
        signals = []
        session = await self._get_session()
        try:
            # Finnhub general news endpoint (free, no key for general)
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
            url = f"https://finnhub.io/api/v1/news?category=general&minId=0&token=demo"

            async with session.get(url) as resp:
                if resp.status != 200:
                    return signals
                data = await resp.json(content_type=None)

            for item in (data or [])[:20]:
                headline = item.get("headline", "")
                summary = item.get("summary", "")
                ts = item.get("datetime", 0)

                if not headline:
                    continue

                full_text = f"{headline} {summary}"
                relevance = self._classify_relevance(full_text)
                if relevance == "GENERAL":
                    continue  # Skip irrelevant news

                sentiment = self._classify_finviz_sentiment(full_text)
                impact = self._score_impact(full_text)

                signals.append(SocialSignal(
                    source="finnhub",
                    content=headline[:200],
                    sentiment=sentiment,
                    relevance=relevance,
                    impact_score=impact,
                    timestamp=datetime.fromtimestamp(ts, tz=timezone.utc) if ts else datetime.now(timezone.utc),
                ))

        except Exception as e:
            logger.debug("Finnhub fetch failed: %s", e)
        return signals

    # -----------------------------------------------------------------------
    # TRADINGVIEW: 트레이더 아이디어/의견 (NQ, CL)
    # -----------------------------------------------------------------------
    async def _fetch_tradingview_ideas(self) -> List[SocialSignal]:
        """TradingView 트레이더 아이디어 — 시장 컨센서스 파악."""
        signals = []
        session = await self._get_session()
        tv_feeds = {
            "NASDAQ": "https://www.tradingview.com/feed/?sort=recent&symbol=NQ1!",
            "OIL": "https://www.tradingview.com/feed/?sort=recent&symbol=CL1!",
        }
        for relevance, url in tv_feeds.items():
            try:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        continue
                    text = await resp.text()

                import xml.etree.ElementTree as ET
                try:
                    root = ET.fromstring(text)
                    bull, bear = 0, 0
                    ideas = []
                    for entry in root.iter("{http://www.w3.org/2005/Atom}entry"):
                        title = entry.find("{http://www.w3.org/2005/Atom}title")
                        if title is not None and title.text:
                            idea = title.text.strip()
                            ideas.append(idea[:80])
                            il = idea.lower()
                            if any(w in il for w in ["long", "buy", "bull", "support", "bounce", "breakout"]):
                                bull += 1
                            elif any(w in il for w in ["short", "sell", "bear", "resistance", "breakdown", "crash"]):
                                bear += 1

                    total = max(bull + bear, 1)
                    bias = "BULLISH" if bull > bear + 2 else "BEARISH" if bear > bull + 2 else "NEUTRAL"

                    # 상위 아이디어 요약
                    summary = f"{bias}({bull}bull/{bear}bear) " + " | ".join(ideas[:3])
                    signals.append(SocialSignal(
                        source="TradingView",
                        content=summary[:200],
                        sentiment=bias,
                        relevance=relevance,
                        impact_score=0.6,
                    ))
                except ET.ParseError:
                    pass
            except Exception as e:
                logger.debug("TradingView fetch failed: %s", e)
        return signals

    # -----------------------------------------------------------------------
    # SEEKING ALPHA: 전문가/분석가 의견
    # -----------------------------------------------------------------------
    async def _fetch_seeking_alpha(self) -> List[SocialSignal]:
        """Seeking Alpha 마켓 커런트 — 분석가 의견/속보."""
        signals = []
        session = await self._get_session()
        try:
            url = "https://seekingalpha.com/market_currents.xml"
            async with session.get(url) as resp:
                if resp.status != 200:
                    return signals
                text = await resp.text()

            import re
            import xml.etree.ElementTree as ET
            try:
                root = ET.fromstring(text)
                items = []
                for item in root.iter("item"):
                    title = item.find("title")
                    desc = item.find("description")
                    if title is not None and title.text:
                        headline = title.text.strip()
                        body = ""
                        if desc is not None and desc.text:
                            body = re.sub(r"<[^>]+>", "", desc.text).strip()[:100]
                        items.append(headline)

                        relevance = self._classify_relevance(headline + " " + body)
                        if relevance == "GENERAL":
                            continue

                        sentiment = self._classify_finviz_sentiment(headline + " " + body)
                        signals.append(SocialSignal(
                            source="SeekingAlpha",
                            content=f"{headline[:80]} — {body[:60]}",
                            sentiment=sentiment,
                            relevance=relevance,
                            impact_score=0.7,
                        ))
            except ET.ParseError:
                pass
        except Exception as e:
            logger.debug("SeekingAlpha fetch failed: %s", e)
        return signals

    # -----------------------------------------------------------------------
    # Classification helpers
    # -----------------------------------------------------------------------
    def _classify_relevance(self, text: str) -> str:
        text_upper = text.upper()
        text_lower = text.lower()

        if any(t in text_upper for t in NASDAQ_TICKERS) or \
           any(kw in text_lower for kw in ["nasdaq", "tech stock", "big tech", "magnificent", "chip", "semiconductor", "ai stock"]):
            return "NASDAQ"
        if any(t in text_upper for t in OIL_TICKERS) or \
           any(kw in text_lower for kw in ["crude", "oil", "opec", "petroleum", "energy sector", "barrel"]):
            return "OIL"
        if any(kw in text_lower for kw in MACRO_KEYWORDS):
            return "MACRO"
        return "GENERAL"

    def _classify_finviz_sentiment(self, text: str) -> str:
        text_lower = text.lower()
        bull_words = ["rally", "surge", "soar", "jump", "gain", "rise", "record",
                      "beat", "strong", "upgrade", "bull", "optimis", "growth", "dovish"]
        bear_words = ["crash", "plunge", "tumble", "selloff", "slump", "drop", "fall",
                      "miss", "weak", "downgrade", "bear", "fear", "panic", "hawkish",
                      "recession", "layoff", "default", "crisis"]

        bull = sum(1 for w in bull_words if w in text_lower)
        bear = sum(1 for w in bear_words if w in text_lower)

        if bull > bear + 1:
            return "BULLISH"
        if bear > bull + 1:
            return "BEARISH"
        return "NEUTRAL"

    def _score_impact(self, text: str) -> float:
        text_lower = text.lower()
        score = 0.3  # Base

        high_impact = ["fed", "fomc", "powell", "cpi", "inflation", "rate",
                       "tariff", "crash", "circuit breaker", "nvidia", "apple",
                       "earnings", "opec", "oil production", "recession", "war"]
        score += sum(0.15 for kw in high_impact if kw in text_lower)

        return min(1.0, score)

    def get_aggregate_sentiment(self) -> dict:
        """Aggregate all cached signals into a summary."""
        signals = self._signals_cache
        if not signals:
            return {"social_sentiment": "NEUTRAL", "social_score": 0.5,
                    "nasdaq_bias": "NEUTRAL", "oil_bias": "NEUTRAL",
                    "top_signals": [], "signal_count": 0}

        # Overall
        bull = sum(1 for s in signals if s.sentiment == "BULLISH")
        bear = sum(1 for s in signals if s.sentiment == "BEARISH")
        total = max(len(signals), 1)

        # Asset-specific
        nq_signals = [s for s in signals if s.relevance in ("NASDAQ", "MACRO")]
        oil_signals = [s for s in signals if s.relevance in ("OIL", "MACRO")]

        nq_bull = sum(1 for s in nq_signals if s.sentiment == "BULLISH")
        nq_bear = sum(1 for s in nq_signals if s.sentiment == "BEARISH")
        oil_bull = sum(1 for s in oil_signals if s.sentiment == "BULLISH")
        oil_bear = sum(1 for s in oil_signals if s.sentiment == "BEARISH")

        def bias(b, br):
            if b > br + 2: return "BULLISH"
            if br > b + 2: return "BEARISH"
            return "NEUTRAL"

        top = [{"source": s.source, "content": s.content[:100], "sentiment": s.sentiment,
                "relevance": s.relevance, "impact": s.impact_score}
               for s in signals[:5] if s.impact_score >= 0.5]

        return {
            "social_sentiment": bias(bull, bear),
            "social_score": bull / total,  # 0 = all bearish, 1 = all bullish
            "nasdaq_bias": bias(nq_bull, nq_bear),
            "oil_bias": bias(oil_bull, oil_bear),
            "top_signals": top,
            "signal_count": len(signals),
            "bull_count": bull,
            "bear_count": bear,
            # 리테일 트레이더 컨센서스 (역지표로 활용)
            "retail_consensus": [s.content[:100] for s in signals
                                 if s.source in ("TradingView", "ApeWisdom")][:2],
            # 애널리스트/전문가 의견
            "analyst_views": [s.content[:100] for s in signals
                              if s.source == "SeekingAlpha"][:2],
        }
