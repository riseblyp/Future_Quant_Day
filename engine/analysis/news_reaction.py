"""
News Reaction Tracker — 뉴스에 대한 시장 반응 속도와 강도를 추적.

측정:
  1. 뉴스 발생 시 가격 기록
  2. 5분 후 즉각 반응 측정
  3. 30분 후 지연 반응 측정
  4. 두 측정으로 "급격 반응" vs "서서히 반응" vs "무반응" 분류
  5. 누적하여 시장 반응 모드 판별
"""
import logging
import time as time_module
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger("NewsReaction")


@dataclass
class PendingReaction:
    headline: str
    sentiment: str
    impact: str
    category: str
    timestamp: float
    price_at_news: float
    symbol: str
    # 5분 측정
    measured_5m: bool = False
    price_after_5m: Optional[float] = None
    reaction_5m_pct: Optional[float] = None
    # 30분 측정
    measured_30m: bool = False
    price_after_30m: Optional[float] = None
    reaction_30m_pct: Optional[float] = None


class NewsReactionTracker:
    def __init__(self):
        self._pending: List[PendingReaction] = []
        self._reactions: List[dict] = []
        self._max_history = 50

    def register_news(self, headline: str, sentiment: str, impact: str,
                      category: str, current_price: float, symbol: str):
        # 중복 체크는 (headline, symbol) 조합으로 — 동일 헤드라인이어도 자산별로
        # 따로 측정돼야 하므로(예: MNQ 반응 vs CL 반응). 기존 headline-only 비교는
        # 첫 자산만 등록되고 이후 자산은 스킵되는 버그가 있었음.
        key = headline[:40]
        for p in self._pending:
            if p.headline[:40] == key and p.symbol == symbol:
                return
        self._pending.append(PendingReaction(
            headline=headline[:100], sentiment=sentiment, impact=impact,
            category=category, timestamp=time_module.time(),
            price_at_news=current_price, symbol=symbol,
        ))

    def measure_reactions(self, current_price: float, symbol: str):
        now = time_module.time()
        for p in self._pending:
            if p.symbol != symbol:
                continue

            age = now - p.timestamp

            # 5분 측정
            if not p.measured_5m and age >= 300:
                p.measured_5m = True
                p.price_after_5m = current_price
                p.reaction_5m_pct = ((current_price - p.price_at_news) / p.price_at_news) * 100

            # 30분 측정
            if not p.measured_30m and age >= 1800:
                p.measured_30m = True
                p.price_after_30m = current_price
                p.reaction_30m_pct = ((current_price - p.price_at_news) / p.price_at_news) * 100

                # 양쪽 다 측정 완료 → 반응 분석
                r5 = p.reaction_5m_pct or 0
                r30 = p.reaction_30m_pct or 0

                reaction_type = self._classify_reaction(p.sentiment, r5, r30)

                self._reactions.append({
                    "headline": p.headline,
                    "sentiment": p.sentiment,
                    "impact": p.impact,
                    "r5m": round(r5, 3),
                    "r30m": round(r30, 3),
                    "type": reaction_type,
                    "timestamp": p.timestamp,
                })

                logger.info("NEWS REACTION: [%s] '%s' → 5m:%+.2f%% 30m:%+.2f%% (%s)",
                            p.sentiment, p.headline[:40], r5, r30, reaction_type)

                # 영구 저장: category-based event_type으로 reactions/에 누적.
                # find_reactions가 유사 과거 사례를 AI에게 보여줄 수 있음.
                try:
                    from engine.memory.store import save_reaction
                    from datetime import datetime as _dt
                    ev_type = (p.category or "news").lower().replace(" ", "_")[:25]
                    save_reaction(ev_type, {
                        "date": _dt.fromtimestamp(p.timestamp).strftime("%Y-%m-%d"),
                        "event": p.headline[:80],
                        "sentiment": p.sentiment,
                        "impact": p.impact,
                        "moves": {
                            p.symbol: {
                                "5m": f"{r5:+.2f}%",
                                "30m": f"{r30:+.2f}%",
                                "price_at_news": p.price_at_news,
                            }
                        },
                        "reaction_type": reaction_type,
                        "tags": [p.category.lower() if p.category else "news",
                                 p.sentiment.lower() if p.sentiment else "neutral"],
                        "lesson": "",  # 일일복기에서 채워짐
                    })
                except Exception as e:
                    logger.debug("save_reaction failed: %s", e)

        # 30분 측정 완료된 것 정리
        self._pending = [p for p in self._pending if not p.measured_30m]
        if len(self._reactions) > self._max_history:
            self._reactions = self._reactions[-self._max_history:]

    @staticmethod
    def _classify_reaction(sentiment: str, r5m: float, r30m: float) -> str:
        """
        반응 패턴 분류:
          INSTANT  = 5분 내 강한 반응 (급격)
          DELAYED  = 5분엔 미미, 30분에 큰 반응 (서서히)
          IGNORED  = 5분, 30분 모두 무반응
          REVERSED = 5분엔 반응했는데 30분에 되돌림
        """
        if sentiment == "NEUTRAL":
            return "NEUTRAL"

        # 뉴스 방향과 가격 방향 일치 판정
        expected_sign = 1 if sentiment == "BULLISH" else -1
        aligned_5m = (r5m * expected_sign) > 0.05
        aligned_30m = (r30m * expected_sign) > 0.05
        strong_5m = abs(r5m) > 0.15
        strong_30m = abs(r30m) > 0.15

        if strong_5m and aligned_5m:
            if aligned_30m and abs(r30m) >= abs(r5m) * 0.7:
                return "INSTANT"      # 급격 + 유지
            else:
                return "REVERSED"     # 급격 + 되돌림
        elif not strong_5m and strong_30m and aligned_30m:
            return "DELAYED"          # 5분엔 미미, 30분에 나타남
        elif not aligned_5m and not aligned_30m:
            return "IGNORED"          # 무반응
        else:
            return "WEAK"             # 약한 반응

    def get_market_mode(self) -> dict:
        if len(self._reactions) < 3:
            return {"mode": "UNKNOWN", "description": "insufficient data",
                    "confidence": 0, "stats": ""}

        recent = self._reactions[-10:]

        # 반응 유형 분포
        types = {}
        for r in recent:
            t = r["type"]
            types[t] = types.get(t, 0) + 1

        total = len(recent)
        bearish_news = [r for r in recent if r["sentiment"] == "BEARISH"]
        bullish_news = [r for r in recent if r["sentiment"] == "BULLISH"]

        bear_ignored = sum(1 for r in bearish_news if r["type"] in ("IGNORED", "REVERSED"))
        bull_ignored = sum(1 for r in bullish_news if r["type"] in ("IGNORED", "REVERSED"))
        bear_total = max(len(bearish_news), 1)
        bull_total = max(len(bullish_news), 1)

        # 평균 반응 크기 (5분 + 30분)
        bear_avg_5m = sum(abs(r["r5m"]) for r in bearish_news) / bear_total if bearish_news else 0
        bear_avg_30m = sum(abs(r["r30m"]) for r in bearish_news) / bear_total if bearish_news else 0
        bull_avg_5m = sum(abs(r["r5m"]) for r in bullish_news) / bull_total if bullish_news else 0
        bull_avg_30m = sum(abs(r["r30m"]) for r in bullish_news) / bull_total if bullish_news else 0

        # 지연 반응 비율
        delayed = sum(1 for r in recent if r["type"] == "DELAYED")
        instant = sum(1 for r in recent if r["type"] == "INSTANT")

        stats = (f"types:{types} bear:{bear_total}(ign:{bear_ignored}) "
                 f"bull:{bull_total}(ign:{bull_ignored}) "
                 f"delayed:{delayed} instant:{instant}")

        # 모드 판별
        bear_ignore_rate = bear_ignored / bear_total
        bull_ignore_rate = bull_ignored / bull_total

        if bear_ignore_rate > 0.6 and bear_total >= 2:
            return {"mode": "IGNORE_BAD", "confidence": min(bear_ignore_rate, 0.9),
                    "description": f"악재 무시 중({bear_ignored}/{bear_total}). 강세 장세.",
                    "stats": stats}

        if bull_ignore_rate > 0.6 and bull_total >= 2:
            return {"mode": "IGNORE_GOOD", "confidence": min(bull_ignore_rate, 0.9),
                    "description": f"호재 무시 중({bull_ignored}/{bull_total}). 약세 장세.",
                    "stats": stats}

        if delayed >= 3:
            return {"mode": "DELAYED_REACTION", "confidence": 0.7,
                    "description": f"뉴스에 서서히 반응({delayed}/{total}). 초기 반응 무시하고 30분 추이 관찰 필요.",
                    "stats": stats}

        if instant >= 3:
            return {"mode": "INSTANT_REACTION", "confidence": 0.7,
                    "description": f"뉴스에 즉각 반응({instant}/{total}). 속보 발생 시 빠른 진입 유리.",
                    "stats": stats}

        if bear_avg_30m > 0.3 and bear_total >= 2:
            return {"mode": "AMPLIFY_BAD", "confidence": 0.7,
                    "description": f"악재에 과민반응(30m avg {bear_avg_30m:.2f}%). 취약한 시장.",
                    "stats": stats}

        if bull_avg_30m > 0.3 and bull_total >= 2:
            return {"mode": "AMPLIFY_GOOD", "confidence": 0.7,
                    "description": f"호재에 과민반응(30m avg {bull_avg_30m:.2f}%). FOMO 장세.",
                    "stats": stats}

        return {"mode": "BALANCED", "confidence": 0.5,
                "description": "뉴스에 정상 반응 중.", "stats": stats}

    def format_for_ai(self) -> str:
        mode = self.get_market_mode()
        if mode["mode"] == "UNKNOWN":
            return "news_reaction: measuring..."

        # 반응 속도 정보도 포함
        recent = self._reactions[-5:]
        delayed_count = sum(1 for r in recent if r["type"] == "DELAYED")
        instant_count = sum(1 for r in recent if r["type"] == "INSTANT")

        speed = ""
        if delayed_count >= 2:
            speed = " reaction_speed:SLOW(30m)"
        elif instant_count >= 2:
            speed = " reaction_speed:FAST(5m)"

        return f"news_reaction: {mode['mode']}({mode['confidence']:.0%}) — {mode['description'][:60]}{speed}"
