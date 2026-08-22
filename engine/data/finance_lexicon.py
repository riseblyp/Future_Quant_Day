"""
금융 뉴스 sentiment 사전 (Loughran-McDonald 스타일 큐레이션).

기존 30단어 하드코딩의 brittle함을 줄이기 위한 금융 전용 어휘 + negation 처리.
토큰 0·무거운 의존성 0. 명백한 방향 단어는 STRONG으로 단독 확정,
나머지는 가중 카운트(부정어 처리 포함). HIGH-impact 헤드라인은 별도 LLM 재확인.

참고: bag-of-words라 완전한 맥락 이해는 아님 → 모호/고임팩트는 LLM 티어가 보완.
"""
import re
from typing import Tuple

# 단독 출현만으로 방향 확정하는 강한(거의 모호하지 않은) 단어.
STRONG_BEARISH = {
    "crash", "rout", "plunge", "plummet", "selloff", "sell-off", "meltdown",
    "collapse", "carnage", "capitulation", "bloodbath", "tumble", "tumbles",
    "sink", "sinks", "slump", "slumps", "crater", "nosedive", "tank", "tanks",
    "slash", "plummets", "cratered", "freefall",
}
STRONG_BULLISH = {
    "surge", "surges", "soar", "soars", "rally", "rallies", "skyrocket",
    "melt-up", "blowout", "rocket", "rockets", "jump", "jumps", "spikes",
}

# 일반 가중 어휘 (mild — 누적 카운트).
NEGATIVE = {
    "decline", "declines", "drop", "drops", "fall", "falls", "falling", "fell",
    "dip", "dips", "retreat", "pullback", "slide", "slides", "slip", "slips",
    "sag", "dive", "dives", "weaken", "weakens", "weak", "weakness", "soft",
    "softer", "sluggish", "stall", "stalls", "contraction", "recession",
    "downturn", "slowdown", "fear", "fears", "panic", "anxiety", "worry",
    "worried", "concern", "concerns", "jitters", "uncertainty", "turmoil",
    "chaos", "crisis", "distress", "default", "bankruptcy", "insolvency",
    "downgrade", "downgraded", "miss", "misses", "missed", "disappointing",
    "disappoint", "shortfall", "warning", "warn", "warns", "risk", "risks",
    "threat", "threaten", "threatens", "hawkish", "tightening", "hike", "hikes",
    "layoff", "layoffs", "jobless", "loss", "losses", "negative", "bearish",
    "bear", "dumping", "erase", "erased", "wiped", "wipeout", "drag", "drags",
    "pressure", "pressured", "hurt", "hammered", "battered", "pummeled", "sour",
    "gloom", "gloomy", "grim", "dire", "bleak", "fragile", "vulnerable",
    "headwind", "headwinds", "tariff", "tariffs", "sanction", "sanctions",
    "ban", "restrict", "conflict", "escalation", "attack", "strike", "invasion",
    "deficit", "shutdown", "freeze", "halt", "suspend", "probe", "lawsuit",
    "fine", "penalty", "fraud", "scandal", "recall", "glut", "oversupply",
    "lower", "lowered", "cuts", "rout", "selling", "red", "worst",
}
POSITIVE = {
    "climb", "climbs", "rise", "rises", "rising", "rose", "gain", "gains",
    "advance", "advances", "rebound", "rebounds", "recover", "recovery",
    "bounce", "bounces", "upbeat", "optimism", "optimistic", "confidence",
    "strong", "strength", "robust", "solid", "healthy", "resilient", "boom",
    "record", "beat", "beats", "exceeded", "outperform", "upgrade", "upgraded",
    "raised", "boost", "boosted", "accelerate", "expansion", "growth", "grow",
    "improve", "improved", "improvement", "dovish", "easing", "stimulus",
    "support", "deal", "agreement", "accord", "truce", "breakthrough", "win",
    "wins", "profit", "profits", "bullish", "bull", "inflow", "inflows",
    "demand", "tailwind", "tailwinds", "momentum", "relief", "calm",
    "stabilize", "stabilized", "settle", "higher", "rebounded",
}
# 양어 bigram (단어 분해 시 놓치는 호재/악재 결합어).
POSITIVE_BIGRAMS = {"rate cut", "cut rate", "rate cuts", "ease tensions",
                    "earnings beat", "better than expected", "lower inflation",
                    "inflation cools", "cooling inflation", "inflation eases",
                    "easing inflation", "lower rates", "lower yields"}
NEGATIVE_BIGRAMS = {"rate hike", "rate hikes", "job cuts", "profit warning",
                    "worse than expected", "sells off", "sell off",
                    "higher inflation", "rising inflation", "lower guidance",
                    "lower profit", "higher yields"}

# 부정어: 직전 윈도우에 있으면 다음 sentiment 단어의 부호를 뒤집음.
NEGATORS = {"no", "not", "never", "without", "nor", "none", "n't", "fails",
            "fail", "unlikely", "isn't", "wasn't", "won't", "didn't"}

_TOKEN_RE = re.compile(r"[a-z][a-z'\-]+")


def _tokens(text: str):
    return _TOKEN_RE.findall(text.lower())


def score_sentiment(text: str) -> Tuple[int, int]:
    """(pos_score, neg_score). STRONG=2, 일반=1, bigram=2. 부정어 윈도우(3) 부호 반전."""
    t = text.lower()
    toks = _tokens(text)
    pos = neg = 0

    # bigram 먼저(가중 2)
    for bg in POSITIVE_BIGRAMS:
        if bg in t:
            pos += 2
    for bg in NEGATIVE_BIGRAMS:
        if bg in t:
            neg += 2

    for i, w in enumerate(toks):
        # 직전 3토큰 내 부정어 → 부호 반전
        negated = any(p in NEGATORS for p in toks[max(0, i - 3):i])
        if w in STRONG_BEARISH:
            if negated:
                pos += 2
            else:
                neg += 2
        elif w in STRONG_BULLISH:
            if negated:
                neg += 2
            else:
                pos += 2
        elif w in NEGATIVE:
            if negated:
                pos += 1
            else:
                neg += 1
        elif w in POSITIVE:
            if negated:
                neg += 1
            else:
                pos += 1
    return pos, neg


def classify_sentiment(text: str) -> str:
    """BULLISH / BEARISH / NEUTRAL. STRONG 단독이면 즉시 확정, 그 외 가중차."""
    t = text.lower()
    toks = set(_tokens(text))
    # 부정어 없이 STRONG 단독이면 즉시 확정(가장 흔한 명백 케이스).
    has_neg = any(n in toks for n in NEGATORS)
    if not has_neg:
        sb = bool(toks & STRONG_BEARISH) or any(b in t for b in NEGATIVE_BIGRAMS)
        sl = bool(toks & STRONG_BULLISH) or any(b in t for b in POSITIVE_BIGRAMS)
        if sb and not sl:
            return "BEARISH"
        if sl and not sb:
            return "BULLISH"
    pos, neg = score_sentiment(text)
    if neg - pos >= 1:
        return "BEARISH"
    if pos - neg >= 1:
        return "BULLISH"
    return "NEUTRAL"
