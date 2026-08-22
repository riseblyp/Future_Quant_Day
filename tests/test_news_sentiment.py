"""
뉴스 sentiment: LM 금융 사전(finance_lexicon) + 고임팩트 LLM 재분류 캐시 테스트.
"""
import asyncio
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.data.finance_lexicon import classify_sentiment as cs
from engine.data.news_feed import NewsFeed, _classify_sentiment, _headline_key


class LexiconTests(unittest.TestCase):
    def test_strong_bearish_single_word(self):
        for h in ["Tech Rout Sends Markets Lower", "Nasdaq tumbles 5%",
                  "Stocks plummet on fears", "Market meltdown deepens"]:
            self.assertEqual(cs(h), "BEARISH", h)

    def test_strong_bullish(self):
        for h in ["Shares surge on earnings beat", "Stocks rally to record",
                  "Nvidia soars after results"]:
            self.assertEqual(cs(h), "BULLISH", h)

    def test_negation_flips(self):
        self.assertEqual(cs("Market not strong despite rally"), "BEARISH")
        self.assertEqual(cs("No recession as inflation cools"), "BULLISH")

    def test_context_bigrams(self):
        self.assertEqual(cs("Fed signals rate cut"), "BULLISH")
        self.assertEqual(cs("Lower inflation lifts mood"), "BULLISH")
        self.assertEqual(cs("Markets brace for rate hike"), "BEARISH")

    def test_neutral(self):
        for h in ["Fed officials discuss balance sheet", "Apple unveils new iPhone"]:
            self.assertEqual(cs(h), "NEUTRAL", h)

    def test_module_alias(self):
        self.assertEqual(_classify_sentiment("Stocks crash"), "BEARISH")


class _Item:
    def __init__(self, headline, impact="HIGH", score=70.0):
        self.headline = headline
        self.sentiment = _classify_sentiment(headline)
        self.impact = impact
        self.impact_score = score


class OverrideCacheTests(unittest.TestCase):
    def setUp(self):
        self.nf = NewsFeed.__new__(NewsFeed)
        self.nf._llm_sentiment = {}
        self.nf._news_cache = [
            _Item("Lower guidance spooks investors", "HIGH", 75),
            _Item("Apple unveils iPhone", "LOW", 10),
        ]

    def test_high_impact_uncached_only_high(self):
        pend = self.nf.high_impact_uncached()
        self.assertEqual(len(pend), 1)
        self.assertIn("Lower guidance", pend[0][1])

    def test_apply_override_updates_item_and_caches(self):
        pend = self.nf.high_impact_uncached()
        key = pend[0][0]
        self.nf.apply_llm_sentiment({key: "BEARISH"})
        self.assertEqual(self.nf._news_cache[0].sentiment, "BEARISH")
        # 이미 분류됨 → 재추출 비어야 (LLM 재호출 방지)
        self.assertEqual(self.nf.high_impact_uncached(), [])

    def test_invalid_verdict_ignored(self):
        key = _headline_key(self.nf._news_cache[0].headline)
        self.nf.apply_llm_sentiment({key: "GARBAGE"})
        self.assertNotIn(key, self.nf._llm_sentiment)


class BatchClassifyTests(unittest.TestCase):
    def _ai(self, returned):
        from engine.ai.decision import TieredAI
        ai = TieredAI.__new__(TieredAI)
        ai.client = object()  # available=True 흉내용 아님 — _call 직접 스텁
        async def fake_call(prompt, fallback, **kw):
            return {"sentiments": returned} if returned is not None else fallback
        ai._call = fake_call
        # available property는 client is not None
        return ai

    def test_normalizes_and_pads(self):
        ai = self._ai(["BULLISH", "bad", "BEARISH"])   # 2번째 비정상
        out = asyncio.run(ai.classify_news_sentiment_batch(["a", "b", "c"]))
        self.assertEqual(out, ["BULLISH", "NEUTRAL", "BEARISH"])

    def test_length_mismatch_padded(self):
        ai = self._ai(["BEARISH"])   # 1개만 반환
        out = asyncio.run(ai.classify_news_sentiment_batch(["a", "b"]))
        self.assertEqual(out, ["BEARISH", "NEUTRAL"])

    def test_empty_input(self):
        ai = self._ai([])
        self.assertEqual(asyncio.run(ai.classify_news_sentiment_batch([])), [])


if __name__ == "__main__":
    unittest.main()
