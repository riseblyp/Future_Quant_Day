"""
Enhanced AI analyst - provides Gemini with comprehensive context:
  - Technical indicators
  - Market regime
  - Real-time news headlines
  - Economic calendar
  - VIX/Fear&Greed sentiment
  - Multi-timeframe candle data

This is the key differentiator: the AI sees everything a professional trader sees.
"""
import json
import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger("AI_Analyst")


class AIAnalyst:
    def __init__(self, api_key: str):
        self.client = None
        self.model_name = "gemini-2.5-flash"

        if not api_key or api_key == "YOUR_GEMINI_API_KEY":
            logger.warning("Gemini API key not set - AI analyst disabled")
            return

        try:
            from google import genai
            from google.genai import types
            self.client = genai.Client(api_key=api_key)
            self._types = types
            logger.info("AI Analyst initialized with %s", self.model_name)
        except ImportError:
            logger.warning("google-genai not installed - AI analyst disabled")

    @property
    def available(self) -> bool:
        return self.client is not None

    def _format_candles(self, df: pd.DataFrame, bars: int) -> str:
        if df is None or df.empty:
            return "No data"
        recent = df.tail(bars)
        lines = ["T,O,H,L,C,V"]
        total = len(recent)
        for i, (_, row) in enumerate(recent.iterrows()):
            offset = total - 1 - i
            t = "NOW" if offset == 0 else f"T-{offset}"
            lines.append(f"{t},{row['Open']:.2f},{row['High']:.2f},{row['Low']:.2f},{row['Close']:.2f},{row['Volume']:.0f}")
        return "\n".join(lines)

    async def evaluate_entry(
        self,
        symbol: str,
        direction: str,
        setup_reason: str,
        confidence: float,
        regime_desc: str,
        indicators_summary: dict,
        news_context: dict,
        df_5m: pd.DataFrame,
        df_1m: pd.DataFrame,
    ) -> dict:
        """
        Comprehensive AI evaluation of entry signal.
        Unlike the old system which only looked at candles, this provides:
        - News headlines and sentiment
        - Economic calendar
        - VIX/Fear&Greed
        - Full technical context
        """
        if not self.available:
            return {"decision": "PASS", "tp_multiplier": 1.0, "confidence_adj": 0.0,
                    "reason": "AI unavailable - auto pass"}

        candles_5m = self._format_candles(df_5m, 12)
        candles_1m = self._format_candles(df_1m, 15)

        # Build comprehensive context
        news_section = self._format_news(news_context)
        indicators_json = json.dumps(indicators_summary, ensure_ascii=False, indent=1)

        prompt = f"""You are an elite quantitative trading risk manager at a top hedge fund.
A trading bot has generated a '{direction}' entry signal for {symbol}.

YOUR CRITICAL ROLE: Evaluate whether this is a high-quality entry or a trap.
You must consider ALL factors below - especially NEWS and MACRO context that pure technical systems miss.

[SIGNAL DETAILS]
- Asset: {symbol} / Direction: {direction}
- Setup reason: {setup_reason}
- Bot confidence: {confidence:.0%}
- Market regime: {regime_desc}

[TECHNICAL INDICATORS]
{indicators_json}

[NEWS & MACRO CONTEXT - THIS IS CRITICAL]
{news_section}

[5-MINUTE CANDLES (Macro trend)]
{candles_5m}

[1-MINUTE CANDLES (Micro structure)]
{candles_1m}

[EVALUATION GUIDELINES]
1. NEWS OVERRIDE: If there are high-impact bearish news/events and signal is LONG, strongly consider BLOCK.
   Similarly for bullish news + SHORT signal. Breaking news can invalidate any technical setup.
2. EVENT RISK: If CPI/FOMC/NFP is imminent (within 10min), BLOCK unless the signal aligns with expected outcome.
3. VIX SPIKE: If VIX jumped >10% today, only allow signals in the direction of the VIX move (SHORT-biased).
4. WICK TRAP: Check 1m candles for long wicks contradicting signal direction.
5. MOMENTUM CONFIRM: Ensure candle bodies confirm direction, not just wick touches.
6. VOLUME: Verify volume is supporting the move, not drying up.

Respond in JSON only:
{{"decision": "PASS" or "BLOCK", "tp_multiplier": 0.8 to 1.5, "confidence_adj": -0.3 to +0.2, "reason": "Korean explanation in 1-2 sentences"}}

- tp_multiplier: Adjust TP target. Below 1.0 = more conservative, above 1.0 = extend target.
- confidence_adj: Adjust bot's confidence score. Negative = reduce, positive = boost."""

        try:
            response = await self.client.aio.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=self._types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            text = response.text.strip().replace("```json", "").replace("```", "").strip()
            result = json.loads(text)
            # Clamp values
            result["tp_multiplier"] = max(0.5, min(1.5, float(result.get("tp_multiplier", 1.0))))
            result["confidence_adj"] = max(-0.3, min(0.2, float(result.get("confidence_adj", 0.0))))
            return result
        except Exception as e:
            logger.error("AI entry evaluation failed: %s", e)
            return {"decision": "PASS", "tp_multiplier": 1.0, "confidence_adj": 0.0,
                    "reason": "AI timeout - auto pass"}

    async def evaluate_exit(
        self,
        symbol: str,
        pos_state: str,
        current_r: float,
        max_r: float,
        indicators_summary: dict,
        news_context: dict,
        df_1m: pd.DataFrame,
    ) -> dict:
        """AI-driven exit decision when in profit."""
        if not self.available:
            return {"decision": "HOLD", "reason": "AI unavailable - hold"}

        candles_1m = self._format_candles(df_1m, 15)
        news_section = self._format_news(news_context)

        prompt = f"""You are a position management AI for {symbol}, currently {pos_state}.
Current P&L: {current_r:.2f}R (peak: {max_r:.2f}R).

[NEWS CONTEXT]
{news_section}

[INDICATORS]
{json.dumps(indicators_summary, ensure_ascii=False)}

[1-MINUTE CANDLES]
{candles_1m}

Should we EXIT now to lock profits, or HOLD for more?
Consider: If bearish news appeared for a LONG position, EXIT immediately.
JSON response: {{"decision": "HOLD" or "EXIT", "reason": "Korean 1 sentence"}}"""

        try:
            response = await self.client.aio.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=self._types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            text = response.text.strip().replace("```json", "").replace("```", "").strip()
            return json.loads(text)
        except Exception as e:
            logger.error("AI exit evaluation failed: %s", e)
            return {"decision": "HOLD", "reason": "AI timeout - hold"}

    def _format_news(self, news_context: dict) -> str:
        if not news_context:
            return "No news data available"

        lines = []

        # Headlines
        headlines = news_context.get("news_headlines", [])
        if headlines:
            lines.append(f"[RECENT HEADLINES] (bias: {news_context.get('news_bias', 'MIXED')})")
            for h in headlines[:8]:
                mins = h.get("minutes_ago", 0)
                lines.append(f"  [{h['sentiment']}] ({mins}min ago) {h['headline']}")
        else:
            lines.append("[NO RECENT HEADLINES]")

        # Economic events
        events = news_context.get("upcoming_economic_events", [])
        if events:
            lines.append("\n[UPCOMING ECONOMIC EVENTS]")
            for e in events:
                lines.append(f"  [{e['impact']}] {e['name']} in {e['minutes_until']}min "
                             f"(forecast: {e.get('forecast', 'N/A')}, prev: {e.get('previous', 'N/A')})")

        # Sentiment
        fg = news_context.get("fear_greed")
        fg_label = news_context.get("fear_greed_label", "N/A")
        vix = news_context.get("vix")
        vix_chg = news_context.get("vix_change_pct")

        lines.append(f"\n[SENTIMENT] Fear&Greed: {fg} ({fg_label}) | VIX: {vix} (change: {vix_chg}%)")

        return "\n".join(lines)
