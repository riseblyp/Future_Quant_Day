"""
News → realized market-move learning loop.

Every news item the system sees becomes a pending observation:
  { seen_at, headline, keywords, anchor_prices }

~10 minutes later we snapshot prices again and record the absolute
% move of each asset. Per-keyword EWMA stats accumulate over time so
the scoring layer can blend in an *empirical* estimate of each keyword's
market impact — not just a hand-tuned tier weight.

Persisted to memory_store/news_empirical.json across restarts.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time as time_module
from typing import Dict, List, Optional, Set

logger = logging.getLogger("NewsLearn")

# Observation lag — news impact usually plays out in first 5-15 min.
# 10 min is a decent middle ground.
RESOLVE_AFTER_SEC = 10 * 60
# Upper bound on how long we keep a pending item before giving up.
MAX_PENDING_SEC = 60 * 60
# EWMA smoothing — higher = more weight to recent. 0.15 ≈ ~6-7 obs half-life.
EWMA_ALPHA = 0.15
# Cap on the empirical boost so a single runaway keyword can't dominate.
MAX_EMPIRICAL_PTS = 35.0

# Drop obviously boilerplate words from the keyword extractor.
# 확장: "contractors, verizon, publicly, fines, pressure, nears" 같은 우연
# 공출현 단어가 학습을 지배하던 문제. 인과성 낮은 일반 동사·서술어·뉴스
# 상용구 대거 추가. 키워드 개수가 줄어도 신호 대 잡음비가 개선됨.
_STOP = {
    "the", "a", "an", "and", "or", "but", "of", "to", "for", "on", "in",
    "with", "by", "at", "as", "is", "are", "was", "were", "be", "been",
    "has", "have", "had", "do", "does", "did", "will", "would", "can",
    "could", "should", "may", "might", "must", "from", "that", "this",
    "it", "its", "he", "she", "they", "them", "their", "his", "her",
    "we", "our", "you", "your", "i", "my", "me", "not", "no", "yes",
    "also", "more", "most", "some", "any", "all", "if", "then", "so",
    "up", "down", "over", "under", "out", "off", "about", "into",
    "than", "very", "just", "only", "new", "old", "year", "years",
    "day", "days", "week", "month", "now", "today", "after", "before",
    "says", "said", "say", "vs", "amid", "among", "live", "updates",
    # 확장: 뉴스 상용구·약한 서술어 (공출현은 많지만 인과성 낮음)
    "reports", "report", "reported", "publishes", "published", "publishing",
    "publicly", "announced", "announces", "announcement", "shares", "share",
    "sharing", "statement", "statements", "comment", "comments", "commented",
    "percent", "pressure", "confirmation", "confirmed", "confirm", "nears",
    "near", "include", "including", "according", "since", "while", "during",
    "around", "through", "per", "like", "likely", "unlikely", "possibly",
    "possible", "expected", "expecting", "expects", "seen", "sees", "seeing",
    "due", "despite", "although", "though", "however", "whether", "within",
    "without", "upon", "because", "since", "against", "toward", "towards",
    "contractors", "contractor", "company", "companies", "group", "groups",
    "team", "teams", "plan", "plans", "planning", "planned", "deal", "deals",
    "influence", "influenced", "public", "private", "sources", "source",
    "official", "officials", "people", "person", "spokesman", "spokesperson",
    "executive", "executives", "leader", "leaders", "meeting", "meetings",
    "statement", "issue", "issues", "issued", "issuing", "fines", "fined",
    "sparked", "sparks", "triggered", "triggers", "heated", "designed", "counter",
    "first", "second", "third", "fourth", "fifth", "last", "next", "previous",
    "major", "minor", "large", "small", "big", "little", "many", "few",
    "high", "low", "higher", "lower", "highest", "lowest", "top", "bottom",
    "good", "bad", "better", "worse", "best", "worst", "great", "poor",
    "right", "wrong", "same", "different", "another", "other", "others",
    "make", "makes", "making", "made", "take", "takes", "taking", "took",
    "give", "gives", "giving", "gave", "come", "comes", "coming", "came",
    "show", "shows", "showing", "showed", "find", "finds", "finding", "found",
    "look", "looks", "looking", "looked", "want", "wants", "wanting", "wanted",
    "need", "needs", "needing", "needed", "try", "tries", "trying", "tried",
    "use", "uses", "using", "used", "work", "works", "working", "worked",
    "call", "calls", "calling", "called", "put", "puts", "putting",
    "add", "adds", "adding", "added", "turn", "turns", "turning", "turned",
    "move", "moves", "moving", "moved", "keep", "keeps", "keeping", "kept",
    "let", "lets", "letting", "begin", "begins", "beginning", "began", "begun",
    "start", "starts", "starting", "started", "end", "ends", "ending", "ended",
    "continue", "continues", "continuing", "continued", "stop", "stops", "stopped",
    "help", "helps", "helping", "helped", "mean", "means", "meaning", "meant",
    "vance's", "biden's", "trump's", "fed's", "china's", "russia's", "iran's",
}
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z'-]{2,}")


def extract_keywords(headline: str, summary: str = "") -> Set[str]:
    """Pull content-bearing lowercase tokens for keyword stats."""
    text = f"{headline} {summary}".lower()
    toks = _WORD_RE.findall(text)
    out = set()
    for t in toks:
        if len(t) < 3 or t in _STOP:
            continue
        out.add(t)
    return out


class NewsLearner:
    def __init__(self, memory_root: str):
        self.path = os.path.join(memory_root, "news_empirical.json")
        self.lock = threading.Lock()
        self._load()
        # Latest known prices — updated externally each scan by run.py
        # Used both when recording a pending item and when resolving one.
        self.latest_prices: Dict[str, float] = {}

    # ── persistence ──────────────────────────────────────────
    def _load(self):
        self.data = {
            "version": 1,
            "kw_stats": {},   # kw -> {hits, ewma_move_pct}
            "pending": [],    # [{seen_at, headline_key, keywords, anchor}]
        }
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if isinstance(saved, dict) and saved.get("version") == 1:
                    self.data.update(saved)
                # 확장된 stop-word 리스트로 과거에 쌓인 잡음 키워드 1회 청소.
                # 5,998개 중 "publicly/contractors/pressure" 등이 상위권에 있던 문제.
                cleaned = {k: v for k, v in self.data.get("kw_stats", {}).items()
                           if k not in _STOP}
                removed = len(self.data.get("kw_stats", {})) - len(cleaned)
                if removed > 0:
                    self.data["kw_stats"] = cleaned
                    logger.info("news_empirical cleanup: removed %d stopword-kws", removed)
            except Exception as e:
                logger.warning("news_empirical load failed: %s", e)

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, separators=(",", ":"))
            os.replace(tmp, self.path)
        except Exception as e:
            logger.warning("news_empirical save failed: %s", e)

    # ── hooks called from engine ─────────────────────────────
    def update_prices(self, prices: Dict[str, float]):
        """Called by run.py after each scan so anchors/resolve have
        real numbers to work with."""
        self.latest_prices = {k: float(v) for k, v in prices.items() if v}

    def record(self, headline: str, summary: str = ""):
        """Register a news item to observe. Idempotent per-headline."""
        with self.lock:
            key = headline.strip().lower()[:80]
            # dedup: if already pending, skip
            for p in self.data["pending"]:
                if p.get("k") == key:
                    return
            kws = list(extract_keywords(headline, summary))
            if not kws:
                return
            entry = {
                "k": key,
                "t": time_module.time(),
                "kw": kws[:20],
                "anchor": dict(self.latest_prices),
            }
            self.data["pending"].append(entry)

    def resolve_pending(self):
        """Promote any pending item that's been sitting for RESOLVE_AFTER_SEC
        seconds — compute realized move vs. anchor, update EWMA stats."""
        now = time_module.time()
        still_pending = []
        updated = 0
        with self.lock:
            kw_stats = self.data.setdefault("kw_stats", {})
            for p in self.data["pending"]:
                age = now - p["t"]
                if age < RESOLVE_AFTER_SEC:
                    # Fill anchor if we didn't have prices at record time.
                    if not p.get("anchor") and self.latest_prices:
                        p["anchor"] = dict(self.latest_prices)
                    still_pending.append(p)
                    continue
                if age > MAX_PENDING_SEC:
                    continue  # too old, give up
                anchor = p.get("anchor") or {}
                if not anchor or not self.latest_prices:
                    # Couldn't anchor — drop silently.
                    continue
                moves = []
                for sym, a in anchor.items():
                    b = self.latest_prices.get(sym)
                    if not a or not b:
                        continue
                    moves.append(abs(b - a) / a * 100.0)  # absolute %
                if not moves:
                    continue
                realized = max(moves)
                for kw in p.get("kw", []):
                    s = kw_stats.get(kw) or {"hits": 0, "ewma": 0.0}
                    s["hits"] = int(s.get("hits", 0)) + 1
                    prev = float(s.get("ewma", 0.0))
                    s["ewma"] = prev * (1 - EWMA_ALPHA) + realized * EWMA_ALPHA
                    kw_stats[kw] = s
                updated += 1

            self.data["pending"] = still_pending
            if updated:
                self._save()
                logger.info("NewsLearn: resolved %d obs, pending=%d, kws=%d",
                            updated, len(still_pending), len(kw_stats))

    # ── scoring hook ─────────────────────────────────────────
    def empirical_score(self, headline: str, summary: str = "") -> float:
        """Estimate 0..MAX_EMPIRICAL_PTS based on which matched keywords
        have historically preceded larger realized moves."""
        kw_stats = self.data.get("kw_stats") or {}
        if not kw_stats:
            return 0.0
        kws = extract_keywords(headline, summary)
        # Take the max EWMA across matched keywords — avoids double-counting
        # common words, rewards presence of any well-correlated term.
        best = 0.0
        total_hits = 0
        for kw in kws:
            s = kw_stats.get(kw)
            if not s:
                continue
            hits = int(s.get("hits", 0))
            # 5회 미만은 우연 공출현 가능성이 높아 신뢰 불가. 2→5로 상향.
            if hits < 5:
                continue
            total_hits += hits
            ewma = float(s.get("ewma", 0.0))
            # Confidence: down-weight until we have ~20 observations.
            # 10→20으로 상향 — 통계적 유의성 확보 후에만 full weight 적용.
            conf = min(1.0, hits / 20.0)
            best = max(best, ewma * conf)
        # Map % move → points. 1% typical move → ~20pt, 2% → ~40pt (capped).
        pts = best * 20.0
        return min(MAX_EMPIRICAL_PTS, pts)

    def stats_snapshot(self, top_n: int = 20) -> List[dict]:
        """For debugging / UI if we ever want to surface it."""
        kw_stats = self.data.get("kw_stats") or {}
        out = [
            {"kw": k, "hits": v.get("hits", 0), "ewma": round(v.get("ewma", 0.0), 3)}
            for k, v in kw_stats.items()
        ]
        out.sort(key=lambda x: x["ewma"], reverse=True)
        return out[:top_n]
