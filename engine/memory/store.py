"""
4-tier hierarchical memory with tag-based retrieval.

L0: Working (in-memory, today only)
L1: Short-term (daily summaries, 7 days)
L2: Medium-term (weekly summaries, 4 weeks)
L3: Long-term (monthly summaries + pattern library, permanent)
"""
import json
import logging
import os
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Set

import numpy as np

logger = logging.getLogger("Memory")
_BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "memory_store")


def _ensure():
    for d in ["narrative", "reactions", "correlation",
              "L1_daily", "L2_weekly", "L3_permanent", "self_stats"]:
        os.makedirs(os.path.join(_BASE, d), exist_ok=True)

_ensure()

def _read_json(path: str, default=None):
    if not os.path.exists(path): return default if default is not None else []
    try:
        with open(path, "r", encoding="utf-8") as f: return json.load(f)
    except Exception: return default if default is not None else []

def _write_json(path: str, data, max_items: int = 0):
    if max_items > 0 and isinstance(data, list) and len(data) > max_items:
        data = data[-max_items:]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False, default=str)

def _read_text(path: str, default: str = "") -> str:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f: return f.read().strip()
    return default

def _write_text(path: str, text: str):
    with open(path, "w", encoding="utf-8") as f: f.write(text.strip())


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# NARRATIVE + ATTENTION + MACRO STATE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def load_narrative() -> str:
    return _read_text(os.path.join(_BASE, "narrative", "current.txt"), "First session. No narrative.")

def save_narrative(t: str):
    _write_text(os.path.join(_BASE, "narrative", "current.txt"), t)

def load_attention() -> str:
    return _read_text(os.path.join(_BASE, "narrative", "attention.txt"), "No focus set.")

def save_attention(t: str):
    _write_text(os.path.join(_BASE, "narrative", "attention.txt"), t)

def load_macro_state() -> dict:
    """지정학 단계, 금리 전망, OPEX 등 매크로 상태."""
    return _read_json(os.path.join(_BASE, "narrative", "macro.json"), {
        "geopolitical_stage": "unknown",   # calm/tension/sanctions/military/war/ceasefire
        "rate_expectation": "unknown",     # cuts_3/cuts_1/hold/hike
        "dominant_theme": "unknown",       # war/tariff/ai_bubble/rate_cut/earnings
        "sell_the_news_regime": False,      # 최근 호재에 하락 패턴 여부
        "opex_week": False,
        "month_end_near": False,
        "updated": "",
    })

def save_macro_state(state: dict):
    state["updated"] = datetime.now(timezone.utc).isoformat()
    _write_json(os.path.join(_BASE, "narrative", "macro.json"), state)

def load_topics() -> str:
    """AI가 정리한 오늘의 핵심 토픽 목록."""
    return _read_text(os.path.join(_BASE, "narrative", "topics.txt"), "")

def save_topics(topics: str):
    _write_text(os.path.join(_BASE, "narrative", "topics.txt"), topics)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CORRELATION REGIME
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def compute_correlations(price_data: Dict[str, list], window: int = 24) -> Dict[str, float]:
    corrs = {}
    syms = list(price_data.keys())
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            a, b = syms[i], syms[j]
            pa, pb = price_data[a], price_data[b]
            n = min(len(pa), len(pb), window + 1)
            if n < 6: continue
            ra = np.diff(pa[-n:]) / np.array(pa[-n:-1])
            rb = np.diff(pb[-n:]) / np.array(pb[-n:-1])
            mask = np.isfinite(ra) & np.isfinite(rb)
            if mask.sum() < 5: continue
            c = float(np.corrcoef(ra[mask], rb[mask])[0, 1])
            if np.isfinite(c): corrs[f"{a}_{b}"] = round(c, 2)
    return corrs

def load_corr_regime() -> dict:
    return _read_json(os.path.join(_BASE, "correlation", "current.json"), {})

def save_corr_regime(regime: dict):
    _write_json(os.path.join(_BASE, "correlation", "current.json"), regime)

def save_corr_snapshot(snap: dict):
    path = os.path.join(_BASE, "correlation", "history.json")
    data = _read_json(path)
    data.append(snap)
    _write_json(path, data, max_items=200)

def format_corr_for_ai(regime: dict) -> str:
    """
    상관관계를 있는 그대로 기술. 정상/비정상 판단을 하지 않음.
    AI가 narrative 맥락에서 직접 해석.

    예: "NQ_Gold:+0.80 NQ_VIX:+0.24 NQ_TNX:+0.39"
    → AI가 "리스크온 장세: 나스닥/금/채권 동반 상승" 해석
    → 또는 "유동성 과잉: 모든 자산 동반 상승" 해석

    이전 대비 변화만 delta로 표시 (판단 아닌 사실):
    "NQ_Gold:+0.80(prev:-0.10 Δ+0.90)"
    """
    cur = regime.get("correlations", {})
    prev = regime.get("prev_correlations", {})
    if not cur: return "corr:N/A"
    parts = []
    for pair, val in cur.items():
        pv = prev.get(pair)
        if pv is not None:
            delta = val - pv
            # 큰 변화만 delta 표시 (사실 기술, 판단 아님)
            if abs(delta) > 0.2:
                parts.append(f"{pair}:{val:+.2f}(Δ{delta:+.2f})")
            else:
                parts.append(f"{pair}:{val:+.2f}")
        else:
            parts.append(f"{pair}:{val:+.2f}")
    ai_note = regime.get("ai_interpretation", "")
    result = " ".join(parts)
    if ai_note: result += f" [{ai_note[:60]}]"
    return result


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# REACTIONS (이벤트 → 전체 자산군 반응)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def save_reaction(event_type: str, reaction: dict):
    path = os.path.join(_BASE, "reactions", f"{event_type}.json")
    data = _read_json(path)
    data.append(reaction)
    _write_json(path, data, max_items=100)

def find_reactions(event_type: str, tags: Set[str] = None, limit: int = 3) -> List[dict]:
    data = _read_json(os.path.join(_BASE, "reactions", f"{event_type}.json"))
    if not data: return []
    if tags:
        scored = []
        for r in data:
            r_tags = set(r.get("tags", []))
            overlap = len(tags & r_tags)
            if overlap > 0: scored.append((overlap, r))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s[1] for s in scored[:limit]]
    return data[-limit:]

def format_reactions_for_ai(reactions: List[dict]) -> str:
    if not reactions: return "no similar history"
    parts = []
    for r in reactions[-3:]:
        moves = r.get("moves", {})
        mv = " ".join(f"{k}:{v.get('5m','?')}/{v.get('30m','?')}" for k, v in list(moves.items())[:4])
        parts.append(f"{r.get('date','')}: surprise:{r.get('surprise','')} "
                     f"narrative:{r.get('narrative','')[:20]} {mv} => {r.get('lesson','')[:50]}")
    return " || ".join(parts)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# L0: SESSION (당일, in-memory)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_session_trades: List[dict] = []
_session_date: Optional[str] = None
_session_key_levels: Dict[str, dict] = {}  # symbol -> {day_high, day_low, vwap, vpoc, ...}

def get_session_trades() -> List[dict]:
    global _session_trades, _session_date
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if _session_date != today:
        _session_trades = []; _session_date = today
    return _session_trades

def add_session_trade(trade: dict):
    get_session_trades().append(trade)

def update_key_levels(symbol: str, levels: dict):
    _session_key_levels[symbol] = levels

def get_key_levels(symbol: str) -> dict:
    return _session_key_levels.get(symbol, {})

def get_session_summary() -> str:
    trades = get_session_trades()
    if not trades: return "today: 0 trades"
    wins = sum(1 for t in trades if t.get("pnl", 0) > 0)
    losses = sum(1 for t in trades if t.get("pnl", 0) < 0)
    total = sum(t.get("pnl", 0) for t in trades)
    ps = f"+${total:.0f}" if total >= 0 else f"-${abs(total):.0f}"
    last = trades[-1]
    return (f"today:{len(trades)}t {wins}W/{losses}L {ps} | "
            f"last:{last.get('action','')}@{last.get('price',0):.0f} pnl:{last.get('pnl',0):+.0f}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# L1: DAILY SUMMARIES (7일 보존)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def save_daily_summary(date_str: str, summary: dict):
    """AI가 압축한 일일 요약 저장."""
    summary["date"] = date_str
    summary.setdefault("tags", [])
    _write_json(os.path.join(_BASE, "L1_daily", f"{date_str}.json"), summary)

def load_daily_summaries(days: int = 7) -> List[dict]:
    d = os.path.join(_BASE, "L1_daily")
    if not os.path.exists(d): return []
    files = sorted(f for f in os.listdir(d) if f.endswith(".json"))
    result = []
    for f in files[-days:]:
        data = _read_json(os.path.join(d, f), {})
        if data: result.append(data)
    return result

def format_daily_for_ai(days: int = 3) -> str:
    summaries = load_daily_summaries(days)
    if not summaries: return "no recent daily summaries"
    parts = []
    for s in summaries[-days:]:
        parts.append(f"{s.get('date','')}: {s.get('summary','')[:120]}")
    return " || ".join(parts)

def cleanup_old_dailies(keep_days: int = 7):
    d = os.path.join(_BASE, "L1_daily")
    if not os.path.exists(d): return
    cutoff = (datetime.now(timezone.utc) - timedelta(days=keep_days)).strftime("%Y-%m-%d")
    for f in os.listdir(d):
        if f.endswith(".json") and f[:10] < cutoff:
            os.remove(os.path.join(d, f))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# L2: WEEKLY SUMMARIES (4주 보존)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def save_weekly_summary(week_str: str, summary: dict):
    summary["week"] = week_str
    _write_json(os.path.join(_BASE, "L2_weekly", f"{week_str}.json"), summary)

def load_weekly_summaries(weeks: int = 4) -> List[dict]:
    d = os.path.join(_BASE, "L2_weekly")
    if not os.path.exists(d): return []
    files = sorted(f for f in os.listdir(d) if f.endswith(".json"))
    return [_read_json(os.path.join(d, f), {}) for f in files[-weeks:]]

def format_weekly_for_ai(weeks: int = 2) -> str:
    sums = load_weekly_summaries(weeks)
    if not sums: return "no weekly summaries"
    return " || ".join(f"{s.get('week','')}: {s.get('summary','')[:100]}" for s in sums[-weeks:])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# L3: PERMANENT PATTERNS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def load_patterns() -> List[dict]:
    return _read_json(os.path.join(_BASE, "L3_permanent", "patterns.json"))

def save_patterns(patterns: List[dict]):
    _write_json(os.path.join(_BASE, "L3_permanent", "patterns.json"), patterns, max_items=50)

def add_pattern(pattern: dict):
    pats = load_patterns()
    pats.append(pattern)
    save_patterns(pats)

def find_patterns_by_tags(tags: Set[str], limit: int = 3) -> List[dict]:
    pats = load_patterns()
    if not pats: return []
    scored = []
    for p in pats:
        p_tags = set(p.get("tags", []))
        overlap = len(tags & p_tags)
        if overlap > 0:
            recency = 1.0  # could weight by date
            scored.append((overlap * recency, p))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s[1] for s in scored[:limit]]

def format_patterns_for_ai(tags: Set[str]) -> str:
    pats = find_patterns_by_tags(tags)
    if not pats: return "no matching patterns"
    return " || ".join(f"[{','.join(p.get('tags',[])[:3])}] {p.get('pattern','')[:80]}" for p in pats)

def load_monthly_summaries() -> List[dict]:
    return _read_json(os.path.join(_BASE, "L3_permanent", "monthly.json"))

def save_monthly_summary(summary: dict):
    data = load_monthly_summaries()
    data.append(summary)
    _write_json(os.path.join(_BASE, "L3_permanent", "monthly.json"), data, max_items=24)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SELF-TRADING STATISTICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def compute_self_stats(trade_history_path: str = None) -> dict:
    """
    매매 기록에서 자기 패턴 통계 계산.

    trade_history.json은 엔트리/엑싯/BLOCKED 를 전부 개별 row로 저장한다.
    기존 구현은 row 수를 그대로 `total`로 써서 WR이 왜곡됨(예: 10건 승리 / 57 row
    = 18% 로 보임). 여기서는 **엔트리-엑싯 쌍**을 one "trade" 로 세고, 엑싯 row의
    pnl을 기준으로 win/loss 집계.
    """
    if trade_history_path is None:
        trade_history_path = os.path.join(os.path.dirname(_BASE), "trade_history.json")
    trades = _read_json(trade_history_path)
    if not trades:
        return {"total": 0, "note": "insufficient data"}

    # 엔트리-엑싯 쌍 재구성 (심볼별).
    by_sym: Dict[str, list] = {}
    for t in trades:
        by_sym.setdefault(t.get("symbol", "?"), []).append(t)

    pairs: List[dict] = []  # 한 pair = {entry, exit, pnl}
    for sym, rows in by_sym.items():
        rows = [r for r in rows if r.get("timestamp")]
        rows.sort(key=lambda r: r.get("timestamp", ""))
        entry = None
        for r in rows:
            act = r.get("action", "")
            if act.startswith("TREND_") and entry is None:
                entry = r
            elif entry is not None and ("EXIT" in act):
                pairs.append({
                    "symbol": sym,
                    "entry_ts": entry.get("timestamp", ""),
                    "exit_ts": r.get("timestamp", ""),
                    "setup": entry.get("setup") or r.get("setup") or "unknown",
                    "pnl": r.get("pnl", 0.0),
                })
                entry = None
            # BLOCKED/CANCEL은 무시. (rows filter 아님 — 그대로 건너뜀.)

    total = len(pairs)
    if total < 3:
        stats = {"total": total, "note": "insufficient pairs (<3)"}
        _write_json(os.path.join(_BASE, "self_stats", "latest.json"), stats)
        return stats

    wins = [p for p in pairs if p["pnl"] > 0]
    losses = [p for p in pairs if p["pnl"] < 0]
    wr = len(wins) / total if total > 0 else 0.0

    # 시간대별 (엔트리 타임스탬프 기준, ET 아님 주의 — 저장이 ET ISO)
    hour_stats: Dict[str, dict] = {}
    for p in pairs:
        ts = p["entry_ts"]
        if len(ts) < 13:
            continue
        try:
            h = int(ts[11:13])
        except (ValueError, IndexError):
            continue
        bucket = f"{h:02d}"
        d = hour_stats.setdefault(bucket, {"w": 0, "l": 0})
        if p["pnl"] > 0:
            d["w"] += 1
        elif p["pnl"] < 0:
            d["l"] += 1

    # 셋업별
    setup_stats: Dict[str, dict] = {}
    for p in pairs:
        setup = p["setup"]
        d = setup_stats.setdefault(setup, {"w": 0, "l": 0, "pnl": 0.0})
        if p["pnl"] > 0:
            d["w"] += 1
        elif p["pnl"] < 0:
            d["l"] += 1
        d["pnl"] = round(d["pnl"] + p["pnl"], 2)

    stats = {
        "total": total,
        "win_rate": round(wr, 3),
        "avg_win": round(sum(p["pnl"] for p in wins) / len(wins), 1) if wins else 0,
        "avg_loss": round(sum(p["pnl"] for p in losses) / len(losses), 1) if losses else 0,
        "total_pnl": round(sum(p["pnl"] for p in pairs), 2),
        "by_hour": hour_stats,
        "by_setup": setup_stats,
    }
    _write_json(os.path.join(_BASE, "self_stats", "latest.json"), stats)
    return stats

def load_self_stats() -> dict:
    return _read_json(os.path.join(_BASE, "self_stats", "latest.json"), {})

def _et_session(hour: int) -> str:
    """ET 시각(시) → 세션 버킷 (shadow_tracker.et_session과 동일 정의)."""
    if hour >= 19 or hour < 2: return "ASIA"
    if hour < 7: return "LONDON"
    if hour < 9: return "NYPRE"
    if hour < 12: return "NYAM"
    if hour < 16: return "NYPM"
    return "OFF"


def format_recent_cases_for_ai(symbol: str, et_hour: int, limit: int = 3,
                               trade_history_path: str = None) -> str:
    """같은 자산·세션의 최근 완료거래 K건을 구체적 사례로 제시 (집계 통계 대용).

    집계("AI_SHORT 3W/13L")는 '이번엔 다르다'로 합리화되지만, 같은 맥락의 구체적
    과거 거래(날짜·방향·손익·당시 판단근거)는 무시하기 어렵다 — AI는 사례로 더 잘 배운다.
    trade_history.json의 진입(TREND_)→청산(EXIT_) 페어를 복원해 사용.
    """
    if trade_history_path is None:
        trade_history_path = os.path.join(os.path.dirname(_BASE), "trade_history.json")
    trades = _read_json(trade_history_path)
    if not trades:
        return ""
    sess = _et_session(et_hour)
    open_e = None
    cases = []
    for t in trades:
        if t.get("symbol") != symbol:
            continue
        act = t.get("action", "")
        if act in ("TREND_LONG", "TREND_SHORT"):
            open_e = {"ts": t.get("timestamp", ""),
                      "dir": "LONG" if act.endswith("LONG") else "SHORT",
                      "reason": t.get("reason", "")}
        elif act.startswith("EXIT_") and open_e:
            open_e["pnl"] = float(t.get("pnl", 0) or 0)
            cases.append(open_e)
            open_e = None
    # 같은 세션 거래만, 최근순
    def _hour_of(ts: str):
        try:
            return datetime.fromisoformat(ts).hour  # ts는 이미 ET 오프셋(-04:00)
        except Exception:
            return -1
    sel = [c for c in cases if _et_session(_hour_of(c["ts"])) == sess][-limit:]
    if not sel:
        return ""
    parts = []
    for c in reversed(sel):
        dd = c["ts"][5:16].replace("T", " ")
        rs = (c.get("reason", "") or "").split("]")[-1].strip()[:38]
        parts.append(f"{dd} {c['dir']} {c['pnl']:+.0f}({rs})")
    return f"recent_cases[{symbol} {sess}]: " + " | ".join(parts)


def format_self_stats_for_ai() -> str:
    s = load_self_stats()
    if not s or s.get("total", 0) < 5: return "self_stats: insufficient data"

    parts = [f"total:{s['total']} WR:{s['win_rate']:.0%} avgW:{s['avg_win']:.0f} avgL:{s['avg_loss']:.0f}"]

    # 시간대별 최선/최악
    by_hour = s.get("by_hour", {})
    if by_hour:
        best_h, worst_h = None, None
        best_wr, worst_wr = -1, 2
        for h, v in by_hour.items():
            t = v["w"] + v["l"]
            if t < 3: continue
            wr = v["w"] / t
            if wr > best_wr: best_wr = wr; best_h = h
            if wr < worst_wr: worst_wr = wr; worst_h = h
        if best_h: parts.append(f"best_hour:{best_h}({best_wr:.0%})")
        if worst_h: parts.append(f"worst_hour:{worst_h}({worst_wr:.0%})")

    # 셋업별
    by_setup = s.get("by_setup", {})
    for setup, v in sorted(by_setup.items(), key=lambda x: x[1].get("pnl", 0), reverse=True)[:3]:
        t = v["w"] + v["l"]
        if t < 2: continue
        parts.append(f"{setup}:{v['w']}W/{v['l']}L({v['pnl']:+.0f})")

    return " ".join(parts)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAG-BASED CROSS-LEVEL SEARCH
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def auto_tags(narrative: str, event_name: str = "", corr_anomalies: List[str] = None) -> Set[str]:
    """현재 상황에서 자동으로 관련 태그 생성."""
    tags = set()
    nl = narrative.lower()

    # 매크로 테마
    for kw, tag in [("war", "war"), ("tariff", "tariff"), ("전쟁", "war"),
                    ("관세", "tariff"), ("inflation", "inflation"), ("인플레", "inflation"),
                    ("rate cut", "rate_cut"), ("금리 인하", "rate_cut"),
                    ("recession", "recession"), ("earnings", "earnings"),
                    ("ai", "ai_tech"), ("opec", "opec")]:
        if kw in nl: tags.add(tag)

    # 이벤트
    el = event_name.lower()
    for kw, tag in [("cpi", "cpi"), ("fomc", "fomc"), ("nfp", "nfp"),
                    ("gdp", "gdp"), ("ppi", "ppi"), ("pce", "pce"),
                    ("retail", "retail_sales"), ("housing", "housing")]:
        if kw in el: tags.add(tag)

    # 상관관계 이상
    if corr_anomalies:
        for a in corr_anomalies:
            tags.add(f"corr_{a.lower()}")

    return tags
