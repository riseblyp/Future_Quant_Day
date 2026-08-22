"""
Yahoo Finance data feed - historical OHLCV, WebSocket live quotes, option chains.
Cleaned and streamlined from original market_data.py.
"""
import logging
import threading
import time as time_module
from datetime import datetime, timezone
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger("Yahoo_Feed")


class YahooFeed:
    CACHE_TTLS = {"1m": 15, "5m": 60, "60m": 900, "1h": 900, "1d": 3600}
    RATE_LIMIT_BASE_BACKOFF = 120
    RATE_LIMIT_MAX_BACKOFF = 1800

    def __init__(self, live_symbols: Iterable[str], live_age_limit: int = 20):
        self.live_symbols = sorted({s for s in live_symbols if s})
        self.live_age_limit = live_age_limit
        self._lock = threading.RLock()
        self._history_cache: Dict[tuple, Tuple[float, pd.DataFrame]] = {}
        self._latest_quotes: Dict[str, dict] = {}
        self._live_bars_1m: Dict[str, Dict[pd.Timestamp, dict]] = {}
        self._last_day_volume: Dict[str, int] = {}
        self._backoff_until: Dict[str, float] = {}
        self._backoff_count: Dict[str, int] = {}
        self._ws = None
        self._ws_thread = None
        self._stop = threading.Event()

    def start(self):
        if not self.live_symbols or self._ws_thread is not None:
            return
        self._ws_thread = threading.Thread(target=self._run_ws, name="YahooWS", daemon=True)
        self._ws_thread.start()
        logger.info("Yahoo WebSocket started for: %s", ", ".join(self.live_symbols))

    def stop(self):
        self._stop.set()
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass

    def is_live_fresh(self, symbol: str) -> bool:
        age = self.quote_age(symbol)
        return age is not None and age <= self.live_age_limit

    def quote_age(self, symbol: str) -> Optional[float]:
        with self._lock:
            q = self._latest_quotes.get(symbol)
        if not q or "timestamp" not in q:
            return None
        return round((datetime.now(timezone.utc) - q["timestamp"]).total_seconds(), 2)

    def get_latest_quote(self, symbol: str) -> Optional[dict]:
        with self._lock:
            q = self._latest_quotes.get(symbol)
            return dict(q) if q else None

    def get_history(self, symbol: str, period: str, interval: str,
                    auto_adjust: bool = True, prepost: bool = True) -> pd.DataFrame:
        norm_interval = "60m" if interval == "1h" else interval
        if symbol in self.live_symbols and norm_interval in {"1m", "5m", "60m"}:
            base = self._download(symbol, period, "1m", auto_adjust, prepost)
            live = self._live_1m_df(symbol)
            merged = self._merge(base, live)
            return merged if norm_interval == "1m" else self._resample(merged, norm_interval)
        return self._download(symbol, period, norm_interval, auto_adjust, prepost)

    def get_option_chain(self, symbol: str, expiry_idx: int = 0):
        tk = yf.Ticker(symbol)
        exps = list(tk.options)
        if not exps:
            return None, None
        exp = exps[min(expiry_idx, len(exps) - 1)]
        return tk.option_chain(exp), exp

    def get_option_expirations(self, symbol: str):
        return list(yf.Ticker(symbol).options)

    # --- WebSocket ---
    def _run_ws(self):
        while not self._stop.is_set():
            try:
                self._ws = yf.WebSocket(verbose=False)
                self._ws.subscribe(self.live_symbols)
                self._ws.listen(self._on_message)
            except Exception as e:
                if self._stop.is_set():
                    break
                logger.warning("Yahoo WS disconnected: %s", e)
                time_module.sleep(3)
            finally:
                self._ws = None

    def _on_message(self, msg: dict):
        symbol = msg.get("id")
        price = msg.get("price")
        raw_time = msg.get("time")
        if not symbol or price is None or raw_time is None:
            return
        try:
            price = float(price)
            ts = pd.Timestamp(int(raw_time), unit="ms", tz="UTC")
        except Exception:
            return

        day_vol = int(msg.get("day_volume", 0) or 0)
        with self._lock:
            self._latest_quotes[symbol] = {
                "price": price, "timestamp": ts.to_pydatetime(),
                "bid": float(msg.get("bid", 0) or 0),
                "ask": float(msg.get("ask", 0) or 0),
                "day_volume": day_vol,
            }
            minute_key = ts.floor("1min")
            bars = self._live_bars_1m.setdefault(symbol, {})
            bar = bars.get(minute_key)
            prev_vol = self._last_day_volume.get(symbol)
            vol_inc = (day_vol - prev_vol) if prev_vol is not None and day_vol >= prev_vol else 0
            self._last_day_volume[symbol] = day_vol

            if bar is None:
                bars[minute_key] = {"Open": price, "High": price, "Low": price, "Close": price, "Volume": vol_inc}
            else:
                bar["High"] = max(bar["High"], price)
                bar["Low"] = min(bar["Low"], price)
                bar["Close"] = price
                bar["Volume"] += vol_inc

            cutoff = minute_key - pd.Timedelta(days=2)
            for k in [k for k in bars if k < cutoff]:
                del bars[k]

    # --- Download ---
    def _download(self, symbol: str, period: str, interval: str,
                  auto_adjust: bool = True, prepost: bool = True) -> pd.DataFrame:
        key = (symbol, period, interval, auto_adjust, prepost)
        ttl = self.CACHE_TTLS.get(interval, 120)
        now = time_module.time()

        with self._lock:
            cached = self._history_cache.get(key)
            if cached and (now - cached[0]) <= ttl:
                return cached[1].copy()
            if now < self._backoff_until.get(symbol, 0):
                return cached[1].copy() if cached else pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

        try:
            df = yf.download(symbol, period=period, interval=interval,
                             progress=False, auto_adjust=auto_adjust,
                             prepost=prepost, threads=False)
            norm = self._normalize(df)
        except Exception as e:
            if "429" in str(e).lower() or "too many" in str(e).lower():
                self._register_backoff(symbol)
                with self._lock:
                    stale = self._history_cache.get(key)
                if stale:
                    return stale[1].copy()
            raise

        with self._lock:
            self._history_cache[key] = (now, norm.copy())
            self._backoff_until.pop(symbol, None)
            self._backoff_count.pop(symbol, None)
        return norm

    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        n = df.copy()
        if isinstance(n.columns, pd.MultiIndex):
            n.columns = n.columns.get_level_values(0)
        keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in n.columns]
        n = n[keep]
        if n.index.tz is None:
            n.index = n.index.tz_localize("UTC")
        else:
            n.index = n.index.tz_convert("UTC")
        return n.sort_index()

    def _live_1m_df(self, symbol: str) -> pd.DataFrame:
        with self._lock:
            raw = dict(self._live_bars_1m.get(symbol, {}))
        if not raw:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        frame = pd.DataFrame.from_dict(raw, orient="index").sort_index()
        return frame[["Open", "High", "Low", "Close", "Volume"]]

    def _merge(self, base: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
        if base.empty:
            return live.copy()
        if live.empty:
            return base.copy()
        overlap = base.index.intersection(live.index)
        if overlap.empty:
            return pd.concat([base, live]).sort_index().pipe(lambda d: d[~d.index.duplicated(keep="last")])
        base_only = base[~base.index.isin(overlap)]
        live_only = live[~live.index.isin(overlap)]
        combined = live.loc[overlap].copy()
        combined["Open"] = base.loc[overlap, "Open"].combine_first(live.loc[overlap, "Open"])
        combined["High"] = pd.concat([base.loc[overlap, "High"], live.loc[overlap, "High"]], axis=1).max(axis=1)
        combined["Low"] = pd.concat([base.loc[overlap, "Low"], live.loc[overlap, "Low"]], axis=1).min(axis=1)
        combined["Close"] = live.loc[overlap, "Close"].combine_first(base.loc[overlap, "Close"])
        combined["Volume"] = pd.concat([base.loc[overlap, "Volume"], live.loc[overlap, "Volume"]], axis=1).max(axis=1)
        return pd.concat([base_only, combined, live_only]).sort_index().pipe(lambda d: d[~d.index.duplicated(keep="last")])

    def _resample(self, df: pd.DataFrame, interval: str) -> pd.DataFrame:
        if df.empty:
            return df.copy()
        rule = {"5m": "5min", "60m": "60min"}[interval]
        r = df.resample(rule, label="left", closed="left").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        return r.dropna(subset=["Open", "High", "Low", "Close"])

    def _register_backoff(self, symbol: str):
        with self._lock:
            cnt = self._backoff_count.get(symbol, 0) + 1
            self._backoff_count[symbol] = cnt
            delay = min(self.RATE_LIMIT_BASE_BACKOFF * (2 ** (cnt - 1)), self.RATE_LIMIT_MAX_BACKOFF)
            self._backoff_until[symbol] = time_module.time() + delay
        logger.warning("Yahoo rate limit for %s - backing off %ds", symbol, delay)
