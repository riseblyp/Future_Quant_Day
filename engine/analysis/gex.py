"""
GEX (Gamma Exposure) estimator using yfinance option chains.
Calculates zero-gamma level and net gamma exposure.
"""
import logging
import time as time_module
from typing import Dict, Optional

import numpy as np
import scipy.stats as si
import yfinance as yf

from engine.config import ASSETS, AssetSpec

logger = logging.getLogger("GEX")


class GEXEstimator:
    def __init__(self, cache_ttl: int = 600, backoff_base: int = 300, backoff_max: int = 3600):
        self.cache: Dict[str, dict] = {}
        self.backoff_until: Dict[str, float] = {}
        self.backoff_count: Dict[str, int] = {}
        self.cache_ttl = cache_ttl
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max

    def get_gex_data(self, asset: AssetSpec, spot_price: float, options_open: bool) -> dict:
        now = time_module.time()
        cached = self.cache.get(asset.symbol)

        # Backoff check
        if now < self.backoff_until.get(asset.symbol, 0):
            return self._default(spot_price, "RATE_LIMIT_BACKOFF")

        # Options closed
        if not options_open:
            if cached:
                return {**cached, "status": "OPTIONS_CLOSED"}
            return self._default(spot_price, "OPTIONS_CLOSED")

        # Cache check
        if cached and (now - cached.get("_ts", 0)) <= self.cache_ttl:
            return cached

        try:
            tk = yf.Ticker(asset.proxy_etf)
            exps = list(tk.options)
            if not exps:
                raise ValueError("No option expirations")

            opt = tk.option_chain(exps[0])
            total_gex = 0.0
            strike_gammas: Dict[float, float] = {}
            lower = spot_price * 0.85
            upper = spot_price * 1.15

            for df_chain, is_call in [(opt.calls, True), (opt.puts, False)]:
                sign = 1 if is_call else -1
                filtered = df_chain[(df_chain["strike"] >= lower) & (df_chain["strike"] <= upper)]
                for _, row in filtered.iterrows():
                    iv = row["impliedVolatility"] if row["impliedVolatility"] > 0 else 0.3
                    T = 0.1  # approximate DTE
                    S = spot_price
                    K = row["strike"]
                    r = 0.045

                    d1 = (np.log(S / K) + (r + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
                    gamma = si.norm.pdf(d1) / (S * iv * np.sqrt(T))
                    val = gamma * row["openInterest"] * 100 * sign * asset.gex_weight
                    total_gex += val
                    strike_gammas[K] = strike_gammas.get(K, 0) + val

            # Find zero-gamma strike
            zg = spot_price
            if strike_gammas:
                sorted_strikes = sorted(strike_gammas.keys())
                cum = 0.0
                for strike in sorted_strikes:
                    cum += strike_gammas[strike]
                    if cum > 0:
                        zg = strike
                        break

            in_zone = (zg * (1 - asset.gamma_buffer)) <= spot_price <= (zg * (1 + asset.gamma_buffer))

            result = {
                "gex": total_gex,
                "zg": zg,
                "in_watch_zone": in_zone,
                "status": "NORMAL",
                "etf_price": spot_price,
                "_ts": now,
            }
            self.cache[asset.symbol] = result
            self.backoff_until.pop(asset.symbol, None)
            self.backoff_count.pop(asset.symbol, None)
            return result

        except Exception as e:
            if "429" in str(e).lower() or "too many" in str(e).lower():
                self._register_backoff(asset.symbol)
            logger.warning("GEX calc failed for %s: %s", asset.symbol, e)
            if cached:
                return {**cached, "status": "ESTIMATED"}
            return self._default(spot_price, "ERROR")

    def _default(self, spot_price: float, status: str) -> dict:
        return {"gex": 0, "zg": spot_price, "in_watch_zone": False, "status": status, "etf_price": spot_price}

    def _register_backoff(self, symbol: str):
        cnt = self.backoff_count.get(symbol, 0) + 1
        self.backoff_count[symbol] = cnt
        delay = min(self.backoff_base * (2 ** (cnt - 1)), self.backoff_max)
        self.backoff_until[symbol] = time_module.time() + delay
        logger.warning("GEX rate limit for %s - backing off %ds", symbol, delay)
