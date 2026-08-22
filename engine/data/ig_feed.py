"""
IG.com real-time futures price feed.
Manages token refresh via Playwright, provides mid-price for NQ=F, CL=F.
"""
import logging
import os
import time as time_module
from datetime import datetime
from typing import Dict, Optional

import requests

logger = logging.getLogger("IG_Feed")

_TOKEN_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "token.txt")


class IGRealtimeTracker:
    BASE_API_URL = "https://api.ig.com/public/chart/snapshot/{epic}/{res}/combined/{points}"
    TARGET_PAGE = "https://www.ig.com/en/indices/markets-indices/weekend-us-tech-100-e1"

    MARKET_CONFIG: Dict[str, dict] = {
        "NQ=F": {"epic": "IX.D.SUNNAS.BMU.IP", "res": "1/MINUTE", "points": "300", "digits": 1},
        # CL은 월물이라 epic이 롤오버됨 — _resolve_cl_epic()이 동적으로 선택
        "CL=F": {"epic": None, "res": "1/MINUTE", "points": "300", "digits": 2},
        # Gold spot — IG weekend perpetual (NQ과 같은 SUN 패턴, 롤오버 없음, 가격 스케일 보정 불필요)
        "GC=F": {"epic": "IX.D.SUNGOLD.BMU.IP", "res": "1/MINUTE", "points": "300", "digits": 1},
    }

    # CL 월물 롤오버 설정. FBMU{n}에서 가장 최신 데이터를 가진 것을 front month로 사용.
    _CL_EPIC_TEMPLATE = "EN.D.CL.FBMU{n}.IP"
    _CL_SUFFIX_RANGE = (1, 2, 3, 4, 5)
    _CL_STALE_HOURS = 2.0           # 데이터가 이보다 오래되면 롤오버 고려
    _CL_PROBE_MIN_INTERVAL = 900    # 15분 내 재-probe 금지 (주말/장마감 시 낭비 방지)
    _CL_ROLLOVER_GAIN_HOURS = 1.0   # 새 EPIC이 현재보다 이만큼 fresher해야 전환

    def __init__(self):
        self.token: Optional[str] = self._load_token()
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://www.ig.com/",
            "Accept": "application/json",
        }
        if self.token:
            self.headers["X-Security-Token"] = self.token
        self._last_prices: Dict[str, tuple] = {}  # ticker -> (price, timestamp)
        self._cl_epic: Optional[str] = None
        self._cl_last_probe_ts: float = 0.0
        self._hist_cache: Dict[tuple, tuple] = {}  # (ticker, res) -> (df, fetched_ts)

    def _load_token(self) -> Optional[str]:
        if os.path.exists(_TOKEN_FILE):
            try:
                with open(_TOKEN_FILE) as f:
                    return f.read().strip()
            except Exception:
                return None
        return None

    def _save_token(self, token: str):
        with open(_TOKEN_FILE, "w") as f:
            f.write(token)

    def fetch_new_token(self) -> bool:
        logger.info("IG token expired - refreshing via Playwright...")
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            logger.error("playwright not installed - cannot refresh IG token")
            return False

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(user_agent=self.headers["User-Agent"])
            page = context.new_page()
            captured_token = None

            def handle_request(request):
                nonlocal captured_token
                t = request.headers.get("x-security-token")
                if t:
                    captured_token = t

            page.on("request", handle_request)
            try:
                page.goto(self.TARGET_PAGE, wait_until="load", timeout=60000)
                for _ in range(40):
                    if captured_token:
                        break
                    time_module.sleep(0.5)
                if captured_token:
                    self.token = captured_token
                    self.headers["X-Security-Token"] = captured_token
                    self._save_token(captured_token)
                    logger.info("IG token refreshed: %s...", self.token[:15])
                    return True
            except Exception as e:
                logger.error("IG token fetch failed: %s", e)
            finally:
                browser.close()
        return False

    def _probe_cl_epics(self) -> list:
        """FBMU{1..5}의 마지막 data timestamp를 조회. [(epic, ts_sec), ...] ts 내림차순."""
        params = {"format": "json", "siteId": "inm", "locale": "en_GB"}
        results = []
        for n in self._CL_SUFFIX_RANGE:
            epic = self._CL_EPIC_TEMPLATE.format(n=n)
            url = self.BASE_API_URL.format(epic=epic, res="1/MINUTE", points="5")
            try:
                r = requests.get(url, params=params, headers=self.headers, timeout=4)
                if r.status_code != 200:
                    continue
                intervals = r.json().get("intervalsDataPointsDto", {}).get("intervalsDataPoints", [])
                for interval in reversed(intervals):
                    pts = interval.get("dataPoints", [])
                    if pts:
                        ts = pts[-1].get("timestamp", 0) / 1000.0
                        results.append((epic, ts))
                        break
            except Exception:
                continue
        results.sort(key=lambda x: x[1], reverse=True)
        self._cl_last_probe_ts = time_module.time()
        return results

    def _resolve_cl_epic(self, current_data_age_sec: Optional[float] = None) -> Optional[str]:
        """CL front-month EPIC을 반환. 필요 시 probe로 롤오버 감지."""
        # 최초 선택
        if self._cl_epic is None:
            results = self._probe_cl_epics()
            if not results:
                return None
            self._cl_epic = results[0][0]
            logger.info("CL front-month epic selected: %s", self._cl_epic)
            return self._cl_epic

        # 현재 데이터가 stale이면 롤오버 고려 (쿨다운 존중)
        if current_data_age_sec is not None and current_data_age_sec > self._CL_STALE_HOURS * 3600:
            if time_module.time() - self._cl_last_probe_ts >= self._CL_PROBE_MIN_INTERVAL:
                results = self._probe_cl_epics()
                if results:
                    best_epic, best_ts = results[0]
                    current_ts = next((ts for ep, ts in results if ep == self._cl_epic), 0.0)
                    gain_hours = (best_ts - current_ts) / 3600.0
                    if best_epic != self._cl_epic and gain_hours >= self._CL_ROLLOVER_GAIN_HOURS:
                        logger.warning(
                            "CL rollover: %s -> %s (new data %.1fh fresher)",
                            self._cl_epic, best_epic, gain_hours,
                        )
                        self._cl_epic = best_epic
        return self._cl_epic

    def get_mid_price(self, ticker: str) -> Optional[float]:
        return self._get_mid_price_impl(ticker, allow_rollover=True)

    def _get_mid_price_impl(self, ticker: str, allow_rollover: bool) -> Optional[float]:
        config = self.MARKET_CONFIG.get(ticker)
        if not config:
            return None
        if not self.token:
            self.fetch_new_token()

        if ticker == "CL=F":
            epic = self._resolve_cl_epic()
            if not epic:
                return None
        else:
            epic = config["epic"]

        url = self.BASE_API_URL.format(epic=epic, res=config["res"], points=config["points"])
        params = {"format": "json", "siteId": "inm", "locale": "en_GB"}

        try:
            response = requests.get(url, params=params, headers=self.headers, timeout=5)
            if response.status_code == 401:
                if self.fetch_new_token():
                    return self._get_mid_price_impl(ticker, allow_rollover)
                return None
            if response.status_code != 200:
                return None

            data = response.json()
            intervals = data.get("intervalsDataPointsDto", {}).get("intervalsDataPoints", [])
            for interval in reversed(intervals):
                points = interval.get("dataPoints", [])
                if points:
                    latest = points[-1]

                    # CL: 데이터 stale 시 롤오버 시도 후 1회 재시도
                    if ticker == "CL=F" and allow_rollover:
                        data_ts = latest.get("timestamp", 0) / 1000.0
                        age = time_module.time() - data_ts
                        new_epic = self._resolve_cl_epic(current_data_age_sec=age)
                        if new_epic and new_epic != epic:
                            return self._get_mid_price_impl(ticker, allow_rollover=False)

                    price = (latest["closePrice"]["bid"] + latest["closePrice"]["ask"]) / 2
                    if ticker == "CL=F":
                        price = price / 100
                    price = round(price, config["digits"])
                    self._last_prices[ticker] = (price, time_module.time())
                    return price
        except Exception as e:
            logger.warning("IG price fetch failed for %s: %s", ticker, e)
        return None

    def get_cached_price(self, ticker: str, max_age_sec: float = 60) -> Optional[float]:
        cached = self._last_prices.get(ticker)
        if cached and (time_module.time() - cached[1]) <= max_age_sec:
            return cached[0]
        return None

    # ──────────────────────────────────────────────────────────
    # 5분봉 OHLC 조회 (Reversal 전략용)
    # ──────────────────────────────────────────────────────────

    def _resolve_epic(self, ticker: str):
        """ticker → 현재 사용 가능한 epic. CL은 동적 롤오버."""
        config = self.MARKET_CONFIG.get(ticker)
        if not config:
            return None, None
        if ticker == "CL=F":
            epic = self._resolve_cl_epic()
        else:
            epic = config["epic"]
        return epic, config

    def get_history_5m(self, ticker: str, points: int = 30,
                       cache_max_age_sec: float = 30.0):
        """IG 5/MINUTE OHLC 봉 조회 (실시간 기준). 마지막 봉은 forming일 수 있음."""
        return self._get_history(ticker, "5/MINUTE", points, cache_max_age_sec)

    def get_history_1m(self, ticker: str, points: int = 60,
                       cache_max_age_sec: float = 15.0):
        """IG 1/MINUTE OHLC 봉 조회 (실시간 기준). 마지막 봉은 forming일 수 있음.
        df_1m을 IG 실시간으로 splice하기 위한 메서드 (2026-06-17 사용자 지시)."""
        return self._get_history(ticker, "1/MINUTE", points, cache_max_age_sec)

    def get_history_30m(self, ticker: str, points: int = 60,
                        cache_max_age_sec: float = 120.0):
        """IG 30/MINUTE OHLC 봉 조회 (HTF 컨텍스트용, 2026-07-28).
        리버설 5분봉 진입의 30분봉 상방과확장 필터에 사용. 30분봉이라 캐시 2분.
        마지막 봉은 forming일 수 있음 — 호출측에서 iloc[:-1]로 닫힌봉만 사용."""
        return self._get_history(ticker, "30/MINUTE", points, cache_max_age_sec)

    def _get_history(self, ticker: str, res: str, points: int,
                     cache_max_age_sec: float):
        """
        IG OHLC 봉 조회 (res = "5/MINUTE" | "1/MINUTE"). 마지막 봉은 forming일 수 있음.
        반환: pandas DataFrame [Open, High, Low, Close, Volume] indexed by UTC timestamp.
        실패 시 None. cache_max_age_sec 이내 재호출이면 캐시 반환.
        """
        try:
            import pandas as pd
        except ImportError:
            return None

        cache_key = (ticker, res)
        cached = self._hist_cache.get(cache_key)
        if cached and (time_module.time() - cached[1]) <= cache_max_age_sec:
            return cached[0]

        if not self.token:
            self.fetch_new_token()

        epic, config = self._resolve_epic(ticker)
        if not epic or not config:
            return None
        digits = config["digits"]

        url = self.BASE_API_URL.format(epic=epic, res=res, points=str(points))
        params = {"format": "json", "siteId": "inm", "locale": "en_GB"}

        try:
            response = requests.get(url, params=params, headers=self.headers, timeout=8)
            if response.status_code == 401:
                if self.fetch_new_token():
                    response = requests.get(url, params=params, headers=self.headers, timeout=8)
                else:
                    return None
            if response.status_code != 200:
                return None

            data = response.json()
            intervals = data.get("intervalsDataPointsDto", {}).get("intervalsDataPoints", [])

            rows = []
            for interval in intervals:
                for pt in interval.get("dataPoints", []):
                    ts_ms = pt.get("timestamp", 0)
                    if ts_ms <= 0:
                        continue
                    op = pt.get("openPrice", {}) or {}
                    hp = pt.get("highPrice", {}) or {}
                    lp = pt.get("lowPrice", {}) or {}
                    cp = pt.get("closePrice", {}) or {}
                    if not (op and hp and lp and cp):
                        continue
                    try:
                        o = (op["bid"] + op["ask"]) / 2
                        h = (hp["bid"] + hp["ask"]) / 2
                        l = (lp["bid"] + lp["ask"]) / 2
                        c = (cp["bid"] + cp["ask"]) / 2
                    except (KeyError, TypeError):
                        continue
                    if ticker == "CL=F":
                        o, h, l, c = o/100, h/100, l/100, c/100
                    vol = pt.get("lastTradedVolume") or 0
                    rows.append((
                        pd.Timestamp(ts_ms, unit="ms", tz="UTC"),
                        round(o, digits), round(h, digits),
                        round(l, digits), round(c, digits), float(vol),
                    ))
            if not rows:
                return None
            df = pd.DataFrame(rows, columns=["ts", "Open", "High", "Low", "Close", "Volume"])
            df = df.drop_duplicates(subset="ts").sort_values("ts").set_index("ts")
            self._hist_cache[cache_key] = (df, time_module.time())
            return df
        except Exception as e:
            logger.warning("IG %s history fetch failed for %s: %s", res, ticker, e)
            return None
