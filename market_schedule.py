from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from typing import Dict, Set

import pytz


ET = pytz.timezone("US/Eastern")
KST = pytz.timezone("Asia/Seoul")


@dataclass(frozen=True)
class MarketState:
    now_et: datetime
    now_kst: datetime
    nyse_session: str
    cme_session: str
    options_session: str
    is_nyse_holiday: bool
    is_cme_holiday: bool
    is_nyse_early_close: bool
    is_weekend: bool

    @property
    def futures_open(self) -> bool:
        return self.cme_session == "OPEN"

    @property
    def equity_core_open(self) -> bool:
        return self.nyse_session == "CORE"

    @property
    def equity_extended_open(self) -> bool:
        return self.nyse_session in {"PREMARKET", "AFTER_HOURS"}

    @property
    def equity_live_expected(self) -> bool:
        return self.nyse_session in {"PREMARKET", "CORE", "AFTER_HOURS"}

    @property
    def options_open(self) -> bool:
        return self.options_session == "CORE"

    @property
    def label(self) -> str:
        return f"NYSE={self.nyse_session}/CME={self.cme_session}/OPT={self.options_session}"


class USMarketCalendar:
    def __init__(self):
        self.et = ET
        self.kst = KST

    def get_market_state(self, now: datetime | None = None) -> MarketState:
        now_et = self._to_et(now or datetime.now(self.et))
        now_kst = now_et.astimezone(self.kst)
        d = now_et.date()

        is_weekend = now_et.weekday() >= 5
        nyse_holidays = self.nyse_holidays(d.year)
        cme_holidays = self.cme_holidays(d.year)
        nyse_early_closes = self.nyse_early_closes(d.year)

        is_nyse_holiday = d in nyse_holidays
        is_cme_holiday = d in cme_holidays
        is_nyse_early_close = d in nyse_early_closes

        nyse_session = self._get_nyse_session(now_et, is_weekend, is_nyse_holiday, is_nyse_early_close)
        options_session = self._get_options_session(now_et, is_weekend, is_nyse_holiday, is_nyse_early_close)
        cme_session = self._get_cme_session(now_et, is_cme_holiday)

        return MarketState(
            now_et=now_et,
            now_kst=now_kst,
            nyse_session=nyse_session,
            cme_session=cme_session,
            options_session=options_session,
            is_nyse_holiday=is_nyse_holiday,
            is_cme_holiday=is_cme_holiday,
            is_nyse_early_close=is_nyse_early_close,
            is_weekend=is_weekend,
        )

    def recommended_loop_interval(self, state: MarketState, has_active_position: bool, has_live_proxy: bool) -> int:
        if has_active_position and state.futures_open:
            return 60
        if state.options_open:
            return 60
        if state.equity_live_expected and has_live_proxy:
            return 180
        if state.futures_open:
            return 900
        return 1800

    def is_trading_window_open(self, now: datetime | None = None) -> bool:
        return self.get_market_state(now).futures_open

    def _get_nyse_session(
        self,
        now_et: datetime,
        is_weekend: bool,
        is_holiday: bool,
        is_early_close: bool,
    ) -> str:
        if is_weekend or is_holiday:
            return "CLOSED"

        current_time = now_et.time()
        core_close = time(13, 0) if is_early_close else time(16, 0)
        after_close = time(17, 0) if is_early_close else time(20, 0)

        if time(4, 0) <= current_time < time(9, 30):
            return "PREMARKET"
        if time(9, 30) <= current_time < core_close:
            return "CORE"
        if core_close <= current_time < after_close:
            return "AFTER_HOURS"
        return "CLOSED"

    def _get_options_session(
        self,
        now_et: datetime,
        is_weekend: bool,
        is_holiday: bool,
        is_early_close: bool,
    ) -> str:
        if is_weekend or is_holiday:
            return "CLOSED"

        current_time = now_et.time()
        options_close = time(13, 0) if is_early_close else time(16, 0)
        if time(9, 30) <= current_time < options_close:
            return "CORE"
        return "CLOSED"

    def _get_cme_session(self, now_et: datetime, is_cme_holiday: bool) -> str:
        weekday = now_et.weekday()
        current_time = now_et.time()

        if weekday == 5:
            return "CLOSED"
        if weekday == 6 and current_time < time(18, 0):
            return "CLOSED"
        if weekday == 4 and current_time >= time(17, 0):
            return "CLOSED"
        if current_time >= time(17, 0) and current_time < time(18, 0):
            return "MAINTENANCE"
        if is_cme_holiday and current_time < time(18, 0):
            return "CLOSED"
        return "OPEN"

    def _to_et(self, dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return self.et.localize(dt)
        return dt.astimezone(self.et)

    @lru_cache(maxsize=8)
    def nyse_holidays(self, year: int) -> Set[date]:
        holidays = {
            self._observed(date(year, 1, 1)),
            self._nth_weekday_of_month(year, 1, 0, 3),   # MLK Day
            self._nth_weekday_of_month(year, 2, 0, 3),   # Presidents Day
            self._good_friday(year),
            self._last_weekday_of_month(year, 5, 0),     # Memorial Day
            self._observed(date(year, 6, 19)),           # Juneteenth
            self._observed(date(year, 7, 4)),            # Independence Day
            self._nth_weekday_of_month(year, 9, 0, 1),   # Labor Day
            self._nth_weekday_of_month(year, 11, 3, 4),  # Thanksgiving
            self._observed(date(year, 12, 25)),          # Christmas
        }
        return holidays

    @lru_cache(maxsize=8)
    def cme_holidays(self, year: int) -> Set[date]:
        # Futures holiday behavior is product-specific. This set is used conservatively
        # to suppress daytime requests on major U.S. holidays; Globex can resume at 18:00 ET.
        return set(self.nyse_holidays(year))

    @lru_cache(maxsize=8)
    def nyse_early_closes(self, year: int) -> Set[date]:
        early = {
            self._day_after_thanksgiving(year),
        }
        christmas_eve = date(year, 12, 24)
        if christmas_eve.weekday() < 5 and christmas_eve not in self.nyse_holidays(year):
            early.add(christmas_eve)

        # Official NYSE calendars confirm July 3 early close in years where July 3 is not
        # already the observed full holiday.
        july_3 = date(year, 7, 3)
        if july_3.weekday() < 5 and july_3 not in self.nyse_holidays(year):
            july_4 = date(year, 7, 4)
            if july_4.weekday() not in {5, 6}:
                early.add(july_3)

        official_overrides: Dict[int, Set[date]] = {
            2025: {date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24)},
            2026: {date(2026, 11, 27), date(2026, 12, 24)},
            2027: {date(2027, 11, 26), date(2027, 12, 24)},
        }
        return official_overrides.get(year, early)

    def _day_after_thanksgiving(self, year: int) -> date:
        thanksgiving = self._nth_weekday_of_month(year, 11, 3, 4)
        return thanksgiving + timedelta(days=1)

    def _observed(self, d: date) -> date:
        if d.weekday() == 5:
            return d - timedelta(days=1)
        if d.weekday() == 6:
            return d + timedelta(days=1)
        return d

    def _nth_weekday_of_month(self, year: int, month: int, weekday: int, n: int) -> date:
        first = date(year, month, 1)
        days_until = (weekday - first.weekday()) % 7
        return first + timedelta(days=days_until + (n - 1) * 7)

    def _last_weekday_of_month(self, year: int, month: int, weekday: int) -> date:
        if month == 12:
            last = date(year + 1, 1, 1) - timedelta(days=1)
        else:
            last = date(year, month + 1, 1) - timedelta(days=1)
        days_back = (last.weekday() - weekday) % 7
        return last - timedelta(days=days_back)

    def _good_friday(self, year: int) -> date:
        return self._easter_sunday(year) - timedelta(days=2)

    def _easter_sunday(self, year: int) -> date:
        a = year % 19
        b = year // 100
        c = year % 100
        d = b // 4
        e = b % 4
        f = (b + 8) // 25
        g = (b - f + 1) // 3
        h = (19 * a + b - d - g + 15) % 30
        i = c // 4
        k = c % 4
        l = (32 + 2 * e + 2 * i - h - k) % 7
        m = (a + 11 * h + 22 * l) // 451
        month = (h + l - 7 * m + 114) // 31
        day = ((h + l - 7 * m + 114) % 31) + 1
        return date(year, month, day)
