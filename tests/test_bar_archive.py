"""
봉 아카이브 증분 누적 테스트 (2026-08-07).

IG 1/MINUTE는 최대 ~2만봉(약 17일) 롤링이라 방치하면 소멸한다. 반대로 매번 2만봉을
받는 것은 낭비다. points_needed가 '비어 있는 만큼만' 요청하도록 보장하고,
suffix 분리(5m/1m)와 append dedup이 깨지지 않는지 확인한다.
"""
import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

from engine.data.bar_archive import BarArchive, points_needed

NOW = pd.Timestamp("2026-08-07 15:00:00", tz="UTC")


def _df(start, n, freq="1min", base=100.0):
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    c = base + np.arange(n) * 0.1
    return pd.DataFrame({"Open": c - 0.1, "High": c + 0.2, "Low": c - 0.2,
                         "Close": c, "Volume": np.zeros(n)}, index=idx)


class PointsNeededTests(unittest.TestCase):
    def test_first_backfill_requests_cap(self):
        self.assertEqual(points_needed(None, NOW, 1, cap=20000), 20000)

    def test_small_gap_requests_small(self):
        last = NOW - pd.Timedelta(minutes=30)
        self.assertEqual(points_needed(last, NOW, 1, margin=20), 50)

    def test_long_gap_scales_up_but_caps(self):
        self.assertEqual(points_needed(NOW - pd.Timedelta(days=2), NOW, 1), 2900)
        self.assertEqual(points_needed(NOW - pd.Timedelta(days=30), NOW, 1, cap=20000),
                         20000)

    def test_bar_minutes_scales(self):
        last = NOW - pd.Timedelta(minutes=30)
        self.assertEqual(points_needed(last, NOW, 5, margin=20), 26)

    def test_future_or_current_requests_nothing(self):
        self.assertEqual(points_needed(NOW, NOW, 1), 0)
        self.assertEqual(points_needed(NOW + pd.Timedelta(minutes=5), NOW, 1), 0)

    def test_naive_timestamp_treated_as_utc(self):
        naive = pd.Timestamp("2026-08-07 14:30:00")
        self.assertEqual(points_needed(naive, NOW, 1, margin=20), 50)


class ArchiveSuffixTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_suffix_separates_files(self):
        a5 = BarArchive(os.path.join(self.root, "b5"))            # 기본 5m
        a1 = BarArchive(os.path.join(self.root, "b1"), suffix="1m")
        self.assertTrue(a5._path_for("NQ=F").endswith("NQ_F_5m.csv"))
        self.assertTrue(a1._path_for("NQ=F").endswith("NQ_F_1m.csv"))

    def test_append_skips_forming_bar_and_dedups(self):
        arc = BarArchive(self.root, suffix="1m")
        first = _df("2026-08-07 10:00", 10)
        n = arc.append_bars("NQ=F", first)
        self.assertEqual(n, 9)                       # 마지막 봉은 형성 중 → 제외
        # 겹치는 구간을 다시 넣어도 중복 append 없음
        again = _df("2026-08-07 10:00", 10)
        self.assertEqual(arc.append_bars("NQ=F", again), 0)
        # 이어지는 구간만 추가
        nxt = _df("2026-08-07 10:09", 5)
        self.assertEqual(arc.append_bars("NQ=F", nxt), 4)
        out = arc.load_history("NQ=F")
        self.assertEqual(len(out), 13)
        self.assertTrue(out.index.is_monotonic_increasing)
        self.assertFalse(out.index.duplicated().any())

    def test_last_stored_ts_roundtrip_feeds_points_needed(self):
        arc = BarArchive(self.root, suffix="1m")
        arc.append_bars("CL=F", _df("2026-08-07 14:00", 31))
        last = arc.last_stored_ts("CL=F")            # 14:29 (마지막 형성봉 제외)
        self.assertEqual(last.tz_convert("UTC"),
                         pd.Timestamp("2026-08-07 14:29:00", tz="UTC"))
        self.assertEqual(points_needed(last, NOW, 1, margin=20), 51)


if __name__ == "__main__":
    unittest.main()
