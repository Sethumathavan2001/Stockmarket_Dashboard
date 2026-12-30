"""Repairs of the stored candles: split breaks and missing 5-minute sessions (market/candle_repair.py)."""
import tempfile
from datetime import date, datetime, time
from io import StringIO
from pathlib import Path
from unittest import mock

import pandas as pd
from django.core.cache import cache
from django.core.management import call_command
from django.test import TestCase

from prediction.market_time import IST

from . import candle_repair as cr
from . import views
from .models import Company, DailyData, FiveMinuteData, IndexFiveMinute, MarketIndex

DAYS = [date(2026, 11, d) for d in (23, 24, 25, 26, 27, 30)]
EX = date(2026, 11, 30)


def at(day, hh, mm):
    return datetime.combine(day, time(hh, mm), tzinfo=IST)


class Base(TestCase):
    def setUp(self):
        cache.clear()
        self.c = Company.objects.create(code="TECHM.NS", name="Tech", exchange="NSE")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for target, value in ((cr, "BACKUP_DIR"), (views, "FETCH_ERROR_DIR")):
            p = mock.patch.object(target, value, Path(tmp.name))
            p.start()
            self.addCleanup(p.stop)
        self.tmp = Path(tmp.name)

    def daily(self, *rows):
        """rows: (day, price) - a day that opens and closes at the price."""
        prev = 0
        for d, p in rows:
            DailyData.objects.create(date=d, company=self.c, previous=prev, open=p, high=p + 4, low=p - 4, close=p, high_low=8,
                                     close_open=0, high_open=4, open_low=4, volume=100)
            prev = p

    def five(self, day, price, times=((10, 0), (12, 0), (14, 0)), company=None, volume=100):
        for hh, mm in times:
            FiveMinuteData.objects.create(timestamp=at(day, hh, mm), company=company or self.c, previous=price, open=price,
                                          high=price, low=price, close=price, volume=volume)

    @staticmethod
    def yahoo(closes, splits):
        """A reference like yahoo_reference(): closes per day in DAYS order."""
        return lambda code, start: (pd.Series(closes, index=DAYS[:len(closes)], dtype=float), splits)

    def closes(self, model=DailyData):
        return [float(x) for x in model.objects.filter(company=self.c).order_by(
            "date" if model is DailyData else "timestamp").values_list("close", flat=True)]


class SplitTests(Base):
    def test_rows_before_a_split_come_to_the_new_scale_in_both_tables(self):
        self.daily(*zip(DAYS, (1800, 1810, 1820, 905, 910, 920)))              # downloaded again from the 26th: break there
        for d, p in zip(DAYS, (1800, 1810, 1820, 1812, 1814, 920)):            # the 5-minute rows break on the day itself
            self.five(d, p)
        ref = self.yahoo((900, 905, 910, 906, 907, 920), [(EX, 2.0)])
        r = cr.fix_splits(self.c, reference=ref)
        self.assertEqual([(s["table"], s["day"], s["factor"], s["rows"]) for s in r["fixed"]],
                         [("daily", DAYS[3], 2.0, 3), ("5min", EX, 2.0, 15)])
        self.assertEqual(self.closes(), [900, 905, 910, 905, 910, 920])
        self.assertEqual(self.closes(FiveMinuteData)[::3], [900, 905, 910, 906, 907, 920])
        first, after = DailyData.objects.get(date=DAYS[0]), DailyData.objects.get(date=DAYS[3])
        self.assertEqual((float(first.high), float(first.high_low), first.volume), (902.0, 4.0, 200))
        self.assertEqual((float(after.previous), float(after.high_low), after.volume), (910.0, 8.0, 100))
        self.assertEqual(cr.fix_splits(self.c, reference=ref), {"fixed": [], "others": []})        # nothing left to do
        self.assertEqual(len(list(self.tmp.glob("*.csv.gz"))), 2)                                  # the old rows are kept
        self.assertEqual(sorted(pd.read_csv(next(self.tmp.glob("daily_*"))).close), [1800, 1810, 1820])

    def test_a_dry_run_writes_nothing(self):
        self.daily(*zip(DAYS, (1800, 1810, 1820, 905, 910, 920)))
        r = cr.fix_splits(self.c, reference=self.yahoo((900, 905, 910, 905, 910, 920), [(EX, 2.0)]), dry_run=True)
        self.assertEqual((len(r["fixed"]), r["fixed"][0]["rows"]), (1, None))
        self.assertEqual(self.closes()[0], 1800)
        self.assertFalse(list(self.tmp.iterdir()))

    def test_a_demerger_or_a_crash_is_left_alone(self):
        rows = (770, 775, 780, 290, 292, 295)
        self.daily(*zip(DAYS, rows))
        r = cr.fix_splits(self.c, reference=self.yahoo(rows, []))                                  # no split listed
        self.assertEqual((r["fixed"], [s["day"] for s in r["others"]]), ([], [DAYS[3]]))
        r = cr.fix_splits(self.c, reference=self.yahoo(rows, [(EX, 2.0)]))   # a split nearby, but the fall is another size
        self.assertEqual(r["fixed"], [])
        self.assertEqual(self.closes(), list(rows))

    def test_a_split_yahoo_applied_twice_for_some_days(self):
        self.daily(*zip(DAYS, (525, 526, 5.25, 5.27, 60, 61)))
        ref = self.yahoo((52.5, 52.6, 52.5, 52.7, 60, 61), [(DAYS[3], 10.0)])
        r = cr.fix_splits(self.c, models=(DailyData,), reference=ref)
        self.assertEqual([round(s["factor"], 4) for s in r["fixed"]], [100.0, 0.1])
        self.assertEqual(self.closes(), [52.5, 52.6, 52.5, 52.7, 60, 61])

    def test_a_split_and_bonus_together_with_one_of_them_listed(self):
        self.daily(*zip(DAYS, (240, 237, 225, 15.1, 15.3, 15.2)))
        close = (16, 15.8, 15, 15.1, 15.3, 15.2)
        r = cr.fix_splits(self.c, models=(DailyData,), reference=self.yahoo(close, [(EX, 3.0)]), dry_run=True)
        self.assertEqual([s["factor"] for s in r["fixed"]], [15.0])
        r = cr.fix_splits(self.c, models=(DailyData,), reference=self.yahoo(close, []), dry_run=True)
        self.assertEqual(r["fixed"], [])                                                           # nothing listed: not touched

    def test_a_listed_split_yahoo_never_rescaled_its_own_history_for(self):
        rows = (2835, 2846, 2824, 285, 281, 282)
        self.daily(*zip(DAYS, rows))
        r = cr.fix_splits(self.c, models=(DailyData,), reference=self.yahoo(rows, [(DAYS[3], 10.0)]), dry_run=True)
        self.assertEqual([s["factor"] for s in r["fixed"]], [10.0])


class GapTests(Base):
    def setUp(self):
        super().setUp()
        nifty = MarketIndex.objects.create(key="NIFTY", name="NIFTY 50", exchange="NSE", angel_token="1")
        for d in DAYS:
            for hh in (10, 12, 14):
                IndexFiveMinute.objects.create(index=nifty, timestamp=at(d, hh, 0), date=d, open=1, high=1, low=1, close=1)
        IndexFiveMinute.objects.create(index=nifty, timestamp=at(date(2026, 11, 28), 18, 0), date=date(2026, 11, 28),
                                       open=1, high=1, low=1, close=1)                            # an evening session only
        self.gap = DAYS[2:4]

    def test_gap_days_are_the_sessions_most_stocks_have_no_candles_for(self):
        for i in range(4):
            c = Company.objects.create(code=f"S{i}.NS", name="S", exchange="NSE")
            for d in DAYS:
                if d not in self.gap or (i == 0 and d == self.gap[0]):                            # one stock has one of them
                    self.five(d, 100, company=c)
        self.assertEqual(cr.gap_days(), self.gap)
        feb, apr, may = date(2026, 2, 2), date(2026, 4, 20), date(2026, 5, 4)
        self.assertEqual(cr.windows([may, feb, apr]), [[feb], [apr, may]])                      # not the weeks in between
        self.assertEqual(cr.windows([feb, apr, may], size=10), [[feb], [apr], [may]])

    def test_missing_candles_come_from_angel_on_the_stored_scale(self):
        self.daily(*zip(DAYS, (100, 101, 102, 103, 104, 105)))
        for d, p in zip(DAYS, (100, 101, 102, 103, 104, 105)):
            if d not in self.gap:
                self.five(d, p)
        self.five(self.gap[0], 102, times=((9, 15),), volume=7)                                   # half a candle day is stored
        calls = []

        def fetch(code, a, b):                                   # the first day unadjusted (2-for-1), the second adjusted
            calls.append((code, a, b))
            return [(at(a, 9, 15), 1, 1, 1, 1, 1), (at(a, 9, 20), 200, 206, 198, 204, 50), (at(b, 9, 15), 102, 104, 101, 103, 80),
                    (at(b, 15, 30), 9, 9, 9, 9, 9)]

        factors = mock.Mock(return_value={2.0})
        r = cr.fill_gaps(self.c, self.gap, fetch=fetch, factors=factors)
        self.assertEqual((r, calls), ({"rows": 2, "days": 2, "skipped": []}, [("TECHM.NS", *self.gap)]))
        self.assertEqual(factors.call_count, 1)
        kept, a, b = FiveMinuteData.objects.filter(timestamp__gte=at(self.gap[0], 0, 0), timestamp__lt=at(DAYS[4], 0, 0)
                                                   ).order_by("timestamp")
        self.assertEqual((float(kept.close), kept.volume), (102.0, 7))                           # a stored candle is never changed
        self.assertEqual([float(x) for x in (a.open, a.high, a.low, a.close, a.high_low)], [100, 103, 99, 102, 4])
        self.assertEqual((a.volume, a.weekday, float(b.previous), b.volume), (100, 4, 102.0, 80))
        nxt = FiveMinuteData.objects.get(timestamp=at(DAYS[4], 10, 0))
        self.assertEqual(float(nxt.previous), 103.0)
        again = cr.fill_gaps(self.c, self.gap, fetch=fetch, factors=factors)
        self.assertEqual(again["rows"], 0)
        with mock.patch.object(cr, "FULL_DAY", 1):                                               # complete: not asked for again
            cr.fill_gaps(self.c, self.gap, fetch=fetch, factors=factors)
        self.assertEqual(len(calls), 2)

    def test_stored_candles_after_added_ones_get_their_previous_close(self):
        self.daily(*zip(DAYS, (100, 101, 102, 103, 104, 105)))
        for d in (DAYS[1], DAYS[4]):
            self.five(d, 101)
        self.five(self.gap[0], 102, times=((9, 25),))                                            # in the middle of the gap
        fetch = lambda code, a, b: [(at(a, 9, 20), 99, 99, 99, 99, 1), (at(a, 9, 30), 103, 103, 103, 103, 1)]
        self.assertEqual(cr.fill_gaps(self.c, self.gap, fetch=fetch)["rows"], 2)
        prev = {t.astimezone(IST).strftime("%d %H:%M"): float(p) for t, p in
                FiveMinuteData.objects.values_list("timestamp", "previous")}
        self.assertEqual([prev[k] for k in ("25 09:20", "25 09:25", "25 09:30", "27 10:00", "27 12:00")],
                         [101.0, 99.0, 102.0, 103.0, 101.0])

    def test_prices_that_dont_fit_and_days_before_the_first_candle_are_not_stored(self):
        self.daily(*zip(DAYS, (100, 101, 102, 103, 104, 105)))
        self.five(DAYS[1], 101)
        self.five(DAYS[5], 105)
        fetch = lambda code, a, b: [(at(d, 10, 0), 61, 61, 61, 61, 1) for d in DAYS]
        r = cr.fill_gaps(self.c, [DAYS[0], DAYS[2]], fetch=fetch, factors=lambda code, start: {2.0})
        self.assertEqual((r["rows"], [d for d, _ in r["skipped"]]), (0, [DAYS[2]]))

    def test_a_special_session_without_a_daily_row_is_checked_against_the_close_before(self):
        self.five(DAYS[1], 100)
        self.five(DAYS[5], 100)
        fetch = lambda price: lambda code, a, b: [(at(a, 10, 0), price, price, price, price, 1)]
        fill = lambda price, f: cr.fill_gaps(self.c, [DAYS[2]], fetch=fetch(price), factors=lambda code, start: f, dry_run=True)
        self.assertEqual((fill(103, set())["rows"], fill(115, set())["rows"]), (1, 1))            # no split: a big move is real
        self.assertEqual(fill(115, {2.0})["rows"], 0)                                              # it may be anything: left out


class CommandAndDownloadTests(Base):
    def test_command_reports_and_goes_on_after_an_error(self):
        Company.objects.create(code="BAD.NS", name="Bad", exchange="NSE")
        self.daily(*zip(DAYS, (1800, 1810, 1820, 905, 910, 920)))
        real, out = cr.fix_splits, StringIO()

        def fix(c, **kw):
            if c.code == "BAD.NS":
                raise cr.RepairError("Yahoo has no daily history")
            return real(c, reference=self.yahoo((900, 905, 910, 905, 910, 920), [(EX, 2.0)]), **kw)

        with mock.patch.object(cr, "fix_splits", fix):
            call_command("repair_candles", stdout=out)
        text = out.getvalue()
        for part in ("split TECHM.NS daily: 1820 -> 905 on 2026-11-26, rows before it / 2 (3 rows)", "fixed 1 split breaks",
                     "error BAD.NS: Yahoo has no daily history", "missing sessions: none"):
            self.assertIn(part, text)

    def test_the_daily_download_rescales_the_history_after_a_split(self):
        self.daily(*zip(DAYS[:5], (1800, 1810, 1820, 1812, 1814)))
        new = pd.DataFrame({"Open": [908.0], "High": [925.0], "Low": [900.0], "Close": [920.0], "Volume": [300]},
                           index=pd.DatetimeIndex([pd.Timestamp(EX)], name="Date"))
        new.columns = pd.MultiIndex.from_product([new.columns, ["TECHM.NS"]])
        ref = self.yahoo((900, 905, 910, 906, 907, 920), [(EX, 2.0)])
        with mock.patch.object(views.yf, "download", return_value=new), mock.patch.object(cr, "yahoo_reference", ref):
            views._daily_worker("t1")
        self.assertEqual(self.closes(), [900, 905, 910, 906, 907, 920])
        self.assertIn("SPLIT | daily prices before 2026-11-30 divided by 2 (5 rows)", next(self.tmp.glob("*.log")).read_text())

    def test_an_ordinary_day_is_not_checked(self):
        self.assertFalse(cr.jumped(100, 108))
        self.assertTrue(cr.jumped(100, 83.3))                                                     # 6-for-5
        self.assertFalse(cr.jumped(None, 50))
