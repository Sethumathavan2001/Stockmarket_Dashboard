"""Tests of the what-if replays on /claude-orders/history/ (claude_whatif.py), the analytics groups (claude_pnl.groups) and
the Excel statement (claude_history_xlsx.py): the same rules as the saved results, other stops, a late entry, a time
window, and the saved results never changed."""
import json
import random
import tempfile
from datetime import date, datetime, time, timedelta
from io import BytesIO
from pathlib import Path
from unittest import mock

import openpyxl
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from prediction.market_time import IST

from . import claude_option_record, claude_pnl, claude_record, claude_whatif
from .models import ClaudeOrderList
from .tests_option_pnl import contract, option, stock_options

DAY = date(2026, 12, 9)
S = claude_whatif.Scenario


def at(hhmm, day=DAY, sec=0):
    h, m = map(int, hhmm.split(":"))
    return datetime.combine(day, time(h, m, sec), tzinfo=IST)


def five_minutes(prices, start="10:00"):
    """5-minute candles from `start`: prices = [(o, h, l, c)]."""
    return [(at(start) + timedelta(minutes=5 * i), *p) for i, p in enumerate(prices)]


def random_bars(rng, n, step, start="09:15", price=100.0):
    out, p = [], price
    for i in range(n):
        o = p
        c = max(0.1, o * (1 + rng.uniform(-0.012, 0.012)))
        h, lo = max(o, c) * (1 + rng.uniform(0, 0.008)), min(o, c) * (1 - rng.uniform(0, 0.008))
        out.append((at(start) + timedelta(minutes=step * i), round(o, 2), round(h, 2), round(lo, 2), round(c, 2)))
        p = c
    return out


def micro(bars):
    return tuple((claude_whatif._us(b[0]), *b[1:]) for b in bars)


class ScenarioTests(SimpleTestCase):
    def test_the_query_read_checked_and_written_back(self):
        sc, err = S.from_query({"sl": "0.8", "tp": " 1.6 ", "osl": "", "otp": "60", "delay": "12", "tfrom": "11:00", "tto": "09:30"})
        self.assertEqual(err, [])
        self.assertEqual((sc.sl, sc.tp, sc.osl, sc.otp, sc.delay), (0.8, 1.6, None, 60.0, 12))
        self.assertEqual((sc.tfrom, sc.tto), (time(9, 30), time(11, 0)))                     # swapped into order
        self.assertTrue(sc.replays and sc.active)
        self.assertEqual(sc.query(), {"sl": "0.8", "tp": "1.6", "otp": "60", "delay": "12", "tfrom": "09:30", "tto": "11:00"})
        self.assertEqual(S.from_query(sc.query())[0], sc)
        self.assertEqual(sc.window, (time(9, 30), time(11, 0, 59, 999999)))                   # the "to" minute counts
        self.assertIn("Entry 12 min after the list", sc.chips())

    def test_wrong_values_are_left_out_and_named(self):
        sc, err = S.from_query({"sl": "abc", "tp": "99", "delay": "-5", "tfrom": "25:99"})
        self.assertEqual(sc, S())
        self.assertEqual(len(err), 4)
        self.assertFalse(sc.active)
        self.assertIsNone(sc.window)

    def test_a_window_alone_is_not_a_replay(self):
        sc, _ = S.from_query({"tfrom": "10:00"})
        self.assertTrue(sc.active)
        self.assertFalse(sc.replays)
        self.assertEqual(sc.window, (time(10, 0), time(23, 59, 59, 999999)))

    def test_stops_of_a_trade(self):
        sc = S(sl=0.5, otp=50.0)
        self.assertEqual(sc.stops({"kind": "stock", "rp_stop": 1.0, "rp_target": 2.0}), (0.5, 2.0))
        self.assertEqual(sc.stops({"kind": "option", "rp_stop": 20.0, "rp_target": 40.0}), (20.0, 50.0))


class ReplayTests(SimpleTestCase):
    def test_the_same_result_as_the_saved_replays(self):
        """As recommended, the what-if gives what claude_record and claude_option_record saved - on random days."""
        rng = random.Random(7)
        for i in range(300):
            option = i % 2 == 1
            bars = random_bars(rng, 375 if option else 75, 1 if option else 5, price=rng.choice([12.5, 140.0, 980.0]))
            made = at("09:15") + timedelta(minutes=rng.randint(0, 380), seconds=rng.randint(0, 59), microseconds=rng.choice([0, 7]))
            side = rng.choice(["BUY", "SELL"])
            stop, target = (rng.uniform(10, 40), rng.uniform(20, 80)) if option else (rng.uniform(0.3, 1.5), rng.uniform(0.6, 3))
            mod = claude_option_record if option else claude_record
            want = mod.outcome(side, claude_record.after(bars, made), stop, target)
            got = claude_whatif.replay(micro(bars), side, claude_whatif._us(made), stop, target, tick=option)
            if want is None:
                self.assertIn("none", got)
                continue
            self.assertEqual({k: got[k] for k in ("result", "entry", "exit", "how", "pct")},
                             {k: want[k] for k in ("result", "entry", "exit", "how", "pct")}, (i, side, made))

    def test_times_and_the_best_and_worst_moves(self):
        bars = micro(five_minutes([(100, 100.4, 99.6, 100), (100, 100.5, 99.7, 100.3), (100.3, 101.5, 100.2, 101.4)]))
        res = claude_whatif.replay(bars, "BUY", claude_whatif._us(at("10:02")), 1.0, 1.0)
        self.assertEqual((res["how"], res["in_at"], res["out_at"], res["held"]), ("target", "10:05", "10:10", 5))
        self.assertEqual((res["best"], res["worst"], res["best_at"], res["worst_at"]), (1.0, -0.3, "10:10", "10:05"))   # no further than the target
        self.assertEqual((res["open_entry"], res["day_high"], res["day_low"]), (0.0, 1.5, -0.4))
        self.assertEqual(claude_whatif.replay(bars, "BUY", claude_whatif._us(at("15:21")), 1.0, 2.0), {"none": "No entry before 15:20"})


class TempCandles:
    def temp_dirs(self):
        d = Path(tempfile.mkdtemp())
        for target, name, value in ((claude_option_record, "FILE", d / "option_outcomes.json"),
                                    (claude_option_record, "CANDLES", d / "candles"), (claude_record, "CANDLES", d / "candles"),
                                    (claude_record, "FILE", d / "outcomes.json")):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        claude_whatif._bars.cache_clear()
        claude_whatif._replayed.cache_clear()
        return d

    @staticmethod
    def keep(path, bars):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([[b[0].isoformat(), *b[1:]] for b in bars]), encoding="utf-8")


class HistoryWhatIfTests(TempCandles, TestCase):
    """AAA bought at 10:02 and again at 11:32 (a repeat), BBB sold at 11:32; AAA's call bought at 10:05."""

    def setUp(self):
        d = self.temp_dirs()
        flat = [(100.0, 100.3, 99.8, 100.0)] * 2
        climb = [(100.0, 100.4, 99.6, 100.2), (100.2, 101.2, 100.1, 101.1), (101.1, 101.6, 100.9, 101.5)]
        rest = [(101.5, 101.7, 101.3, 101.5)] * 59                                      # to the 15:15 candle
        self.aaa = five_minutes(flat + climb + rest)                                      # 10:00 ... 15:15
        self.bbb = five_minutes([(200.0, 200.4, 199.6, 200.0)] * 18 + [(200.0, 200.2, 197.0, 197.2)] + [(197.2, 197.5, 197.0, 197.3)] * 45)
        self.keep(d / "candles" / DAY.isoformat() / "AAA.NS.json", self.aaa)
        self.keep(d / "candles" / DAY.isoformat() / "BBB.NS.json", self.bbb)
        rec = lambda i, code, side: {"id": i, "code": code, "name": code[:3], "side": side, "stop_pct": 1, "target_pct": 3,   # noqa: E731
                                     "conviction": "Medium"}
        self.first = [rec("a-AAA", "AAA.NS", "BUY")]
        self.later = [rec("b-AAA", "AAA.NS", "BUY"), rec("b-BBB", "BBB.NS", "SELL")]
        for made, orders in ((at("10:02"), self.first), (at("11:32"), self.later)):
            ClaudeOrderList.objects.create(generated=made, session=DAY, count=len(orders), payload={"source": "Signal board", "orders": orders})
        con = contract()
        self.call = [(at("10:06") + timedelta(minutes=i), *p) for i, p in
                     enumerate([(10.0, 10.2, 9.9, 10.1), (10.1, 12.6, 10.0, 12.5)] + [(12.5, 12.6, 12.4, 12.5)] * 300)]
        self.keep(d / "candles" / DAY.isoformat() / "options" / f"{claude_option_record.contract_name(con)}.json", self.call)
        stock_options(at("10:02") + timedelta(microseconds=7), at("10:05", sec=30), option("o-AAA", con, stock_code="AAA.NS", stock_side="BUY", stop_pct=20, target_pct=40))
        saved = {}
        for made, orders in ((at("10:02"), self.first), (at("11:32"), self.later)):
            for r in orders:
                saved[r["id"]] = claude_record.score(r, claude_record.after(self.aaa if "AAA" in r["id"] else self.bbb, made))
        claude_record._save(saved)
        claude_option_record._save({"o-AAA": claude_option_record.outcome("BUY", claude_record.after(self.call, at("10:05", sec=30)), 20, 40)})
        self.files = (claude_record.FILE.read_text(), claude_option_record.FILE.read_text())

    def trades(self, **q):
        sc, _ = S.from_query(q)
        return claude_whatif.apply(claude_pnl.trades(DAY, DAY, "all", category="", window=sc.window), sc), sc

    def test_as_recommended_and_with_other_stops(self):
        rows, _ = self.trades()
        aaa = next(t for t in rows if t["id"] == "a-AAA")
        self.assertEqual((aaa["entry"], aaa["how"], aaa["exit"]), (100.0, "square-off", 101.5))      # 3% target never reached
        claude_whatif.details(rows)
        self.assertEqual((aaa["in_at"], aaa["out_at"]), ("10:05", "15:20"))
        rows, _ = self.trades(tp="1")
        aaa = next(t for t in rows if t["id"] == "a-AAA")
        self.assertEqual((aaa["how"], aaa["exit"], aaa["target_pct"], aaa["out_at"]), ("target", 101.0, 1.0, "10:15"))
        self.assertGreater(aaa["net"], 0)
        self.assertEqual(aaa["qty"], 1000)

    def test_a_late_entry_moves_to_the_next_candle(self):
        rows, _ = self.trades(delay="12")
        aaa = next(t for t in rows if t["id"] == "a-AAA")
        self.assertEqual((aaa["in_at"], aaa["entry"]), ("10:15", 100.2))                             # 10:02 + 12 -> the 10:15 candle
        opt = next(t for t in rows if t["kind"] == "option")
        self.assertEqual((opt["in_at"], opt["entry"]), ("10:18", 12.5))                              # 1-minute candles: 10:05:30 + 12
        rows, _ = self.trades(delay="300", tfrom="11:00")                                            # 11:32 + 5 hours: after 15:20
        self.assertEqual({t["note"] for t in rows}, {"No entry before 15:20"})
        self.assertEqual(claude_pnl.summarise(rows)["total"]["trades"], 0)

    def test_option_stops(self):
        rows, _ = self.trades(otp="20")
        opt = next(t for t in rows if t["kind"] == "option")
        self.assertEqual((opt["how"], opt["exit"], opt["target_pct"]), ("target", 12.0, 20.0))        # 10.0 + 20%, on the tick
        self.assertEqual(next(t for t in rows if t["id"] == "a-AAA")["how"], "square-off")             # the stocks as recommended

    def test_the_window_counts_the_first_list_in_it(self):
        rows, _ = self.trades()
        self.assertEqual([t["id"] for t in rows if t["kind"] == "stock"], ["a-AAA", "b-BBB"])          # b-AAA repeats a-AAA
        rows, _ = self.trades(tfrom="11:00", tto="12:00")
        self.assertEqual([t["id"] for t in rows], ["b-AAA", "b-BBB"])                                  # the option list is 10:02
        rows, _ = self.trades(tto="10:02")
        self.assertEqual({t["id"] for t in rows}, {"a-AAA", "o-AAA"})

    def test_groups(self):
        rows, _ = self.trades()
        g = claude_pnl.groups(rows)
        self.assertEqual([x["label"] for x in g["side"]], ["BUY", "SELL"])
        self.assertEqual({x["label"]: x["trades"] for x in g["time"]}, {"10:00 - 11:00": 2, "11:00 - 12:00": 1})
        self.assertEqual(sum(x["trades"] for x in g["exit"]), 3)
        self.assertEqual([x["label"] for x in g["conviction"]], ["Medium"])

    def test_the_page_the_excel_file_and_the_saved_results_untouched(self):
        url = reverse("paper_trading:claude_orders_history")
        q = {"range": "custom", "from": DAY.isoformat(), "to": DAY.isoformat(), "day": DAY.isoformat()}
        plain = self.client.get(url, q)
        self.assertIsNone(plain.context["compare"])
        self.assertContains(plain, "What-if replay")
        self.assertContains(plain, "How they ended")
        r = self.client.get(url, {**q, "tp": "1", "delay": "12", "tfrom": "09:30", "tto": "12:00", "sl": "x"})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.context["scenario"].active)
        self.assertEqual(len(r.context["scenario_errors"]), 1)
        cmp = {c["label"]: c for c in r.context["compare"]}
        self.assertEqual(cmp["Orders"]["a"], plain.context["total"]["trades"])
        self.assertEqual(cmp["Net P&L"]["b"], r.context["total"]["net"])
        self.assertIn("tp=1", r.context["day_link"])                                                   # the filters keep it
        self.assertIn("delay=12", r.context["ranges"][0][2])
        self.assertNotIn("tp=", r.context["reset_url"])
        self.assertContains(r, "SHOWING · NOT SAVED")
        x = self.client.get(url, {**q, "tp": "1", "format": "xlsx"})
        self.assertEqual(x["Content-Type"], "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        self.assertIn("_whatif.xlsx", x["Content-Disposition"])
        wb = openpyxl.load_workbook(BytesIO(x.content))
        self.assertEqual(wb.sheetnames, ["Orders", "Summary"])
        ws = wb["Orders"]
        self.assertEqual([c.value for c in ws[1]][:6], ["Date", "List made", "Symbol", "Name", "Product", "Side"])
        self.assertEqual(sorted(ws.cell(row=i, column=3).value for i in range(2, 5)), ["AAA", "AAA 29 Dec 1000 CE", "BBB"])
        self.assertEqual(ws.cell(row=5, column=1).value, "Total")
        self.assertIn("What-if", wb["Summary"]["A2"].value)
        self.assertEqual((claude_record.FILE.read_text(), claude_option_record.FILE.read_text()), self.files)
