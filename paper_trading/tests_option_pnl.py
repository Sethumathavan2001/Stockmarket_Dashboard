"""Tests of the option orders in the Claude Orders history's P&L (claude_option_record.py, claude_pnl.py): the replay of one
lot on the contract's 1-minute candles, scoring the finished days once, the candles kept on disk, the counting in the
calendar and the totals beside the stocks, and the page."""
import json
import tempfile
from datetime import date, datetime, time, timedelta
from pathlib import Path
from unittest import mock

from django.core.cache import cache
from django.test import TestCase
from django.urls import reverse

from prediction.market_time import IST

from . import auto_refresh, claude_option_record, claude_pnl, claude_record
from .models import ClaudeOrderList

DAY = date(2026, 12, 9)


def at(hhmm, day=DAY):
    h, m = map(int, hhmm.split(":"))
    return datetime.combine(day, time(h, m), tzinfo=IST)


def bars(*rows, start="10:31"):
    """1-minute candles (open, high, low, close) from `start`."""
    return [(at(start) + timedelta(minutes=i), *r) for i, r in enumerate(rows)]


def contract(symbol="AAA", strike=1000.0, kind="CE", expiry="2026-12-29", lot=500):
    return {"symbol": symbol, "expiry": expiry, "strike": strike, "option_type": kind, "lot_size": lot}


def option(oid, con, side="BUY", stop_pct=20.0, target_pct=40.0, price=10.0, **extra):
    return {"id": oid, "category": "options", "code": con["symbol"], "side": side, "contract": con, "lots": 1,
            "quantity": con["lot_size"], "name": f"{con['symbol']} 29 Dec {con['strike']:g} {con['option_type']}",
            "label": "Call buy" if con["option_type"] == "CE" else "Put buy", "price_at": price, "stop_pct": stop_pct,
            "target_pct": target_pct, "stop": price * (1 - stop_pct / 100), "target": price * (1 + target_pct / 100),
            "conviction": "Medium", "sample": False, **extra}


def option_list(made, saved, orders, **payload):
    row = ClaudeOrderList.objects.create(generated=made, session=made.date(), count=len(orders),
                                         payload={"category": "options", "orders": orders, **payload})
    ClaudeOrderList.objects.filter(pk=row.pk).update(created_at=saved)              # when the premiums were priced
    row.refresh_from_db()
    return row


def stock_options(made, saved, *orders, page_source="Signal board"):
    return option_list(made, saved, list(orders), source="Claude Orders options", kind="stock options", **{"for": page_source})


class TempFiles:
    def temp_files(self):
        d = Path(tempfile.mkdtemp())
        for target, name, value in ((claude_option_record, "FILE", d / "option_outcomes.json"),
                                    (claude_option_record, "CANDLES", d / "candles"),
                                    (claude_record, "FILE", d / "outcomes.json")):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        return d


class OutcomeTests(TestCase):
    r = claude_option_record

    def test_target_and_stop_on_the_tick_from_the_first_open(self):
        up = bars((10.0, 10.5, 9.9, 10.4), (10.4, 14.1, 10.2, 13.9))
        res = self.r.outcome("BUY", up, 23.0, 37.0)
        self.assertEqual((res["result"], res["entry"], res["stop"], res["target"], res["exit"], res["how"]),
                         ("profit", 10.0, 7.7, 13.7, 13.7, "target"))
        self.assertEqual((res["in_at"], res["out_at"]), (at("10:31").isoformat(), at("10:32").isoformat()))
        down = bars((10.0, 10.1, 7.6, 7.8))
        self.assertEqual(self.r.outcome("BUY", down, 23.0, 37.0)["how"], "stop loss")
        self.assertAlmostEqual(self.r.outcome("BUY", down, 23.0, 37.0)["pct"], -23.0)

    def test_one_candle_through_both_is_the_stop(self):
        self.assertEqual(self.r.outcome("BUY", bars((10.0, 15.0, 7.0, 10.0)), 20.0, 40.0)["how"], "stop loss")

    def test_square_off_and_a_written_option(self):
        flat = bars((10.0, 10.5, 9.5, 10.2), (10.2, 10.6, 9.8, 9.6))
        res = self.r.outcome("BUY", flat, 20.0, 40.0)
        self.assertEqual((res["how"], res["exit"], res["result"], res["out_at"]), ("square-off", 9.6, "loss", None))
        sold = self.r.outcome("SELL", bars((10.0, 10.2, 5.9, 6.0)), 30.0, 40.0)            # written: profit when it falls
        self.assertEqual((sold["stop"], sold["target"], sold["how"], sold["result"]), (13.0, 6.0, "target", "profit"))
        self.assertIsNone(self.r.outcome("BUY", [], 20.0, 40.0))

    def test_old_orders_without_percentages_use_their_prices(self):
        o = option("o1", contract(), price=10.0)
        o.pop("stop_pct"), o.pop("target_pct")
        self.assertEqual([round(x, 6) for x in claude_option_record._pcts(o)], [20.0, 40.0])


class UpdateTests(TempFiles, TestCase):
    def setUp(self):
        self.d = self.temp_files()
        con = contract()
        self.done = stock_options(at("10:00"), at("10:30"), option("sopt-board-a", con, stock_code="AAA.NS", stock_side="BUY"),
                                  option("sopt-board-b", contract("BBB", 500.0, "PE"), stock_code="BBB.NS", stock_side="SELL"))
        today = date(2026, 12, 10)
        self.later = stock_options(at("10:00", today), at("10:30", today), option("sopt-board-c", con))

    def test_finished_days_are_replayed_once_after_their_list_was_saved(self):
        candles = mock.Mock(side_effect=lambda con, day: bars((9.0, 9.0, 9.0, 9.0), start="10:29")
                            + bars((10.0, 14.5, 9.9, 14.0), (14.0, 14.2, 13.0, 13.5)) if con["symbol"] == "AAA" else [])
        now = at("11:00", date(2026, 12, 10))                              # 9 Dec is over, 10 Dec is not
        self.assertEqual(claude_option_record.update(now, candles=candles), {"scored": 2, "kept_for_later": 0})
        scored = claude_option_record.load()
        self.assertEqual(set(scored), {"sopt-board-a", "sopt-board-b"})
        self.assertEqual((scored["sopt-board-a"]["entry"], scored["sopt-board-a"]["how"]), (10.0, "target"))   # not the 10:29 bar
        self.assertIsNone(scored["sopt-board-b"])                          # no candles
        self.assertEqual(claude_option_record.update(now, candles=candles), {"scored": 0, "kept_for_later": 0})
        self.assertEqual(candles.call_count, 2)

    def test_angel_one_busy_is_kept_for_later(self):
        candles = mock.Mock(side_effect=RuntimeError("busy"))
        now = at("16:00", date(2026, 12, 10))                              # both days over: three contract-days to read
        self.assertEqual(claude_option_record.update(now, candles=candles), {"scored": 0, "kept_for_later": 3})
        self.assertEqual(claude_option_record.load(), {})

    def test_candles_come_from_disk_else_angel_one_once_listed(self):
        con, gone = contract(), contract("OLD", 100.0, "PE", expiry="2026-12-08")
        got = claude_option_record.Candles([con, gone])
        with mock.patch.object(claude_option_record, "tokens_for", return_value={("AAA", "2026-12-29", 1000.0, "CE"): "123"}) as tokens, \
                mock.patch.object(claude_option_record, "day_candles", return_value=bars((10.0, 11.0, 9.0, 10.5))) as fetch, \
                mock.patch.object(claude_record, "CALL_GAP", 0):
            first = got(con, DAY)
            self.assertEqual(got(con, DAY), first)                         # the second time from disk
            self.assertEqual(got(gone, DAY), [])                           # not listed any more: nothing to replay
        tokens.assert_called_once()
        fetch.assert_called_once_with("123", DAY)
        f = self.d / "candles" / DAY.isoformat() / "options" / "AAA_2026-12-29_1000CE.json"
        self.assertEqual(json.loads(f.read_text())[0], [at("10:31").isoformat(), 10.0, 11.0, 9.0, 10.5])

    def test_the_stock_scoring_replays_the_options_too(self):
        cache.clear()
        with mock.patch.object(claude_option_record, "update", return_value={"scored": 2, "kept_for_later": 1}) as opt:
            out = claude_record.update(now=at("16:00"))
            self.assertEqual(out, {"scored": 0, "kept_for_later": 0, "options_scored": 2, "options_kept_for_later": 1})
            claude_record.update(now=at("16:00"), candles=lambda code, day: [])              # tests' own candles: stocks only
        opt.assert_called_once()

    def test_the_auto_refresh_scores_once_after_the_close(self):
        auto_refresh._scored["day"] = None
        with mock.patch.object(claude_record, "start_update", side_effect=[False, True]) as start:
            auto_refresh._score_after_close(at("15:20"))                   # still open
            auto_refresh._score_after_close(at("15:31"))                   # a scoring is running: next round
            auto_refresh._score_after_close(at("15:32"))
            auto_refresh._score_after_close(at("15:40"))                   # done for the day
            auto_refresh._score_after_close(at("16:00", date(2026, 12, 12)))     # Saturday
        self.assertEqual(start.call_count, 2)
        self.assertEqual(auto_refresh._scored["day"], DAY)


class PnlTests(TempFiles, TestCase):
    def setUp(self):
        self.temp_files()
        a, b = contract(), contract("BBB", 500.0, "PE", lot=1000)
        self.first = stock_options(at("10:00"), at("10:05"), option("sopt-board-1-a", a, stock_code="AAA.NS", stock_side="BUY"),
                                   option("sopt-board-1-b", b, stock_code="BBB.NS", stock_side="SELL"))
        self.repeat = stock_options(at("10:30"), at("10:35"), option("sopt-board-2-a", contract(strike=1010.0), stock_code="AAA.NS",
                                                                     stock_side="BUY"))
        self.debate = stock_options(at("10:40"), at("10:41"), option("sopt-chat-a", a, stock_code="AAA.NS", stock_side="BUY"),
                                    page_source="Bull vs Bear debate (Judge agent)")
        nifty = contract("NIFTY", 25900.0, "CE", expiry="2026-12-15", lot=65)
        self.samples = option_list(at("11:00"), at("11:00"), [option("opt-sample", nifty, sample=True)],
                                   source="Claude Agent Option Orders", kind="samples")
        self.recommended = option_list(at("11:30"), at("11:31"), [option("opt-rec", nifty, side="SELL", margin=130000.0)],
                                       source="Claude Agent Option Orders", kind="recommended")
        self.stock = ClaudeOrderList.objects.create(
            generated=at("10:00") + timedelta(microseconds=7), session=DAY, count=1,
            payload={"source": "Signal board", "orders": [{"id": "s-AAA", "code": "AAA.NS", "name": "AAA", "side": "BUY",
                                                          "stop_pct": 1, "target_pct": 2}]})
        res = lambda entry, exit_, how: {"result": "profit" if how == "target" else "loss", "entry": entry, "exit": exit_, "how": how, "pct": 0}
        claude_option_record._save({"sopt-board-1-a": res(10.0, 14.0, "target"), "sopt-board-1-b": None,
                                    "sopt-board-2-a": res(10.0, 8.0, "stop loss"), "sopt-chat-a": res(12.0, 9.6, "stop loss"),
                                    "opt-sample": res(50.0, 60.0, "target"), "opt-rec": res(40.0, 30.0, "target")})
        claude_record._save({"s-AAA": {"result": "profit", "entry": 250.0, "exit": 255.0, "how": "target", "pct": 2.0}})
        self.now = at("16:00")

    def trades(self, source="all", category=""):
        return claude_pnl.trades(DAY, DAY, source, now=self.now, category=category)

    def test_one_lot_each_once_per_stock_and_source_samples_left_out(self):
        rows = self.trades(category="options")
        self.assertEqual([(t["id"], t["source"], t["status"]) for t in rows],
                         [("sopt-board-1-a", "claude", "done"), ("sopt-board-1-b", "claude", "no data"),
                          ("sopt-chat-a", "agent", "done"), ("opt-rec", "agent2", "done")])     # 2-a repeats 1-a
        a = rows[0]
        self.assertEqual((a["kind"], a["qty"], a["gross"], a["invested"], a["gross_pct"]), ("option", 500, 2000.0, 5000.0, 40.0))
        self.assertEqual((a["symbol"], a["name"], a["made"]), ("AAA 29 Dec 1000 CE", "Call buy for BUY AAA", at("10:00")))
        self.assertGreater(a["charges"], 0)
        self.assertAlmostEqual(a["net"], a["gross"] - a["charges"], places=2)
        sold = rows[3]
        self.assertEqual((sold["gross"], sold["invested"]), (650.0, 130000.0))         # written: 65 x (40 - 30), the margin put in

    def test_categories_and_the_totals(self):
        both, stocks, options = self.trades(), self.trades(category="stocks"), self.trades(category="options")
        self.assertEqual([t["id"] for t in stocks], ["s-AAA"])
        self.assertEqual(len(both), len(stocks) + len(options))
        self.assertEqual([t["id"] for t in self.trades("agent2")], ["opt-rec"])
        s = claude_pnl.summarise(both)
        self.assertEqual((s["total"]["trades"], s["total"]["options"]), (4, 3))
        board = next(x for x in s["sources"] if x["key"] == "claude")
        self.assertEqual([(p["label"], p["trades"]) for p in board["parts"]], [("Stocks", 1), ("Options", 1)])
        self.assertEqual(next(x for x in s["sources"] if x["key"] == "agent")["parts"], [])      # options only: no split
        kinds = {x["symbol"]: x["kind"] for x in s["stocks"]}
        self.assertEqual((kinds["AAA"], kinds["AAA 29 Dec 1000 CE"]), ("stock", "option"))
        cal = claude_pnl.calendar(DAY, DAY, s["days"], DAY)
        self.assertEqual(next(c for w in cal[0]["weeks"] for c in w if c and c["date"] == DAY)["data"]["options"], 3)

    def test_pending_until_the_day_is_over(self):
        claude_option_record._save({})
        rows = claude_pnl.trades(DAY, DAY, "all", now=at("12:00"), category="options")
        self.assertEqual({t["status"] for t in rows}, {"pending"})
        self.assertEqual([t["finished"] for t in rows], [False] * 4)
        late = claude_pnl.trades(DAY, DAY, "all", now=self.now, category="options")
        self.assertEqual(claude_pnl.summarise(late)["total"]["unscored"], 4)

    def test_the_history_page(self):
        url = reverse("paper_trading:claude_orders_history")
        q = {"range": "custom", "from": DAY.isoformat(), "to": DAY.isoformat(), "day": DAY.isoformat()}
        with mock.patch("paper_trading.claude_orders.svc.today_ist", return_value=DAY + timedelta(days=1)):
            r = self.client.get(url, {**q, "category": "options"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual((r.context["total"]["trades"], r.context["category_label"]), (3, "Options"))
            past = r.context["day_trades"][0]["past"]                           # AAA's options of every page, under the stock
            self.assertEqual([(p["page"], p["profit"], p["loss"]) for p in past["pages"]], [("Claude Order", 1, 0), ("Agent", 0, 1)])
            html = r.content.decode()
            for text in ("AAA 29 Dec 1000 CE", "Call buy for BUY AAA", "Replayed, 1 lot", "sample, not counted",
                         'title="Counted from the first list of the day that had it">repeat', "Show:"):
                self.assertIn(text, html)
            self.assertEqual(self.client.get(url, {**q, "category": "stocks"}).context["total"]["trades"], 1)
            self.assertEqual(self.client.get(url, q).context["total"]["trades"], 4)
            csv = self.client.get(url, {**q, "format": "csv", "category": "options"})
            text = csv.content.decode("utf-8-sig")
            self.assertIn("_options.csv", csv["Content-Disposition"])
            self.assertIn("Claude Order,\"Option, 1 lot\",AAA 29 Dec 1000 CE,Call buy for BUY AAA,BUY,Medium", text)
