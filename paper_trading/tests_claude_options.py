"""Tests of the Options tab's option trades for a page's own stocks (paper_trading/claude_options.py): a call bought for
a BUY, a put for a SELL, the stock's stop and target as premiums, the lots, what can't be traded, the API, placing in
Paper Trading 2, the Claude Orders history and the tab on all five pages."""
import json
import math
from datetime import date, datetime, timedelta
from unittest import mock

from django.test import SimpleTestCase
from django.urls import reverse

from options import chain as ch
from options import greeks
from options import services as osvc
from options.models import MIS, OptionOrder

from . import claude_board, claude_board2, claude_chat, claude_debate, claude_options, claude_orders, claude_orders2
from . import services as svc
from .agents import config
from .models import ClaudeOrderList
from .tests import BaseCase
from .tests_agents import NOW, TempDirMixin

EXP = date(2026, 12, 29)                                        # the stock options' monthly expiry after NOW
LOTS = {"AAA": {"kind": "stock"}, "BBB": {"kind": "stock"}, "NIFTY": {"kind": "index"}}


class Frozen(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW


def stock_chain(symbol, spot, exp=EXP, now=NOW, iv=25.0, step=10):
    """A stock's chain priced by Black-Scholes: strikes every `step` around the spot, bid / ask 0.10 around the price."""
    t, rows = greeks.years_to(ch.expiry_dt(exp), now), []
    base = round(spot / step) * step
    for k in range(int(base - 10 * step), int(base + 10 * step) + 1, step):
        row = {"strike": float(k)}
        for kind in ("CE", "PE"):
            ltp = round(greeks.price(spot, k, t, iv, kind), 2)
            row[kind] = {"ltp": ltp, "bid": round(ltp - 0.1, 2), "ask": round(ltp + 0.1, 2), "bid_qty": 500, "ask_qty": 500,
                         "iv": iv, "oi": 1000, "chg_oi": 10, "vol": 10, "chg": 0, "pchg": 0}
        rows.append(row)
    return {"symbol": symbol, "expiry": exp.isoformat(), "spot": spot, "rows": rows, "timestamp": now.isoformat(),
            "fetched_at": now.isoformat(), "stale": False}


def rec(code="AAA", side="BUY", price=1000.0, stop_pct=1.0, target_pct=1.5):
    sign = 1 if side == "BUY" else -1
    return {"id": f"20261202-1100-{code}-{side}", "code": f"{code}.NS", "name": f"{code} Ltd", "side": side, "conviction": "High",
            "price_at": price, "stop": round(price * (1 - sign * stop_pct / 100), 2),
            "target": round(price * (1 + sign * target_pct / 100), 2), "stop_pct": stop_pct, "target_pct": target_pct}


def started(test, *patches):
    for p in patches:
        p.start()
        test.addCleanup(p.stop)


class Offline:
    """NSE offline: AAA and BBB have options (lot 500), CCC has none; spot per stock in self.spots."""

    def offline(self):
        self.spots = {"AAA": 1000.0, "BBB": 500.0}

        def chain(symbol, exp, max_age=3):
            if symbol not in self.spots:
                raise ch.ChainError(f"NSE returned no {symbol} contracts")
            return stock_chain(symbol, self.spots[symbol], exp)

        def quote(symbol, exp, strike, kind, max_age=3):
            c = chain(symbol, exp)
            return next((r[kind] for r in c["rows"] if r["strike"] == float(strike)), None), c["spot"], c

        started(self, mock.patch.object(ch, "_lots", return_value=LOTS),
                mock.patch.object(ch, "expiries", return_value=[EXP, EXP + timedelta(days=28)]),
                mock.patch.object(ch, "lot_size", return_value=500),
                mock.patch.object(ch, "chain", side_effect=chain), mock.patch.object(ch, "quote", side_effect=quote))


FUNDS = {"capital": 500000.0, "available": 500000.0}


# ==========================================================================
class TradeTests(Offline, SimpleTestCase):
    def setUp(self):
        self.offline()

    def trade(self, r, funds=FUNDS):
        return claude_options.trade_for("board", r, NOW, funds, config.cfg())

    def test_a_buy_is_a_call_bought_and_a_sell_a_put_bought(self):
        for side, kind in (("BUY", "CE"), ("SELL", "PE")):
            with self.subTest(side=side):
                t = self.trade(rec(side=side))
                k = t["contract"]
                self.assertEqual((t["status"], t["action"], t["product"], t["label"]), ("ok", "BUY", MIS, "Call buy" if kind == "CE" else "Put buy"))
                self.assertEqual((k["symbol"], k["expiry"], k["strike"], k["option_type"], k["lot_size"]), ("AAA", "2026-12-29", 1000.0, kind, 500))
                self.assertEqual(t["entry"], round(round(k["ask"] / 0.05) * 0.05, 2))     # bought at the ask, on the tick
                self.assertTrue(t["stop"] < t["entry"] < t["target"])
                sign = 1 if side == "BUY" else -1                                 # the stock's own percentages, from the price now
                self.assertEqual((t["stop_level"], t["target_level"]), (1000 - sign * 10, 1000 + sign * 15))
                self.assertEqual(t["id"], f"sopt-board-20261202-1100-AAA-{side}")

    def test_the_premium_levels_follow_the_stock_from_where_it_is_now(self):
        self.spots["AAA"] = 1006.0                                                # moved, but not past the stop or target
        t = self.trade(rec())
        self.assertEqual((t["contract"]["strike"], t["stop_level"], t["target_level"]), (1010.0, 995.94, 1021.09))

    def test_the_lots_keep_the_loss_at_the_stop_within_the_risk_limit(self):
        t = self.trade(rec())
        limit = 500000 * config.cfg()["risk_per_trade_pct"] / 100
        self.assertEqual(t["lots"], min(math.floor(limit / t["one"]["risk"]), math.floor(500000 / t["one"]["cost"])))
        self.assertEqual((t["quantity"], t["risk_amount"], t["over_risk"], t["over_cash"]), (t["lots"] * 500, round(t["one"]["risk"] * t["lots"], 2), False, False))
        small = self.trade(rec(), {"capital": 20000.0, "available": 10000.0})        # one lot is over the limit: still one, marked
        self.assertEqual((small["lots"], small["over_risk"], small["over_cash"]), (1, True, True))

    def test_what_cannot_be_traded(self):
        self.assertEqual(self.trade(rec("CCC"))["status"], "no_options")
        self.assertEqual(self.trade({**rec("NIFTY"), "code": "NIFTY"})["status"], "no_options")          # an index is not a stock
        self.spots["AAA"] = 989.0
        t = self.trade(rec())
        self.assertEqual((t["status"], t["contract"]["strike"]), ("missed", 990.0))
        self.assertIn("already passed the stop loss", t["note"])
        self.spots["AAA"] = 1016.0
        self.assertIn("already reached the target", self.trade(rec())["note"])
        with mock.patch.object(ch, "chain", side_effect=ch.ChainError("NSE refused the request")):
            t = self.trade(rec())
        self.assertEqual(t["status"], "error")
        self.assertIn("NSE refused", t["note"])

    def test_the_next_expiry_on_expiry_afternoon(self):
        late = datetime.combine(EXP, datetime.min.time().replace(hour=14, minute=10), tzinfo=NOW.tzinfo)
        with mock.patch.object(ch, "expiries", return_value=[EXP, EXP + timedelta(days=28)]):
            t = claude_options.trade_for("board", rec(), late, FUNDS, config.cfg())
        self.assertEqual(t["contract"]["expiry"], (EXP + timedelta(days=28)).isoformat())


class ChainSymbolTests(SimpleTestCase):
    def test_symbols_with_an_ampersand_are_sent_whole(self):
        from django.core.cache import cache

        cache.delete("opt:exp:M&M")
        with mock.patch.object(ch, "_nse", return_value={"expiryDates": ["29-Dec-2026"]}) as nse:
            ch.expiries("M&M")
        self.assertEqual(nse.call_args[0][0], "/api/option-chain-contract-info?symbol=M%26M")
        cache.delete("opt:exp:M&M")


# ==========================================================================
class ApiTests(Offline, TempDirMixin, BaseCase):
    def setUp(self):
        super().setUp()
        d = self.temp_dirs()
        self.offline()
        claude_options._cache.clear()
        claude_options._saved.clear()
        svc.add_to_wallet(svc.get_account(2), "500000")
        self.status = "OPEN"
        started(self, *[mock.patch.object(m, "ORDERS_FILE", d / f"{i}.json") for i, m in enumerate((claude_orders, claude_orders2, claude_chat))],
                mock.patch.object(claude_options, "get_market_status", side_effect=lambda now=None: self.status),
                mock.patch.object(osvc, "get_market_status", side_effect=lambda now=None: self.status),
                mock.patch.object(osvc, "now_ist", return_value=NOW), mock.patch.object(claude_options, "datetime", Frozen),
                mock.patch.object(claude_options, "start", side_effect=lambda key, data=None: claude_options.build(key, data, now=NOW)))
        self.write(claude_orders.ORDERS_FILE, [rec("AAA", "BUY"), rec("BBB", "SELL", price=500.0), rec("CCC")])
        self.url = reverse("paper_trading:claude_orders_options_stocks_place")

    def write(self, path, orders, when=NOW, source="Signal board"):
        path.write_text(json.dumps({"generated": when.isoformat(), "session": when.date().isoformat(), "source": source,
                                    "orders": orders}), encoding="utf-8")

    def state(self, page="board"):
        r = self.client.get(reverse("paper_trading:claude_orders_options_stocks"), {"page": page})
        self.assertEqual(r.status_code, 200)
        return r.json()

    def refused(self, body):
        r = self.post(self.url, {"page": "board", **body})
        self.assertEqual(r.status_code, 400, r.content)
        return r.json()["error"]

    def test_the_page_list_as_option_trades(self):
        st = self.state()
        self.assertEqual((st["is_today"], st["count"], st["running"], st["done"], st["total"]), (True, 3, False, 3, 3))
        self.assertEqual([(r["symbol"], r["status"], (r["contract"] or {}).get("option_type"), r["placed"]) for r in st["rows"]],
                         [("AAA", "ok", "CE", None), ("BBB", "ok", "PE", None), ("CCC", "no_options", None, None)])
        self.assertEqual(st["funds"], {"capital": 500000.0, "available": 500000.0, "open_positions": 0})
        self.assertEqual(st["config"]["risk_per_trade_pct"], config.cfg()["risk_per_trade_pct"])
        self.assertEqual(self.state("v2")["rows"], [])                            # its own list: none written
        self.write(claude_chat.ORDERS_FILE, [rec("BBB", "BUY", price=500.0)], source="Bull vs Bear debate (Judge agent)")
        self.assertEqual([r["id"] for r in self.state("debate")["rows"]], ["sopt-chat-20261202-1100-BBB-BUY"])   # the chat page's list
        self.assertEqual([r["id"] for r in self.state("chat")["rows"]], ["sopt-chat-20261202-1100-BBB-BUY"])

    def test_an_earlier_days_list_is_not_priced(self):
        self.write(claude_orders.ORDERS_FILE, [rec()], when=NOW - timedelta(days=1))
        st = self.state()
        self.assertEqual((st["is_today"], st["rows"], st["session"]), (False, [], "2026-12-01"))
        self.assertIn("Only today's", self.refused({"id": "sopt-board-20261202-1100-AAA-BUY"}))

    def test_placing_one_in_paper_trading_2(self):
        row = self.state()["rows"][0]
        r = self.post(self.url, {"page": "board", "id": row["id"], "lots": 2})
        self.assertEqual(r.status_code, 200, r.content)
        d, o = r.json(), OptionOrder.objects.get()
        self.assertEqual((o.side, o.product, o.quantity, o.symbol, float(o.strike), o.option_type, o.expiry), ("BUY", MIS, 1000, "AAA", 1000.0, "CE", EXP))
        self.assertEqual(o.message, f"Claude Orders options {row['id']}")
        self.assertTrue(float(o.stop_loss) < float(o.price) < float(o.target))
        self.assertEqual((d["stop"], d["target"]), (float(o.stop_loss), float(o.target)))
        self.assertLess(svc.get_account(2).balance, 500000)                       # Paper Trading 2 paid for it
        got = {x["symbol"]: x["placed"] for x in d["state"]["rows"]}
        self.assertEqual((got["AAA"]["lots"], got["AAA"]["closed"], got["BBB"]), (2, False, None))
        self.assertIn("Already placed", self.refused({"id": row["id"]}))
        r = self.post(self.url, {"page": "board", "id": self.state()["rows"][1]["id"]})    # the suggested lots
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(OptionOrder.objects.filter(option_type="PE").get().quantity, self.state()["rows"][1]["placed"]["quantity"])

    def test_what_cannot_be_placed(self):
        ids = {r["symbol"]: r["id"] for r in self.state()["rows"]}
        self.assertIn("no longer in the list", self.refused({"id": "sopt-board-nothing"}))
        self.assertIn("has no options on NSE", self.refused({"id": ids["CCC"]}))
        self.spots["AAA"] = 989.0
        self.assertIn("already passed the stop loss", self.refused({"id": ids["AAA"]}))
        self.spots["AAA"] = 1000.0
        self.assertIn("Lots must be between 1 and 100", self.refused({"id": ids["AAA"], "lots": 101}))
        osvc.place_order(osvc.get_account(), symbol="AAA", expiry=EXP, strike=1000, option_type="CE", side="SELL", lots=1, product=MIS)
        self.assertIn("already open in Paper Trading 2, sold", self.refused({"id": ids["AAA"]}))
        self.status = "CLOSED"
        self.assertIn("The market is closed", self.refused({"id": ids["BBB"]}))
        self.assertEqual(OptionOrder.objects.count(), 1)

    def test_each_list_is_saved_once_in_the_history_under_options(self):
        stock = ClaudeOrderList.objects.create(generated=NOW, session=NOW.date(), count=3, payload={"source": "Signal board", "orders": []})
        st = self.state()
        self.state()
        row = ClaudeOrderList.objects.get(payload__kind="stock options")
        self.assertEqual((row.payload["category"], row.payload["for"], row.payload["page"], row.count, row.session), ("options", "Signal board", "board", 2, NOW.date()))
        self.assertEqual(row.generated, NOW + timedelta(microseconds=3))         # beside the stock list, not on it
        self.assertEqual(ClaudeOrderList.objects.get(pk=stock.pk).payload["orders"], [])
        self.assertEqual([(o["id"], o["side"], o["code"], o["stock_side"], o["name"]) for o in row.payload["orders"]],
                         [(st["rows"][0]["id"], "BUY", "AAA", "BUY", "AAA 29 Dec 1000 CE"), (st["rows"][1]["id"], "BUY", "BBB", "SELL", "BBB 29 Dec 500 PE")])
        self.assertEqual(row.payload["left_out"], {"no_options": ["CCC"]})
        self.post(self.url, {"page": "board", "id": st["rows"][0]["id"]})
        html = self.client.get(reverse("paper_trading:claude_orders_history"), {"category": "options"}).content.decode()
        self.assertIn("for the Signal board stocks", html)
        self.assertIn("for BUY AAA", html)
        self.assertIn("1 placed in Paper Trading 2", html)

    def test_a_refreshed_board_prices_its_list(self):
        with mock.patch.object(claude_options, "build") as build:
            claude_options.after_refresh(claude_orders.ORDERS_FILE)
            claude_options.after_refresh(claude_orders2.ORDERS_FILE)
            claude_options.after_refresh(claude_chat.ORDERS_FILE.with_name("other.json"))
        self.assertEqual([c.args[0] for c in build.call_args_list], ["board", "v2"])

    def test_the_boards_call_it_after_a_refresh(self):
        for board in (claude_board, claude_board2):
            with self.subTest(board=board.__name__), mock.patch.object(board, "build", return_value={"generated": NOW.isoformat(), "orders": []}), \
                    mock.patch("paper_trading.claude_record.start_update"), mock.patch.object(claude_options, "after_refresh") as hook:
                board._run(claude_orders.ORDERS_FILE)
                hook.assert_called_once_with(claude_orders.ORDERS_FILE)


# ==========================================================================
class TabTests(TempDirMixin, BaseCase):
    def setUp(self):
        super().setUp()
        d = self.temp_dirs()
        files = [(claude_orders, "ORDERS_FILE"), (claude_orders2, "ORDERS_FILE"), (claude_chat, "ORDERS_FILE"),
                 (claude_chat, "CHAT_FILE"), (claude_debate, "DEBATE_FILE")]
        started(self, mock.patch("paper_trading.surveillance.nse_lists", return_value={}),
                mock.patch("paper_trading.claude_chat.tools.get_live_quote", return_value={"ltp": 100.0}),
                mock.patch("market.index_membership.constituents", side_effect=OSError("offline")),
                *[mock.patch.object(m, name, d / f"{i}.json") for i, (m, name) in enumerate(files)])

    def test_every_page_asks_for_its_own_list(self):
        pages = {"claude_orders": "board", "claude_orders2": "v2", "claude_orders_chat": "chat", "claude_orders_debate": "debate",
                 "claude_orders_agents": "agents"}
        for name, key in pages.items():
            with self.subTest(page=name):
                html = self.client.get(reverse(f"paper_trading:{name}")).content.decode()
                self.assertIn(f'const PAGE = "{key}";', html)
                for url in ("claude_orders_options_stocks", "claude_orders_options_stocks_place"):
                    self.assertIn(f'"{reverse(f"paper_trading:{url}")}"', html)
                self.assertTrue(html.index('id="soCard"') < html.index("<h3>NIFTY options</h3>") < html.index('class="opt-bar"'))
