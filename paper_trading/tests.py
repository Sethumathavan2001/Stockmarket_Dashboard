import json
import os
import random
import threading
import types
from datetime import datetime, time, timedelta
from decimal import Decimal
from io import StringIO
from unittest import mock

import pandas as pd
from django.core.cache import cache
from django.db import connection
from django.test import TestCase, TransactionTestCase
from django.urls import reverse

from market.models import Company, DailyData, FiveMinuteData

from . import services as svc
from .models import PaperAccount, PaperOrder, PaperPosition

D = Decimal


def make_candles(company, day, closes):
    """One 5-min candle per close, starting 09:15 IST, each with a 1-point range around it."""
    start = datetime.combine(day, time(9, 15), tzinfo=svc.IST)
    rows = []
    prev = closes[0]
    for i, close in enumerate(closes):
        c = D(str(close))
        o = D(str(prev))
        rows.append(
            FiveMinuteData(
                timestamp=start + timedelta(minutes=5 * i),
                company=company,
                open=o,
                high=max(o, c) + D("1"),
                low=min(o, c) - D("1"),
                close=c,
            )
        )
        prev = close
    FiveMinuteData.objects.bulk_create(rows)
    return rows


class BaseCase(TestCase):
    def setUp(self):
        cache.clear()      # DB primary keys repeat between tests, so cached live data must not leak
        self.company = Company.objects.create(name="Test Co", code="TST")
        self.other = Company.objects.create(name="Other Co", code="OTH")
        self.day = svc.today_ist() - timedelta(days=3)
        make_candles(self.company, self.day, [100, 102, 101, 105, 103, 99])
        self.account = PaperAccount.objects.create(owner_key="test", balance=D("10000"))

    def trade(self, side, qty, price, company=None):
        return svc.execute_order(
            account=self.account,
            company=company or self.company,
            side=side,
            quantity=qty,
            price=D(str(price)),
            mode=svc.LIVE,
            replay_date=None,
            market_time=None,
        )

    def balance(self):
        self.account.refresh_from_db()
        return self.account.balance

    def post(self, url, payload):
        return self.client.post(url, json.dumps(payload), content_type="application/json")


class WalletTests(BaseCase):
    def test_add_amount(self):
        acct = svc.add_to_wallet(self.account, "2500.50")
        self.assertEqual(acct.balance, D("12500.50"))

    def test_rejects_bad_amounts(self):
        for bad in ["0", "-5", "abc", "", None, "NaN", "Infinity", "999999999999"]:
            with self.assertRaises(svc.TradeError, msg=repr(bad)):
                svc.add_to_wallet(self.account, bad)
        self.assertEqual(self.balance(), D("10000"))

    def test_api_add_then_balance_visible(self):
        r = self.post(reverse("paper_trading:wallet_add"), {"amount": 1000})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["balance"], 1000.0)
        r = self.client.get(reverse("paper_trading:account"), {"mode": "live"})
        self.assertEqual(r.json()["balance"], 1000.0)

    def test_api_rejects_negative(self):
        r = self.post(reverse("paper_trading:wallet_add"), {"amount": -10})
        self.assertEqual(r.status_code, 400)


class EngineTests(BaseCase):
    def test_buy_deducts_wallet_and_opens_long(self):
        _, pos, _ = self.trade("BUY", 10, 100)
        self.assertEqual(self.balance(), D("9000"))
        self.assertEqual((pos.quantity, pos.avg_price), (10, D("100")))

    def test_insufficient_balance_rejected_and_nothing_changes(self):
        with self.assertRaises(svc.TradeError):
            self.trade("BUY", 101, 100)  # needs 10,100 > 10,000
        self.assertEqual(self.balance(), D("10000"))
        self.assertFalse(PaperOrder.objects.exists())
        self.assertFalse(PaperPosition.objects.exclude(quantity=0).exists())

    def test_exact_balance_is_allowed(self):
        self.trade("BUY", 100, 100)
        self.assertEqual(self.balance(), D("0"))

    def test_sell_long_at_profit(self):
        self.trade("BUY", 10, 100)
        order, pos, _ = self.trade("SELL", 10, 110)
        self.assertEqual(order.realized_pnl, D("100"))
        self.assertEqual(self.balance(), D("10100"))
        self.assertEqual((pos.quantity, pos.cost_basis), (0, D("0")))

    def test_sell_long_at_loss(self):
        self.trade("BUY", 10, 100)
        order, _, _ = self.trade("SELL", 10, 95)
        self.assertEqual(order.realized_pnl, D("-50"))
        self.assertEqual(self.balance(), D("9950"))

    def test_average_price_when_adding(self):
        self.trade("BUY", 10, 100)
        _, pos, _ = self.trade("BUY", 10, 110)
        self.assertEqual(pos.quantity, 20)
        self.assertEqual(pos.avg_price, D("105"))

    def test_partial_close_keeps_average(self):
        self.trade("BUY", 10, 100)
        self.trade("BUY", 10, 110)  # avg 105
        order, pos, _ = self.trade("SELL", 5, 120)
        self.assertEqual(order.realized_pnl, D("75"))  # (120-105)*5
        self.assertEqual((pos.quantity, pos.avg_price), (15, D("105")))

    def test_short_sell_blocks_notional_then_cover_at_profit(self):
        _, pos, _ = self.trade("SELL", 10, 100)
        self.assertEqual(pos.quantity, -10)
        self.assertEqual(self.balance(), D("9000"))  # notional blocked
        order, pos, _ = self.trade("BUY", 10, 90)
        self.assertEqual(order.realized_pnl, D("100"))
        self.assertEqual(self.balance(), D("10100"))
        self.assertEqual(pos.quantity, 0)

    def test_short_cover_at_loss(self):
        self.trade("SELL", 10, 100)
        order, _, _ = self.trade("BUY", 10, 108)
        self.assertEqual(order.realized_pnl, D("-80"))
        self.assertEqual(self.balance(), D("9920"))

    def test_short_needs_wallet_too(self):
        with self.assertRaises(svc.TradeError):
            self.trade("SELL", 101, 100)

    def test_flip_long_to_short_in_one_order(self):
        self.trade("BUY", 10, 100)  # wallet 9000
        order, pos, _ = self.trade("SELL", 15, 110)
        # closes 10 @ +10 = +100 -> wallet 9000 + 1100 = 10100; opens short 5 @110 blocks 550
        self.assertEqual(order.realized_pnl, D("100"))
        self.assertEqual((pos.quantity, pos.avg_price), (-5, D("110")))
        self.assertEqual(self.balance(), D("9550"))

    def test_flip_rejected_if_remainder_unaffordable(self):
        self.trade("BUY", 100, 100)  # wallet 0
        # closing 100 @100 returns 10,000; remainder 101 @100 needs 10,100 -> reject
        with self.assertRaises(svc.TradeError):
            self.trade("SELL", 201, 100)
        self.assertEqual(self.balance(), D("0"))
        self.assertEqual(PaperPosition.objects.get().quantity, 100)

    def test_positions_are_per_company(self):
        self.trade("BUY", 5, 100, self.company)
        self.trade("SELL", 5, 100, self.other)
        self.assertEqual(PaperPosition.objects.exclude(quantity=0).count(), 2)

    def test_conservation_invariant_over_random_orders(self):
        """wallet + blocked basis must always equal deposits + realized P&L, to the paisa."""
        rng = random.Random(7)
        self.account.balance = D("50000")
        self.account.save()
        deposits, realized_total = D("50000"), D("0")
        for _ in range(300):
            side = rng.choice(["BUY", "SELL"])
            qty = rng.randint(1, 40)
            price = D(str(round(rng.uniform(90, 120), 2)))
            company = rng.choice([self.company, self.other])
            try:
                order, _, _ = self.trade(side, qty, price, company)
                realized_total += order.realized_pnl
            except svc.TradeError:
                pass
            blocked = sum(p.cost_basis for p in PaperPosition.objects.all())
            self.assertEqual(self.balance() + blocked, deposits + realized_total)
            self.assertGreaterEqual(self.balance(), 0)


class ReplayApiTests(BaseCase):
    def setUp(self):
        super().setUp()
        self.client.post(reverse("paper_trading:wallet_add"), json.dumps({"amount": 10000}), content_type="application/json")

    def candle(self, i):
        return svc.load_replay_candles(self.company, self.day)[i]

    def order(self, side, qty, i, price=None, day=None, company="TST"):
        c = self.candle(i)
        return self.post(
            reverse("paper_trading:order"),
            {
                "company": company,
                "side": side,
                "quantity": qty,
                "mode": "replay",
                "date": (day or self.day).isoformat(),
                "market_time": c["x"],
                "price": price if price is not None else c["c"],
            },
        )

    def test_candles_endpoint_returns_the_day(self):
        r = self.client.get(reverse("paper_trading:candles", args=["TST"]), {"mode": "replay", "date": self.day.isoformat()})
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(len(data["candles"]), 6)
        self.assertTrue(data["candles"][0]["x"].endswith("+05:30"))
        self.assertIn("T09:15:00", data["candles"][0]["x"])

    def test_today_and_future_dates_rejected(self):
        for d in (svc.today_ist(), svc.today_ist() + timedelta(days=2)):
            r = self.client.get(reverse("paper_trading:candles", args=["TST"]), {"mode": "replay", "date": d.isoformat()})
            self.assertEqual(r.status_code, 400)

    def test_day_without_data_gives_clear_error(self):
        d = self.day - timedelta(days=10)
        r = self.client.get(reverse("paper_trading:candles", args=["TST"]), {"mode": "replay", "date": d.isoformat()})
        self.assertEqual(r.status_code, 400)
        self.assertIn("No 5-minute candles", r.json()["error"])

    def test_date_range(self):
        r = self.client.get(reverse("paper_trading:date_range", args=["TST"]))
        self.assertEqual(r.json(), {"min": self.day.isoformat(), "max": self.day.isoformat()})
        r = self.client.get(reverse("paper_trading:date_range", args=["OTH"]))
        self.assertEqual(r.json(), {"min": None, "max": None})

    def test_buy_then_sell_round_trip_updates_wallet(self):
        r = self.order("BUY", 10, 0, price="100.00")
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(r.json()["balance"], 9000.0)
        r = self.order("SELL", 10, 3, price="105.00")
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(r.json()["order"]["realized_pnl"], 50.0)
        self.assertEqual(r.json()["balance"], 10050.0)
        self.assertIsNone(r.json()["position"])

    def test_price_outside_candle_range_rejected(self):
        c = self.candle(0)  # 100 candle: range 99..101
        r = self.order("BUY", 1, 0, price=str(c["h"] + 5))
        self.assertEqual(r.status_code, 400)
        self.assertIn("outside", r.json()["error"])

    def test_wrong_date_or_missing_candle_rejected(self):
        r = self.order("BUY", 1, 0, day=self.day - timedelta(days=1))
        self.assertEqual(r.status_code, 400)

    def test_insufficient_wallet_message(self):
        r = self.order("BUY", 500, 0, price="100.00")
        self.assertEqual(r.status_code, 400)
        self.assertIn("Insufficient wallet balance", r.json()["error"])

    def test_bad_inputs(self):
        for qty in (0, -3, 1.5, "abc", None):
            self.assertEqual(self.order("BUY", qty, 0).status_code, 400, qty)
        for bad_price in ("NaN", "Infinity", "-5", "0", "abc"):
            self.assertEqual(self.order("BUY", 1, 0, price=bad_price).status_code, 400, bad_price)
        self.assertEqual(self.order("HOLD", 1, 0).status_code, 400)
        self.assertEqual(self.order("BUY", 1, 0, company="NOPE").status_code, 400)

    def test_positions_orders_and_resume_time(self):
        self.order("BUY", 4, 2, price="101.00")
        r = self.client.get(
            reverse("paper_trading:account"),
            {"mode": "replay", "date": self.day.isoformat(), "company": "TST"},
        )
        data = r.json()
        self.assertEqual(len(data["positions"]), 1)
        self.assertEqual(data["positions"][0]["quantity"], 4)
        self.assertEqual(data["positions"][0]["side"], "LONG")
        self.assertEqual(data["blocked"], 404.0)
        self.assertEqual(len(data["orders"]), 1)
        self.assertEqual(data["resume_market_time"], self.candle(2)["x"])

        # Live context is separate: no positions, no resume time.
        live = self.client.get(reverse("paper_trading:account"), {"mode": "live"}).json()
        self.assertEqual(live["positions"], [])
        self.assertIsNone(live["resume_market_time"])

    def test_no_resume_once_flat(self):
        self.order("BUY", 4, 2, price="101.00")
        self.order("SELL", 4, 3, price="104.00")
        data = self.client.get(
            reverse("paper_trading:account"),
            {"mode": "replay", "date": self.day.isoformat(), "company": "TST"},
        ).json()
        self.assertEqual(data["positions"], [])
        self.assertIsNone(data["resume_market_time"])
        self.assertEqual(data["realized_pnl"], 12.0)

    def test_account_is_the_same_in_every_browser_but_books_are_separate(self):
        other = self.client_class()                        # a new browser / session sees the same book 1
        self.assertEqual(other.get(reverse("paper_trading:account"), {"mode": "live"}).json()["balance"], 10000.0)
        book2 = other.get(reverse("paper_trading:account"), {"mode": "live", "book": 2}).json()
        self.assertEqual(book2["balance"], 0.0)            # Paper Trading 2 has its own account
        self.assertEqual(other.get(reverse("paper_trading:account"), {"mode": "live", "book": 3}).status_code, 400)


def live_frame(minutes_ago, close=250.0):
    ts = datetime.now(svc.IST) - timedelta(minutes=minutes_ago)
    return pd.DataFrame(
        [{"timestamp": pd.Timestamp(ts), "open": close - 1, "high": close + 1, "low": close - 2, "close": close, "volume": 10.0, "source": "yfinance"}]
    )


class LiveApiTests(BaseCase):
    def setUp(self):
        super().setUp()
        self.client.post(reverse("paper_trading:wallet_add"), json.dumps({"amount": 10000}), content_type="application/json")

    def live_order(self, side="BUY", qty=2):
        return self.post(reverse("paper_trading:order"), {"company": "TST", "side": side, "quantity": qty, "mode": "live"})

    def test_rejected_when_market_closed(self):
        with mock.patch.object(svc, "get_market_status", return_value="CLOSED"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(2)):
            r = self.live_order()
        self.assertEqual(r.status_code, 400)
        self.assertIn("market is closed", r.json()["error"].lower())
        self.assertFalse(PaperOrder.objects.exists())

    def test_rejected_when_data_stale(self):
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(180)):
            r = self.live_order()
        self.assertEqual(r.status_code, 400)
        self.assertIn("stale", r.json()["error"].lower())

    def test_rejected_when_no_live_data(self):
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=pd.DataFrame()):
            self.assertEqual(self.live_order().status_code, 400)

    def test_server_uses_its_own_live_price_and_ignores_client_price(self):
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(2, close=250.0)):
            r = self.post(reverse("paper_trading:order"),
                          {"company": "TST", "side": "BUY", "quantity": 2, "mode": "live", "price": 1})
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(r.json()["order"]["price"], 250.0)
        self.assertEqual(r.json()["balance"], 9500.0)
        self.assertEqual(r.json()["position"]["context"], "live")

    def test_live_snapshot_flags(self):
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(2, close=250.0)):
            data = self.client.get(reverse("paper_trading:candles", args=["TST"]), {"mode": "live"}).json()
        self.assertTrue(data["tradable"])
        self.assertEqual(data["ltp"], 250.0)
        self.assertEqual(len(data["candles"]), 1)

        with mock.patch.object(svc, "get_market_status", return_value="POST_MARKET"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(2, close=250.0)):
            data = self.client.get(reverse("paper_trading:candles", args=["TST"]), {"mode": "live"}).json()
        self.assertFalse(data["tradable"])

        with mock.patch.object(svc, "get_market_status", return_value="CLOSED"), \
             mock.patch.object(svc, "fetch_live_today", return_value=pd.DataFrame()):
            data = self.client.get(reverse("paper_trading:candles", args=["TST"]), {"mode": "live"}).json()
        self.assertEqual(data["candles"], [])
        self.assertFalse(data["tradable"])

    def test_live_fetch_never_touches_the_database(self):
        before = FiveMinuteData.objects.count()
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(2)):
            self.live_order()
            self.client.get(reverse("paper_trading:candles", args=["TST"]), {"mode": "live"})
        self.assertEqual(FiveMinuteData.objects.count(), before)


class PageTests(BaseCase):
    def test_page_renders_with_companies_and_csrf_cookie(self):
        r = self.client.get(reverse("paper_trading:page"))
        self.assertEqual(r.status_code, 200)
        html = r.content.decode()
        self.assertIn("TST — Test Co", html)
        self.assertIn("csrftoken", r.cookies)
        self.assertIn("/api/paper/order/", html)


class BracketServiceTests(BaseCase):
    def buy(self, qty, price, **levels):
        return svc.execute_order(
            account=self.account, company=self.company, side="BUY", quantity=qty, price=D(str(price)),
            mode=svc.LIVE, replay_date=None, market_time=None, levels=levels or None,
        )

    def sell(self, qty, price, **levels):
        return svc.execute_order(
            account=self.account, company=self.company, side="SELL", quantity=qty, price=D(str(price)),
            mode=svc.LIVE, replay_date=None, market_time=None, levels=levels or None,
        )

    def test_long_percent_levels_resolve_from_entry_price(self):
        _, pos, _ = self.buy(10, 100, sl_percent=D("2"), target_percent=D("5"))
        self.assertEqual(pos.stop_loss, D("98.00"))
        self.assertEqual(pos.target_price, D("105.00"))

    def test_short_percent_levels_are_mirrored(self):
        _, pos, _ = self.sell(10, 100, sl_percent=D("2"), target_percent=D("5"))
        self.assertEqual(pos.stop_loss, D("102.00"))
        self.assertEqual(pos.target_price, D("95.00"))

    def test_absolute_prices_are_stored_as_given(self):
        _, pos, _ = self.buy(10, 100, sl_price=D("97.5"), target_price=D("110"))
        self.assertEqual((pos.stop_loss, pos.target_price), (D("97.50"), D("110.00")))

    def test_percent_wins_over_price_when_both_given(self):
        _, pos, _ = self.buy(10, 100, sl_percent=D("1"), sl_price=D("50"))
        self.assertEqual(pos.stop_loss, D("99.00"))

    def test_wrong_side_levels_rejected_and_order_rolled_back(self):
        bad = [
            dict(sl_price=D("101")),       # long: stop above entry
            dict(target_price=D("99")),    # long: target below entry
            dict(sl_price=D("100")),       # equal to entry
            dict(sl_percent=D("100")),     # parse limit is enforced in parse_bracket; here -> price 0
        ]
        for levels in bad:
            with self.assertRaises(svc.TradeError, msg=str(levels)):
                self.buy(10, 100, **levels)
        self.assertEqual(self.balance(), D("10000"))
        self.assertFalse(PaperOrder.objects.exists())
        self.assertFalse(PaperPosition.objects.exclude(quantity=0).exists())

    def test_short_wrong_side_rejected(self):
        with self.assertRaises(svc.TradeError):
            self.sell(10, 100, sl_price=D("99"))
        with self.assertRaises(svc.TradeError):
            self.sell(10, 100, target_price=D("101"))

    def test_adding_without_levels_keeps_existing_levels(self):
        self.buy(10, 100, sl_price=D("95"), target_price=D("110"))
        _, pos, _ = self.buy(10, 104)
        self.assertEqual((pos.stop_loss, pos.target_price), (D("95.00"), D("110.00")))

    def test_adding_with_percent_anchors_to_blended_average(self):
        self.buy(10, 100)
        _, pos, _ = self.buy(10, 110, sl_percent=D("2"))   # avg 105 -> 102.9
        self.assertEqual(pos.stop_loss, D("102.90"))

    def test_partial_exit_leaves_levels_alone(self):
        self.buy(10, 100, sl_price=D("95"), target_price=D("110"))
        _, pos, _ = self.sell(4, 103)
        self.assertEqual(pos.quantity, 6)
        self.assertEqual((pos.stop_loss, pos.target_price), (D("95.00"), D("110.00")))

    def test_partial_exit_ignores_levels_passed_with_it(self):
        self.buy(10, 100, sl_price=D("95"))
        _, pos, _ = self.sell(4, 103, sl_price=D("1"))     # would be invalid for a short, but this is only a reduce
        self.assertEqual(pos.stop_loss, D("95.00"))

    def test_full_exit_clears_levels(self):
        self.buy(10, 100, sl_price=D("95"), target_price=D("110"))
        _, pos, _ = self.sell(10, 101)
        self.assertEqual(pos.quantity, 0)
        self.assertIsNone(pos.stop_loss)
        self.assertIsNone(pos.target_price)

    def test_flip_clears_old_levels_or_applies_new_ones(self):
        self.buy(10, 100, sl_price=D("95"), target_price=D("110"))
        _, pos, _ = self.sell(15, 101)                    # flips to short 5, no new levels
        self.assertEqual(pos.quantity, -5)
        self.assertIsNone(pos.stop_loss)
        self.assertIsNone(pos.target_price)

        _, pos, _ = self.buy(5, 100)                      # flat again
        _, pos, _ = self.buy(10, 100, sl_price=D("95"))
        _, pos, _ = self.sell(15, 101, sl_percent=D("2"), target_percent=D("3"))   # flips, new short levels
        self.assertEqual(pos.quantity, -5)
        self.assertEqual((pos.stop_loss, pos.target_price), (D("103.02"), D("97.97")))

    def test_check_levels_hit(self):
        hit = svc.check_levels_hit
        self.assertEqual(hit(5, D("95"), D("110"), D("95")), "stop_loss")
        self.assertEqual(hit(5, D("95"), D("110"), D("94")), "stop_loss")
        self.assertEqual(hit(5, D("95"), D("110"), D("110")), "target")
        self.assertIsNone(hit(5, D("95"), D("110"), D("100")))
        self.assertEqual(hit(-5, D("105"), D("90"), D("105")), "stop_loss")
        self.assertEqual(hit(-5, D("105"), D("90"), D("89")), "target")
        self.assertIsNone(hit(-5, D("105"), D("90"), D("100")))
        self.assertIsNone(hit(0, D("95"), D("110"), D("1")))

    def test_conservation_invariant_still_holds_with_levels(self):
        rng = random.Random(11)
        self.account.balance = D("50000")
        self.account.save()
        deposits, realized_total = D("50000"), D("0")
        for _ in range(200):
            side = rng.choice(["BUY", "SELL"])
            price = D(str(round(rng.uniform(90, 120), 2)))
            levels = {"sl_percent": D("1.5"), "target_percent": D("3")} if rng.random() < 0.5 else None
            try:
                order, _, _ = svc.execute_order(
                    account=self.account, company=self.company, side=side, quantity=rng.randint(1, 30),
                    price=price, mode=svc.LIVE, replay_date=None, market_time=None, levels=levels,
                )
                realized_total += order.realized_pnl
            except svc.TradeError:
                pass
            blocked = sum(p.cost_basis for p in PaperPosition.objects.all())
            self.assertEqual(self.balance() + blocked, deposits + realized_total)


class BracketParsingTests(TestCase):
    def test_blank_inputs_are_none(self):
        parsed = svc.parse_bracket({"stop_loss_percent": "", "stop_loss_price": None, "target_percent": "  ", "target_price": ""})
        self.assertEqual(set(parsed.values()), {None})

    def test_valid_inputs(self):
        parsed = svc.parse_bracket({"stop_loss_percent": "2.5", "target_price": "123.456"})
        self.assertEqual(parsed["sl_percent"], D("2.5"))
        self.assertEqual(parsed["target_price"], D("123.46"))

    def test_bad_inputs_rejected(self):
        for key, val in [
            ("stop_loss_percent", "0"), ("stop_loss_percent", "-1"), ("stop_loss_percent", "100"),
            ("stop_loss_percent", "abc"), ("stop_loss_percent", "NaN"),
            ("target_percent", "1000"), ("target_percent", "Infinity"),
            ("stop_loss_price", "0"), ("stop_loss_price", "-3"), ("target_price", "x"), ("target_price", "NaN"),
        ]:
            with self.assertRaises(svc.TradeError, msg=f"{key}={val}"):
                svc.parse_bracket({key: val})


class BracketApiTests(BaseCase):
    def setUp(self):
        super().setUp()
        self.client.post(reverse("paper_trading:wallet_add"), json.dumps({"amount": 10000}), content_type="application/json")

    def candle(self, i):
        return svc.load_replay_candles(self.company, self.day)[i]

    def order(self, side, qty, i, price, **extra):
        c = self.candle(i)
        payload = {"company": "TST", "side": side, "quantity": qty, "mode": "replay", "date": self.day.isoformat(),
                   "market_time": c["x"], "price": price}
        payload.update(extra)
        return self.post(reverse("paper_trading:order"), payload)

    def state(self):
        return self.client.get(reverse("paper_trading:account"),
                               {"mode": "replay", "date": self.day.isoformat(), "company": "TST"}).json()

    def bracket(self, **payload):
        base = {"company": "TST", "mode": "replay", "date": self.day.isoformat()}
        base.update(payload)
        return self.post(reverse("paper_trading:bracket"), base)

    def test_order_with_percent_levels_exposes_prices_in_account_state(self):
        r = self.order("BUY", 10, 0, "100.00", stop_loss_percent="2", target_percent="4")
        self.assertEqual(r.status_code, 200, r.content)
        pos = r.json()["position"]
        self.assertEqual((pos["stop_loss"], pos["target_price"]), (98.0, 104.0))
        pos = self.state()["positions"][0]
        self.assertEqual((pos["stop_loss"], pos["target_price"]), (98.0, 104.0))

    def test_order_with_price_levels(self):
        r = self.order("BUY", 10, 0, "100.00", stop_loss_price="97", target_price="106")
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual((r.json()["position"]["stop_loss"], r.json()["position"]["target_price"]), (97.0, 106.0))

    def test_invalid_levels_reject_the_whole_order(self):
        r = self.order("BUY", 10, 0, "100.00", stop_loss_price="103")
        self.assertEqual(r.status_code, 400)
        self.assertIn("below your entry price", r.json()["error"])
        self.assertEqual(self.state()["positions"], [])
        self.assertEqual(self.state()["balance"], 10000.0)

    def test_malformed_level_input_is_a_clean_400(self):
        r = self.order("BUY", 1, 0, "100.00", stop_loss_percent="abc")
        self.assertEqual(r.status_code, 400)

    def test_auto_exit_reason_is_recorded_and_clears_levels(self):
        self.order("BUY", 10, 0, "100.00", stop_loss_price="98", target_price="106")
        r = self.order("SELL", 10, 5, "98.00", reason="stop_loss")   # candle 5 spans 98..104
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(r.json()["order"]["reason"], "stop_loss")
        self.assertEqual(r.json()["order"]["realized_pnl"], -20.0)
        self.assertEqual(self.state()["positions"], [])
        self.assertEqual(r.json()["balance"], 9980.0)

    def test_unknown_reason_is_ignored_not_trusted(self):
        r = self.order("BUY", 1, 0, "100.00", reason="<script>")
        self.assertEqual(r.json()["order"]["reason"], "")

    def test_update_levels_on_open_position(self):
        self.order("BUY", 10, 0, "100.00")
        r = self.bracket(stop_loss_percent="1", target_price="108")
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual((r.json()["position"]["stop_loss"], r.json()["position"]["target_price"]), (99.0, 108.0))

    def test_update_does_not_touch_the_wallet_or_orders(self):
        self.order("BUY", 10, 0, "100.00")
        before = self.state()
        self.bracket(stop_loss_price="95")
        after = self.state()
        self.assertEqual(before["balance"], after["balance"])
        self.assertEqual(len(before["orders"]), len(after["orders"]))

    def test_update_only_changes_the_fields_given(self):
        self.order("BUY", 10, 0, "100.00", stop_loss_price="95", target_price="110")
        self.bracket(stop_loss_price="96")
        pos = self.state()["positions"][0]
        self.assertEqual((pos["stop_loss"], pos["target_price"]), (96.0, 110.0))

    def test_clear_flags(self):
        self.order("BUY", 10, 0, "100.00", stop_loss_price="95", target_price="110")
        self.assertEqual(self.bracket(clear_stop_loss=True).status_code, 200)
        pos = self.state()["positions"][0]
        self.assertEqual((pos["stop_loss"], pos["target_price"]), (None, 110.0))
        self.assertEqual(self.bracket(clear_target=True).status_code, 200)
        pos = self.state()["positions"][0]
        self.assertEqual((pos["stop_loss"], pos["target_price"]), (None, None))

    def test_update_needs_an_open_position(self):
        r = self.bracket(stop_loss_percent="1")
        self.assertEqual(r.status_code, 400)
        self.assertIn("no open intraday position", r.json()["error"].lower())

    def test_update_with_nothing_to_change_is_rejected(self):
        self.order("BUY", 10, 0, "100.00")
        self.assertEqual(self.bracket().status_code, 400)

    def test_update_validates_against_average_entry_price(self):
        self.order("BUY", 10, 0, "100.00")
        self.assertEqual(self.bracket(stop_loss_price="101").status_code, 400)
        self.assertEqual(self.bracket(target_price="99").status_code, 400)

    def test_short_position_levels(self):
        self.order("SELL", 10, 0, "100.00", stop_loss_percent="3", target_percent="6")
        pos = self.state()["positions"][0]
        self.assertEqual((pos["stop_loss"], pos["target_price"]), (103.0, 94.0))
        self.assertEqual(self.bracket(stop_loss_price="99").status_code, 400)

    def test_levels_are_per_context(self):
        self.order("BUY", 10, 0, "100.00", stop_loss_price="95")
        live = self.client.get(reverse("paper_trading:account"), {"mode": "live"}).json()
        self.assertEqual(live["positions"], [])


class PreviousDayTests(BaseCase):
    def test_falls_back_to_aggregating_five_minute_candles(self):
        # BaseCase seeded 6 candles on self.day: closes [100,102,101,105,103,99], +-1 ranges
        prev = svc.previous_day_ohlc(self.company, self.day + timedelta(days=1))
        self.assertEqual(prev["date"], self.day.isoformat())
        self.assertEqual(prev["open"], 100.0)
        self.assertEqual(prev["close"], 99.0)
        self.assertEqual(prev["high"], 106.0)    # 105 candle high = max(open 101, close 105) + 1
        self.assertEqual(prev["low"], 98.0)      # 99 candle low  = min(open 103, close 99) - 1

    def test_prefers_daily_data_when_available(self):
        DailyData.objects.create(date=self.day, company=self.company,
                                 open=D("1"), high=D("9"), low=D("0.5"), close=D("5"))
        prev = svc.previous_day_ohlc(self.company, self.day + timedelta(days=1))
        self.assertEqual((prev["open"], prev["high"], prev["low"], prev["close"]), (1.0, 9.0, 0.5, 5.0))

    def test_incomplete_daily_row_falls_back_to_candles(self):
        DailyData.objects.create(date=self.day, company=self.company, open=D("1"), high=None, low=D("0.5"), close=D("5"))
        prev = svc.previous_day_ohlc(self.company, self.day + timedelta(days=1))
        self.assertEqual(prev["open"], 100.0)

    def test_none_when_no_earlier_data(self):
        self.assertIsNone(svc.previous_day_ohlc(self.company, self.day))
        self.assertIsNone(svc.previous_day_ohlc(self.other, self.day + timedelta(days=5)))

    def test_skips_non_trading_days(self):
        prev = svc.previous_day_ohlc(self.company, self.day + timedelta(days=4))   # gap of empty days
        self.assertEqual(prev["date"], self.day.isoformat())

    def test_replay_snapshot_previous_day_comes_from_the_database(self):
        later = self.day + timedelta(days=1)
        make_candles(self.company, later, [110, 111])
        data = svc.replay_snapshot(self.company, later)
        self.assertEqual(data["previous_day"]["date"], self.day.isoformat())
        self.assertEqual(data["previous_day"]["close"], 99.0)

    def test_api_exposes_previous_day(self):
        later = self.day + timedelta(days=1)
        make_candles(self.company, later, [110, 111])
        r = self.client.get(reverse("paper_trading:candles", args=["TST"]), {"mode": "replay", "date": later.isoformat()})
        self.assertEqual(r.json()["previous_day"]["close"], 99.0)
        r = self.client.get(reverse("paper_trading:candles", args=["TST"]), {"mode": "replay", "date": self.day.isoformat()})
        self.assertIsNone(r.json()["previous_day"])


# ===========================================================================
# helpers for the product / live-Yahoo / quotes / square-off tests
# ===========================================================================
def daily_frame(rows):
    """Yahoo-style daily DataFrame. rows: [(date, open, high, low, close), ...]"""
    idx = pd.DatetimeIndex([pd.Timestamp(r[0]).tz_localize("Asia/Kolkata") for r in rows])
    return pd.DataFrame(
        {"Open": [r[1] for r in rows], "High": [r[2] for r in rows], "Low": [r[3] for r in rows],
         "Close": [r[4] for r in rows], "Volume": [1] * len(rows)},
        index=idx,
    )


def at(day, hh, mm):
    return datetime.combine(day, time(hh, mm), tzinfo=svc.IST)


class ProductTests(BaseCase):
    def go(self, side, qty, price, product, company=None, mode=svc.LIVE, replay_date=None, market_time=None, **kw):
        return svc.execute_order(
            account=self.account, company=company or self.company, side=side, quantity=qty, price=D(str(price)),
            mode=mode, replay_date=replay_date, market_time=market_time, product=product, **kw,
        )

    def test_default_product_is_intraday(self):
        order, pos, _ = svc.execute_order(account=self.account, company=self.company, side="BUY", quantity=1,
                                          price=D("100"), mode=svc.LIVE, replay_date=None, market_time=None)
        self.assertEqual((order.product, pos.product), ("INTRADAY", "INTRADAY"))

    def test_same_stock_can_be_held_in_both_products_separately(self):
        self.go("BUY", 5, 100, "INTRADAY")
        self.go("BUY", 7, 100, "DELIVERY")
        rows = {p.product: p.quantity for p in PaperPosition.objects.exclude(quantity=0)}
        self.assertEqual(rows, {"INTRADAY": 5, "DELIVERY": 7})

    def test_a_delivery_buy_does_not_cover_an_intraday_short(self):
        self.go("SELL", 5, 100, "INTRADAY")                   # short 5 intraday
        self.go("BUY", 5, 100, "DELIVERY")                    # a *separate* long 5
        rows = {p.product: p.quantity for p in PaperPosition.objects.exclude(quantity=0)}
        self.assertEqual(rows, {"INTRADAY": -5, "DELIVERY": 5})

    def test_delivery_sell_without_holding_is_rejected_and_leaves_nothing_behind(self):
        with self.assertRaises(svc.TradeError) as cm:
            self.go("SELL", 1, 100, "DELIVERY")
        self.assertIn("nothing to sell", str(cm.exception))
        self.assertEqual(PaperPosition.objects.count(), 0)        # the get_or_create row was rolled back
        self.assertFalse(PaperOrder.objects.exists())
        self.assertEqual(self.balance(), D("10000"))

    def test_delivery_cannot_sell_more_than_held(self):
        self.go("BUY", 5, 100, "DELIVERY")
        with self.assertRaises(svc.TradeError) as cm:
            self.go("SELL", 6, 100, "DELIVERY")
        self.assertIn("hold only 5", str(cm.exception))
        self.assertEqual(PaperPosition.objects.get().quantity, 5)

    def test_delivery_sells_down_to_flat_with_correct_pnl(self):
        self.go("BUY", 10, 100, "DELIVERY")
        o1, p, _ = self.go("SELL", 4, 110, "DELIVERY")
        self.assertEqual((o1.realized_pnl, p.quantity), (D("40"), 6))
        o2, p, _ = self.go("SELL", 6, 95, "DELIVERY")
        self.assertEqual((o2.realized_pnl, p.quantity), (D("-30"), 0))
        self.assertEqual(self.balance(), D("10010"))

    def test_intraday_shorting_is_unchanged(self):
        o, p, _ = self.go("SELL", 5, 100, "INTRADAY")
        self.assertEqual(p.quantity, -5)

    def test_levels_apply_per_product(self):
        self.go("BUY", 5, 100, "INTRADAY", levels={"sl_price": D("95")})
        _, p, _ = self.go("BUY", 5, 100, "DELIVERY", levels={"sl_price": D("90"), "target_price": D("130")})
        by = {x.product: (x.stop_loss, x.target_price) for x in PaperPosition.objects.exclude(quantity=0)}
        self.assertEqual(by["INTRADAY"], (D("95.00"), None))
        self.assertEqual(by["DELIVERY"], (D("90.00"), D("130.00")))

    def test_last_entry_at_tracks_entries_not_exits(self):
        t1, t2 = at(self.day, 10, 0), at(self.day, 11, 0)
        _, p, _ = self.go("BUY", 10, 100, "INTRADAY", market_time=t1)
        self.assertEqual(svc.to_ist(p.last_entry_at), t1)
        _, p, _ = self.go("BUY", 5, 100, "INTRADAY", market_time=t2)
        self.assertEqual(svc.to_ist(p.last_entry_at), t2)
        _, p, _ = self.go("SELL", 3, 101, "INTRADAY", market_time=at(self.day, 12, 0))
        self.assertEqual(svc.to_ist(p.last_entry_at), t2)           # a partial exit is not an entry
        _, p, _ = self.go("SELL", 12, 101, "INTRADAY", market_time=at(self.day, 12, 5))
        self.assertIsNone(p.last_entry_at)                           # flat

    def test_conservation_invariant_with_mixed_products(self):
        rng = random.Random(21)
        self.account.balance = D("80000")
        self.account.save()
        realized_total = D("0")
        for _ in range(250):
            product = rng.choice(["INTRADAY", "DELIVERY"])
            side = rng.choice(["BUY", "SELL"])
            price = D(str(round(rng.uniform(90, 120), 2)))
            company = rng.choice([self.company, self.other])
            try:
                order, _, _ = self.go(side, rng.randint(1, 25), price, product, company=company)
                realized_total += order.realized_pnl
            except svc.TradeError:
                pass
            blocked = sum(p.cost_basis for p in PaperPosition.objects.all())
            self.assertEqual(self.balance() + blocked, D("80000") + realized_total)
            # delivery is never short
            self.assertFalse(PaperPosition.objects.filter(product="DELIVERY", quantity__lt=0).exists())


class ReplayDeliveryTests(BaseCase):
    """Old-mode Delivery holdings carry across replay dates; intraday stay on their day."""

    def setUp(self):
        super().setUp()
        self.d1 = self.day
        self.d2 = self.day + timedelta(days=1)
        make_candles(self.company, self.d2, [100, 101, 102])

    def trade(self, side, qty, price, product, day, hh=10, mm=0, company=None):
        return svc.execute_order(
            account=self.account, company=company or self.company, side=side, quantity=qty, price=D(str(price)),
            mode=svc.REPLAY, replay_date=day, market_time=at(day, hh, mm), product=product,
        )

    def snap(self, day):
        return svc.account_snapshot(self.account, svc.REPLAY, day, self.company)

    def test_storage_contexts(self):
        self.trade("BUY", 5, 100, "INTRADAY", self.d1)
        self.trade("BUY", 5, 100, "DELIVERY", self.d1)
        ctx = {p.product: p.context for p in PaperPosition.objects.all()}
        self.assertEqual(ctx, {"INTRADAY": self.d1.isoformat(), "DELIVERY": "replay"})
        self.assertEqual(set(PaperOrder.objects.values_list("context", flat=True)), {self.d1.isoformat()})

    def test_delivery_holding_is_visible_on_later_dates_but_intraday_is_not(self):
        self.trade("BUY", 5, 100, "INTRADAY", self.d1)
        self.trade("BUY", 7, 100, "DELIVERY", self.d1)
        d1_view = {p["product"]: p["quantity"] for p in self.snap(self.d1)["positions"]}
        d2_view = {p["product"]: p["quantity"] for p in self.snap(self.d2)["positions"]}
        before = {p["product"]: p["quantity"] for p in self.snap(self.d1 - timedelta(days=2))["positions"]}
        self.assertEqual(d1_view, {"INTRADAY": 5, "DELIVERY": 7})
        self.assertEqual(d2_view, {"DELIVERY": 7})
        self.assertEqual(before, {})

    def test_sell_the_holding_on_a_later_date(self):
        self.trade("BUY", 10, 100, "DELIVERY", self.d1, 10, 0)
        order, pos, _ = self.trade("SELL", 10, 102, "DELIVERY", self.d2, 9, 15)
        self.assertEqual(order.realized_pnl, D("20"))
        self.assertEqual(pos.quantity, 0)
        self.assertEqual(order.context, self.d2.isoformat())      # shown in the day it was sold
        self.assertEqual(self.snap(self.d2)["positions"], [])

    def test_cannot_trade_a_holding_before_its_own_last_trade(self):
        self.trade("BUY", 10, 100, "DELIVERY", self.d1, 11, 0)
        with self.assertRaises(svc.TradeError) as cm:
            self.trade("SELL", 5, 100, "DELIVERY", self.d1, 10, 0)           # same day, earlier time
        self.assertIn("before your last Delivery trade", str(cm.exception))
        with self.assertRaises(svc.TradeError):
            self.trade("SELL", 5, 100, "DELIVERY", self.d1 - timedelta(days=1), 12, 0)   # earlier date
        with self.assertRaises(svc.TradeError):
            self.trade("BUY", 5, 100, "DELIVERY", self.d1, 10, 30)          # adding in the past too
        self.assertEqual(PaperPosition.objects.get().quantity, 10)
        self.trade("SELL", 5, 100, "DELIVERY", self.d1, 11, 0)               # same moment is fine

    def test_resume_time_uses_latest_order_across_all_stocks(self):
        make_candles(self.other, self.d1, [50, 51, 52, 53])
        self.trade("BUY", 5, 100, "INTRADAY", self.d1, 10, 0, company=self.company)
        self.trade("BUY", 5, 50, "INTRADAY", self.d1, 10, 40, company=self.other)
        snap = svc.account_snapshot(self.account, svc.REPLAY, self.d1, self.other)
        self.assertEqual(snap["resume_market_time"], at(self.d1, 10, 40).isoformat())
        # ... and it's the same clock whichever stock you open
        snap = svc.account_snapshot(self.account, svc.REPLAY, self.d1, self.company)
        self.assertEqual(snap["resume_market_time"], at(self.d1, 10, 40).isoformat())

    def test_all_stocks_appear_in_the_snapshot(self):
        make_candles(self.other, self.d1, [50, 51, 52])
        self.trade("BUY", 5, 100, "INTRADAY", self.d1, 10, 0, company=self.company)
        self.trade("SELL", 3, 50, "INTRADAY", self.d1, 10, 5, company=self.other)
        snap = self.snap(self.d1)
        self.assertEqual({(p["company"], p["quantity"]) for p in snap["positions"]}, {("TST", 5), ("OTH", -3)})

    def test_a_carried_holding_alone_does_not_force_a_resume(self):
        self.trade("BUY", 5, 100, "DELIVERY", self.d1, 10, 0)
        self.assertIsNone(self.snap(self.d2)["resume_market_time"])         # fresh day from 9:15
        self.assertEqual(self.snap(self.d1)["resume_market_time"], at(self.d1, 10, 0).isoformat())

    def test_bracket_update_finds_delivery_holding_on_a_later_date(self):
        self.trade("BUY", 5, 100, "DELIVERY", self.d1)
        pos = svc.update_bracket(account=self.account, company=self.company, mode=svc.REPLAY, replay_date=self.d2,
                                 levels={"sl_price": D("95")}, product="DELIVERY")
        self.assertEqual(pos.stop_loss, D("95.00"))
        with self.assertRaises(svc.TradeError):
            svc.update_bracket(account=self.account, company=self.company, mode=svc.REPLAY, replay_date=self.d2,
                               levels={"sl_price": D("95")}, product="INTRADAY")


class ProductApiTests(BaseCase):
    def setUp(self):
        super().setUp()
        self.client.post(reverse("paper_trading:wallet_add"), json.dumps({"amount": 10000}), content_type="application/json")

    def order(self, side, qty, i, price, **extra):
        c = svc.load_replay_candles(self.company, self.day)[i]
        payload = {"company": "TST", "side": side, "quantity": qty, "mode": "replay", "date": self.day.isoformat(),
                   "market_time": c["x"], "price": price}
        payload.update(extra)
        return self.post(reverse("paper_trading:order"), payload)

    def state(self):
        return self.client.get(reverse("paper_trading:account"),
                               {"mode": "replay", "date": self.day.isoformat(), "company": "TST"}).json()

    def test_product_is_recorded_and_returned(self):
        r = self.order("BUY", 5, 0, "100.00", product="DELIVERY")
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(r.json()["order"]["product"], "DELIVERY")
        self.assertEqual(r.json()["position"]["product"], "DELIVERY")
        self.assertEqual(self.state()["positions"][0]["product"], "DELIVERY")

    def test_missing_product_defaults_to_intraday(self):
        r = self.order("BUY", 5, 0, "100.00")
        self.assertEqual(r.json()["order"]["product"], "INTRADAY")

    def test_bad_product_is_a_clean_400(self):
        for bad in ("MARGIN", "x", 5):
            self.assertEqual(self.order("BUY", 1, 0, "100.00", product=bad).status_code, 400, bad)

    def test_delivery_short_sell_is_rejected_with_guidance(self):
        r = self.order("SELL", 5, 0, "100.00", product="DELIVERY")
        self.assertEqual(r.status_code, 400)
        self.assertIn("Switch to Intraday", r.json()["error"])
        self.assertEqual(self.state()["positions"], [])

    def test_lowercase_product_accepted(self):
        self.assertEqual(self.order("BUY", 1, 0, "100.00", product="delivery").json()["order"]["product"], "DELIVERY")

    def test_bracket_endpoint_is_product_aware(self):
        self.order("BUY", 5, 0, "100.00", product="DELIVERY")
        base = {"company": "TST", "mode": "replay", "date": self.day.isoformat(), "stop_loss_price": "95"}
        self.assertEqual(self.post(reverse("paper_trading:bracket"), {**base, "product": "INTRADAY"}).status_code, 400)
        r = self.post(reverse("paper_trading:bracket"), {**base, "product": "DELIVERY"})
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(r.json()["position"]["stop_loss"], 95.0)


class LiveYahooPreviousDayTests(BaseCase):
    """Live mode takes the previous day from Yahoo - never from the database."""

    def test_previous_day_comes_from_yahoo_not_the_database(self):
        yday = svc.today_ist() - timedelta(days=1)
        DailyData.objects.create(date=yday, company=self.company, open=D("1"), high=D("2"), low=D("0.5"), close=D("1.5"))
        make_candles(self.company, yday, [10, 11])                                  # DB candles for yesterday too
        frame = daily_frame([(yday - timedelta(days=1), 200, 210, 195, 205), (yday, 300, 320, 290, 310)])
        with mock.patch.object(svc, "_yf_history", return_value=frame):
            prev = svc.live_previous_day(self.company)
        self.assertEqual(prev, {"date": yday.isoformat(), "open": 300.0, "high": 320.0, "low": 290.0, "close": 310.0})

    def test_todays_partial_row_is_never_used(self):
        today, yday = svc.today_ist(), svc.today_ist() - timedelta(days=1)
        frame = daily_frame([(yday, 300, 320, 290, 310), (today, 311, 312, 309, 311.5)])
        with mock.patch.object(svc, "_yf_history", return_value=frame):
            self.assertEqual(svc.live_previous_day(self.company)["date"], yday.isoformat())

    def test_yahoo_failure_gives_none_and_does_not_fall_back_to_the_database(self):
        yday = svc.today_ist() - timedelta(days=1)
        DailyData.objects.create(date=yday, company=self.company, open=D("1"), high=D("2"), low=D("0.5"), close=D("1.5"))
        make_candles(self.company, yday, [10, 11])
        with mock.patch.object(svc, "_yf_history", side_effect=RuntimeError("rate limited")):
            self.assertIsNone(svc.live_previous_day(self.company))
        cache.clear()
        with mock.patch.object(svc, "_yf_history", return_value=pd.DataFrame()):
            self.assertIsNone(svc.live_previous_day(self.company))

    def test_nan_rows_are_skipped(self):
        yday = svc.today_ist() - timedelta(days=1)
        frame = daily_frame([(yday - timedelta(days=1), 1, 2, 0.5, float("nan")), (yday, 3, 4, 2, 3.5)])
        with mock.patch.object(svc, "_yf_history", return_value=frame):
            self.assertEqual(svc.live_previous_day(self.company)["close"], 3.5)

    def test_results_are_cached(self):
        yday = svc.today_ist() - timedelta(days=1)
        with mock.patch.object(svc, "_yf_history", return_value=daily_frame([(yday, 3, 4, 2, 3.5)])) as m:
            svc.live_previous_day(self.company)
            svc.live_previous_day(self.company)
            svc.daily_close_on(self.company, yday)
        # one daily and one 5-minute request, each cached - nothing repeated
        intervals = sorted(c.kwargs.get("interval") for c in m.call_args_list)
        self.assertEqual(intervals, ["1d", "5m"])

    def test_ticker_mapping_is_used(self):
        yday = svc.today_ist() - timedelta(days=1)
        with mock.patch.object(svc, "_yf_history", return_value=daily_frame([(yday, 3, 4, 2, 3.5)])) as m:
            svc.live_previous_day(self.company)
        self.assertEqual(m.call_args.args[0], "TST.NS")

    def test_live_snapshot_uses_yahoo_while_replay_snapshot_uses_the_database(self):
        yday = svc.today_ist() - timedelta(days=1)
        make_candles(self.company, yday, [10, 11])           # DB says yesterday closed at 11
        frame = daily_frame([(yday, 300, 320, 290, 310)])
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(2)), \
             mock.patch.object(svc, "_yf_history", return_value=frame):
            live = svc.live_snapshot(self.company)
        self.assertEqual(live["previous_day"]["close"], 310.0)
        replay = svc.replay_snapshot(self.company, yday)
        self.assertEqual(replay["previous_day"]["date"], self.day.isoformat())   # DB, an earlier stored day

    def test_live_candles_endpoint_exposes_yahoo_previous_day(self):
        yday = svc.today_ist() - timedelta(days=1)
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(2)), \
             mock.patch.object(svc, "_yf_history", return_value=daily_frame([(yday, 300, 320, 290, 310)])):
            r = self.client.get(reverse("paper_trading:candles", args=["TST"]), {"mode": "live"})
        self.assertEqual(r.json()["previous_day"]["high"], 320.0)

    def test_daily_close_on(self):
        yday = svc.today_ist() - timedelta(days=1)
        with mock.patch.object(svc, "_yf_history", return_value=daily_frame([(yday, 3, 4, 2, 3.5)])):
            self.assertEqual(svc.daily_close_on(self.company, yday), 3.5)
            self.assertIsNone(svc.daily_close_on(self.company, yday - timedelta(days=9)))


class QuotesApiTests(BaseCase):
    def frames(self):
        return {"TST": live_frame(2, close=250.0), "OTH": live_frame(2, close=77.5)}

    def get(self, companies):
        frames = self.frames()
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", side_effect=lambda c, use_cache=True: frames[c.code]):
            return self.client.get(reverse("paper_trading:quotes"), {"companies": companies})

    def test_returns_a_quote_per_company(self):
        r = self.get("TST,OTH").json()
        self.assertEqual(r["quotes"]["TST"]["ltp"], 250.0)
        self.assertEqual(r["quotes"]["OTH"]["ltp"], 77.5)
        self.assertTrue(r["quotes"]["OTH"]["tradable"])
        self.assertEqual(r["quotes"]["OTH"]["market_status"], "OPEN")

    def test_unknown_codes_are_reported_not_fatal(self):
        r = self.get("TST,NOPE").json()
        self.assertEqual(list(r["quotes"]), ["TST"])
        self.assertEqual(r["unknown"], ["NOPE"])

    def test_duplicates_blank_and_empty(self):
        self.assertEqual(list(self.get("TST,,TST , ").json()["quotes"]), ["TST"])
        self.assertEqual(self.get("").json(), {"quotes": {}, "unknown": []})

    def test_closed_market_marks_quotes_untradable(self):
        frames = self.frames()
        with mock.patch.object(svc, "get_market_status", return_value="CLOSED"), \
             mock.patch.object(svc, "fetch_live_today", side_effect=lambda c, use_cache=True: frames[c.code]):
            q = self.client.get(reverse("paper_trading:quotes"), {"companies": "TST"}).json()["quotes"]["TST"]
        self.assertFalse(q["tradable"])
        self.assertEqual(q["ltp"], 250.0)

    def test_company_without_data_has_null_price(self):
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=pd.DataFrame()):
            q = self.client.get(reverse("paper_trading:quotes"), {"companies": "TST"}).json()["quotes"]["TST"]
        self.assertIsNone(q["ltp"])
        self.assertFalse(q["tradable"])

    def test_levels_add_day_open_and_previous_close_only_when_asked(self):
        frames = self.frames()
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", side_effect=lambda c, use_cache=True: frames[c.code]), \
             mock.patch.object(svc, "live_previous_day", return_value={"close": 240.0}) as prev:
            plain = self.client.get(reverse("paper_trading:quotes"), {"companies": "TST"}).json()["quotes"]["TST"]
            prev.assert_not_called()                                  # the Paper Trading page's poll stays light
            q = self.client.get(reverse("paper_trading:quotes"), {"companies": "TST", "levels": "1"}).json()["quotes"]["TST"]
        self.assertNotIn("prev_close", plain)
        self.assertEqual(q["prev_close"], 240.0)
        self.assertEqual(q["day_open"], round(float(frames["TST"].iloc[0]["open"]), 2))

    def test_levels_survive_a_failed_previous_day_lookup(self):
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=pd.DataFrame()), \
             mock.patch.object(svc, "live_previous_day", side_effect=RuntimeError("yahoo down")):
            q = self.client.get(reverse("paper_trading:quotes"), {"companies": "TST", "levels": "1"}).json()["quotes"]["TST"]
        self.assertIsNone(q["prev_close"])
        self.assertIsNone(q["day_open"])


class SquareoffTests(BaseCase):
    def open_live(self, qty, price, when, product="INTRADAY", side="BUY", company=None):
        return svc.execute_order(account=self.account, company=company or self.company, side=side, quantity=qty,
                                 price=D(str(price)), mode=svc.LIVE, replay_date=None, market_time=when, product=product)

    def test_position_left_from_an_earlier_day_is_settled_at_that_days_close(self):
        yday = svc.today_ist() - timedelta(days=1)
        self.open_live(10, 100, at(yday, 10, 0))
        with mock.patch.object(svc, "_yf_history", return_value=daily_frame([(yday, 99, 105, 98, 103)])):
            res = svc.squareoff_live_intraday(self.account, now=at(svc.today_ist(), 9, 30))
        self.assertEqual(len(res["closed"]), 1)
        order = res["closed"][0]
        self.assertEqual((order.price, order.reason, order.side), (D("103.0000"), "session_end", "SELL"))
        self.assertEqual(order.realized_pnl, D("30"))
        self.assertEqual(self.balance(), D("10030"))
        self.assertFalse(PaperPosition.objects.exclude(quantity=0).exists())

    def candles(self, day, *rows):
        """5-minute candles on `day`: rows of (hh, mm, open, high, low, close)."""
        return pd.DataFrame([{"timestamp": pd.Timestamp(at(day, h, m)), "open": o, "high": hi, "low": lo, "close": c, "volume": 1.0}
                             for h, m, o, hi, lo, c in rows])

    def test_stop_hit_while_the_server_was_off_closes_at_the_stop(self):
        yday = svc.today_ist() - timedelta(days=1)
        self.open_live(10, 100, at(yday, 10, 0))
        PaperPosition.objects.update(stop_loss=D("99"), target_price=D("102"), updated_at=at(yday, 10, 0))
        day = self.candles(yday, (10, 30, 100, 100.5, 99.5, 100), (11, 0, 100, 100.2, 98.8, 99), (15, 25, 104, 104, 103, 103.5))
        with mock.patch.object(svc, "candles_on", return_value=day), \
             mock.patch.object(svc, "_yf_history", return_value=daily_frame([(yday, 99, 105, 98, 103)])):
            res = svc.squareoff_live_intraday(self.account, now=at(svc.today_ist(), 9, 30))
        order = res["closed"][0]
        self.assertEqual((order.reason, order.price, order.realized_pnl), ("stop_loss", D("99.0000"), D("-10")))
        self.assertEqual(svc.to_ist(order.market_time), at(yday, 11, 0))

    def test_target_hit_before_the_cutoff_closes_at_the_target(self):
        today = svc.today_ist()
        self.open_live(10, 100, at(today, 10, 0), side="SELL")
        PaperPosition.objects.update(stop_loss=D("101"), target_price=D("98"), updated_at=at(today, 10, 0))
        day = self.candles(today, (10, 30, 100, 100.4, 99.6, 99.8), (12, 0, 99, 99.2, 97.9, 98.5), (15, 15, 99, 99.5, 98.8, 99.4))
        with mock.patch.object(svc, "candles_on", return_value=day), mock.patch.object(svc, "fetch_live_today", return_value=day):
            order = svc.squareoff_live_intraday(self.account, now=at(today, 17, 0))["closed"][0]
        self.assertEqual((order.reason, order.side, order.price, order.realized_pnl), ("target", "BUY", D("98.0000"), D("20")))

    def test_levels_not_reached_still_square_off_as_before(self):
        yday = svc.today_ist() - timedelta(days=1)
        self.open_live(10, 100, at(yday, 10, 0))
        PaperPosition.objects.update(stop_loss=D("90"), target_price=D("120"), updated_at=at(yday, 10, 0))
        quiet = self.candles(yday, (10, 30, 100, 101, 99, 100), (15, 25, 80, 130, 80, 103))        # after 15:20: ignored
        with mock.patch.object(svc, "candles_on", return_value=quiet), \
             mock.patch.object(svc, "_yf_history", return_value=daily_frame([(yday, 99, 105, 98, 103)])):
            order = svc.squareoff_live_intraday(self.account, now=at(svc.today_ist(), 9, 30))["closed"][0]
        self.assertEqual((order.reason, order.price), ("session_end", D("103.0000")))

    def test_short_left_overnight_is_covered_at_that_days_close(self):
        yday = svc.today_ist() - timedelta(days=1)
        self.open_live(10, 100, at(yday, 10, 0), side="SELL")
        with mock.patch.object(svc, "_yf_history", return_value=daily_frame([(yday, 99, 105, 98, 96)])):
            res = svc.squareoff_live_intraday(self.account, now=at(svc.today_ist(), 9, 30))
        self.assertEqual((res["closed"][0].side, res["closed"][0].realized_pnl), ("BUY", D("40")))

    def test_todays_position_is_closed_after_the_cutoff_even_if_data_is_no_longer_fresh(self):
        today = svc.today_ist()
        self.open_live(10, 100, at(today, 10, 0))
        stale = live_frame(60, close=108.0)                       # an hour old: "stale" for trading, fine for square-off
        with mock.patch.object(svc, "fetch_live_today", return_value=stale):
            res = svc.squareoff_live_intraday(self.account, now=at(today, 15, 21))
        self.assertEqual(res["closed"][0].price, D("108.0000"))
        self.assertEqual(res["closed"][0].realized_pnl, D("80"))

    def test_nothing_happens_before_the_cutoff(self):
        today = svc.today_ist()
        self.open_live(10, 100, at(today, 10, 0))
        with mock.patch.object(svc, "fetch_live_today", return_value=live_frame(2, close=108.0)):
            res = svc.squareoff_live_intraday(self.account, now=at(today, 14, 0))
        self.assertEqual((res["closed"], res["skipped"]), ([], []))
        self.assertEqual(PaperPosition.objects.get().quantity, 10)

    def test_delivery_is_never_squared_off(self):
        yday, today = svc.today_ist() - timedelta(days=1), svc.today_ist()
        self.open_live(10, 100, at(yday, 10, 0), product="DELIVERY")
        with mock.patch.object(svc, "_yf_history", return_value=daily_frame([(yday, 99, 105, 98, 103)])), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(2, close=108.0)):
            res = svc.squareoff_live_intraday(self.account, now=at(today, 15, 25))
        self.assertEqual(res["closed"], [])
        self.assertEqual(PaperPosition.objects.get().quantity, 10)

    def test_missing_price_is_skipped_and_the_position_stays_open(self):
        yday, today = svc.today_ist() - timedelta(days=1), svc.today_ist()
        self.open_live(10, 100, at(yday, 10, 0))
        with mock.patch.object(svc, "_yf_history", return_value=pd.DataFrame()):
            res = svc.squareoff_live_intraday(self.account, now=at(today, 9, 30))
        self.assertEqual(res["closed"], [])
        self.assertIn("TST", res["skipped"][0])
        self.assertEqual(PaperPosition.objects.get().quantity, 10)

        self.open_live(5, 50, at(today, 10, 0), company=self.other)
        with mock.patch.object(svc, "fetch_live_today", return_value=pd.DataFrame()):
            res = svc.squareoff_live_intraday(self.account, now=at(today, 15, 30))
        self.assertTrue(any("OTH" in m for m in res["skipped"]))

    def test_replay_positions_are_not_touched(self):
        svc.execute_order(account=self.account, company=self.company, side="BUY", quantity=5, price=D("100"),
                          mode=svc.REPLAY, replay_date=self.day, market_time=at(self.day, 10, 0))
        res = svc.squareoff_live_intraday(self.account, now=at(svc.today_ist(), 15, 30))
        self.assertEqual(res["closed"], [])
        self.assertEqual(PaperPosition.objects.get().quantity, 5)

    def test_endpoint(self):
        self.client.post(reverse("paper_trading:wallet_add"), json.dumps({"amount": 10000}), content_type="application/json")
        r = self.post(reverse("paper_trading:squareoff"), {})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["closed"], [])
        self.assertEqual(self.client.get(reverse("paper_trading:squareoff")).status_code, 405)


class DirectUrlTests(BaseCase):
    def initial(self, url):
        r = self.client.get(url)
        return r, (r.context["initial"] if r.context else None)

    def test_live_link(self):
        r, ini = self.initial("/paper-trading/TST/live/")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(ini, {"company": "TST", "mode": "live", "date": None, "error": "", "autostart": True})
        self.assertIn("csrftoken", r.cookies)

    def test_old_link_with_date_in_the_path(self):
        r, ini = self.initial(f"/paper-trading/TST/old/{self.day.isoformat()}/")
        self.assertEqual(r.status_code, 200)
        self.assertEqual((ini["mode"], ini["date"], ini["autostart"]), ("replay", self.day.isoformat(), True))

    def test_old_link_with_date_as_query_string(self):
        r, ini = self.initial(f"/paper-trading/TST/old/?date={self.day.isoformat()}")
        self.assertEqual((r.status_code, ini["date"], ini["autostart"]), (200, self.day.isoformat(), True))

    def test_old_without_a_date_shows_the_reason_and_does_not_autostart(self):
        r, ini = self.initial("/paper-trading/TST/old/")
        self.assertEqual(r.status_code, 400)
        self.assertFalse(ini["autostart"])
        self.assertIn("valid date", ini["error"])
        self.assertIn("TST — Test Co", r.content.decode())           # the page itself still renders

    def test_bad_dates_are_rejected_politely(self):
        for bad in ("not-a-date", "2026-13-45", svc.today_ist().isoformat(),
                    (svc.today_ist() + timedelta(days=3)).isoformat()):
            r, ini = self.initial(f"/paper-trading/TST/old/{bad}/")
            self.assertEqual(r.status_code, 400, bad)
            self.assertFalse(ini["autostart"], bad)
            self.assertEqual(ini["company"], "TST")

    def test_unknown_company_and_unknown_mode_are_404(self):
        self.assertEqual(self.client.get("/paper-trading/NOPE/live/").status_code, 404)
        self.assertEqual(self.client.get(f"/paper-trading/NOPE/old/{self.day.isoformat()}/").status_code, 404)
        self.assertEqual(self.client.get("/paper-trading/TST/sideways/").status_code, 404)
        self.assertEqual(self.client.get("/paper-trading/TST/").status_code, 404)

    def test_plain_page_has_nothing_preselected(self):
        r, ini = self.initial("/paper-trading/")
        self.assertEqual(ini, {"company": "", "mode": "live", "date": None, "error": "", "autostart": False})

    def test_links_are_get_only(self):
        for url in ("/paper-trading/TST/live/", f"/paper-trading/TST/old/{self.day.isoformat()}/"):
            self.assertEqual(self.client.post(url).status_code, 405)
            self.assertEqual(self.client.head(url).status_code, 200)

    def test_url_names_reverse_to_the_documented_paths(self):
        self.assertEqual(reverse("paper_trading:page_live", args=["TST"]), "/paper-trading/TST/live/")
        self.assertEqual(reverse("paper_trading:page_old", args=["TST", "2026-10-05"]), "/paper-trading/TST/old/2026-10-05/")

    def test_initial_state_is_embedded_safely_in_the_html(self):
        r = self.client.get(f"/paper-trading/TST/old/{self.day.isoformat()}/")
        self.assertIn('id="initial-state"', r.content.decode())


# --------------------------------------------------------------------------
# strategy signals
# --------------------------------------------------------------------------
from . import signals as sg  # noqa: E402


def bar(day, hhmm, o, h, l, c, v=1000):
    hh, mm = map(int, hhmm.split(":"))
    return sg.Bar(datetime.combine(day, time(hh, mm), tzinfo=svc.IST), o, h, l, c, v)


def flat_day(day, price=100.0, n=75):
    start = datetime.combine(day, time(9, 15), tzinfo=svc.IST)
    return [sg.Bar(start + timedelta(minutes=5 * i), price, price + 0.2, price - 0.2, price, 1000) for i in range(n)]


class SignalEngineTests(TestCase):
    def setUp(self):
        self.d0 = datetime(2026, 1, 5).date()
        self.d1 = datetime(2026, 1, 6).date()

    def orb_day(self):
        """Opening range 99.5-100.5, then a rising close above it at 09:30 and a run up to 104."""
        day = [bar(self.d1, "09:15", 100, 100.5, 99.5, 100.2),
               bar(self.d1, "09:20", 100.2, 100.4, 99.8, 100.0),
               bar(self.d1, "09:25", 100.0, 100.3, 99.9, 100.1),
               bar(self.d1, "09:30", 100.1, 101.2, 100.0, 101.0),     # closes above 100.5
               bar(self.d1, "09:35", 101.0, 101.4, 100.9, 101.3)]     # entry at this open
        price = 101.3
        start = datetime.combine(self.d1, time(9, 40), tzinfo=svc.IST)
        for i in range(60):
            price += 0.05
            day.append(sg.Bar(start + timedelta(minutes=5 * i), price - 0.05, price + 0.05, price - 0.08, price, 1000))
        return day

    def test_orb_long_signal_enters_next_open_with_stop_at_breakout_low(self):
        F = sg.build_features([flat_day(self.d0), self.orb_day()])
        sigs = [s for s in sg.find_signals(F, [1]) if s.strategy == "orb"]
        self.assertEqual(len(sigs), 1)
        s = sigs[0]
        self.assertEqual(s.side, 1)
        self.assertEqual(F.bars[s.k].ts.time(), time(9, 30))
        self.assertEqual(s.entry, 101.0)                 # open of the 09:35 candle
        self.assertEqual(s.stop, 100.0)                  # low of the breakout candle

    def test_signal_uses_only_past_bars(self):
        """Changing what happens after the signal must not change the signal itself."""
        a = self.orb_day()
        b = self.orb_day()[:6] + [bar(self.d1, "09:40", 101.3, 101.3, 90, 90)] * 1
        sa = [s for s in sg.find_signals(sg.build_features([flat_day(self.d0), a]), [1]) if s.strategy == "orb"][0]
        sb = [s for s in sg.find_signals(sg.build_features([flat_day(self.d0), b]), [1]) if s.strategy == "orb"][0]
        self.assertEqual((sa.k, sa.entry, sa.stop), (sb.k, sb.entry, sb.stop))

    def test_stop_assumed_first_when_both_levels_in_one_candle(self):
        day = flat_day(self.d1, 100, 20)
        day[5] = bar(self.d1, "09:40", 100, 103, 97, 100)          # touches both
        F = sg.build_features([flat_day(self.d0), day])
        s = sg.Signal("orb", F.day_start[1] + 3, 1, 100.0, 99.0, 1.0, "", True, None, None)
        res = sg.simulate(F, s, 2.0)
        self.assertEqual(res["reason"], "Stop loss")
        self.assertLess(res["r_net"], -1.0)                         # -1 R plus charges

    def test_live_trade_without_exit_stays_open(self):
        day = flat_day(self.d1, 100, 20)
        F = sg.build_features([flat_day(self.d0), day])
        s = sg.Signal("orb", F.day_start[1] + 3, 1, 100.0, 99.0, 1.0, "", True, None, None)
        self.assertTrue(sg.simulate(F, s, 2.0, open_ended=True)["open"])
        self.assertEqual(sg.simulate(F, s, 2.0)["reason"], "Day end")

    def test_strategy_needs_enough_trades_to_qualify(self):
        F = sg.build_features([flat_day(self.d0), self.orb_day()])
        rep = sg.backtest(F, [1])
        self.assertFalse(rep["orb"]["qualified"])
        self.assertIn("Fewer than", rep["orb"]["reason"])


class SignalApiTests(BaseCase):
    def test_replay_signals_endpoint(self):
        url = reverse("paper_trading:signals", args=[self.company.code])
        res = self.client.get(url, {"mode": "replay", "date": self.day.isoformat()})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual([s["key"] for s in data["strategies"]], [k for k, _, _ in sg.STRATEGIES])
        self.assertIn("signals", data)
        self.assertEqual(data["date"], self.day.isoformat())

    def test_unknown_company(self):
        res = self.client.get(reverse("paper_trading:signals", args=["NOPE"]), {"mode": "replay", "date": self.day.isoformat()})
        self.assertEqual(res.status_code, 400)


class LiveSignalGapTests(BaseCase):
    """Live mode fills the days the database is missing from Yahoo; Old mode never calls Yahoo."""

    def yahoo_frame(self, day):
        idx = pd.date_range(datetime.combine(day, time(9, 15)), periods=75, freq="5min", tz=svc.IST)
        return pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1000}, index=idx)

    def test_live_history_includes_days_missing_from_database(self):
        today = svc.today_ist()
        missing = today - timedelta(days=1)            # the database stops at self.day (3 days ago)
        with mock.patch.object(svc, "_yf_history", return_value=self.yahoo_frame(missing)) as yf_hist, \
                mock.patch.object(svc, "fetch_live_today", return_value=pd.DataFrame(
                    columns=["timestamp", "open", "high", "low", "close", "volume"])):
            data = sg.session_signals(self.company, svc.LIVE, None)
        self.assertTrue(yf_hist.called)
        self.assertEqual(data["history"]["to"], missing.isoformat())
        self.assertEqual(data["history"]["from_yahoo"], 1)
        self.assertEqual(data["history"]["days"], 2)                 # database day + Yahoo day

    def test_yahoo_gap_ignores_today_and_known_days(self):
        today = svc.today_ist()
        frame = pd.concat([self.yahoo_frame(self.day), self.yahoo_frame(today - timedelta(days=1)),
                           self.yahoo_frame(today)])
        with mock.patch.object(svc, "_yf_history", return_value=frame):
            days = sg._yahoo_gap_bars(self.company, self.day, today)
        self.assertEqual([d[0].ts.date() for d in days], [today - timedelta(days=1)])

    def test_old_mode_does_not_call_yahoo(self):
        with mock.patch.object(svc, "_yf_history") as yf_hist:
            sg.session_signals(self.company, svc.REPLAY, self.day)
        yf_hist.assert_not_called()


class LivePreviousDayFrom5mTests(BaseCase):
    """Yahoo's daily feed can lag a day; Live mode then builds the previous day from 5-minute candles."""

    def test_uses_newer_day_from_5_minute_candles(self):
        today = svc.today_ist()
        older, newer = today - timedelta(days=3), today - timedelta(days=1)
        daily = pd.DataFrame({"Open": [10.0], "High": [11.0], "Low": [9.0], "Close": [10.5]},
                             index=pd.DatetimeIndex([datetime.combine(older, time())], tz=svc.IST))
        idx = pd.date_range(datetime.combine(newer, time(9, 15)), periods=3, freq="5min", tz=svc.IST)
        five = pd.DataFrame({"Open": [20.0, 21.0, 22.0], "High": [21.0, 25.0, 23.0],
                             "Low": [19.0, 20.0, 18.0], "Close": [21.0, 22.0, 22.5]}, index=idx)

        def fake(symbol, **kw):
            return five if kw.get("interval") == "5m" else daily

        with mock.patch.object(svc, "_yf_history", side_effect=fake):
            prev = svc.live_previous_day(self.company)
        self.assertEqual(prev, {"date": newer.isoformat(), "open": 20.0, "high": 25.0, "low": 18.0, "close": 22.5})

    def test_keeps_daily_candle_when_it_is_current(self):
        today = svc.today_ist()
        newer = today - timedelta(days=1)
        daily = pd.DataFrame({"Open": [10.0], "High": [11.0], "Low": [9.0], "Close": [10.5]},
                             index=pd.DatetimeIndex([datetime.combine(newer, time())], tz=svc.IST))
        with mock.patch.object(svc, "_yf_history", return_value=daily):
            prev = svc.live_previous_day(self.company)
        self.assertEqual((prev["date"], prev["close"]), (newer.isoformat(), 10.5))


# --------------------------------------------------------------------------
# wallet withdraw, limit orders, trade log, 1-minute candles
# --------------------------------------------------------------------------
from .models import PaperLimitOrder  # noqa: E402


class WithdrawTests(BaseCase):
    def test_withdraw_reduces_balance(self):
        acct = svc.withdraw_from_wallet(self.account, "2500")
        self.assertEqual(acct.balance, D("7500"))

    def test_cannot_withdraw_more_than_available(self):
        for bad in ["10000.01", "0", "-1", "abc"]:
            with self.assertRaises(svc.TradeError, msg=bad):
                svc.withdraw_from_wallet(self.account, bad)

    def test_withdraw_api(self):
        self.post(reverse("paper_trading:wallet_add"), {"amount": 500})
        r = self.post(reverse("paper_trading:wallet_withdraw"), {"amount": 200})
        self.assertEqual(r.json()["balance"], 300.0)
        self.assertEqual(self.post(reverse("paper_trading:wallet_withdraw"), {"amount": 301}).status_code, 400)


class ReplayLimitTests(BaseCase):
    """Old mode: candles 100, 102, 101, 105, 103, 99 (each with a 1-point range around open/close)."""

    def setUp(self):
        super().setUp()
        self.post(reverse("paper_trading:wallet_add"), {"amount": 10000})
        self.c = svc.load_replay_candles(self.company, self.day)

    def place(self, side, qty, limit, i, price=None, product="INTRADAY"):
        return self.post(reverse("paper_trading:order"), {
            "company": "TST", "side": side, "quantity": qty, "mode": "replay", "date": self.day.isoformat(),
            "market_time": self.c[i]["x"], "price": price if price is not None else self.c[i]["c"],
            "order_type": "LIMIT", "limit_price": limit, "product": product,
        }).json()

    def snap(self):
        return self.client.get(reverse("paper_trading:account"), {"mode": "replay", "date": self.day.isoformat()}).json()

    def test_marketable_limit_fills_at_once_at_the_current_price(self):
        res = self.place("BUY", 2, "103", 1, price="102")          # price 102 <= limit 103
        self.assertEqual(res["limit_order"]["status"], "FILLED")
        self.assertEqual((res["order"]["price"], res["order"]["order_type"]), (102.0, "LIMIT"))

    def test_resting_limit_waits_then_fills_at_the_limit(self):
        res = self.place("BUY", 2, "100.50", 1, price="102")
        self.assertIsNone(res["order"])
        lo = res["limit_order"]
        self.assertEqual(lo["status"], "OPEN")
        self.assertEqual(self.snap()["limit_orders"][0]["status"], "OPEN")
        # candle 2 (open 102, close 101, low 100) reaches 100.50
        r = self.post(reverse("paper_trading:limit_fill", args=[lo["id"]]), {"market_time": self.c[2]["x"]}).json()
        self.assertEqual((r["limit_order"]["status"], r["order"]["price"]), ("FILLED", 100.5))
        self.assertEqual(self.snap()["positions"][0]["quantity"], 2)

    def test_fill_is_checked_against_the_candle(self):
        lo = self.place("BUY", 1, "95", 1, price="102")["limit_order"]
        r = self.post(reverse("paper_trading:limit_fill", args=[lo["id"]]), {"market_time": self.c[3]["x"]})
        self.assertEqual(r.status_code, 400)                        # candle 3 never traded at 95
        self.assertIn("did not reach", r.json()["error"])

    def test_sell_limit_fills_at_the_limit_or_a_better_gap_open(self):
        # SELL limit 102.5 placed in candle 2 (price 101). Candle 3 opens 101 and trades up to 106: fills at 102.5.
        lo = self.place("SELL", 1, "102.5", 2, price="101")["limit_order"]
        r = self.post(reverse("paper_trading:limit_fill", args=[lo["id"]]), {"market_time": self.c[3]["x"]}).json()
        self.assertEqual(r["order"]["price"], 102.5)
        # another one, reported in candle 4 which OPENS at 105 - above the limit: fills at the better open
        lo2 = self.place("SELL", 1, "102.5", 2, price="101")["limit_order"]
        r2 = self.post(reverse("paper_trading:limit_fill", args=[lo2["id"]]), {"market_time": self.c[4]["x"]}).json()
        self.assertEqual(r2["order"]["price"], 105.0)

    def test_cancel_and_expire(self):
        a = self.place("BUY", 1, "90", 1, price="102")["limit_order"]
        b = self.place("BUY", 1, "91", 1, price="102")["limit_order"]
        self.assertEqual(self.post(reverse("paper_trading:limit_cancel", args=[a["id"]]), {}).json()["limit_order"]["status"], "CANCELLED")
        self.assertEqual(self.post(reverse("paper_trading:limit_cancel", args=[a["id"]]), {}).status_code, 400)
        self.post(reverse("paper_trading:limit_expire"), {"date": self.day.isoformat()})
        self.assertEqual(PaperLimitOrder.objects.get(pk=b["id"]).status, "EXPIRED")

    def test_unaffordable_fill_is_rejected_not_executed(self):
        lo = self.place("BUY", 500, "100.50", 1, price="102")["limit_order"]    # needs 50,250 > 10,000
        r = self.post(reverse("paper_trading:limit_fill", args=[lo["id"]]), {"market_time": self.c[2]["x"]}).json()
        self.assertEqual(r["limit_order"]["status"], "REJECTED")
        self.assertIsNone(r["order"])
        self.assertEqual(self.snap()["positions"], [])

    def test_books_do_not_see_each_others_orders(self):
        lo = self.place("BUY", 1, "90", 1, price="102")["limit_order"]
        r = self.post(reverse("paper_trading:limit_cancel", args=[lo["id"]]), {"book": 2})
        self.assertEqual(r.status_code, 400)                       # book 2 can't touch book 1's order


class LiveLimitTests(BaseCase):
    def setUp(self):
        super().setUp()
        self.account = svc.get_account(1)
        self.account.balance = D("10000")
        self.account.save()

    def frame(self, rows):
        return pd.DataFrame([{"timestamp": pd.Timestamp(ts), "open": o, "high": h, "low": l, "close": c, "volume": 10.0,
                              "source": "yfinance"} for ts, o, h, l, c in rows])

    def test_open_live_limit_fills_from_later_candles(self):
        now = datetime.now(svc.IST).replace(second=0, microsecond=0)
        placed = now - timedelta(minutes=20)
        lo = PaperLimitOrder.objects.create(account=self.account, company=self.company, side="BUY", quantity=3,
                                            limit_price=D("99"), mode="live", context="live", placed_at=placed)
        rows = [(placed - timedelta(minutes=5), 100, 101, 95, 100),     # before the order: ignored
                (placed + timedelta(minutes=5), 100, 101, 99.5, 100),
                (placed + timedelta(minutes=10), 100, 100, 98.5, 99)]   # reaches 99
        with mock.patch.object(svc, "fetch_live_today", return_value=self.frame(rows)):
            filled = svc.process_live_limits(self.account, now=now)
        lo.refresh_from_db()
        self.assertEqual((lo.status, len(filled), filled[0].price), ("FILLED", 1, D("99.0000")))

    def test_old_live_limit_expires(self):
        lo = PaperLimitOrder.objects.create(account=self.account, company=self.company, side="BUY", quantity=1,
                                            limit_price=D("50"), mode="live", context="live",
                                            placed_at=datetime.now(svc.IST) - timedelta(days=1))
        with mock.patch.object(svc, "_yahoo_day_5m", return_value=pd.DataFrame()):
            svc.process_live_limits(self.account)
        lo.refresh_from_db()
        self.assertEqual(lo.status, "EXPIRED")

    def test_reopened_next_day_still_fills_from_its_own_day(self):
        placed = datetime.combine(svc.today_ist() - timedelta(days=1), time(10, 0), tzinfo=svc.IST)
        lo = PaperLimitOrder.objects.create(account=self.account, company=self.company, side="SELL", quantity=2,
                                            limit_price=D("110"), mode="live", context="live", placed_at=placed)
        day = self.frame([(placed + timedelta(minutes=30), 108, 111, 107, 110.5)])
        with mock.patch.object(svc, "_yahoo_day_5m", return_value=day):
            svc.process_live_limits(self.account)
        lo.refresh_from_db()
        self.assertEqual((lo.status, lo.filled_order.price), ("FILLED", D("110.0000")))


class TradeLogTests(BaseCase):
    def trade(self, side, qty, price, minute, reason=""):
        t = datetime.combine(self.day, time(9, 15), tzinfo=svc.IST) + timedelta(minutes=minute)
        return svc.execute_order(account=self.account, company=self.company, side=side, quantity=qty,
                                 price=D(str(price)), mode=svc.REPLAY, replay_date=self.day, market_time=t,
                                 reason=reason)

    def test_buy_then_sell_is_one_trade(self):
        self.trade("BUY", 10, 100, 0)
        self.trade("SELL", 10, 104, 25, reason="target")
        rows = svc.trade_log(self.account, svc.REPLAY, self.day)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["side"], r["quantity"], r["entry_price"], r["exit_price"], r["pnl"], r["minutes"], r["exit_reason"]),
                         ("LONG", 10, 100.0, 104.0, 40.0, 25, "target"))

    def test_partial_exits_and_open_remainder(self):
        self.trade("BUY", 10, 100, 0)
        self.trade("BUY", 10, 102, 5)                  # average 101
        self.trade("SELL", 5, 105, 10)
        rows = svc.trade_log(self.account, svc.REPLAY, self.day)
        open_row, closed = rows[0], rows[1]
        self.assertEqual((open_row["status"], open_row["quantity"], open_row["entry_price"]), ("OPEN", 15, 101.0))
        self.assertEqual((closed["quantity"], closed["entry_price"], closed["pnl"]), (5, 101.0, 20.0))

    def test_short_trade(self):
        self.trade("SELL", 4, 100, 0)
        self.trade("BUY", 4, 97, 10)
        r = svc.trade_log(self.account, svc.REPLAY, self.day)[0]
        self.assertEqual((r["side"], r["pnl"]), ("SHORT", 12.0))


class OneMinuteCandleTests(BaseCase):
    def test_old_dates_beyond_yahoo_history_are_refused(self):
        with self.assertRaises(svc.TradeError):
            svc.replay_candles_1m(self.company, svc.today_ist() - timedelta(days=60))

    def test_minute_candles_from_yahoo(self):
        idx = pd.date_range(datetime.combine(self.day, time(9, 15)), periods=3, freq="1min", tz=svc.IST)
        raw = pd.DataFrame({"Open": [1.0, 2, 3], "High": [2.0, 3, 4], "Low": [0.5, 1, 2], "Close": [1.5, 2.5, 3.5]}, index=idx)
        with mock.patch.object(svc, "_yf_history", return_value=raw):
            r = self.client.get(reverse("paper_trading:candles", args=["TST"]),
                                {"mode": "replay", "date": self.day.isoformat(), "interval": "1m"}).json()
        self.assertEqual([c["c"] for c in r["candles"]], [1.5, 2.5, 3.5])


class PaperTrading2PageTests(BaseCase):
    def test_page2_uses_book_2(self):
        r = self.client.get(reverse("paper_trading:page2"))
        self.assertContains(r, "const BOOK = 2;")
        self.assertContains(r, "Paper Trading 2")
        self.assertContains(self.client.get(reverse("paper_trading:page")), "const BOOK = 1;")


class DuplicateExitTests(BaseCase):
    """Several open tabs sending the same stop loss / target / exit must never open a new position."""

    def setUp(self):
        super().setUp()
        self.post(reverse("paper_trading:wallet_add"), {"amount": 100000})

    def live(self, **body):
        payload = {"company": "TST", "mode": "live", "product": "INTRADAY", **body}
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(1, close=95.0)):
            return self.post(reverse("paper_trading:order"), payload)

    def position(self):
        pos = PaperPosition.objects.filter(account__owner_key="book:1", company=self.company).first()
        return pos.quantity if pos else 0

    def short_with_target(self):
        r = self.live(side="SELL", quantity=100, target_price="90")
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(self.position(), -100)

    def test_target_exit_sent_twice_closes_once(self):
        self.short_with_target()
        first = self.live(side="BUY", quantity=100, reason="target")
        second = self.live(side="BUY", quantity=100, reason="target")          # the other tab
        self.assertEqual(first.status_code, 200, first.content)
        self.assertEqual(second.status_code, 409)
        self.assertEqual(second.json()["code"], "already_closed")
        self.assertEqual(self.position(), 0)                                    # no new LONG
        self.assertEqual(PaperOrder.objects.filter(reason="target").count(), 1)

    def test_exit_button_never_flips_and_is_capped(self):
        self.short_with_target()
        r = self.live(side="BUY", quantity=500, close_only=True)                # stale, bigger quantity
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(r.json()["order"]["quantity"], 100)
        self.assertEqual(self.position(), 0)
        again = self.live(side="BUY", quantity=100, close_only=True)
        self.assertEqual(again.status_code, 409)

    def test_stop_loss_exit_after_the_level_was_removed_is_refused(self):
        self.live(side="BUY", quantity=10, stop_loss_price="90")
        self.post(reverse("paper_trading:bracket"), {"company": "TST", "mode": "live", "product": "INTRADAY",
                                                     "clear_stop_loss": True})
        r = self.live(side="SELL", quantity=10, reason="stop_loss")
        self.assertEqual(r.status_code, 409)
        self.assertEqual(self.position(), 10)

    def test_same_order_id_runs_once(self):
        a = self.live(side="BUY", quantity=5, client_order_id="abc-123")
        b = self.live(side="BUY", quantity=5, client_order_id="abc-123")         # double click / retry
        self.assertEqual(a.status_code, 200)
        self.assertEqual(b.status_code, 409)
        self.assertEqual(self.position(), 5)

    def test_normal_orders_can_still_reverse(self):
        self.live(side="BUY", quantity=10)
        r = self.live(side="SELL", quantity=30)                                 # a deliberate manual reversal
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.position(), -20)

    def test_squareoff_from_two_tabs_closes_once(self):
        today = svc.today_ist()
        svc.execute_order(account=svc.get_account(1), company=self.company, side="BUY", quantity=10,
                          price=D("100"), mode=svc.LIVE, replay_date=None, market_time=at(today, 10, 0))
        with mock.patch.object(svc, "fetch_live_today", return_value=live_frame(1, close=101.0)):
            a = svc.squareoff_live_intraday(svc.get_account(1), now=at(today, 15, 21))
            b = svc.squareoff_live_intraday(svc.get_account(1), now=at(today, 15, 21))
        self.assertEqual((len(a["closed"]), len(b["closed"])), (1, 0))
        self.assertEqual(self.position(), 0)


class ConcurrentExitTests(TransactionTestCase):
    """Two exits arriving at the same moment (two tabs) - the order lock makes them run one at a time."""

    def test_simultaneous_exits(self):
        company = Company.objects.create(name="Test Co", code="TST")
        account = PaperAccount.objects.create(owner_key="book:1", balance=D("100000"))
        svc.execute_order(account=account, company=company, side="SELL", quantity=100, price=D("100"),
                          mode=svc.LIVE, replay_date=None, market_time=None, levels={"target_price": D("95")})
        barrier, results = threading.Barrier(2), []

        def exit_once():
            barrier.wait()
            try:
                svc.execute_order(account=account, company=company, side="BUY", quantity=100, price=D("95"),
                                  mode=svc.LIVE, replay_date=None, market_time=None, reason="target", close_only=True)
                results.append("filled")
            except svc.AlreadyClosed:
                results.append("already_closed")
            finally:
                connection.close()

        threads = [threading.Thread(target=exit_once) for _ in range(2)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(sorted(results), ["already_closed", "filled"])
        self.assertEqual(PaperPosition.objects.get(company=company).quantity, 0)


class ChargesTests(BaseCase):
    """Zerodha / Angel One charges (paper_trading/charges.py) and their use in the trade log."""

    def test_zerodha_intraday_worked_example(self):
        from . import charges
        # buy 1000 @ 100, sell 1000 @ 101 (NSE, intraday)
        c = charges.trade_charges("zerodha", "INTRADAY", D("100000"), D("101000"),
                                  [(D("100000"), D("1")), (D("101000"), D("1"))])
        self.assertEqual(c["brokerage"], D("40.00"))                 # 0.03% = Rs 30 -> capped at Rs 20, x2 orders
        self.assertEqual(c["stt"], D("25.25"))                       # 0.025% of the sell side
        self.assertEqual(c["exchange"], D("6.17"))                   # 0.00307% of 2,01,000
        self.assertEqual(c["stamp"], D("3.00"))                      # 0.003% of the buy side
        self.assertEqual(c["gst"], D("8.35"))                        # 18% of brokerage + exchange + SEBI
        self.assertEqual(c["dp"], D("0.00"))
        self.assertEqual(c["total"], sum(v for k, v in c.items() if k != "total"))

    def test_angel_one_brokerage_rate_minimum_and_cap(self):
        from . import charges
        self.assertEqual(charges.order_brokerage("angelone", "INTRADAY", D("10000")), D("10"))     # 0.1%
        self.assertEqual(charges.order_brokerage("angelone", "INTRADAY", D("1000")), D("5"))       # minimum
        self.assertEqual(charges.order_brokerage("angelone", "DELIVERY", D("500000")), D("20"))    # cap
        self.assertEqual(charges.order_brokerage("zerodha", "INTRADAY", D("10000")), D("3"))       # 0.03%
        self.assertEqual(charges.order_brokerage("zerodha", "DELIVERY", D("500000")), D("0"))      # free

    def test_delivery_pays_stt_both_sides_and_dp(self):
        from . import charges
        z = charges.trade_charges("zerodha", "DELIVERY", D("50000"), D("52000"), [(D("50000"), 1), (D("52000"), 1)])
        a = charges.trade_charges("angelone", "DELIVERY", D("50000"), D("52000"), [(D("50000"), 1), (D("52000"), 1)])
        self.assertEqual(z["stt"], D("102.00"))                      # 0.1% of 50,000 + 52,000
        self.assertEqual(z["stamp"], D("7.50"))                      # 0.015% of the buy
        self.assertEqual((z["brokerage"], z["dp"]), (D("0.00"), D("15.34")))
        self.assertEqual((a["brokerage"], a["dp"]), (D("40.00"), D("23.60")))

    def test_trade_log_charges_each_order_once(self):
        # two buys of 5 then one sell of 10: three orders -> three brokerages in one trade
        self.trade("BUY", 5, 100)
        self.trade("BUY", 5, 102)
        self.trade("SELL", 10, 103)
        row = [r for r in svc.trade_log(self.account, "live") if r["status"] == "CLOSED"][0]
        z = row["charges"]["zerodha"]
        expected = 0.0003 * (500 + 510 + 1030)                      # 0.03% each, all under the Rs 20 cap
        self.assertAlmostEqual(z["brokerage"], round(expected, 2), places=2)
        self.assertAlmostEqual(row["net_pnl"]["zerodha"], row["pnl"] - z["total"], places=2)

    def test_partial_exit_splits_the_entry_brokerage(self):
        self.trade("BUY", 10, 1000)                                  # Rs 10,000 entry order -> Rs 3 brokerage (Zerodha)
        self.trade("SELL", 4, 1010)
        rows = svc.trade_log(self.account, "live")
        closed = [r for r in rows if r["status"] == "CLOSED"][0]
        still = [r for r in rows if r["status"] == "OPEN"][0]
        # 40% of the entry order's Rs 3 + the whole exit order's brokerage (0.03% of 4,040 = 1.212)
        self.assertAlmostEqual(closed["charges"]["zerodha"]["brokerage"], round(3 * 0.4 + 1.212, 2), places=2)
        self.assertEqual(still["entry_legs"], [[10000.0, 0.6]])

    def test_page_ships_the_rates(self):
        r = self.client.get(reverse("paper_trading:page"))
        self.assertContains(r, 'id="brokers-data"')
        self.assertContains(r, "Angel One")
        self.assertContains(r, "zerodha.com/charges")


class ClaudeOrdersTests(BaseCase):
    """Claude Orders page: recommendations from claude_orders.json placed into Paper Trading 2."""

    def setUp(self):
        super().setUp()
        import tempfile
        from pathlib import Path
        from . import claude_orders
        self.mod = claude_orders
        self.tmp = Path(tempfile.mkdtemp()) / "claude_orders.json"
        self.patcher = mock.patch.object(claude_orders, "ORDERS_FILE", self.tmp)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        no_lists = mock.patch("paper_trading.surveillance.nse_lists", return_value={})     # no NSE download in tests
        no_lists.start()
        self.addCleanup(no_lists.stop)
        svc.add_to_wallet(svc.get_account(2), "100000")

    def write(self, session=None, **over):
        order = {"id": "20261019-1024-TST-BUY", "code": "TST", "name": "Test Co", "sector": "", "side": "BUY",
                 "product": "INTRADAY", "conviction": "Medium", "score": 1.0, "price_at": 100.0,
                 "price_time": "2026-10-19T10:20:00+05:30", "stop": 99.0, "target": 101.5, "stop_pct": 1.0,
                 "target_pct": 1.5, "reasons": [], "news": [], "square_off_by": "15:20"}
        order.update(over)
        self.tmp.write_text(json.dumps({"generated": "2026-10-19T10:24:00+05:30",
                                        "session": session or svc.today_ist().isoformat(), "orders": [order]}),
                            encoding="utf-8")

    def place(self, close=100.2, qty=10):
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(1, close=close)):
            return self.post(reverse("paper_trading:claude_orders_place"), {"id": "20261019-1024-TST-BUY", "quantity": qty})

    def test_places_into_book_2_with_percent_levels_from_the_fill(self):
        self.write()
        r = self.place(close=100.2)
        self.assertEqual(r.status_code, 200, r.content)
        o = PaperOrder.objects.get()
        self.assertEqual((o.account.owner_key, o.side, o.quantity, o.reason), ("book:2", "BUY", 10, "claude"))
        pos = PaperPosition.objects.get(account=o.account)
        self.assertAlmostEqual(float(pos.stop_loss), 100.2 * 0.99, places=2)        # 1% below the actual fill
        self.assertAlmostEqual(float(pos.target_price), 100.2 * 1.015, places=2)
        self.assertFalse(PaperOrder.objects.filter(account__owner_key="book:1").exists())

    def test_cannot_place_twice(self):
        self.write()
        self.assertEqual(self.place().status_code, 200)
        r = self.place()
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["code"], "already_placed")
        self.assertEqual(PaperOrder.objects.count(), 1)

    def test_old_recommendations_are_refused(self):
        self.write(session="2026-01-01")
        r = self.place()
        self.assertEqual(r.status_code, 400)
        self.assertIn("2026-01-01", r.json()["error"])

    def test_refused_when_price_already_passed_stop_or_target(self):
        self.write()
        self.assertEqual(self.place(close=98.5).json()["code"], "missed")          # below the 99 stop
        self.assertEqual(self.place(close=102.0).json()["code"], "missed")         # above the 101.5 target
        self.assertFalse(PaperOrder.objects.exists())

    def test_page_and_state(self):
        self.write()
        r = self.client.get(reverse("paper_trading:claude_orders"))
        self.assertContains(r, "Claude Orders")
        self.assertContains(r, "20261019-1024-TST-BUY")
        st = self.client.get(reverse("paper_trading:claude_orders_state")).json()
        self.assertTrue(st["is_today"])
        self.assertIsNone(st["orders"][0]["placed"])


class MonitorTests(BaseCase):
    """Server-side stop loss / target watcher (paper_trading/monitor.py) - works with no page open."""

    def setUp(self):
        super().setUp()
        from . import monitor
        self.mon = monitor
        self.book = svc.get_account(2)
        svc.add_to_wallet(self.book, "100000")
        self.today = svc.today_ist()

    def frame(self, rows):
        """5-minute candles today: [(HH:MM, open, high, low, close)]."""
        return pd.DataFrame([{"timestamp": pd.Timestamp(datetime.combine(self.today, time(*map(int, hm.split(":"))),
                                                                         tzinfo=svc.IST)),
                              "open": o, "high": h, "low": l, "close": c, "volume": 1000}
                             for hm, o, h, l, c in rows])

    def open_long(self, at="10:02", sl="99", tp="102"):
        svc.execute_order(account=self.book, company=self.company, side="BUY", quantity=10, price=D("100"),
                          mode=svc.LIVE, replay_date=None, market_time=at_(self.today, at),
                          levels={"sl_price": D(sl), "target_price": D(tp)})
        pos = PaperPosition.objects.get(account=self.book)
        # pretend the position (and its levels) were last changed at entry time
        PaperPosition.objects.filter(pk=pos.pk).update(updated_at=at_(self.today, at))
        return PaperPosition.objects.get(pk=pos.pk)

    def test_level_hit_rules(self):
        pos = self.open_long()
        since = at_(self.today, "10:02")
        before = self.frame([("10:00", 100, 100.5, 98.0, 99.5)])                    # dips below SL but before entry
        self.assertIsNone(self.mon.level_hit(pos, before, since))
        tp = self.frame([("10:05", 100, 102.4, 99.8, 102.1)])
        self.assertEqual(self.mon.level_hit(pos, tp, since)[:2], ("target", 102.0))
        gap = self.frame([("10:05", 98.5, 99.0, 98.2, 98.6)])                        # opened below the stop
        self.assertEqual(self.mon.level_hit(pos, gap, since)[:2], ("stop_loss", 98.5))
        both = self.frame([("10:05", 100, 102.5, 98.5, 101)])
        self.assertEqual(self.mon.level_hit(pos, both, since)[0], "stop_loss")

    def test_run_once_closes_on_target_and_never_twice(self):
        self.open_long()
        df = self.frame([("10:05", 100, 100.6, 99.6, 100.4), ("10:10", 100.4, 102.3, 100.2, 102.1)])
        with mock.patch.object(svc, "fetch_live_today", return_value=df):
            exits, _ = self.mon.run_once(now=at_(self.today, "10:16"))
            again, _ = self.mon.run_once(now=at_(self.today, "10:17"))
        self.assertEqual(len(exits), 1)
        self.assertEqual((exits[0].reason, exits[0].side, exits[0].price), ("target", "SELL", D("102.0000")))
        self.assertEqual(again, [])
        self.assertEqual(PaperPosition.objects.get(account=self.book).quantity, 0)

    def test_squares_off_intraday_at_cutoff(self):
        svc.execute_order(account=self.book, company=self.company, side="BUY", quantity=5, price=D("100"),
                          mode=svc.LIVE, replay_date=None, market_time=at_(self.today, "10:00"))
        df = self.frame([("15:15", 101, 101.2, 100.8, 101.0)])
        with mock.patch.object(svc, "fetch_live_today", return_value=df):
            _, closed = self.mon.run_once(now=at_(self.today, "15:21"))
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0].reason, "session_end")


def at_(day, hm):
    h, m = map(int, hm.split(":"))
    return datetime.combine(day, time(h, m), tzinfo=svc.IST)


class ClaudeBoardTests(BaseCase):
    """Refresh orders: the signal board's decision rules and the background refresh endpoint."""

    def stock(self, forecast_up=True, cred=True, price=101.0, **over):
        pu = 0.7 if forecast_up else 0.3
        s = {"code": "TST.NS", "name": "Test Co", "sector": "Tech", "price": price, "asof": "2026-10-21T10:00:00+05:30",
             "has_candles": True, "vwap_last": 100.0, "levels": {"pdc": 100.0}, "active": [], "pattern_vote": 0, "ml": None,
             "forecast": {"band": [[i, price - 1, price + 1] for i in range(12)],
                          "main": {"label": "15 min", "p_up": pu, "ret_pct": 0.1, "accuracy": 0.56 if cred else 0.48,
                                   "baseline": 0.52},
                          "news": None, "news_items": []}}
        s.update(over)
        return s

    def test_buy_needs_a_model_signal_with_price_action(self):
        from . import claude_board as b
        s = b.score(self.stock(), {"dir": 1, "day_pct": 0.5, "last30_pct": 0.1}, set(), set())
        self.assertEqual(s["decision"], "BUY")
        self.assertAlmostEqual(s["plan"]["risk_pct"], 0.990, places=2)            # (101 - 100) / 101, inside 0.4-1.2 %
        self.assertAlmostEqual(s["plan"]["target"], 101 * (1 + 1.5 * 0.0099), places=1)
        order = b.to_order(s, datetime(2026, 10, 21, 10, 5, tzinfo=svc.IST))
        self.assertEqual(order["id"], "20261021-1005-TST-BUY")
        self.assertEqual([r["signal"] for r in order["reasons"]], ["Candle forecast", "Price action", "Market (NIFTY)"])

    def test_untested_forecast_or_market_against_gives_watch(self):
        from . import claude_board as b
        up = {"dir": 1, "day_pct": 0.5, "last30_pct": 0.1}
        self.assertEqual(b.score(self.stock(cred=False), up, set(), set())["decision"], "WATCH")
        self.assertEqual(b.score(self.stock(), {"dir": -1, "day_pct": -0.5, "last30_pct": -0.1}, set(), set())["decision"], "WATCH")
        self.assertEqual(b.score(self.stock(has_candles=False), up, set(), set())["decision"], "SKIP")

    def test_refresh_runs_in_background_and_writes_the_file(self):
        import tempfile
        from pathlib import Path
        from . import claude_board, claude_orders
        tmp = Path(tempfile.mkdtemp()) / "claude_orders.json"
        payload = {"generated": "2026-10-21T10:05:00+05:30", "session": svc.today_ist().isoformat(), "orders": []}
        ran = threading.Event()

        def fake_build():
            ran.set()
            return payload
        with mock.patch.object(claude_orders, "ORDERS_FILE", tmp), mock.patch.object(claude_board, "build", fake_build), \
             mock.patch.object(claude_board, "archive"), mock.patch("django.db.connection.close"):
            with mock.patch("threading.Thread.start"):                               # first: check the busy guard
                claude_board._set(running=True)
                self.assertEqual(self.client.post(reverse("paper_trading:claude_orders_refresh")).status_code, 409)
                claude_board._set(running=False)
            r = self.client.post(reverse("paper_trading:claude_orders_refresh"))
            self.assertEqual(r.status_code, 202)
            for _ in range(100):
                if not claude_board.progress()["running"]:
                    break
                threading.Event().wait(0.05)
            self.assertTrue(ran.is_set())
            self.assertEqual(json.loads(tmp.read_text(encoding="utf-8"))["generated"], payload["generated"])
            st = self.client.get(reverse("paper_trading:claude_orders_state")).json()
        self.assertFalse(st["refresh"]["running"])
        self.assertEqual(st["refresh"]["orders"], 0)
        self.assertIsNone(st["refresh"]["error"])


class FakeAngel:
    """Stands in for paper_trading.angel: an order book in memory, prices set by the test."""

    def __init__(self):
        self.price, self.orders, self.n = 100.0, {}, 0
        self.fill_market, self.cancel_works = True, True

    def _new(self, **o):
        self.n += 1
        oid = f"A{self.n}"
        self.orders[oid] = o
        return oid

    def place_market(self, account, inst, side, qty, consent=False):
        return self._new(kind="market", side=side, qty=qty, status="complete" if self.fill_market else "open",
                         avg=self.price if self.fill_market else 0, consent=consent)

    def place_stop(self, account, inst, side, qty, trigger, consent=False):
        return self._new(kind="stop", side=side, qty=qty, status="trigger pending", avg=0, trigger=trigger,
                         consent=consent), D(str(trigger))

    def cancel(self, account, oid, variety):
        if self.cancel_works and self.orders[oid]["status"] == "trigger pending":
            self.orders[oid]["status"] = "cancelled"

    def order_status(self, account, oid):
        o = self.orders[oid]
        return o["status"], o["avg"], o["qty"] if o["status"] == "complete" else 0, ""

    def wait_for(self, account, oid, seconds=0, step=0):
        return self.order_status(account, oid)

    def patches(self, live=True, configured=True):
        from . import angel
        cfg = ({k: "x" for k in angel.KEYS}, [] if configured else ["ANGEL_VIVEK_API_KEY"])
        return [mock.patch.object(angel, "config", return_value=cfg),
                mock.patch.object(angel, "live_enabled", return_value=live),
                mock.patch.object(angel, "instrument", return_value={"symbol": "TST-EQ", "token": "1", "tick": D("0.05")}),
                mock.patch.object(angel, "ltp", side_effect=lambda a, i: self.price)] + \
               [mock.patch.object(angel, n, getattr(self, n)) for n in ("place_market", "place_stop", "cancel", "order_status", "wait_for")]


class BrokerTests(TestCase):
    """Real Angel One trades from Claude Orders - against FakeAngel, never the real broker."""

    MON_10 = datetime(2026, 10, 26, 10, 0, tzinfo=svc.IST)

    def setUp(self):
        from . import broker
        self.b = broker
        self.fake = FakeAngel()
        self.start(self.fake.patches())
        self.start([mock.patch.object(broker, "get_market_status", return_value="OPEN"),
                    mock.patch("paper_trading.surveillance.nse_lists", return_value={})])

    def start(self, ps):
        for p in ps:
            p.start()
            self.addCleanup(p.stop)

    def place(self, side="BUY", sl=2, tp=3, now=None, **kw):
        return self.b.place("vivek", rec_id="r1", code="TST.NS", side=side, quantity=10, stop_pct=sl, target_pct=tp,
                            now=now or self.MON_10, **kw)

    def test_refusals(self):
        from . import angel
        with mock.patch.object(angel, "live_enabled", return_value=False):
            with self.assertRaisesMessage(self.b.BrokerError, "ANGEL_LIVE_TRADING=1"):
                self.place()
        with mock.patch.object(angel, "config", return_value=({}, ["ANGEL_VIVEK_PIN"])):
            with self.assertRaisesMessage(self.b.BrokerError, "ANGEL_VIVEK_PIN"):
                self.place()
        with self.assertRaisesMessage(self.b.BrokerError, "09:15 and 15:00"):
            self.place(now=datetime(2026, 10, 26, 15, 5, tzinfo=svc.IST))
        with self.assertRaisesMessage(self.b.BrokerError, "already passed the recommendation's stop"):
            self.place(guard=(101, 110))
        with self.assertRaisesMessage(self.b.BrokerError, "between 0.05% and 20%"):
            self.place(sl=25)
        with mock.patch.object(angel, "max_order_value", return_value=500):
            with self.assertRaisesMessage(self.b.BrokerError, "above the limit"):
                self.place()
        self.assertEqual(self.fake.orders, {})                              # nothing reached the broker

    def test_entry_then_stop_order_at_broker_and_no_duplicate(self):
        bo = self.place()
        self.assertEqual((bo.status, bo.entry_price, bo.sl_trigger), ("open", D("100.00"), D("98")))
        stop = self.fake.orders[bo.sl_order_id]
        self.assertEqual((stop["kind"], stop["side"], stop["qty"]), ("stop", "SELL", 10))
        with self.assertRaisesMessage(self.b.BrokerError, "Already placed today"):
            self.place()

    def test_target_cancels_the_stop_first_then_exits(self):
        bo = self.place()
        self.fake.price = 102.0
        self.b.watch(self.MON_10)
        bo.refresh_from_db()
        self.assertEqual(bo.status, "open")
        self.fake.price = 103.5
        self.b.watch(self.MON_10)
        bo.refresh_from_db()
        self.assertEqual(self.fake.orders[bo.sl_order_id]["status"], "cancelled")
        self.assertEqual((bo.status, bo.exit_reason, bo.exit_price, bo.pnl), ("closed", "target", D("103.50"), D("35.0000")))

    def test_no_exit_while_the_stop_cannot_be_cancelled(self):
        bo = self.place()
        self.fake.cancel_works = False
        self.fake.price = 104.0
        self.b.watch(self.MON_10)
        bo.refresh_from_db()
        self.assertEqual((bo.status, bo.exit_order_id), ("open", ""))           # never two exits
        self.assertIn("still 'trigger pending'", bo.message)

    def test_stop_filled_at_broker_and_1515_exit(self):
        bo = self.place()
        self.fake.orders[bo.sl_order_id].update(status="complete", avg=97.9)
        self.b.watch(self.MON_10)
        bo.refresh_from_db()
        self.assertEqual((bo.status, bo.exit_reason, bo.exit_price), ("closed", "stop_loss", D("97.90")))
        bo2 = self.b.place("sethu", rec_id="r1", code="TST.NS", side="SELL", quantity=5, stop_pct=2, target_pct=3, now=self.MON_10)
        self.assertEqual((bo2.stop, bo2.target), (D("102.00"), D("97.00")))
        self.b.watch(datetime(2026, 10, 26, 15, 15, tzinfo=svc.IST))
        bo2.refresh_from_db()
        self.assertEqual((bo2.status, bo2.exit_reason), ("closed", "squareoff"))
        self.assertEqual(self.fake.orders[bo2.exit_order_id]["side"], "BUY")

    def test_pending_entry_finished_by_the_watcher(self):
        self.fake.fill_market = False
        bo = self.place()
        self.assertEqual(bo.status, "pending")
        self.fake.orders[bo.entry_order_id].update(status="complete", avg=100.2)
        self.b.watch(self.MON_10)
        bo.refresh_from_db()
        self.assertEqual((bo.status, bo.entry_price), ("open", D("100.20")))
        self.assertEqual((bo.stop, bo.target), (D("98.20"), D("103.21")))         # % from the actual fill
        self.assertEqual(self.fake.orders[bo.sl_order_id]["trigger"], D("98.20"))


class ClaudeOrdersAccountsTests(ClaudeOrdersTests):
    """Claude Orders page: per-account placing (paper with edited levels, Angel One via broker.place)."""

    def test_paper_with_edited_stop_and_target(self):
        self.write()
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(1, close=100.2)):
            r = self.post(reverse("paper_trading:claude_orders_place"),
                          {"id": "20261019-1024-TST-BUY", "account": "paper", "quantity": 10, "stop_pct": 0.7, "target_pct": 1.8})
        self.assertEqual(r.status_code, 200, r.content)
        pos = PaperPosition.objects.get(account=svc.get_account(2), quantity=10)
        self.assertEqual((pos.stop_loss, pos.target_price), (D("99.50"), D("102.00")))

    def test_angel_account_goes_through_the_broker(self):
        from . import broker
        fake = FakeAngel()
        fake.price = 100.2
        now = datetime.combine(svc.today_ist(), time(10, 0), tzinfo=svc.IST)
        for p in fake.patches() + [mock.patch.object(broker, "get_market_status", return_value="OPEN"),
                                   mock.patch.object(broker, "now_ist", return_value=now)]:
            p.start()
            self.addCleanup(p.stop)
        self.write()
        r = self.post(reverse("paper_trading:claude_orders_place"),
                      {"id": "20261019-1024-TST-BUY", "account": "vivek", "quantity": 7, "stop_pct": 1, "target_pct": 1.3})
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(r.json()["broker"]["status"], "open")
        self.assertEqual((r.json()["broker"]["stop"], r.json()["broker"]["target"]), (99.2, 101.5))    # from the 100.2 fill
        st = self.client.get(reverse("paper_trading:claude_orders_state")).json()
        self.assertEqual(st["orders"][0]["broker"]["vivek"]["quantity"], 7)
        self.assertIsNone(st["orders"][0]["broker"]["sethu"])
        self.assertIsNone(st["orders"][0]["placed"])                                  # paper untouched
        again = self.post(reverse("paper_trading:claude_orders_place"),
                          {"id": "20261019-1024-TST-BUY", "account": "vivek", "quantity": 7})
        self.assertEqual(again.status_code, 409)

    def ratio_place(self, account="paper", **body):
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(1, close=100.2)):
            return self.post(reverse("paper_trading:claude_orders_place"),
                             {"id": "20261019-1024-TST-BUY", "account": account, "quantity": 10, **body})

    def test_ratio_reverses_the_side_and_swaps_stop_and_target(self):
        self.write()
        r = self.ratio_place(ratio=True)
        self.assertEqual(r.status_code, 200, r.content)
        o = PaperOrder.objects.get()
        self.assertEqual(o.side, "SELL")
        pos = PaperPosition.objects.get(account=svc.get_account(2))
        self.assertAlmostEqual(float(pos.stop_loss), 100.2 * 1.015, places=2)        # the recommendation's 1.5% target
        self.assertAlmostEqual(float(pos.target_price), 100.2 * 0.99, places=2)      # and its 1% stop
        self.assertEqual(self.client.get(reverse("paper_trading:claude_orders_state")).json()["orders"][0]["placed"]["side"], "SELL")

    def test_ratio_price_guard_uses_the_swapped_levels(self):
        self.write(target=100.1)                                  # reversed, this is a SELL whose stop is 100.1
        r = self.ratio_place(ratio=True)
        self.assertEqual((r.status_code, r.json()["code"]), (409, "missed"))
        self.assertIn("stop loss", r.json()["error"])

    def test_a_recommendation_goes_only_one_way_on_paper(self):
        self.write()
        self.assertEqual(self.ratio_place(ratio=True).status_code, 200)
        r = self.ratio_place()
        self.assertEqual((r.status_code, r.json()["code"]), (409, "already_placed"))
        self.assertEqual(PaperOrder.objects.count(), 1)

    def test_paper_order_from_before_this_list_does_not_block_the_other_side(self):
        self.write()
        self.assertEqual(self.ratio_place(ratio=True).status_code, 200)
        later = (datetime.now(svc.IST) + timedelta(minutes=1)).isoformat()
        data = json.loads(self.tmp.read_text(encoding="utf-8"))
        self.tmp.write_text(json.dumps({**data, "generated": later}), encoding="utf-8")
        self.assertIsNone(self.client.get(reverse("paper_trading:claude_orders_state")).json()["orders"][0]["placed"])

    def test_ratio_on_a_real_account_sends_the_reversed_order_once(self):
        from . import broker
        fake = FakeAngel()
        fake.price = 100.2
        now = datetime.combine(svc.today_ist(), time(10, 0), tzinfo=svc.IST)
        for p in fake.patches() + [mock.patch.object(broker, "get_market_status", return_value="OPEN"),
                                   mock.patch.object(broker, "now_ist", return_value=now)]:
            p.start()
            self.addCleanup(p.stop)
        self.write()
        url = reverse("paper_trading:claude_orders_place")
        body = {"id": "20261019-1024-TST-BUY", "account": "vivek", "quantity": 7}
        r = self.post(url, {**body, "ratio": True})
        self.assertEqual(r.status_code, 200, r.content)
        b = r.json()["broker"]
        self.assertEqual((b["side"], b["stop_pct"], b["target_pct"]), ("SELL", 1.5, 1.0))
        self.assertEqual(self.client.get(reverse("paper_trading:claude_orders_state")).json()["orders"][0]["broker"]["vivek"]["side"], "SELL")
        again = self.post(url, body)
        self.assertEqual((again.status_code, again.json()["code"]), (409, "already_placed"))

    def test_wallets(self):
        from . import angel
        with mock.patch.object(angel, "funds", side_effect=lambda acc, use_cache=True: {"configured": acc == "vivek", "available": 12345.0}):
            w = self.client.get(reverse("paper_trading:claude_orders_wallets")).json()
        self.assertEqual(w["vivek"]["available"], 12345.0)
        self.assertFalse(w["sethu"]["configured"])
        self.assertEqual(w["paper"]["available"], 100000.0)


class LeverageTests(TestCase):
    """Company.leverage from Angel One's margin calculator."""

    def test_leverage_is_value_over_margin(self):
        from . import angel
        with mock.patch.object(angel, "read_any", return_value=("vivek", {"data": {"totalMarginRequired": 200.0}})) as read:
            self.assertEqual(angel.intraday_leverage({"token": "1"}, 100.0), 5.0)
        with mock.patch.object(angel, "read_any", return_value=("vivek", {"data": {"totalMarginRequired": 0}})):
            self.assertEqual(angel.intraday_leverage({"token": "1"}, 100.0), 0.0)
        self.assertEqual(read.call_count, 1)

    def test_command_fills_the_table_and_keeps_what_it_could_not_read(self):
        from django.core.management import call_command
        from . import angel
        for code, old in (("FIVE.NS", None), ("TWO.NS", None), ("GONE.NS", 5.0), ("FAILS.NS", 5.0)):
            Company.objects.create(name=code, code=code, leverage=old)

        def instrument(code):
            if code == "GONE.NS":
                raise angel.AngelError("not listed")
            return {"token": code, "symbol": code, "tick": D("0.05")}

        tries = {"RETRY.NS": 0}
        Company.objects.create(name="Retry", code="RETRY.NS")

        def leverage(inst, price):
            if inst["token"] == "RETRY.NS":
                tries["RETRY.NS"] += 1
                if tries["RETRY.NS"] == 1:
                    raise angel.AngelError("limited")
                return 5.0
            if inst["token"] == "FAILS.NS":
                raise angel.AngelError("down")
            return {"FIVE.NS": 5.0, "TWO.NS": 2.0}[inst["token"]]

        with mock.patch.object(angel, "instrument", side_effect=instrument), mock.patch.object(angel, "intraday_leverage", side_effect=leverage), \
             mock.patch.object(angel, "quotes", return_value={c: {"ltp": 100.0} for c in ("FIVE.NS", "TWO.NS", "FAILS.NS", "RETRY.NS")}), mock.patch("time.sleep"):
            call_command("update_leverage", stdout=StringIO(), stderr=StringIO())
        got = dict(Company.objects.values_list("code", "leverage"))
        self.assertEqual(got, {"FIVE.NS": 5.0, "TWO.NS": 2.0, "GONE.NS": 0.0, "FAILS.NS": 5.0, "RETRY.NS": 5.0})
        self.assertIsNone(Company.objects.get(code="FAILS.NS").leverage_checked)
        self.assertEqual(Company.objects.get(code="FIVE.NS").leverage_checked, svc.today_ist())


class SurveillanceTests(TestCase):
    """Stocks Angel One calls "cautionary listings": NSE ASM / GSM lists and its own recent refusals."""

    def test_caution_from_nse_lists_and_past_refusals(self):
        from . import surveillance as sv
        from .models import BrokerOrder
        nse = {"GANDHAR": "Long Term Additional Surveillance Measure (LTASM) - Stage I"}
        self.assertIn("LTASM", sv.caution("GANDHAR.NS", nse, {}))
        self.assertIsNone(sv.caution("INFY.NS", nse, {}))
        BrokerOrder.objects.create(account="vivek", session=svc.today_ist(), code="HEXT.NS", side="SELL", quantity=1,
                                   stop=1, target=1, status="rejected",
                                   message="Angel One: The order cannot be processed as the token is categorised under cautionary listings by the exchange.")
        self.assertIn("flagged it", sv.caution("HEXT.NS", nse, None))

    def test_broker_refuses_before_sending(self):
        from . import broker, surveillance as sv
        fake = FakeAngel()
        for p in fake.patches() + [mock.patch.object(broker, "get_market_status", return_value="OPEN"),
                                   mock.patch.object(sv, "nse_lists", return_value={"TST": "ASM Stage I"})]:
            p.start()
            self.addCleanup(p.stop)
        now = datetime(2026, 10, 26, 10, 0, tzinfo=svc.IST)
        with self.assertRaises(broker.BrokerError) as cm:                       # flagged: asks before sending
            broker.place("vivek", rec_id="r", code="TST.NS", side="BUY", quantity=1, stop_pct=1, target_pct=2, now=now)
        self.assertEqual(cm.exception.code, "consent_required")
        self.assertEqual(fake.orders, {})
        bo = broker.place("vivek", rec_id="r", code="TST.NS", side="BUY", quantity=1, stop_pct=1, target_pct=2,
                          consent=True, now=now)
        self.assertTrue(bo.scrip_consent)
        self.assertEqual([o["consent"] for o in fake.orders.values()], [True, True])     # entry and stop-loss order

    def test_scripconsent_in_the_request_and_first_ab4036_asks_for_consent(self):
        from . import angel, broker
        self.assertEqual(angel._base({"symbol": "X-EQ", "token": "1"}, "SELL", 5, consent=True)["scripconsent"], "yes")
        self.assertNotIn("scripconsent", angel._base({"symbol": "X-EQ", "token": "1"}, "SELL", 5))
        fake = FakeAngel()

        def refuse(account, inst, side, qty, consent=False):
            raise angel.AngelError("Angel One: The order cannot be processed as the token is categorised under "
                                   "cautionary listings by the exchange. (AB4036)")
        for p in [x for x in fake.patches() if getattr(x, "attribute", "") != "place_market"] + [
                mock.patch.object(angel, "place_market", refuse),
                mock.patch.object(broker, "get_market_status", return_value="OPEN"),
                mock.patch("paper_trading.surveillance.nse_lists", return_value={})]:
            p.start()
            self.addCleanup(p.stop)
        with self.assertRaises(broker.BrokerError) as cm:
            broker.place("vivek", rec_id="r", code="ENRIN.NS", side="SELL", quantity=1, stop_pct=1, target_pct=2,
                         now=datetime(2026, 10, 26, 10, 0, tzinfo=svc.IST))
        self.assertEqual(cm.exception.code, "consent_required")


class AngelRetryTests(TestCase):
    """Network retries: logins / reads retry any network error, orders only when certainly never sent."""

    def test_retry_rules(self):
        import requests
        from . import angel
        calls = []

        def flaky(exc, n):
            def fn():
                calls.append(1)
                if len(calls) <= n:
                    raise exc
                return "ok"
            return fn
        with mock.patch.object(angel._time, "sleep"):
            self.assertEqual(angel._retry(flaky(requests.exceptions.ConnectTimeout("x"), 2), safe_any=False), "ok")
            calls.clear()
            self.assertEqual(angel._retry(flaky(requests.exceptions.ReadTimeout("x"), 1), safe_any=True), "ok")
            calls.clear()
            with self.assertRaises(requests.exceptions.ReadTimeout):              # an order may have arrived
                angel._retry(flaky(requests.exceptions.ReadTimeout("x"), 1), safe_any=False)
            self.assertEqual(len(calls), 1)

    def test_uncertain_order_is_reported_and_blocks_a_resend(self):
        import requests
        from . import angel, broker
        fake = FakeAngel()
        sc = mock.Mock()
        sc.placeOrderFullResponse.side_effect = requests.exceptions.ReadTimeout("slow")
        ps = [p for p in fake.patches() if getattr(p, "attribute", "") != "place_market"] + [
            mock.patch.object(angel, "client", return_value=sc),
            mock.patch.object(broker, "get_market_status", return_value="OPEN"),
            mock.patch("paper_trading.surveillance.nse_lists", return_value={})]
        for p in ps:
            p.start()
            self.addCleanup(p.stop)
        now = datetime(2026, 10, 26, 10, 0, tzinfo=svc.IST)
        with self.assertRaisesMessage(broker.BrokerError, "MAY have gone through"):
            broker.place("vivek", rec_id="r", code="TST.NS", side="BUY", quantity=1, stop_pct=1, target_pct=2, now=now)
        self.assertEqual(sc.placeOrderFullResponse.call_count, 1)               # not sent twice
        with self.assertRaisesMessage(broker.BrokerError, "Already placed today"):
            broker.place("vivek", rec_id="r", code="TST.NS", side="BUY", quantity=1, stop_pct=1, target_pct=2, now=now)


class AngelSessionTests(TestCase):
    def test_cautionary_rejection_is_not_a_session_error_and_is_sent_once(self):
        from . import angel
        self.assertFalse(angel._session_expired("The order cannot be processed as the token is categorised under "
                                                "cautionary listings by the exchange.", "AB4036"))
        self.assertTrue(angel._session_expired("Invalid Token", "AG8001"))
        sc = mock.Mock()
        sc.placeOrderFullResponse.return_value = {"status": False, "errorcode": "AB4036", "data": None,
                                                  "message": "The order cannot be processed as the token is categorised "
                                                             "under cautionary listings by the exchange."}
        with mock.patch.object(angel, "client", return_value=sc):
            with self.assertRaisesMessage(angel.AngelError, "AB4036"):
                angel.place_market("vivek", {"symbol": "X-EQ", "token": "1", "tick": D("0.05")}, "SELL", 1)
        self.assertEqual(sc.placeOrderFullResponse.call_count, 1)


class ExitAndRouteTests(TestCase):
    """Exiting a real trade, and per-account network routing for Angel One."""

    def setUp(self):
        from . import broker
        self.b = broker
        self.fake = FakeAngel()
        for p in self.fake.patches() + [mock.patch.object(broker, "get_market_status", return_value="OPEN"),
                                        mock.patch("paper_trading.surveillance.nse_lists", return_value={})]:
            p.start()
            self.addCleanup(p.stop)
        self.now = datetime.combine(svc.today_ist(), time(10, 0), tzinfo=svc.IST)

    def place(self, acc):
        return self.b.place(acc, rec_id="r", code="TST.NS", side="SELL", quantity=5, stop_pct=1, target_pct=2, now=self.now)

    def test_exit_trade_cancels_the_stop_first_then_exits(self):
        bo = self.place("vivek")
        out = self.b.exit_trade(bo.pk)
        self.assertEqual((out.status, out.exit_reason), ("closed", "manual"))
        self.assertEqual(self.fake.orders[bo.sl_order_id]["status"], "cancelled")
        self.assertEqual(self.fake.orders[out.exit_order_id]["side"], "BUY")
        with self.assertRaisesMessage(self.b.BrokerError, "is not open"):
            self.b.exit_trade(bo.pk)

    def test_exit_api_takes_one_trade(self):
        bo = self.place("vivek")
        url = reverse("paper_trading:claude_orders_exit")
        self.assertEqual(self.client.post(url, {"account": "vivek"}, content_type="application/json").status_code, 400)
        bo.refresh_from_db()
        self.assertEqual(bo.status, "open")
        r = self.client.post(url, {"id": bo.pk}, content_type="application/json").json()
        self.assertTrue(r["ok"])

    def test_route_binds_each_account_to_its_adapter(self):
        import os
        from . import netroute
        ads = {"Wi-Fi": {"up": True, "ipv4": ["192.168.1.10"]}, "Ethernet 3": {"up": True, "ipv4": ["192.168.42.129"]}}
        env = {"ANGEL_VIVEK_INTERFACE": "Wi-Fi", "ANGEL_SETHU_INTERFACE": "Ethernet 3"}
        with mock.patch.object(netroute, "adapters", return_value=ads), mock.patch.dict(os.environ, env):
            self.assertEqual(netroute.source_ip("vivek"), "192.168.1.10")
            self.assertEqual(netroute.source_ip("sethu"), "192.168.42.129")
            with netroute.via("sethu") as ip:
                self.assertEqual(ip, "192.168.42.129")
                ad = netroute._local.session.get_adapter("https://apiconnect.angelone.in")
                self.assertEqual(ad.ip, "192.168.42.129")
            self.assertIsNone(getattr(netroute._local, "session", None))      # restored after the block
        with mock.patch.object(netroute, "adapters", return_value={"Wi-Fi": ads["Wi-Fi"]}), mock.patch.dict(os.environ, env):
            with self.assertRaisesMessage(netroute.RouteError, "not connected"):  # phone unplugged: refuse
                netroute.source_ip("sethu")
        with mock.patch.dict(os.environ, {"ANGEL_SETHU_INTERFACE": "", "ANGEL_SETHU_SOURCE_IP": ""}):
            self.assertIsNone(netroute.source_ip("sethu"))                       # not set: normal route


class TurnoverParseTests(TestCase):
    def test_both_nse_formats(self):
        from .claude_board import turnover_lakh
        self.assertEqual(turnover_lakh(2000), 2000.0)                 # old: a number in Rs lakh
        self.assertAlmostEqual(turnover_lakh("3,812.46 Cr"), 381246.0, places=6)   # new: text in Rs crore
        self.assertAlmostEqual(turnover_lakh("80.76 Cr"), 8076.0, places=6)
        self.assertEqual(turnover_lakh("950.5 L"), 950.5)
        self.assertEqual(turnover_lakh(None), 0.0)
        self.assertEqual(turnover_lakh("-"), 0.0)


class OrderValueLimitTests(TestCase):
    def test_limit_values(self):
        import os
        from . import angel
        for raw, want in (("unlimited", None), ("0", None), ("none", None), ("500000", 500000.0), ("", 200000.0), ("abc", 200000.0)):
            with mock.patch.dict(os.environ, {"ANGEL_MAX_ORDER_VALUE": raw}):
                self.assertEqual(angel.max_order_value(), want, raw)

    def test_unlimited_lets_a_big_order_through(self):
        import os
        from . import broker
        fake = FakeAngel()
        fake.price = 2703.20
        for p in fake.patches() + [mock.patch.object(broker, "get_market_status", return_value="OPEN"),
                                   mock.patch("paper_trading.surveillance.nse_lists", return_value={}),
                                   mock.patch.dict(os.environ, {"ANGEL_MAX_ORDER_VALUE": "unlimited"})]:
            p.start()
            self.addCleanup(p.stop)
        bo = broker.place("vivek", rec_id="r", code="TST.NS", side="BUY", quantity=100, stop_pct=1, target_pct=2,
                          now=datetime(2026, 10, 26, 10, 0, tzinfo=svc.IST))           # Rs 2,70,320
        self.assertEqual(bo.status, "open")


class ClaudeOrderHistoryTests(TestCase):
    SCORED = {"x-TST-SELL": {"result": "profit", "entry": 100.0, "exit": 98.0, "how": "target", "pct": 2.0}}

    def test_refresh_lists_are_archived_once_and_history_renders(self):
        from . import claude_board
        from .models import ClaudeOrderList
        payload = {"generated": "2026-11-02T10:05:00+05:30", "session": svc.today_ist().isoformat(), "counts": {"SELL": 1},
                   "source": "Signal board",
                   "orders": [{"id": "x-TST-SELL", "code": "TST.NS", "name": "Test", "side": "SELL", "price_at": 100,
                               "stop": 101, "target": 98, "stop_pct": 1, "target_pct": 2, "conviction": "High"}]}
        claude_board.archive(payload)
        claude_board.archive(payload)
        self.assertEqual(ClaudeOrderList.objects.count(), 1)
        url = reverse("paper_trading:claude_orders_history")
        with mock.patch("paper_trading.claude_record.load", return_value=self.SCORED):
            r = self.client.get(url)
            self.assertEqual(r.status_code, 200)
            total = r.context["total"]
            self.assertEqual((total["trades"], total["won"], total["gross"]), (1, 1, 2000.0))     # 1,000 shares, 100 -> 98 short
            self.assertAlmostEqual(total["net"], total["gross"] - total["charges"], places=2)
            self.assertGreater(total["charges"], 0)
            self.assertEqual((total["invested"], total["gross_pct"]), (100000.0, 2.0))                # % of the money put in
            self.assertAlmostEqual(total["net_pct"], total["net"] / 1000, places=3)
            self.assertContains(r, "₹2,000.00")
            self.assertContains(r, "+2.00%")
            self.assertContains(r, "Profit and Loss Details")
            self.assertNotContains(r, "Vivek")
            self.assertEqual(r.context["day"], svc.today_ist())
            self.assertEqual(self.client.get(url, {"source": "agent"}).context["total"]["trades"], 0)
            self.assertEqual(self.client.get(url, {"source": "claude"}).context["total"]["trades"], 1)
            for q in ({"range": "week"}, {"range": "custom", "from": "2026-11-01", "to": "2026-11-30"}, {"range": "nope", "source": "x"},
                      {"days": "7", "account": "sethu"}, {"day": "bad"}, {"category": "options"}):
                self.assertEqual(self.client.get(url, q).status_code, 200, q)
            csv = self.client.get(url, {"format": "csv"})
            self.assertEqual(csv["Content-Type"], "text/csv; charset=utf-8")
            text = csv.content.decode("utf-8-sig")
            self.assertIn("TST,Test,SELL,High", text)
            self.assertIn("Put in,Realised P&L,Realised %,Charges,Net P&L,Net %", text)
            self.assertIn(",100000.0,2000.0,2.0,", text)

    def test_score_now_starts_the_replay_in_the_background(self):
        url = reverse("paper_trading:claude_orders_history_score")
        with mock.patch("paper_trading.claude_record.start_update", return_value=True) as start:
            self.assertEqual(self.client.get(url).json(), {"started": False, "running": False})
            self.assertTrue(self.client.post(url).json()["started"])
        start.assert_called_once()


class ClaudePnlTests(TestCase):
    """The P&L calendar of the Claude Orders history (claude_pnl.py)."""

    def make(self, source, when, *recs, **extra):
        from .models import ClaudeOrderList
        made = datetime(2026, 12, 9, *when, tzinfo=svc.IST)
        orders = [{"id": f"{source}-{h}{m}-{c}-{s}", "code": c, "name": c, "side": s, "stop_pct": 1, "target_pct": 2}
                  for c, s in recs for h, m in [when]]
        ClaudeOrderList.objects.create(generated=made, session=made.date(), count=len(orders),
                                       payload={"source": source, "orders": orders, **extra})
        return orders

    def test_sources(self):
        from .claude_pnl import source_of
        for payload, key in (({"source": "Signal board"}, "claude"), ({"source": "Nifty 50 screen (turnover 25-50 cr)"}, "claude"),
                             ({"source": "Signal board 2.0"}, "claude2"), ({"source": "Claude Orders 2.0 new rules, replayed"}, "claude2"),
                             ({"source": "Bull vs Bear debate (Judge agent)"}, "agent"), ({"source": "Claude Agent Orders"}, "agent2"),
                             ({"source": "Claude chat"}, "other"), ({"source": "Claude Orders options", "category": "options",
                                                                     "for": "Signal board 2.0"}, "claude2"),
                             ({"source": "Claude Agent Option Orders", "category": "options"}, "agent2")):
            self.assertEqual(source_of(payload), key, payload)

    def test_a_repeat_counts_once_per_source(self):
        from . import claude_pnl
        a = self.make("Signal board", (10, 0), ("AAA.NS", "BUY"), ("BBB.NS", "SELL"))
        b = self.make("Signal board", (10, 30), ("AAA.NS", "BUY"), ("AAA.NS", "SELL"))
        c = self.make("Bull vs Bear debate (Judge agent)", (10, 5), ("AAA.NS", "BUY"))
        self.make("Claude Orders options", (10, 1), ("AAA.NS", "BUY"), category="options", **{"for": "Signal board"})   # no contract: skipped
        scored = {a[0]["id"]: {"entry": 250.0, "exit": 255.0, "how": "target", "pct": 2.0, "result": "profit"},
                  a[1]["id"]: None,                                             # no candles on Angel One
                  b[1]["id"]: {"entry": 250.0, "exit": 252.5, "how": "stop loss", "pct": -1.0, "result": "loss"}}
        now = datetime(2026, 12, 9, 12, 0, tzinfo=svc.IST)
        with mock.patch("paper_trading.claude_record.load", return_value=scored):
            rows = claude_pnl.trades(now.date(), now.date(), "all", now=now)
            only = claude_pnl.trades(now.date(), now.date(), "agent", now=now)
        self.assertEqual([(t["id"], t["status"]) for t in rows],
                         [(a[0]["id"], "done"), (a[1]["id"], "no data"), (c[0]["id"], "pending"), (b[1]["id"], "done")])
        self.assertEqual([t["id"] for t in only], [c[0]["id"]])
        self.assertFalse(rows[2]["finished"])                                  # 12:00: the day is not over
        first = rows[0]
        self.assertEqual((first["qty"], first["gross"], first["invested"], first["gross_pct"]), (400, 2000.0, 100000.0, 2.0))   # Rs 1,00,000 / 250
        self.assertEqual(rows[3]["gross"], -1000.0)                             # short 400 at 250, out at 252.5
        s = claude_pnl.summarise(rows)["total"]
        self.assertEqual((s["trades"], s["won"], s["lost"], s["pending"], s["gross"], s["invested"], s["gross_pct"]),
                         (2, 1, 1, 1, 1000.0, 200000.0, 0.5))
        self.assertEqual(rows[3]["gross_pct"], -1.0)
        self.assertIsNone(rows[2]["net_pct"])                                   # pending: no % yet
        self.assertAlmostEqual(s["net"], s["gross"] - s["charges"], places=2)

    def test_calendar_has_a_dot_per_weekday(self):
        from datetime import date
        from . import claude_pnl
        days = {date(2026, 12, 9): {"trades": 2, "net": -50.0, "pending": 0, "invested": 200000.0},
                date(2026, 12, 8): {"trades": 1, "net": 200.0, "pending": 0, "invested": 100000.0}}
        cal = claude_pnl.calendar(date(2026, 11, 15), date(2026, 12, 10), days, date(2026, 12, 10), selected=date(2026, 12, 9))
        self.assertEqual([m["first"] for m in cal], [date(2026, 11, 1), date(2026, 12, 1)])
        dec = cal[1]
        cells = [c for w in dec["weeks"] for c in w if c]
        self.assertEqual(len(cells), 23)                                        # weekdays in December 2026
        self.assertEqual(dec["weeks"][0][:2], [None, cells[0]])                 # 1 Dec 2026 is a Tuesday
        by = {c["date"]: c for c in cells}
        self.assertEqual((by[date(2026, 12, 8)]["tone"], by[date(2026, 12, 8)]["level"]), ("up", 3))
        self.assertEqual((by[date(2026, 12, 9)]["tone"], by[date(2026, 12, 9)]["level"], by[date(2026, 12, 9)]["selected"]), ("down", 1, True))
        self.assertTrue(by[date(2026, 12, 11)]["future"])
        self.assertEqual((dec["net"], dec["net_pct"]), (150.0, 0.05))                # of Rs 3,00,000 put in
        self.assertIsNone(cal[0]["net"])
        self.assertFalse(next(c for w in cal[0]["weeks"] for c in w if c)["in_range"])     # 2 Nov is before the 15th

    def test_rupees_in_indian_grouping(self):
        from .templatetags.pnl import inr, pct, tone
        self.assertEqual([inr(123456.784), inr(-2112.63), inr(0), inr(999.5, 0), inr(None), inr(-0.001)],
                         ["₹1,23,456.78", "−₹2,112.63", "₹0.00", "₹1,000", "—", "₹0.00"])
        self.assertEqual([tone(1), tone(-1), tone(0), tone(None)], ["up", "down", "", ""])
        self.assertEqual([pct(1.234), pct(-0.456), pct(0), pct(-0.001), pct(None), pct(2, 1)], ["+1.23%", "−0.46%", "0.00%", "0.00%", "—", "+2.0%"])


class MostActiveCandidateTests(TestCase):
    """Most active stocks are looked at on Refresh, and shown on an order - never a vote for its direction."""

    def setUp(self):
        for code in ("HDFCBANK.NS", "PENNY.NS"):
            Company.objects.create(name=code, code=code, leverage=5.0)
        Company.objects.create(name="Gold ETF", code="GOLDBEES.NS", sector="ETF", leverage=5.0)

    def candidates(self, live):
        from . import claude_board
        with mock.patch("news.fetch.market_news", return_value={"items": []}), \
             mock.patch("pathlib.Path.glob", return_value=[]):
            return claude_board.candidates(live)

    def test_listed_with_the_reason_and_cheap_or_etf_rows_left_out(self):
        order, why = self.candidates({
            "most_active_value": [{"symbol": "HDFCBANK", "value_cr": 1857.9}, {"symbol": "GOLDBEES", "value_cr": 900.0}],
            "most_active_volume": [{"symbol": "HDFCBANK", "value_cr": 1857.9}, {"symbol": "PENNY", "value_cr": 3.5}]})
        self.assertEqual(order, ["HDFCBANK.NS"])
        self.assertEqual(why["HDFCBANK.NS"], ["Live: most active by value (₹1,858 Cr traded)",
                                              "Live: most active by volume (₹1,858 Cr traded)"])

    def test_only_stocks_with_5x_margin_are_looked_at(self):
        Company.objects.filter(code="PENNY.NS").update(leverage=2.0)
        Company.objects.create(name="Unchecked", code="UNCHECKED.NS")
        Company.objects.create(name="No margin", code="NOMARGIN.NS", leverage=0.0)
        rows = [{"symbol": s, "value_cr": 900.0} for s in ("HDFCBANK", "PENNY", "UNCHECKED", "NOMARGIN")]
        self.assertEqual(self.candidates({"most_active_value": rows})[0], ["HDFCBANK.NS"])

    def test_open_interest_spurts_join_the_list(self):
        """The debate adds the Live page's open interest spurts: a build-up of 10%+, 5x stocks only, after the others."""
        from . import claude_board2 as b
        Company.objects.filter(code="PENNY.NS").update(leverage=2.0)
        oi = {"HDFCBANK": {"symbol": "HDFCBANK", "avgInOI": 14.2}, "GOLDBEES": {"symbol": "GOLDBEES", "avgInOI": 25.0},
              "PENNY": {"symbol": "PENNY", "avgInOI": 30.0}, "SMALL": {"symbol": "SMALL", "avgInOI": 4.0},
              "FINNIFTY": {"symbol": "FINNIFTY", "avgInOI": 30.0}}
        self.assertNotIn("SMALL.NS", b.oi_reasons(oi))
        order, why = b.add_candidates(["OTHER.NS"], {"OTHER.NS": ["Live: top gainer +3.00%"]}, b.oi_reasons(oi))
        self.assertEqual(order, ["OTHER.NS", "HDFCBANK.NS"])          # ETF, under-5x and index rows left out
        self.assertEqual(why["HDFCBANK.NS"], ["Live: open interest +14%"])

    def test_refresh_says_so_when_the_leverage_table_is_empty(self):
        from . import claude_board
        Company.objects.update(leverage=None)
        with self.assertRaisesMessage(RuntimeError, "update_leverage"):
            claude_board.five_x_stocks()

    def test_shown_on_the_order_without_changing_the_signals(self):
        from datetime import datetime
        from . import claude_board
        s = {"code": "HDFCBANK.NS", "name": "HDFC", "side": "SELL", "decision": "SELL", "conviction": "Medium", "score": -0.5,
             "price": 100.0, "asof": "x", "plan": {"stop": 101.0, "target": 98.5, "risk_pct": 1.0},
             "signals": [{"name": "ML model", "dir": -1, "cred": True, "detail": "down"}],
             "why": ["Live: most active by value (₹1,858 Cr traded)", "Live: top loser -2.00%"]}
        o = claude_board.to_order(s, datetime(2026, 11, 5, 10, 0))
        self.assertEqual(o["reasons"], [{"signal": "ML model", "detail": "down"},
                                        {"signal": "Most active", "detail": "value (₹1,858 Cr traded)"}])


def signal(name, direction, weight=1.0):
    return {"name": name, "dir": direction, "w": weight, "cred": bool(direction and weight), "detail": ""}


class ClaudeBoard2DecisionTests(TestCase):
    """Claude Orders 2.0: which signals may make a BUY / SELL."""

    def setUp(self):
        from . import claude_board2
        self.b = claude_board2

    def decide(self, *signals):
        return self.b.decide([signal(*s) for s in signals])[0]

    def test_needs_stock_signals_and_a_model(self):
        b = self.b
        self.assertEqual(self.decide(("Candle forecast", 1), ("Price action", 1), (b.BEHAVIOUR, 1)), "BUY")
        self.assertEqual(self.decide(("Candle forecast", -1), (b.BEHAVIOUR, -1), (b.GLOBAL, -1, 0.5)), "SELL")
        self.assertEqual(self.decide(("Candle forecast", 1), (b.BEHAVIOUR, 1)), "WATCH")             # only two agree
        # the market alone can't carry a stock, however many indices are up
        self.assertEqual(self.decide(("Candle forecast", 1), (b.MARKET, 1), (b.ALL_INDICES, 1), (b.GLOBAL, 1), (b.SECTOR, 1)), "WATCH")
        self.assertEqual(self.decide(("Price action", 1), (b.BEHAVIOUR, 1), (b.MARKET, 1)), "WATCH")  # no tested model
        self.assertEqual(self.decide((b.ML_DAILY, 1, 0.5), ("Price action", 1), (b.BEHAVIOUR, 1), (b.MARKET, 1)), "WATCH")  # next-days only

    def test_needs_behaviour_or_a_pattern_then_the_world_or_a_third_stock_signal(self):
        b = self.b
        # a forecast and price action alone lost money in the year's replay, whatever the market did
        self.assertEqual(self.decide(("Candle forecast", 1), ("Price action", 1), (b.MARKET, 1), (b.GLOBAL, 1, 0.5)), "WATCH")
        self.assertEqual(self.decide(("Candle forecast", 1), ("ML model", 1), ("Price action", 1), (b.MARKET, 1)), "WATCH")
        two = [("Candle forecast", 1), ("Reliable patterns", 1), (b.SECTOR, 1)]
        self.assertEqual(self.decide(*two), "WATCH")                                # confirmed, but neither world nor a third
        self.assertEqual(self.decide(*two, (b.GLOBAL, 1, 0.5)), "BUY")
        self.assertEqual(self.decide(*two, ("Price action", 1)), "BUY")

    def test_behaviour_or_sector_against_it_stops_the_order(self):
        b = self.b
        base = [("Candle forecast", 1), ("ML model", 1), ("Reliable patterns", 1), ("Price action", 1), (b.MARKET, 1)]
        self.assertEqual(self.decide(*base), "BUY")
        self.assertEqual(self.decide(*base, (b.BEHAVIOUR, -1, 0.5)), "WATCH")
        self.assertEqual(self.decide(*base, (b.SECTOR, -1)), "WATCH")

    def test_against_nifty_takes_four_stock_signals(self):
        b = self.b
        three = [("Candle forecast", 1), ("Reliable patterns", 1), ("Price action", 1), (b.SECTOR, 1)]
        self.assertEqual(self.decide(*three, (b.MARKET, -1)), "WATCH")
        self.assertEqual(self.decide(*three, (b.BEHAVIOUR, 1), (b.MARKET, -1)), "BUY")

    def test_conviction_wants_the_world_and_three_stock_signals(self):
        b = self.b
        three = [signal("Candle forecast", 1), signal("Price action", 1), signal(b.BEHAVIOUR, 1)]
        medium, higher = b.decide(three), b.decide(three + [signal(b.GLOBAL, 1, 0.5)])
        self.assertEqual((medium[2], higher[2]), ("Medium", "Higher"))

    def test_stop_is_widened_by_the_usual_session_range_within_the_limits(self):
        s = {"price": 100.0, "forecast": {"band": [[0, 99.7, 100.3]]}}
        self.assertAlmostEqual(self.b.plan_for(s, 1, None)["risk_pct"], 1.0)                 # floor
        self.assertAlmostEqual(self.b.plan_for(s, 1, 4.4)["risk_pct"], 1.1)                  # a quarter of 4.4%
        self.assertAlmostEqual(self.b.plan_for(s, -1, 20.0)["risk_pct"], 1.2)                # ceiling
        plan = self.b.plan_for(s, -1, 4.4)
        self.assertAlmostEqual(plan["target"], 100 * (1 - 0.022))                            # 2x the stop distance
        self.assertAlmostEqual(plan["reward_pct"], 2.2)
        self.assertIsNone(self.b.plan_for({"price": 100.0}, 1, 3.0))

    def test_a_stretched_stock_is_left_alone(self):
        b = self.b
        stock = lambda price: {"price": price, "levels": {"pdc": 100.0}, "forecast": {"band": [[0, price * 0.99, price * 1.01]]}}
        self.assertFalse(b.stretched(stock(103.9), 1))
        self.assertTrue(b.stretched(stock(104.0), 1))                # 4% up already: buying is chasing
        self.assertTrue(b.stretched(stock(96.0), -1))
        self.assertFalse(b.stretched(stock(99.1), 1))
        self.assertTrue(b.stretched(stock(98.9), 1))                 # more than 1% down: buying fights the day
        self.assertFalse(b.stretched({"price": 104.0}, 1))           # no previous close: nothing to measure
        sig = [signal("Candle forecast", 1), signal("Price action", 1), signal(b.BEHAVIOUR, 1)]
        self.assertEqual(b.settle(stock(102.0), list(sig))["decision"], "BUY")
        late = b.settle(stock(105.0), list(sig))
        self.assertEqual((late["decision"], late["plan"], late["conviction"]), ("WATCH", None, None))

    def test_the_order_carries_this_versions_id_and_target(self):
        b = self.b
        s = b.settle({"code": "A.NS", "name": "A", "sector": "", "asof": "2026-11-16T09:25:00+05:30", "price": 100.0,
                      "levels": {"pdc": 99.5}, "forecast": {"band": [[0, 99.0, 101.0]]}},
                     [signal("Candle forecast", -1), signal("Price action", -1), signal(b.BEHAVIOUR, -1)])
        o = b.order_for(s, datetime(2026, 11, 16, 9, 30))
        self.assertEqual((o["id"], o["side"], o["stop_pct"], o["target_pct"]), ("v2-20261116-0930-A-SELL", "SELL", 1.0, 2.0))
        self.assertEqual((o["stop"], o["target"]), (101.0, 98.0))


class ClaudeBoard2TodayTests(TestCase):
    """Reading the day: indices, world, session, expiry."""

    def setUp(self):
        from . import claude_board2
        self.b = claude_board2

    def test_index_direction_needs_the_close_and_the_open_to_agree(self):
        row = self.b._index_row
        self.assertEqual(row("A", 101, 100, 1.5)["dir"], 1)
        self.assertEqual(row("A", 99, 100, 1.5)["dir"], 0)              # gapped up, then sold
        self.assertEqual(row("A", 99, 100, -1.5)["dir"], -1)
        self.assertEqual(row("A", 100.1, 100, 0.1)["dir"], 0)           # flat
        self.assertEqual(row("A", None, 100, None)["dir"], 0)

    def test_breadth_counts_broad_and_sector_indices_but_not_vix_or_themes(self):
        def rows(*pcts):
            return {f"I{i}": {"name": f"I{i}", "pct": p, "group": "SECTORAL INDICES"} for i, p in enumerate(pcts)}
        indices = {**rows(1, 1, 1, -1), "INDIA VIX": {"name": "INDIA VIX", "pct": 9.0, "group": "SECTORAL INDICES"},
                   "X": {"name": "X", "pct": -5, "group": "THEMATIC INDICES"}}
        b = self.b.breadth(indices)
        self.assertEqual((b["dir"], b["up"], b["down"], b["total"], b["vix_pct"]), (1, 3, 1, 4, 9.0))
        self.assertEqual(self.b.breadth(rows(1, -1))["dir"], 0)
        self.assertEqual(self.b.breadth({})["dir"], 0)

    def test_world_direction_is_a_clear_majority(self):
        def world(*pcts):
            return self.b.world([{"short": str(i), "pct": p} for i, p in enumerate(pcts)])
        self.assertEqual(world(1, 1, 1, -1, 0)["dir"], 1)
        self.assertEqual(world(-1, -1, -1, 1)["dir"], -1)
        self.assertEqual(world(1, 1, -1, -1, 0)["dir"], 0)
        self.assertEqual(self.b.world([{"short": "A", "pct": 1, "stale": True}])["total"], 0)

    def test_session_follows_the_clock(self):
        at = lambda h, m: datetime(2026, 11, 5, h, m)
        self.assertEqual([self.b.current_session(at(*t)) for t in ((8, 0), (11, 29), (11, 30), (13, 30), (16, 0))],
                         ["morning", "morning", "afternoon", "evening", "evening"])

    def test_session_move_starts_at_the_session_open(self):
        bars = [[f"2026-11-05T{h}:00+05:30", 200, 0, 0, c] for h, c in (("11:25", 300), ("11:30", 200), ("11:35", 201), ("11:40", 202))]
        self.assertAlmostEqual(self.b.session_move({"candles": bars}, "afternoon"), 1.0)
        self.assertIsNone(self.b.session_move({"candles": bars[:3]}, "afternoon"))           # too early to say
        self.assertIsNone(self.b.session_move({}, "morning"))

    def test_today_expiries_from_the_last_files(self):
        from datetime import date
        today = date(2026, 11, 5)                                     # a Thursday
        self.b._expiry_day.clear()
        self.addCleanup(self.b._expiry_day.clear)
        nse = {"NIFTY": {date(2026, 11, 10)}, "BANKNIFTY": {today, date(2026, 12, 29)}}
        bse = {"SENSEX": {today, date(2026, 11, 12)}}
        with mock.patch("market.index_data.nse_expiries", return_value=nse) as n, \
             mock.patch("market.index_data.bse_expiries", return_value=bse):
            self.assertEqual(self.b.today_expiries(today), {"BANKNIFTY": "monthly", "SENSEX": "weekly"})
            self.b.today_expiries(today)
        self.assertEqual(n.call_count, 1)                             # once a day
        self.assertEqual(n.call_args[0][0], date(2026, 11, 4))

    def test_a_source_that_fails_leaves_the_rest(self):
        boom = RuntimeError("down")
        with mock.patch.object(self.b, "read_indices", side_effect=boom), mock.patch("market.indices.index_chart", side_effect=boom), \
             mock.patch("market.indices.global_indices", side_effect=boom), mock.patch.object(self.b, "today_expiries", side_effect=boom):
            ctx = self.b.read_context(None, datetime(2026, 11, 5, 10, 0, tzinfo=self.b.IST))
        self.assertEqual((ctx["indices"], ctx["expiry"], ctx["breadth"]["total"], ctx["world"]["total"], ctx["session"]),
                         ({}, {}, 0, 0, "morning"))
        self.assertEqual(self.b.backdrop_signals(ctx), [])
        self.assertIn("Thursday, Morning", self.b.summary(ctx, None))


class ClaudeBoard2BehaviourTests(TestCase):
    """Stock Behaviour with today's filters: only what repeats gets a vote."""

    def market(self, habit):
        """80 stocks that follow nothing, the first 25 (HOT among them) leaning up by `habit`."""
        import numpy as np
        from market.tests import behaviour_matrix
        rng = np.random.default_rng(3)
        data = behaviour_matrix(560)
        n, m = len(data["days"]), 80
        noise = rng.normal(size=(n, m)).astype(np.float32)
        noise[:, :25] += habit
        names = [f"S{i}" for i in range(m)]
        names[0] = "HOT"
        data.update(codes=np.array([f"{x}.NS" for x in names]), names=np.array(names), sectors=np.array(["Technology"] * m),
                    turnover=np.full(m, 100, dtype=np.float32), o2c=noise, c2c=noise, rng=np.abs(noise) + 1)
        return data

    def condition(self, data, **filters):
        from market.stock_behaviour import Engine, Filters
        from .claude_board2 import Condition
        return Condition("x", "These days", Engine(data, Filters(period="all", **filters)))

    def test_a_habit_that_repeats_votes(self):
        c = self.condition(self.market(1.0))
        self.assertTrue(c.repeats())
        sign, strength, words = c.vote("HOT.NS")
        self.assertEqual((sign, strength), (1, 1.0))
        self.assertIn("typical stock", words)
        self.assertIsNone(c.vote("S70.NS"))                          # a stock with no habit
        self.assertIsNone(c.vote("NOPE.NS"))
        self.assertIn(("HOT.NS", 1), c.candidates())

    def test_noise_gets_no_vote_even_if_a_stock_looks_good(self):
        c = self.condition(self.market(0.0))
        self.assertFalse(c.repeats())
        self.assertTrue(all(c.vote(code) is None for code in c.position))
        self.assertEqual(c.candidates(), [])

    def test_too_few_days_is_no_condition(self):
        c = self.condition(self.market(1.0), weekday=0, expiry="monthly", trend="up", move=50.0)
        self.assertEqual((c.sides, c.vote("HOT.NS")), ({}, None))

    def test_signal_says_what_did_not_repeat(self):
        from . import claude_board2 as b
        good, noise = self.condition(self.market(1.0)), self.condition(self.market(0.0))
        s = b.behaviour_signal("HOT.NS", [good, noise])
        self.assertEqual((s["dir"], s["w"], s["cred"]), (1, 1.0, True))
        self.assertIn("didn't repeat: These days", s["detail"])
        s = b.behaviour_signal("S70.NS", [good])
        self.assertEqual((s["dir"], s["w"], s["cred"]), (0, 0.0, False))

    def test_todays_filters_become_conditions(self):
        from market.tests import behaviour_matrix
        from . import claude_board2 as b
        ctx = {"session": "afternoon", "weekday": 0, "session_move": 0.5, "expiry": {"NIFTY": "weekly"},
               "indices": {"NIFTY 50": {"o2c": -1.0}, "NIFTY IT": {"o2c": 0.05}}}
        common, home = b.conditions(behaviour_matrix(200), ctx)
        self.assertEqual([c.label for c in common], ["NIFTY down days", "Afternoon with NIFTY up", "Mondays with NIFTY down",
                                                     "Monday afternoons", "NIFTY weekly expiries"])
        self.assertEqual([c.engine.f.trend for c in common[:3]], ["down", "up", "down"])
        self.assertEqual(common[1].engine.f.session, "afternoon")
        self.assertEqual(common[2].engine.f.weekday, 0)
        self.assertEqual(list(home), ["NIFTYIT"])
        self.assertEqual(home["NIFTYIT"].engine.f.trend, "any")     # NIFTY IT is flat from its open
        self.assertIn("MONDAY.NS", b.session_ranges(behaviour_matrix(200), "morning"))


class ClaudeBoard2SignalTests(TestCase):
    def setUp(self):
        from . import claude_board2
        self.b = claude_board2
        self.ctx = {"indices": {"NIFTY BANK": {"name": "NIFTY BANK", "pct": 1.0, "dir": 1},
                                "NIFTY FINANCIAL SERVICES": {"name": "NIFTY FINANCIAL SERVICES", "pct": 0.8, "dir": 1},
                                "NIFTY METAL": {"name": "NIFTY METAL", "pct": -1.0, "dir": -1}},
                    "breadth": {"dir": 1, "up": 8, "down": 1, "total": 10, "vix_pct": -2.0},
                    "world": {"dir": -1, "up": 0, "down": 3, "total": 5, "detail": "x"}}

    def test_sector_signal_uses_the_stocks_own_indices_else_its_sector(self):
        member = lambda code: {"indices": [{"name": "NIFTY FIN SERVICE", "group": "sector"}, {"name": "NIFTY BANK", "group": "sector"},
                                           {"name": "NIFTY 50", "group": "broad"}]}
        s = self.b.sector_signal({"code": "A.NS"}, self.ctx, member)
        self.assertEqual((s["dir"], s["w"]), (1, 1.0))
        self.assertIn("NIFTY BANK", s["detail"])
        none = lambda code: {"indices": []}
        self.assertEqual(self.b.sector_signal({"code": "A.NS", "sector": "Basic Materials"}, self.ctx, none)["dir"], -1)
        self.assertIsNone(self.b.sector_signal({"code": "A.NS", "sector": "Unknown"}, self.ctx, none))

    def test_home_index_is_the_narrowest(self):
        member = lambda *names: (lambda code: {"indices": [{"name": n} for n in names]})
        self.assertEqual(self.b.home_index("A.NS", member("NIFTY 50", "NIFTY FIN SERVICE", "NIFTY BANK")), "BANKNIFTY")
        self.assertEqual(self.b.home_index("A.NS", member("NIFTY SMALLCAP 100")), "NIFTYSML100")
        self.assertIsNone(self.b.home_index("A.NS", member("NIFTY 50")))

    def test_ml_daily_counts_only_with_an_edge_and_at_half_weight(self):
        f = lambda edge: [{"in": "1 day", "direction": "up", "ret_pct": 0.5, "edge": edge}]
        self.assertIsNone(self.b.ml_daily_signal({"ml_daily": f(False)}))
        self.assertIsNone(self.b.ml_daily_signal({}))
        self.assertEqual(self.b.ml_daily_signal({"ml_daily": f(True)})["w"], 0.5)

    def test_open_interest_reads_with_the_price(self):
        oi = {"A": {"avgInOI": 40.0}, "B": {"avgInOI": 3.0}}
        stock = lambda code, price: {"code": code, "price": price, "levels": {"pdc": 100.0}}
        self.assertEqual(self.b.oi_signal(stock("A.NS", 101), oi)["dir"], 1)
        self.assertIn("short build-up", self.b.oi_signal(stock("A.NS", 99), oi)["detail"])
        self.assertIsNone(self.b.oi_signal(stock("B.NS", 101), oi))
        self.assertIsNone(self.b.oi_signal(stock("C.NS", 101), oi))

    def test_rescore_leaves_a_skipped_stock_alone(self):
        s = {"code": "A.NS", "decision": "SKIP"}
        self.assertEqual(self.b.rescore(s, self.ctx, []), {"code": "A.NS", "decision": "SKIP"})

    def test_rescore_decides_again_with_the_new_signals(self):
        s = {"code": "A.NS", "price": 100.0, "sector": "Basic Materials", "decision": "BUY", "forecast": {"band": [[0, 99.0, 101.0]]},
             "signals": [signal("Candle forecast", 1), signal("Price action", 1), signal("ML model", 1), signal(self.b.MARKET, 1)]}
        with mock.patch("market.index_membership.indices_for", return_value={"indices": []}):
            self.b.rescore(s, self.ctx, [])
        self.assertEqual(s["decision"], "WATCH")                     # metals are falling: the first version said BUY
        self.assertIsNone(s["plan"])
        self.assertEqual([x["name"] for x in s["signals"]][-3:], [self.b.SECTOR, self.b.ALL_INDICES, self.b.GLOBAL])


class ClaudeOrders2PageTests(ClaudeOrdersTests):
    """The 2.0 page: the first version's page and order handling, on its own list."""

    def setUp(self):
        super().setUp()
        from . import claude_orders2
        self.tmp2 = self.tmp.with_name("claude_orders2.json")
        patcher = mock.patch.object(claude_orders2, "ORDERS_FILE", self.tmp2)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write2(self):
        self.tmp2.write_text(json.dumps({
            "generated": "2026-10-19T10:30:00+05:30", "session": svc.today_ist().isoformat(), "source": "Signal board 2.0",
            "orders": [{"id": "v2-20261019-1030-TST-BUY", "code": "TST", "name": "Test Co", "sector": "", "side": "BUY",
                        "product": "INTRADAY", "conviction": "Higher", "score": 0.8, "price_at": 100.0,
                        "price_time": "2026-10-19T10:20:00+05:30", "stop": 99.0, "target": 101.5, "stop_pct": 1.0,
                        "target_pct": 1.5, "reasons": [], "news": [], "square_off_by": "15:20"}]}), encoding="utf-8")

    def place2(self):
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(1, close=100.2)):
            return self.post(reverse("paper_trading:claude_orders2_place"), {"id": "v2-20261019-1030-TST-BUY", "quantity": 10})

    def test_secure_exit_is_gone_from_both_pages(self):
        for name in ("claude_orders", "claude_orders2"):
            page = self.client.get(reverse(f"paper_trading:{name}")).content.decode().lower()
            for word in ("secure exit", "secureexit", "secure_exit", "exit all", "exitall"):
                self.assertNotIn(word, page)
            self.assertIn('id="bulkmsg"', page)

    def test_each_page_shows_its_own_list_and_uses_its_own_urls(self):
        self.write()
        self.write2()
        one, two = self.client.get(reverse("paper_trading:claude_orders")), self.client.get(reverse("paper_trading:claude_orders2"))
        self.assertContains(two, "<title>Claude Orders 2.0</title>")
        self.assertContains(two, reverse("paper_trading:claude_orders2_refresh"))
        self.assertContains(two, reverse("paper_trading:claude_orders2_place"))
        self.assertContains(two, "v2-20261019-1030-TST-BUY")
        self.assertContains(one, "<title>Claude Orders</title>")
        self.assertNotContains(one, reverse("paper_trading:claude_orders2_refresh"))
        self.assertNotContains(one, "v2-20261019-1030-TST-BUY")
        self.assertEqual(self.client.get(reverse("paper_trading:claude_orders2_state")).json()["source"], "Signal board 2.0")

    def test_both_sit_in_the_orders_dropdown(self):
        page = self.client.get(reverse("paper_trading:claude_orders2")).content.decode()
        menu = page[page.index(">Orders\n"):]
        menu = menu[:menu.index("</nav>")]
        self.assertIn(reverse("paper_trading:claude_orders"), menu)
        self.assertIn(reverse("paper_trading:claude_orders2"), menu)
        self.assertIn('class="active"><b>Claude Orders 2.0', menu)
        self.assertNotIn('class="active"><b>Claude Orders<', menu)
        first = self.client.get(reverse("paper_trading:claude_orders")).content.decode()
        self.assertIn('class="active"><b>Claude Orders<', first)
        self.assertNotIn('class="active"><b>Claude Orders 2.0', first)

    def test_placing_from_either_page_blocks_the_other(self):
        self.write()
        self.write2()
        r = self.place2()
        self.assertEqual(r.status_code, 200, r.content)
        o = PaperOrder.objects.get()
        self.assertEqual((o.account.owner_key, o.side, o.quantity, o.reason), ("book:2", "BUY", 10, "claude"))
        self.assertEqual(self.place().status_code, 409)
        self.assertEqual(PaperOrder.objects.count(), 1)
        st = self.client.get(reverse("paper_trading:claude_orders2_state")).json()
        self.assertEqual(st["orders"][0]["placed"]["quantity"], 10)

    def test_a_first_version_id_is_unknown_here(self):
        self.write()
        self.write2()
        r = self.post(reverse("paper_trading:claude_orders2_place"), {"id": "20261019-1024-TST-BUY", "quantity": 1})
        self.assertEqual(r.status_code, 404)

    def test_refresh_runs_apart_from_the_first_version(self):
        from . import claude_board, claude_board2
        fake = {"generated": "2026-11-05T10:00:00+05:30", "session": svc.today_ist().isoformat(), "orders": [],
                "source": "Signal board 2.0"}
        with mock.patch.object(claude_board2, "build", return_value=fake), mock.patch.object(claude_board, "archive"), \
             mock.patch("django.db.connection.close"):
            claude_board._set(running=True)                          # the first version busy doesn't block 2.0
            self.addCleanup(claude_board._set, running=False)
            self.assertEqual(self.client.post(reverse("paper_trading:claude_orders2_refresh")).status_code, 202)
            for _ in range(200):
                if not claude_board2.progress()["running"]:
                    break
                threading.Event().wait(0.01)
        self.assertEqual(json.loads(self.tmp2.read_text(encoding="utf-8"))["source"], "Signal board 2.0")
        self.assertFalse(self.tmp.exists())                          # the first version's list wasn't touched

    def test_build_keeps_the_order_format_and_marks_its_ids(self):
        from . import claude_board, claude_board2 as b
        Company.objects.update_or_create(code="TST.NS", defaults={"name": "Test Co", "sector": "Technology", "leverage": 5.0})

        def gathered(code, why):
            return {"code": code, "name": "Test Co", "sector": "Technology", "why": why, "price": 100.0, "asof": "2026-11-05T10:00:00+05:30",
                    "forecast": {"band": [[0, 99.0, 101.0]], "news_items": []}, "decision": "BUY", "conviction": "Medium", "score": 1,
                    "signals": [signal("Candle forecast", 1), signal("Reliable patterns", 1), signal("Price action", 1)]}

        ctx = {"day": svc.today_ist(), "weekday": 3, "session": "morning", "indices": {}, "session_move": None, "expiry": {},
               "breadth": {"dir": 1, "up": 8, "down": 1, "total": 10, "vix_pct": 1.0},
               "world": {"dir": 0, "up": 1, "down": 1, "total": 5, "detail": "x"}}
        live = {"gainers": [{"x": 1}], "open_intrest": [{"symbol": "TST", "avgInOI": 30.0}, {"symbol": "FINNIFTY", "avgInOI": 30.0}]}
        with mock.patch("market.views.live_snapshot", return_value=live), mock.patch.object(claude_board, "market_direction", return_value=None), \
             mock.patch.object(claude_board, "read_news"), mock.patch.object(b, "read_context", return_value=ctx), mock.patch("market.behaviour_data.load", return_value=None), \
             mock.patch.object(claude_board, "candidates", return_value=([], {})), mock.patch.object(claude_board, "gather", side_effect=gathered), \
             mock.patch.object(claude_board, "score", side_effect=lambda s, *a: s), mock.patch.object(b, "home_index", return_value=None), \
             mock.patch("market.index_membership.indices_for", return_value={"indices": []}), mock.patch("django.db.connection.close"):
            out = b.build()
        self.assertEqual((out["checked"], out["counts"]["BUY"], len(out["orders"])), (1, 1, 1))     # FINNIFTY is not a company
        order = out["orders"][0]
        self.assertTrue(order["id"].startswith("v2-") and order["id"].endswith("-TST-BUY"))
        for key in ("code", "side", "conviction", "price_at", "stop", "target", "stop_pct", "target_pct", "reasons", "news", "square_off_by"):
            self.assertIn(key, order)
        self.assertEqual((order["stop_pct"], order["target_pct"]), (1.0, 2.0))                      # target 2x the stop
        self.assertIn("Stock Behaviour data is not built", out["method"])


class BoardPoolTests(TestCase):
    """Refresh orders in worker processes: it must never start a second watcher, and it must lose no stock."""

    def frame(self, closes):
        import pandas as pd
        idx = pd.date_range("2026-11-06 10:00", periods=len(closes), freq="5min", tz="Asia/Kolkata")
        return pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 10.0}, index=idx)

    def test_a_worker_process_never_starts_the_watcher(self):
        from django.apps import apps
        from . import monitor
        cfg = apps.get_app_config("paper_trading")
        with mock.patch("sys.argv", ["manage.py", "runserver"]), mock.patch.dict("os.environ", {"RUN_MAIN": "true"}), \
             mock.patch.object(monitor, "start") as start:
            with mock.patch("multiprocessing.parent_process", return_value=object()):
                cfg.ready()
            start.assert_not_called()
            with mock.patch("multiprocessing.parent_process", return_value=None):
                cfg.ready()
            start.assert_called_once()

    def test_workers_follow_free_memory(self):
        import psutil
        from . import board_pool as p
        with mock.patch("sys.argv", ["manage.py", "runserver"]), mock.patch.dict("os.environ", {"CLAUDE_BOARD_WORKERS": ""}), \
             mock.patch("os.cpu_count", return_value=8):
            for free_mb, want in ((400, p.MIN_WORKERS), (2000, 4), (16000, p.MAX_WORKERS)):
                with mock.patch.object(psutil, "virtual_memory", return_value=mock.Mock(available=free_mb << 20)):
                    self.assertEqual(p.worker_count(), want)
        with mock.patch.dict("os.environ", {"CLAUDE_BOARD_WORKERS": "0"}):
            self.assertEqual(p.worker_count(), 0)

    def test_an_angel_one_trade_moves_the_last_candle_or_starts_one(self):
        import pandas as pd
        from . import board_pool as p
        f = self.frame([100.0, 101.0])                             # candles at 10:00 and 10:05
        same = p.with_last_trade(f, 103.0, pd.Timestamp("2026-11-06 10:07:30", tz="Asia/Kolkata"))
        self.assertEqual((len(same), same["Close"].iloc[-1], same["High"].iloc[-1], same["Open"].iloc[-1]), (2, 103.0, 103.0, 101.0))
        later = p.with_last_trade(f, 99.0, pd.Timestamp("2026-11-06 10:11:00", tz="Asia/Kolkata"))
        self.assertEqual((len(later), later["Close"].iloc[-1], later.index[-1].minute), (3, 99.0, 10))
        old = p.with_last_trade(f, 50.0, pd.Timestamp("2026-11-06 09:50:00", tz="Asia/Kolkata"))
        self.assertEqual(old["Close"].iloc[-1], 101.0)
        self.assertEqual(f["Close"].iloc[-1], 101.0)               # the original frame is left alone

    def test_downloaded_frames_are_used_without_calling_yahoo(self):
        from django.core.cache import cache
        from prediction import datasets
        from . import board_pool as p
        cache.clear()
        p._seed({datasets.yahoo_key("TST.NS", **p.CANDLES): self.frame([100.0])})
        with mock.patch("yfinance.Ticker") as ticker:
            out = datasets._yahoo("TST.NS", period="5d", interval="5m", prepost=False)
        ticker.assert_not_called()
        self.assertEqual(out["Close"].iloc[-1], 100.0)

    def test_history_is_read_once_per_stock_in_a_worker_only(self):
        import pandas as pd
        from prediction import data
        reads = []

        def read():
            reads.append(1)
            return pd.DataFrame({"a": [1]})
        data.remembered(("5m", 1), read)
        data.remembered(("5m", 1), read)
        self.assertEqual(len(reads), 2)                            # outside a worker every read is fresh
        self.addCleanup(setattr, data, "_memo", None)
        data.remember_only(9)
        first = data.remembered(("5m", 1), read)
        first["a"] = 5                                             # a caller's changes don't reach the kept copy
        self.assertEqual(data.remembered(("5m", 1), read)["a"].iloc[0], 1)
        self.assertEqual(len(reads), 3)
        data.remembered(("5m", 9), read)
        data.remember_only(9)                                      # next stock: only the market stays
        data.remembered(("5m", 9), read)
        data.remembered(("5m", 1), read)
        self.assertEqual(len(reads), 5)

    def test_a_stopped_worker_loses_no_stock(self):
        from concurrent.futures import Future
        from concurrent.futures.process import BrokenProcessPool
        from . import board_pool as p, claude_board

        class Pool:
            def submit(self, fn, code, why, frames):
                job = Future()
                if code == "A.NS":
                    job.set_result({"code": code, "worker": True})
                else:
                    job.set_exception(BrokenProcessPool("stopped"))
                return job

        w = p.Workers()
        w.pool, w.live_prices = Pool(), 0
        out = {}
        batches = [({"A.NS": {}, "B.NS": {}}, 2), ({"C.NS": {}}, 1)]
        with mock.patch.object(p, "prefetch", return_value=iter(batches)), \
             mock.patch.object(claude_board, "gather", side_effect=lambda code, why: {"code": code, "worker": False}):
            w.gather(["A.NS", "B.NS", "C.NS"], {"A.NS": [], "B.NS": [], "C.NS": []}, each=out.__setitem__)
        self.assertEqual(set(out), {"A.NS", "B.NS", "C.NS"})
        self.assertEqual(w.live_prices, 3)
        self.assertFalse(out["C.NS"]["worker"])

    def test_outside_market_hours_angel_one_is_not_asked(self):
        from . import angel, board_pool as p
        with mock.patch("prediction.market_time.get_market_status", return_value="CLOSED"), mock.patch.object(angel, "quotes") as q:
            self.assertEqual(p.angel_trades(["TST.NS"]), {})
        q.assert_not_called()

    def test_quotes_go_50_a_call(self):
        from . import angel
        sent = []

        def read(fn):
            sc = mock.Mock()
            sc.getMarketData.side_effect = lambda mode, t: sent.append(len(t["NSE"])) or {
                "data": {"fetched": [{"symbolToken": x, "ltp": 1} for x in t["NSE"]]}}
            return "vivek", fn(sc)
        with mock.patch.object(angel, "read_any", side_effect=read), mock.patch.object(angel._time, "sleep"):
            out = angel.quotes([str(i) for i in range(120)])
        self.assertEqual((sent, len(out)), ([50, 50, 20], 120))


class TotpCodeTests(TestCase):
    """The 6-digit code button: each account's Angel One TOTP code, worked out on the server."""
    SECRET = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"          # RFC 6238 test key ("12345678901234567890")

    def test_rfc_6238_vectors_and_pyotp_agree(self):
        from . import angel
        import pyotp
        self.assertEqual(angel.generate_totp(self.SECRET, now=59), ("287082", 1))
        self.assertEqual(angel.generate_totp(self.SECRET, now=1111111109)[0], "081804")
        self.assertEqual(angel.generate_totp("gezd gnbv gy3t qojq", now=1000)[0], pyotp.TOTP("GEZDGNBVGY3TQOJQ").at(1000))

    def test_button_on_every_page_and_codes_without_the_secret(self):
        from . import angel
        for name in ("claude_orders", "claude_orders2"):
            self.assertContains(self.client.get(reverse(f"paper_trading:{name}")), 'id="totpBtn"')
        url = reverse("paper_trading:claude_orders_totp")
        self.assertEqual(self.client.get(url).status_code, 405)
        env = {"ANGEL_VIVEK_TOTP_SECRET": self.SECRET, "ANGEL_SETHU_TOTP_SECRET": "not base32!"}
        with mock.patch.dict(os.environ, env):
            resp = self.client.post(url)
        out = resp.json()["accounts"]
        self.assertEqual(resp["Cache-Control"], "no-store")
        self.assertRegex(out["vivek"]["code"], r"^\d{6}$")
        self.assertTrue(1 <= out["vivek"]["seconds"] <= 30)
        self.assertIsNone(out["sethu"]["code"])
        self.assertIn("not a valid Base32", out["sethu"]["error"])
        self.assertNotIn(self.SECRET, resp.content.decode())

    def test_unset_secret(self):
        with mock.patch.dict(os.environ, {"ANGEL_VIVEK_TOTP_SECRET": ""}):
            out = self.client.post(reverse("paper_trading:claude_orders_totp")).json()["accounts"]
        self.assertIn("ANGEL_VIVEK_TOTP_SECRET", out["vivek"]["error"])


class OrderChartPopupTests(TestCase):
    """Hovering a stock name on every Claude Orders page opens today's 5m / 1m chart."""

    def test_every_order_page_has_the_chart_popup(self):
        candles = reverse("paper_trading:candles", args=["CODE_PLACEHOLDER"])
        for name in ("claude_orders", "claude_orders2", "claude_orders_chat"):
            html = self.client.get(reverse(f"paper_trading:{name}")).content.decode()
            self.assertIn("lightweight-charts@4.1.3", html)
            self.assertIn('data-chart="${esc(o.id)}"', html)
            self.assertIn(candles, html)


class ConnectIpTests(TestCase):
    """The Connect IP button on both Claude Orders pages."""

    def post(self):
        return self.client.post(reverse("paper_trading:claude_orders_connect"))

    def test_button_is_on_both_pages_and_needs_a_post(self):
        for name in ("claude_orders", "claude_orders2"):
            self.assertContains(self.client.get(reverse(f"paper_trading:{name}")), 'id="connectBtn"')
        self.assertEqual(self.client.get(reverse("paper_trading:claude_orders_connect")).status_code, 405)

    def test_connected_account_logs_in_again_with_a_fresh_ip(self):
        from . import angel, netroute
        route = {"setting": "adapter Wi-Fi", "local_ip": "192.168.1.2", "public_ip": "203.0.113.7"}
        with mock.patch.object(angel, "configured", return_value=True), mock.patch.object(netroute, "describe", return_value=route) as d, \
             mock.patch.object(angel, "client") as login, mock.patch.object(angel, "funds", return_value={"available": 500.0, "error": None}):
            out = self.post().json()["accounts"]
        self.assertTrue(out["vivek"]["ok"])
        self.assertEqual(out["vivek"]["available"], 500.0)
        d.assert_any_call("vivek", fresh=True)
        login.assert_any_call("vivek", fresh=True)

    def test_a_missing_connection_is_reported_without_a_login(self):
        from . import angel, netroute
        with mock.patch.object(angel, "configured", return_value=True), \
             mock.patch.object(netroute, "describe", return_value={"setting": "adapter Ethernet", "error": "Network adapter 'Ethernet' is not connected"}), \
             mock.patch.object(angel, "client") as login:
            out = self.post().json()["accounts"]
        self.assertFalse(out["sethu"]["ok"])
        self.assertIn("not connected", out["sethu"]["error"])
        login.assert_not_called()

    def test_failed_login_and_unset_account(self):
        from . import angel, netroute
        with mock.patch.object(angel, "configured", side_effect=lambda a: a == "vivek"), \
             mock.patch.object(netroute, "describe", return_value={"public_ip": "203.0.113.7"}), \
             mock.patch.object(angel, "client", side_effect=angel.AngelError("Angel One login failed: bad TOTP")):
            out = self.post().json()["accounts"]
        self.assertIn("bad TOTP", out["vivek"]["error"])
        self.assertIn("Not set up", out["sethu"]["error"])

    def test_an_ip_angel_one_refused_before_is_flagged(self):
        from . import angel, netroute
        from .models import BrokerOrder
        BrokerOrder.objects.create(account="vivek", session=svc.today_ist(), code="INFY.NS", side="SELL", quantity=1, stop=1, target=1,
                                   status="rejected", message="Angel One did not accept the order: 203.0.113.7 is not a registered IP")
        with mock.patch.object(angel, "configured", return_value=True), \
             mock.patch.object(netroute, "describe", return_value={"public_ip": "203.0.113.7"}), \
             mock.patch.object(angel, "client"), mock.patch.object(angel, "funds", return_value={"available": 1.0}):
            out = self.post().json()["accounts"]
        self.assertEqual(out["vivek"]["refused_on"], svc.today_ist().isoformat())
        self.assertIsNone(out["sethu"]["refused_on"])


class ClaudeRecordTests(TestCase):
    """Track record of past recommendations (claude_record.py): replayed on 5-minute candles - no network."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        from . import claude_record
        self.r = claude_record
        cache.clear()
        file = mock.patch.object(claude_record, "FILE", Path(tempfile.mkdtemp()) / "outcomes.json")
        file.start()
        self.addCleanup(file.stop)
        self.day = datetime(2026, 11, 5, tzinfo=svc.IST).date()

    def at(self, hhmm, day=None):
        h, m = map(int, hhmm.split(":"))
        return datetime.combine(day or self.day, time(h, m), tzinfo=svc.IST)

    def bars(self, *rows, start="10:30"):
        t = self.at(start)
        return [(t + timedelta(minutes=5 * i), *r) for i, r in enumerate(rows)]

    def test_target_first_is_profit_and_stop_first_is_loss(self):
        up = self.bars((100, 100.5, 99.8, 100.4), (100.4, 101.6, 100.2, 101.2))
        self.assertEqual(self.r.outcome("BUY", up, 1.0, 1.5), {"result": "profit", "entry": 100, "exit": 101.5, "how": "target", "pct": 1.5})
        down = self.bars((100, 100.2, 98.9, 99.0))
        self.assertEqual(self.r.outcome("BUY", down, 1.0, 1.5)["how"], "stop loss")
        self.assertEqual(self.r.outcome("SELL", down, 1.0, 0.5)["result"], "profit")
        self.assertEqual(self.r.outcome("SELL", up, 0.5, 1.0)["result"], "loss")

    def test_one_candle_through_both_counts_as_loss(self):
        wide = self.bars((100, 102, 98, 101))
        self.assertEqual(self.r.outcome("BUY", wide, 1.0, 1.5)["result"], "loss")

    def test_square_off_by_the_side_of_the_price(self):
        drift = self.bars((100, 100.3, 99.7, 100.1), (100.1, 100.4, 99.9, 100.3))
        out = self.r.outcome("BUY", drift, 1.0, 1.5)
        self.assertEqual((out["result"], out["how"], out["exit"]), ("profit", "square-off", 100.3))
        self.assertEqual(self.r.outcome("SELL", drift, 1.0, 1.5)["result"], "loss")
        self.assertEqual(self.r.outcome("BUY", self.bars((100, 100.2, 99.9, 100)), 1, 1.5)["result"], "flat")
        self.assertIsNone(self.r.outcome("BUY", [], 1, 1.5))

    def test_only_candles_after_the_list_and_before_15_20(self):
        candles = [(self.at(t), 1, 1, 1, 1) for t in ("10:20", "10:25", "10:30", "15:15", "15:20", "15:25")]
        kept = self.r.after(candles, self.at("10:24"))
        self.assertEqual([c[0].strftime("%H:%M") for c in kept], ["10:25", "10:30", "15:15"])

    def save_list(self, hhmm, *recs, day=None, source=None):
        from .models import ClaudeOrderList
        made = self.at(hhmm, day)
        orders = [{"id": f"{made:%H%M}-{code}-{side}", "code": code, "side": side, "stop_pct": 1.0, "target_pct": 1.5}
                  for code, side in recs]
        ClaudeOrderList.objects.create(generated=made, session=made.date(), count=len(orders),
                                       payload={"orders": orders, **({"source": source} if source else {})})

    def candles(self, code, day):
        from . import angel
        if code == "BUSY.NS":
            raise angel.AngelError("Angel One is limiting requests for a moment - trying again.")
        if code == "GONE.NS":
            raise angel.AngelError("GONE is not an NSE equity on Angel One.")
        rise = [(self.at("09:15", day) + timedelta(minutes=5 * i), 100 + i * .2, 100.3 + i * .2, 99.9 + i * .2, 100.2 + i * .2) for i in range(74)]
        return rise

    def test_update_scores_finished_days_and_keeps_busy_ones_for_later(self):
        self.save_list("10:24", ("TST.NS", "BUY"), ("TST.NS", "SELL"), ("BUSY.NS", "BUY"), ("GONE.NS", "BUY"))
        self.save_list("11:00", ("TST.NS", "BUY"), day=self.day + timedelta(days=1))           # that day isn't over yet
        now = self.at("12:00", self.day + timedelta(days=1))
        with mock.patch.object(self.r._time, "sleep"):
            done = self.r.update(now, candles=self.candles)
        self.assertEqual(done, {"scored": 3, "kept_for_later": 1})
        scored = self.r.load()
        self.assertEqual(scored["1024-TST.NS-BUY"]["result"], "profit")
        self.assertEqual(scored["1024-TST.NS-SELL"]["result"], "loss")
        self.assertIsNone(scored["1024-GONE.NS-BUY"])
        self.assertNotIn("1024-BUSY.NS-BUY", scored)
        self.assertNotIn("1100-TST.NS-BUY", scored)

    def test_records_count_each_stock_side_and_day_once(self):
        self.save_list("10:24", ("TST.NS", "BUY"), ("TST.NS", "SELL"))
        self.save_list("13:00", ("TST.NS", "BUY"))                                           # the same pick again: not counted
        self.save_list("10:00", ("TST.NS", "BUY"), day=self.day + timedelta(days=1))
        self.r._save({"1024-TST.NS-BUY": {"result": "profit"}, "1024-TST.NS-SELL": {"result": "loss"},
                      "1300-TST.NS-BUY": {"result": "loss"}, "1000-TST.NS-BUY": {"result": "profit"}})
        self.assertEqual(self.r.records()["TST.NS"], {"profit": 2, "loss": 1, "flat": 0, "from": "2026-11-05", "to": "2026-11-06"})

    def test_state_carries_the_record(self):
        self.save_list("10:24", ("TST", "BUY"))
        self.r._save({"1024-TST-BUY": {"result": "profit"}})
        from . import claude_orders
        with mock.patch.object(claude_orders, "load_orders", return_value={"orders": [{"id": "x", "code": "TST", "side": "BUY", "stop_pct": 1.0, "target_pct": 1.5, "stop": 99.0, "target": 101.5}],
                                                                           "session": None, "generated": None}), \
             mock.patch("paper_trading.surveillance.nse_lists", return_value={}):
            st = self.client.get(reverse("paper_trading:claude_orders_state")).json()
        self.assertEqual(st["orders"][0]["record"]["profit"], 1)

    PAGES = {"claude_orders_state": "Signal board", "claude_orders2_state": "Signal board 2.0",
             "claude_orders_chat_state": "Bull vs Bear debate (Judge agent)", "claude_orders_agents_state": "Claude Agent Orders"}

    def save_every_page(self):
        """TST.NS on one day: page 1 bought it twice (the repeat doesn't count) and shorted it, 2.0 bought it later, the
        debate shorted it; the agents never listed it."""
        res = lambda kind, pct: {"result": kind, "pct": pct, "entry": 100.0, "exit": 100.0 + pct, "how": "target",
                                 "reverse": {"result": "loss" if kind == "profit" else "profit", "pct": -pct}}
        self.save_list("10:00", ("TST.NS", "BUY"), source="Signal board")
        self.save_list("10:05", ("TST.NS", "BUY"), source="Signal board 2.0")
        self.save_list("10:10", ("TST.NS", "SELL"), source="Bull vs Bear debate (Judge agent)")
        self.save_list("10:30", ("TST.NS", "BUY"), ("TST.NS", "SELL"), source="Signal board")
        self.r._save({"1000-TST.NS-BUY": res("profit", 1.5), "1005-TST.NS-BUY": res("loss", -1.0), "1010-TST.NS-SELL": res("loss", -0.5),
                      "1030-TST.NS-BUY": res("loss", -1.0), "1030-TST.NS-SELL": res("profit", 0.8)})

    def test_records_of_one_page_count_only_its_own_lists(self):
        self.save_every_page()
        counts = lambda source: {c: (r["profit"], r["loss"]) for c, r in self.r.records(source).items()}
        self.assertEqual(counts("claude"), {"TST.NS": (2, 0)})              # its 10:30 SELL counts, though the debate had it first
        self.assertEqual(counts("claude2"), {"TST.NS": (0, 1)})             # its own first list, not page 1's earlier one
        self.assertEqual(counts("agent"), {"TST.NS": (0, 1)})
        self.assertEqual((counts("agent2"), counts("other")), ({}, {}))
        self.assertEqual(counts(None), {"TST.NS": (1, 1)})                  # every page together, for the agents' research

    def test_each_page_shows_its_own_counts(self):
        from . import claude_orders
        self.save_every_page()
        seen = {}
        for url, source in self.PAGES.items():
            order = {"id": "x", "code": "TST.NS", "side": "BUY", "stop_pct": 1.0, "target_pct": 1.5, "stop": 99.0, "target": 101.5, "reasons": []}
            with mock.patch.object(claude_orders, "load_orders", return_value={"orders": [order], "session": svc.today_ist().isoformat(),
                                                                               "generated": None, "source": source}), \
                 mock.patch("paper_trading.surveillance.nse_lists", return_value={}):
                st = self.client.get(reverse(f"paper_trading:{url}")).json()
            r = st["orders"][0]["record"]
            seen[st["record_page"]] = r and (r["profit"], r["loss"])
            if url == "claude_orders2_state":                               # 2.0's buy that lost: shorted it would have paid
                both = st["orders"][0]["both_ways"]
                self.assertEqual((both["BUY"]["n"], both["BUY"]["loss"], both["SELL"]["n"], both["SELL"]["profit"]), (1, 1, 1, 1))
                self.assertEqual((st["learn"]["own_trades"], st["learn"]["trades"]), (1, 2))
                self.assertEqual({(v["version"], v["side"]): v["n"] for v in st["learn"]["versions"] if not v["side"].startswith("rev")},
                                 {("Claude Orders", "BUY"): 1, ("Claude Orders", "SELL"): 1, ("Claude Orders 2.0", "BUY"): 1, ("Debate", "SELL"): 1})
        self.assertEqual(seen, {"Claude Orders": (2, 0), "Claude Orders 2.0": (0, 1), "Claude Debate Orders": (0, 1), "Claude Agent Orders": None})

    def test_history_counts_each_stock_for_every_page_or_one(self):
        self.save_every_page()
        url, day = reverse("paper_trading:claude_orders_history"), {"range": "custom", "from": "2026-11-01", "to": "2026-11-30", "day": "2026-11-05"}
        r = self.client.get(url, day)
        past = r.context["day_trades"][0]["past"]
        self.assertEqual((past["profit"], past["loss"], past["n"], past["avg"]), (2, 2, 4, 0.2))
        self.assertEqual([(p["page"], p["profit"], p["loss"]) for p in past["pages"]],
                         [("Claude Order", 2, 0), ("Claude Order 2.0", 0, 1), ("Agent", 0, 1)])
        self.assertContains(r, "✔ 2 profit")
        self.assertContains(r, "Claude Order: 2 profit, 0 loss · Claude Order 2.0: 0 profit, 1 loss")
        for source, want in (("claude", (2, 0)), ("claude2", (0, 1)), ("agent", (0, 1))):
            ctx = self.client.get(url, {**day, "source": source}).context
            for past in (ctx["day_trades"][0]["past"], ctx["lists"][0]["orders"][0]["past"]):
                self.assertEqual((past["profit"], past["loss"]), want, source)
            own = self.r.records(source)["TST.NS"]
            self.assertEqual((own["profit"], own["loss"]), want)            # the same counts as on that page

    def test_a_share_dearer_than_one_order_still_counts(self):
        self.save_list("10:00", ("MRF.NS", "SELL"), source="Signal board")
        self.r._save({"1000-MRF.NS-SELL": {"result": "loss", "pct": -0.7, "entry": 130000.0, "exit": 130910.0, "how": "stop loss"}})
        r = self.client.get(reverse("paper_trading:claude_orders_history"),
                            {"range": "custom", "from": "2026-11-01", "to": "2026-11-30", "day": "2026-11-05"})
        t = r.context["day_trades"][0]
        self.assertEqual((t["status"], t["past"]["loss"], r.context["total"]["trades"]), ("no data", 1, 0))
        self.assertContains(r, "One share costs more than ₹1,00,000")
        self.assertEqual(self.r.records("claude")["MRF.NS"]["loss"], 1)


class ClaudeLearnTests(TestCase):
    """Claude Orders 2.0 learning from history (claude_learn.py): picks replayed both ways, the walk-forward test."""

    setUp, at, bars, save_list, candles = (ClaudeRecordTests.setUp, ClaudeRecordTests.at, ClaudeRecordTests.bars,
                                           ClaudeRecordTests.save_list, ClaudeRecordTests.candles)

    def test_reverse_is_the_other_side_with_levels_swapped(self):
        up = self.bars((100, 100.5, 99.8, 100.4), (100.4, 101.6, 100.2, 101.2))
        res = self.r.score({"side": "BUY", "stop_pct": 1.0, "target_pct": 1.5}, up)
        self.assertEqual((res["result"], res["how"]), ("profit", "target"))
        self.assertEqual(res["reverse"], self.r.outcome("SELL", up, 1.5, 1.0))
        self.assertEqual((res["reverse"]["result"], res["reverse"]["how"]), ("loss", "stop loss"))

    def test_update_replays_old_scores_again_for_the_reverse(self):
        self.save_list("10:24", ("TST.NS", "BUY"))
        self.r._save({"1024-TST.NS-BUY": {"result": "loss", "pct": -1.0}})                 # scored before the reverse
        with mock.patch.object(self.r._time, "sleep"):
            self.assertEqual(self.r.update(self.at("16:00"), candles=self.candles)["scored"], 1)
        res = self.r.load()["1024-TST.NS-BUY"]
        self.assertEqual((res["result"], res["reverse"]["result"]), ("profit", "loss"))
        with mock.patch.object(self.r._time, "sleep"):
            self.assertEqual(self.r.update(self.at("16:00"), candles=self.candles)["scored"], 0)

    def test_stock_record_both_ways(self):
        from . import claude_learn as L
        day = self.day
        data = [{"day": day, "code": "A", "side": "BUY", "version": "2.0", "signals": [],
                 "as": {"pct": 1.0}, "rev": {"pct": -0.5}},
                {"day": day, "code": "A", "side": "SELL", "version": "2.0", "signals": [],             # same day, already counted
                 "as": {"pct": 0.5}, "rev": {"pct": -1.0}},
                {"day": day + timedelta(days=1), "code": "A", "side": "SELL", "version": "1", "signals": [],
                 "as": {"pct": 0.8}, "rev": None}]
        t = L.stocks(data)["A"]
        self.assertEqual((t["BUY"]["n"], t["BUY"]["profit"], t["BUY"]["loss"]), (1, 1, 0))
        self.assertEqual((t["SELL"]["n"], t["SELL"]["profit"], t["SELL"]["loss"], t["SELL"]["avg"]), (2, 1, 1, 0.15))

    def days_of(self, n, good=1.0, bad=-1.0):
        """n days, each with four BUYs on a signal that paid and four on one that lost."""
        out = []
        for i in range(n):
            d = self.day + timedelta(days=i)
            out += [{"day": d, "code": f"G{j}", "side": "BUY", "version": "2.0", "signals": ["Good"], "as": {"pct": good}, "rev": None} for j in range(4)]
            out += [{"day": d, "code": f"B{j}", "side": "BUY", "version": "2.0", "signals": ["Bad"], "as": {"pct": bad}, "rev": None} for j in range(4)]
        return out

    def test_walk_forward_switches_on_only_after_enough_days_ahead(self):
        from . import claude_learn as L
        long = L.walk_forward(self.days_of(12))
        self.assertEqual((long["days"], long["all"]["avg"], long["kept"]["avg"], long["kept"]["n"], long["on"]), (10, 0.0, 1.0, 40, True))
        short = L.walk_forward(self.days_of(6))
        self.assertEqual((short["days"], short["kept"]["avg"], short["on"]), (4, 1.0, False))
        same = L.walk_forward(self.days_of(12, good=0.2, bad=0.2))                       # nothing to tell apart
        self.assertFalse(same["on"])

    def test_learns_only_from_earlier_days(self):
        from . import claude_learn as L
        flip = self.days_of(3) + self.days_of(1, good=-1.0, bad=1.0)
        for r in flip[-8:]:
            r["day"] = self.day + timedelta(days=3)
        t = L.walk_forward(flip)
        self.assertEqual(t["per_day"][-1]["kept"]["avg"], -1.0)          # day 4 judged on days 1-3, where Good paid

    def summ(self, on):
        from . import claude_learn as L
        data = self.days_of(12)
        test = L.walk_forward(data)
        test["on"] = on
        return {"stats": L.fit(data), "test": test, "stocks": {}}

    def order(self, code, side, signal):
        return {"id": f"v2-{code}", "code": code, "side": side, "reasons": [{"signal": signal, "detail": ""}]}

    def test_apply_drops_picks_rated_below_zero_only_when_the_test_is_on(self):
        from . import claude_learn as L
        orders = lambda: [self.order("X", "BUY", "Bad"), self.order("Y", "BUY", "Good"), self.order("Z", "SELL", "Good")]
        with mock.patch.object(L, "summary", return_value=self.summ(False)):
            kept, dropped, note = L.apply(orders())
        self.assertEqual(([o["code"] for o in kept], dropped), (["X", "Y", "Z"], 0))
        self.assertIn("drops none", note)
        self.assertLess(kept[0]["history"]["expect"], 0)
        self.assertGreater(kept[1]["history"]["expect"], 0)
        with mock.patch.object(L, "summary", return_value=self.summ(True)):
            kept, dropped, note = L.apply(orders())
        self.assertEqual(([o["code"] for o in kept], dropped), (["Y"], 2))           # Z: no SELL history, rated 0
        self.assertIn("dropped 2", note)

    def test_v2_state_carries_the_history(self):
        self.save_list("10:24", ("TST", "BUY"))
        self.r._save({"1024-TST-BUY": {"result": "profit", "pct": 1.2, "reverse": {"result": "loss", "pct": -1.0}}})
        from . import claude_orders
        order = {"id": "v2-x", "code": "TST", "side": "SELL", "stop_pct": 1.0, "target_pct": 1.5, "stop": 101.0, "target": 98.5, "reasons": []}
        with mock.patch.object(claude_orders, "load_orders", return_value={"orders": [order], "session": None, "generated": None}), \
             mock.patch("paper_trading.surveillance.nse_lists", return_value={}):
            st = self.client.get(reverse("paper_trading:claude_orders2_state")).json()
        o = st["orders"][0]
        self.assertEqual((o["both_ways"]["BUY"]["profit"], o["both_ways"]["SELL"]["loss"]), (1, 1))
        self.assertIn("expect", o["history"])
        self.assertEqual((st["learn"]["trades"], st["learn"]["test"]["days"]), (1, 0))
        self.assertNotIn("stats", st["learn"])

    def test_state_carries_the_stock_indices(self):
        from . import claude_orders
        order = {"id": "x", "code": "HDFCBANK.NS", "side": "SELL", "stop_pct": 1.0, "target_pct": 1.5, "stop": 101.0, "target": 98.5, "reasons": []}
        lists = {"as_of": "2026-11-14T08:00:00+05:30", "members": {"NIFTY 50": ["HDFCBANK"], "NIFTY BANK": ["HDFCBANK"]}, "failed": []}
        with mock.patch.object(claude_orders, "load_orders", return_value={"orders": [order], "session": None, "generated": None}), \
             mock.patch("paper_trading.surveillance.nse_lists", return_value={}), \
             mock.patch("market.index_membership.constituents", return_value=lists):
            st = self.client.get(reverse("paper_trading:claude_orders_state")).json()
        self.assertEqual(st["orders"][0]["indices"], [{"name": "NIFTY 50", "group": "broad"}, {"name": "NIFTY BANK", "group": "sector"}])
        with mock.patch.object(claude_orders, "load_orders", return_value={"orders": [order], "session": None, "generated": None}), \
             mock.patch("paper_trading.surveillance.nse_lists", return_value={}), \
             mock.patch("market.index_membership.constituents", side_effect=OSError("offline")):
            st = self.client.get(reverse("paper_trading:claude_orders_state")).json()
        self.assertEqual(st["orders"][0]["indices"], [])


class ClaudeChatTests(BaseCase):
    """Claude Chat Orders: Claude builds the list in a chat; the page places it like the other Claude Orders pages."""

    def setUp(self):
        super().setUp()
        import tempfile
        from pathlib import Path
        from . import claude_chat
        self.chat = claude_chat
        d = Path(tempfile.mkdtemp())
        for name, path in (("ORDERS_FILE", d / "claude_orders_chat.json"), ("CHAT_FILE", d / "claude_chat.json")):
            p = mock.patch.object(claude_chat, name, path)
            p.start()
            self.addCleanup(p.stop)
        for target, kw in (("paper_trading.surveillance.nse_lists", {"return_value": {}}),
                           ("paper_trading.claude_chat.tools.get_live_quote", {"return_value": {"ltp": 100.0}}),
                           ("market.index_membership.constituents", {"side_effect": OSError("offline")})):
            p = mock.patch(target, **kw)
            p.start()
            self.addCleanup(p.stop)
        svc.add_to_wallet(svc.get_account(2), "100000")

    def order(self, **over):
        return {"company_code": "TST", "side": "BUY", "conviction": "Medium", "stop_loss": 99.0, "target": 101.5,
                "reasons": [{"signal": "VWAP", "detail": "holding above VWAP 99.6"}], **over}

    def sync(self):
        """Run the background answer in this thread."""
        class Now:
            def __init__(self, target, args, **kw):
                self.go = lambda: target(*args)

            def start(self):
                self.go()
        return mock.patch.object(self.chat.threading, "Thread", Now)

    def test_a_published_list_is_checked_against_the_live_price(self):
        n, errors = self.chat.publish({"summary": "x", "orders": [self.order(stop_loss=100.5)]})
        self.assertEqual(n, 0)
        self.assertIn("a BUY needs stop_loss < price (100.0) < target", errors[0])
        n, errors = self.chat.publish({"summary": "x", "orders": [self.order(stop_loss=90.0)]})
        self.assertIn("keep the stop", errors[0])                       # 10% is no intraday stop
        n, errors = self.chat.publish({"summary": "x", "orders": [self.order(), self.order()]})
        self.assertIn("listed twice", errors[0])
        self.assertFalse(self.chat.ORDERS_FILE.exists())

    def test_a_good_list_is_saved_in_the_claude_orders_format(self):
        n, errors = self.chat.publish({"summary": "Two ideas", "orders": [
            self.order(), self.order(company_code="OTH", side="SELL", stop_loss=100.8, target=98.8)]})
        self.assertEqual((n, errors), (2, []))
        data = self.chat.claude_orders.load_orders(self.chat.ORDERS_FILE)
        self.assertEqual(data["session"], svc.today_ist().isoformat())
        self.assertEqual(data["counts"], {"BUY": 1, "SELL": 1})
        buy = next(o for o in data["orders"] if o["side"] == "BUY")
        self.assertTrue(buy["id"].startswith("chat-") and buy["id"].endswith("-TST-BUY"))
        self.assertEqual((buy["price_at"], buy["stop_pct"], buy["target_pct"], buy["product"]), (100.0, 1.0, 1.5, "INTRADAY"))
        # "add" keeps the rest of today's list, replacing the same stock and side
        self.chat.publish({"summary": "more", "mode": "add", "orders": [self.order(target=102.0)]})
        data = self.chat.claude_orders.load_orders(self.chat.ORDERS_FILE)
        self.assertEqual(sorted((o["code"], o["target"]) for o in data["orders"]), [("OTH", 98.8), ("TST", 102.0)])

    def test_placing_from_the_chat_list(self):
        self.chat.publish({"summary": "x", "orders": [self.order()]})
        rec = self.chat.claude_orders.load_orders(self.chat.ORDERS_FILE)["orders"][0]
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(1, close=100.2)):
            r = self.post(reverse("paper_trading:claude_orders_chat_place"), {"id": rec["id"], "quantity": 5})
        self.assertEqual(r.status_code, 200, r.content)
        o = PaperOrder.objects.get()
        self.assertEqual((o.account.owner_key, o.side, o.quantity, o.reason), ("book:2", "BUY", 5, "claude"))

    def test_page_and_menu(self):
        page = self.client.get(reverse("paper_trading:claude_orders_chat"))
        self.assertContains(page, "<title>Claude Chat Orders</title>")
        self.assertContains(page, reverse("paper_trading:claude_orders_chat_send"))
        self.assertNotContains(page, 'id="refreshBtn"')
        html = page.content.decode()
        self.assertIn('class="active"><b>Claude Chat Orders', html)
        self.assertNotIn('class="active"><b>Claude Orders<', html)
        st = self.client.get(reverse("paper_trading:claude_orders_chat_state")).json()
        self.assertEqual((st["orders"], st["chat"]["messages"], st["chat"]["job"]["running"]), ([], [], False))

    def test_a_message_gets_claudes_answer(self):
        with self.sync(), mock.patch.object(self.chat.agent, "has_credentials", return_value=True), \
             mock.patch.object(self.chat, "converse", return_value=("Published 2 SELL ideas.", 2)) as conv:
            r = self.post(reverse("paper_trading:claude_orders_chat_send"), {"message": "2 shorts please"})
        self.assertEqual(r.status_code, 202, r.content)
        sent = conv.call_args[0][1]
        self.assertEqual(sent[-1]["role"], "user")
        self.assertIn("2 shorts please", sent[-1]["content"])
        self.assertIn("no order list for today", sent[-1]["content"])
        msgs = self.chat.load_chat()["messages"]
        self.assertEqual([(m["role"], m["text"]) for m in msgs], [("user", "2 shorts please"), ("assistant", "Published 2 SELL ideas.")])
        self.assertEqual(msgs[1]["published"], 2)
        # the next message carries the conversation so far
        with self.sync(), mock.patch.object(self.chat.agent, "has_credentials", return_value=True), \
             mock.patch.object(self.chat, "converse", return_value=("ok", 0)) as conv:
            self.post(reverse("paper_trading:claude_orders_chat_send"), {"message": "now longs"})
        self.assertEqual([m["role"] for m in conv.call_args[0][1]], ["user", "assistant", "user"])

    def test_no_api_key_is_reported_in_the_chat(self):
        with self.sync(), mock.patch.object(self.chat.agent, "has_credentials", return_value=False):
            self.post(reverse("paper_trading:claude_orders_chat_send"), {"message": "hi"})
        last = self.chat.load_chat()["messages"][-1]
        self.assertEqual(last["role"], "error")
        self.assertIn("ANTHROPIC_API_KEY", last["text"])
        self.assertFalse(self.chat.chat_state()["job"]["running"])

    def test_empty_message_busy_and_clear(self):
        self.assertEqual(self.post(reverse("paper_trading:claude_orders_chat_send"), {"message": " "}).status_code, 400)
        self.chat._job["running"] = True
        try:
            self.assertEqual(self.post(reverse("paper_trading:claude_orders_chat_send"), {"message": "x"}).status_code, 409)
            self.assertEqual(self.client.post(reverse("paper_trading:claude_orders_chat_clear")).status_code, 409)
        finally:
            self.chat._job["running"] = False
        self.chat._add_message("user", "hello")
        r = self.client.post(reverse("paper_trading:claude_orders_chat_clear"))
        self.assertEqual(r.json()["chat"]["messages"], [])


class ClaudeDebateTests(BaseCase):
    """Claude Debate Orders: a Bull and a Bear agent argue over the Live page's stocks, a Judge agent publishes the orders."""

    def setUp(self):
        super().setUp()
        import tempfile
        import types
        from pathlib import Path
        from . import claude_chat, claude_debate
        self.deb, self.chat, self.ns = claude_debate, claude_chat, types.SimpleNamespace
        d = Path(tempfile.mkdtemp())
        for mod, name, path in ((claude_chat, "ORDERS_FILE", d / "claude_orders_chat.json"), (claude_chat, "CHAT_FILE", d / "claude_chat.json"),
                                (claude_debate, "DEBATE_FILE", d / "claude_debate.json")):
            p = mock.patch.object(mod, name, path)
            p.start()
            self.addCleanup(p.stop)
        self.sent = []                                           # (system, messages, tool names) of every model call
        self.script = {claude_debate.BULL: [], claude_debate.BEAR: [], claude_debate.JUDGE: []}
        test = self

        class Stream:
            def __init__(self, **kw):
                test.sent.append((kw["system"], json.loads(json.dumps(kw["messages"], default=lambda o: vars(o))),
                                  [t["name"] for t in kw["tools"]]))
                self.reply = test.script[kw["system"]].pop(0)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def __iter__(self):
                return iter(())

            def get_final_message(self):
                usage = test.ns(input_tokens=1000, output_tokens=500, cache_creation_input_tokens=0, cache_read_input_tokens=0)
                return test.ns(content=self.reply, stop_reason="tool_use" if any(b.type == "tool_use" for b in self.reply) else "end_turn",
                               usage=usage, model="claude-opus-5-5")

        client = self.ns(beta=self.ns(messages=self.ns(stream=lambda **kw: Stream(**kw))))

        class Day:
            def __init__(self):
                self.now = datetime.now(svc.IST).replace(microsecond=0)
                self.codes = ["TST", "OTH"]
                self.why = {"TST": ["Live: top gainer +2.10%"], "OTH": ["Live: top loser -1.80%"]}
                self.info = {c.code: c for c in Company.objects.all()}
                self.summary = "Read for Tuesday, Morning session."

            def table(self):
                return "TST |  | top gainer +2.10%\nOTH |  | top loser -1.80%"

            def signal_board(self, company_code):
                return {"code": company_code, "board_decision": "WATCH", "signals": []}

            def backdrop(self):
                return {}

            live_page = backdrop

        class Now:                                               # the two sides one after the other, in this thread
            def __init__(self, target, args=(), **kw):
                self.go = lambda: target(*args)

            def start(self):
                self.go()

            def join(self):
                pass

        for target, name, kw in ((claude_debate.agent, "_client", {"return_value": client}),
                                 (claude_debate.agent, "has_credentials", {"return_value": True}),
                                 (claude_debate, "Day", {"new": Day}),
                                 (claude_debate.threading, "Thread", {"new": Now})):
            p = mock.patch.object(target, name, **kw)
            p.start()
            self.addCleanup(p.stop)
        for target, kw in (("paper_trading.surveillance.nse_lists", {"return_value": {}}),
                           ("paper_trading.claude_chat.tools.get_live_quote", {"return_value": {"ltp": 100.0}}),
                           ("market.index_membership.constituents", {"side_effect": OSError("offline")})):
            p = mock.patch(target, **kw)
            p.start()
            self.addCleanup(p.stop)

    def use(self, name, **inp):
        self.uses = getattr(self, "uses", 0) + 1
        return self.ns(type="tool_use", id=f"tu{self.uses}", name=name, input=inp)

    def case(self, code, stop, target):
        return {"company_code": code, "thesis": f"{code} thesis", "evidence": ["above VWAP 99.6", "PDH 99.8 broken"],
                "stop_loss": stop, "target": target, "confidence": 7}

    def full_script(self):
        B, R, J = self.deb.BULL, self.deb.BEAR, self.deb.JUDGE
        self.script[B] += [
            [self.use("get_signal_board", company_code="TST")],
            [self.use("submit_cases", cases=[self.case("TST", 99.0, 102.0)])],
            [self.use("submit_rebuttals", rebuttals=[{"company_code": "OTH", "position": "weaken", "argument": "OTH short is late",
                                                     "key_risk": "bounce from 99"}])],
            [self.use("submit_defence", replies=[{"company_code": "TST", "stance": "stand", "reply": "VWAP still holds"}])]]
        self.script[R] += [
            [self.use("submit_cases", cases=[self.case("OTH", 101.0, 98.0)])],
            [self.use("submit_rebuttals", rebuttals=[{"company_code": "TST", "position": "reject", "argument": "TST is stretched",
                                                     "key_risk": "gap fill"}])],
            [self.use("submit_defence", replies=[{"company_code": "OTH", "stance": "withdraw", "reply": "the Bull is right"}])]]
        self.script[J] += [[self.use("submit_verdicts", summary="Bull took TST; OTH dropped.", verdicts=[
            {"company_code": "TST", "decision": "BUY", "winner": "bull", "conviction": "Medium", "stop_loss": 99.0, "target": 102.0,
             "reasoning": "The VWAP point survived.", "reasons": [{"signal": "VWAP", "detail": "holding above 99.6"}]},
            {"company_code": "OTH", "decision": "NO_TRADE", "winner": "none", "conviction": "Low", "stop_loss": None, "target": None,
             "reasoning": "The Bear withdrew.", "reasons": []}])]]

    def test_a_debate_runs_four_rounds_and_publishes_the_judges_orders(self):
        self.full_script()
        r = self.post(reverse("paper_trading:claude_orders_debate_start"), {"count": 3, "focus": "next hour only"})
        self.assertEqual(r.status_code, 202, r.content)
        self.assertIsNone(self.deb._job["error"])
        rec = self.deb.load_debate()
        self.assertEqual((rec["published"], rec["count"], rec["focus"], rec["live_count"]), (1, 3, "next hour only", 2))
        by = {s["code"]: s for s in rec["stocks"]}
        self.assertEqual(by["TST"]["bull_case"]["side"], "BUY")
        self.assertEqual((by["TST"]["bear_attack"]["position"], by["TST"]["bull_defence"]["stance"]), ("reject", "stand"))
        self.assertEqual((by["OTH"]["bull_attack"]["position"], by["OTH"]["bear_defence"]["stance"]), ("weaken", "withdraw"))
        self.assertEqual((by["TST"]["verdict"]["decision"], by["OTH"]["verdict"]["decision"]), ("BUY", "NO_TRADE"))
        self.assertEqual(sorted(rec["agents"]), ["Bear", "Bull", "Judge"])
        self.assertEqual(rec["agents"]["Bull"]["data_calls"], 1)
        # the order is on the Claude Chat Orders list, in the Claude Orders format
        data = self.chat.claude_orders.load_orders(self.chat.ORDERS_FILE)
        self.assertEqual(data["source"], self.deb.SOURCE)
        o, = data["orders"]
        self.assertEqual((o["code"], o["side"], o["stop"], o["target"], o["conviction"]), ("TST", "BUY", 99.0, 102.0, "Medium"))
        self.assertEqual(o["reasons"][0], {"signal": "Judge: Bull won the debate", "detail": "The VWAP point survived."})
        self.assertEqual(self.chat.load_chat()["messages"][-1]["published"], 1)
        # every agent had the product's tools; each round's task carried the other side's words
        system, messages, names = self.sent[0]
        for name in ("web_search", "get_signal_board", "get_live_quote", "get_market_backdrop", "get_claude_orders", "submit_cases"):
            self.assertIn(name, names)
        first = messages[0]["content"][-1]["text"]
        self.assertIn("TST |  | top gainer", first)
        self.assertIn("next hour only", first)
        bull = [m for s, m, _ in self.sent if s == self.deb.BULL][-1]
        rounds = [m["content"] for m in bull if m["role"] == "user"]
        self.assertEqual(rounds[2][0]["content"], "Recorded.")                 # the accepted cases, then round 2's task
        self.assertIn("OTH thesis", rounds[2][-1]["text"])
        self.assertIn("TST is stretched", rounds[3][-1]["text"])
        judge = [m for s, m, _ in self.sent if s == self.deb.JUDGE][0][0]["content"][-1]["text"]
        for words in ("TST thesis", "BEAR ATTACK: REJECT. TST is stretched", "BULL DEFENCE: STAND. VWAP still holds", "BEAR DEFENCE: WITHDRAW"):
            self.assertIn(words, judge)
        # and the page shows it
        st = self.client.get(reverse("paper_trading:claude_orders_debate_state")).json()
        self.assertEqual((st["job"]["running"], st["in_progress"], st["debate"]["published"]), (False, False, 1))

    def test_answers_that_fail_the_checks_go_back_to_the_agent(self):
        self.full_script()
        B, J = self.deb.BULL, self.deb.JUDGE
        self.script[B].insert(1, [self.use("submit_cases", cases=[self.case("NOPE", 99.0, 102.0), self.case("TST", 102.0, 99.0)])])
        good = self.script[J][0][0].input
        self.script[J].insert(0, [self.use("submit_verdicts", summary=good["summary"], verdicts=[
            {**good["verdicts"][0], "stop_loss": 100.5}, good["verdicts"][1]])])          # stop above the live price 100
        self.post(reverse("paper_trading:claude_orders_debate_start"), {"count": 3})
        self.assertIsNone(self.deb._job["error"])
        bull = [m for s, m, _ in self.sent if s == self.deb.BULL][2]
        back = bull[-1]["content"][0]
        self.assertTrue(back["is_error"])
        self.assertIn("a BUY needs stop_loss below target", back["content"])
        judge = [m for s, m, _ in self.sent if s == self.deb.JUDGE][1]
        self.assertIn("a BUY needs stop_loss < price (100.0) < target", judge[-1]["content"][0]["content"])
        self.assertEqual(self.deb.load_debate()["published"], 1)

    def test_no_cases_means_no_orders_and_the_old_list_stays(self):
        self.chat.publish({"summary": "earlier", "orders": [{"company_code": "OTH", "side": "SELL", "conviction": "Low", "stop_loss": 101.0,
                                                             "target": 98.5, "reasons": [{"signal": "x", "detail": "y"}]}]})
        self.script[self.deb.BULL].append([self.use("submit_cases", cases=[])])
        self.script[self.deb.BEAR].append([self.use("submit_cases", cases=[])])
        self.post(reverse("paper_trading:claude_orders_debate_start"), {})
        self.assertIsNone(self.deb._job["error"])
        rec = self.deb.load_debate()
        self.assertEqual((rec["stocks"], rec["published"]), ([], 0))
        self.assertIn("Neither side", rec["summary"])
        self.assertEqual(len(self.chat.claude_orders.load_orders(self.chat.ORDERS_FILE)["orders"]), 1)

    def test_the_checks(self):
        day = self.deb.Day()
        ok, errors = self.deb.check_cases({"cases": [self.case("TST", 99.0, 102.0)]}, "bull", 3, day)
        self.assertEqual((ok[0]["side"], errors), ("BUY", []))
        for data, side, words in (({"cases": [self.case("TST", 99.0, 102.0), self.case("TST", 99.0, 102.0)]}, "bull", "given twice"),
                                  ({"cases": [self.case("TST", 99.0, 102.0)]}, "bear", "a SELL needs target below stop_loss"),
                                  ({"cases": [self.case("TST", 99.0, 102.0), self.case("OTH", 99.0, 102.0)]}, "bull", "at most 1"),
                                  ({"cases": [{**self.case("TST", 99.0, 102.0), "evidence": ["one"]}]}, "bull", "two pieces of evidence")):
            ok, errors = self.deb.check_cases(data, side, 1 if "at most" in words else 3, day)
            self.assertIsNone(ok)
            self.assertIn(words, " ".join(errors))
        Company.objects.create(name="Third", code="THIRD")
        ok, errors = self.deb.check_cases({"cases": [self.case("THIRD", 99.0, 102.0)]}, "bull", 3, day)
        self.assertIn("not in the Live list", errors[0])
        rows, errors = self.deb.check_rebuttals({"rebuttals": [{"company_code": "TST", "position": "reject", "argument": "a", "key_risk": "b"}]},
                                                ["TST", "OTH"])
        self.assertIn("nothing for OTH", errors[0])
        v = {"company_code": "TST", "decision": "SELL", "winner": "bear", "conviction": "Higher", "stop_loss": None, "target": 98.0,
             "reasoning": "r", "reasons": [{"signal": "s", "detail": "d"}]}
        self.assertIn("needs stop_loss and target", self.deb.check_verdicts({"summary": "s", "verdicts": [v]}, ["TST"])[2][0])

    def test_page_menu_and_start_rules(self):
        page = self.client.get(reverse("paper_trading:claude_orders_debate"))
        self.assertContains(page, "<title>Claude Debate Orders</title>")
        self.assertContains(page, reverse("paper_trading:claude_orders_debate_start"))
        html = page.content.decode()
        self.assertIn('class="active"><b>Claude Debate Orders', html)
        self.assertNotIn('class="active"><b>Claude Orders<', html)
        self.assertNotIn('class="active"><b>Claude Chat Orders', html)
        st = self.client.get(reverse("paper_trading:claude_orders_debate_state")).json()
        self.assertEqual((st["debate"], st["job"]["running"], st["has_key"]), (None, False, True))
        url = reverse("paper_trading:claude_orders_debate_start")
        self.assertEqual(self.post(url, {"count": 20}).status_code, 400)
        self.assertEqual(self.post(url, {"count": 3, "focus": "x" * 700}).status_code, 400)
        self.deb._job["running"] = True
        try:
            self.assertEqual(self.post(url, {"count": 3}).status_code, 409)
        finally:
            self.deb._job["running"] = False
        with mock.patch.object(self.deb.agent, "has_credentials", return_value=False):
            self.post(url, {"count": 3})
        self.assertIn("ANTHROPIC_API_KEY", self.deb._job["error"])
        self.assertFalse(self.deb._job["running"])
        self.deb._job["error"] = None


class OpenMoveTests(TestCase):
    """paper_trading.open_moves: the usual move from the day open, and the stop / target it gives."""

    def setUp(self):
        from . import open_moves
        self.om = open_moves
        open_moves._cache.clear()
        self.c = Company.objects.create(name="Move Co", code="MOVE.NS")
        start = datetime(2026, 1, 1).date()
        # every day: open 100, high 101 (+1% from the open), low 99.5 (-0.5%), close 100.5
        for i in range(100):
            DailyData.objects.create(date=start + timedelta(days=i), company=self.c,
                                     open=D("100"), high=D("101"), low=D("99.5"), close=D("100.5"))
        # a split-like print and a broken row are left out
        DailyData.objects.create(date=start + timedelta(days=100), company=self.c,
                                 open=D("100"), high=D("150"), low=D("99"), close=D("140"))
        DailyData.objects.create(date=start + timedelta(days=101), company=self.c,
                                 open=D("100"), high=None, low=D("99"), close=D("100"))

    def test_profile_measures_from_the_open(self):
        p = self.om.profile(self.c)
        self.assertEqual(p["days"], 100)
        self.assertEqual(p["up"]["typical"], 1.0)
        self.assertEqual(p["down"]["typical"], 0.5)
        self.assertEqual(p["range"]["typical"], 1.5)
        self.assertEqual(p["share_of_days"]["up_1pct"], 1.0)
        self.assertEqual(p["share_of_days"]["up_1.5pct"], 0.0)
        self.assertEqual(p["share_of_days"]["closed_above_open"], 1.0)
        self.assertNotIn("_ups", self.om.public(p))

    def test_too_little_history(self):
        c = Company.objects.create(name="New Co", code="NEW.NS")
        self.assertIsNone(self.om.profile(c))
        self.assertIn("error", self.om.plan(c, "BUY", 100, 101, 99, 100))

    def test_buy_plan_levels(self):
        r = self.om.plan(self.c, "BUY", 100, 100.2, 99.9, 100.1)
        # stop: beyond the typical 0.5% down move (+0.1) = 99.4, 0.7% away -> raised to the 0.8% floor
        self.assertEqual(r["stop_pct"], 0.8)
        self.assertAlmostEqual(r["stop_loss"], 100.1 * 0.992, places=2)
        # target: the 1-day-in-4 up move from the open (1%)
        self.assertEqual(r["target"], 101.0)
        self.assertEqual(r["target_reached_share"], 1.0)
        self.assertEqual(r["verdict"], "THIN")            # 0.9% room for a 0.8% stop

    def test_sell_plan_capped_by_the_days_range(self):
        # up 1.2% from the open already: the usual 1.5% range from today's high (99.7) is nearer than the usual
        # 0.5% down move from the open (99.5), so it sets the target
        r = self.om.plan(self.c, "SELL", 100, 101.2, 99.9, 101.1)
        self.assertEqual(r["target"], 99.7)
        self.assertIn("range", r["target_basis"])
        self.assertLess(r["target"], r["price"])
        self.assertGreater(r["stop_loss"], r["price"])

    def test_no_room_once_the_usual_move_is_used(self):
        r = self.om.plan(self.c, "BUY", 100, 101.2, 99.9, 101.1)
        self.assertEqual(r["verdict"], "NO ROOM")
        self.assertIsNone(r["target"])


class AutoRefreshTests(TestCase):
    """paper_trading.auto_refresh: Claude Orders 1 and 2.0 every half hour, 09:30-14:00."""

    def setUp(self):
        from . import auto_refresh
        self.ar = auto_refresh
        self.ist = svc.IST

    def at(self, h, m, day=1):
        return datetime(2026, 12, day, h, m, tzinfo=self.ist)        # 1 Dec 2026 is a Tuesday

    def test_slots_every_half_hour_from_0930_to_1400(self):
        self.assertEqual([t.strftime("%H:%M") for t in self.ar.SLOTS],
                         ["09:30", "10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30", "14:00"])

    def test_due_slot(self):
        self.assertIsNone(self.ar.due_slot(self.at(9, 29), set()))
        self.assertEqual(self.ar.due_slot(self.at(9, 30), set()), self.at(9, 30))
        self.assertEqual(self.ar.due_slot(self.at(10, 12), set()), self.at(10, 0))      # caught up within 20 min
        self.assertIsNone(self.ar.due_slot(self.at(10, 25), set()))                      # too late for 10:00
        self.assertIsNone(self.ar.due_slot(self.at(10, 5), {self.at(10, 0)}))           # already run
        self.assertEqual(self.ar.due_slot(self.at(14, 10), set()), self.at(14, 0))
        self.assertIsNone(self.ar.due_slot(self.at(14, 30), set()))                      # nothing after 14:00
        self.assertIsNone(self.ar.due_slot(self.at(10, 0, day=5), set()))               # Saturday

    def test_run_slot_refreshes_both_boards_and_skips_one_already_made(self):
        from .models import ClaudeOrderList
        at = self.at(10, 0)
        ClaudeOrderList.objects.create(generated=at + timedelta(minutes=1), session=at.date(), count=0,
                                       payload={"source": "Signal board", "orders": []})
        b1, b2 = mock.Mock(), mock.Mock()
        for b in (b1, b2):
            b.progress.return_value = {"running": False, "step": "Done", "orders": 3}
            b.start_refresh.return_value = True
        with mock.patch.object(self.ar, "_boards", return_value=(("Signal board", b1, "f1"), ("Signal board 2.0", b2, "f2"))):
            self.ar.run_slot(at)
        b1.start_refresh.assert_not_called()                       # a 10:01 list already exists
        b2.start_refresh.assert_called_once_with("f2")
