"""Tests of Claude Agent Option Orders (paper_trading/agents/option_orders.py): the contracts for a view, both ways to
trade it, the vetoes, the recommendations in force, placing with Paper Trading 2's wallet, the API, the command and the
Stocks | Options tabs of every Claude Orders page."""
import io
import json
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import SimpleTestCase
from django.urls import reverse

from options import chain as ch
from options import greeks
from options import services as osvc
from options.models import MIS, OptionOrder, OptionPosition
from prediction.market_time import IST

from . import claude_chat, claude_debate, claude_orders, claude_orders2, claude_record
from . import services as svc
from .agents import claude as cl
from .agents import config, learning, option_orders, pipeline
from .agents import indexes as ix
from .models import ClaudeOrderList
from .tests import BaseCase
from .tests_agents import MARKET, NOW, TempDirMixin, answers, bundle, candles, stock_for_plan

EXP = date(2026, 12, 8)                                         # the Tuesday after NOW
SPOT = 25700.0
WALLS = {(25600, "PE"): 90000, (25800, "CE"): 80000}


class Frozen(datetime):
    """datetime with now() = NOW (Wednesday 11:00)."""

    @classmethod
    def now(cls, tz=None):
        return NOW


def chain(spot=SPOT, now=NOW, iv=13.0, oi=WALLS, exp=EXP, **over):
    """A NIFTY chain priced by Black-Scholes: strikes every 50, bid / ask 0.50 around the last price."""
    t, rows = greeks.years_to(ch.expiry_dt(exp), now), []
    for k in range(25300, 26101, 50):
        row = {"strike": float(k)}
        for kind in ("CE", "PE"):
            ltp = round(greeks.price(spot, k, t, iv, kind), 2)
            row[kind] = {"ltp": ltp, "bid": round(ltp - 0.5, 2), "ask": round(ltp + 0.5, 2), "bid_qty": 650, "ask_qty": 650,
                         "iv": iv, "oi": oi.get((k, kind), 1000 if oi else 0), "chg_oi": 50, "vol": 10, "chg": 0, "pchg": 0}
        rows.append(row)
    return {"symbol": "NIFTY", "expiry": exp.isoformat(), "spot": spot, "rows": rows, "timestamp": now.isoformat(),
            "fetched_at": now.isoformat(), "stale": False, **over}


def nse(**kw):
    """The option chain module, offline: two expiries, lot 65 and chain(**kw)."""
    return [mock.patch.object(ch, "expiries", return_value=[EXP, EXP + timedelta(days=7)]),
            mock.patch.object(ch, "lot_size", return_value=65),
            mock.patch.object(ch, "chain", side_effect=lambda s, e, max_age=3: chain(exp=e, **kw))]


def started(test, *patches):
    for p in patches:
        p.start()
        test.addCleanup(p.stop)


def account(**over):
    return {"capital": 1000000.0, "available": 1000000.0, "blocked_margin": 0.0, "realized_today": 0.0, "unrealized": 0.0,
            "day_pnl": 0.0, "positions": [], **over}


def position(strike, kind, quantity, exp=EXP):
    return {"symbol": "NIFTY", "expiry": exp.isoformat(), "strike": float(strike), "option_type": kind, "product": "MIS",
            "quantity": quantity, "lots": quantity / 65, "direction": option_orders._direction(kind, quantity)}


def nifty(regime="TRENDING_UP", event_risk="LOW", **levels):
    """NIFTY as the code agents leave it: a trending day with the VWAP 110 points below (a stop for an up view)."""
    s = stock_for_plan(SPOT, atr=60.0, **(levels or {"vwap": 25590.0}))
    s.update({"code": "NIFTY.IDX", "kind": "index", "symbol": "NIFTY", "name": "NIFTY 50", "sector": "Index", "debated": True,
              "final": None, "regime": {"regime": regime, "recommended_strategy": "trend-following"},
              "weighted": {"score": 30, "direction": "BULLISH"}, "option_menu": None,
              "gates": {"timing": {"allowed": True, "reason": ""}, "sanity": {"allowed": True, "issues": []}}})
    s["analysts"]["news"] = {"event_risk": event_risk}
    return s


def option_run(s=None, now=NOW):
    return {"id": now.strftime("%Y%m%d-%H%M%S") + "-opt", "mode": "options", "started": now.isoformat(), "status": "analysed",
            "finished": None, "stocks": [s or nifty()], "skipped": [], "market": {}, "option_recs": [], "claude": None}


def judged(decision="BUY", confidence=72, style="BUY"):
    """The four agents' answers as a chat writes them."""
    a = answers(["NIFTY.IDX"], [(decision, confidence)])
    a["judge"]["decisions"][0]["option_style"] = style
    return a


def finish(s=None, decision="BUY", confidence=72, style="BUY", **kw):
    ans, errors = cl.accept_all(judged(decision, confidence, style), ["NIFTY.IDX"], options=True)
    assert not errors, errors
    kw = {"save": False, "now": NOW, "oacct": account(), "index_price": lambda st: SPOT, **kw}
    return option_orders.finish(option_run(s), ans, by="test", **kw)


# ==========================================================================
class MenuTests(SimpleTestCase):
    def test_the_contracts_for_each_view(self):
        started(self, *nse())
        m = option_orders.menu("NIFTY", NOW)
        self.assertEqual((m["expiry"], m["lot_size"], m["spot"], m["atm"], m["atm_iv"]), ("2026-12-08", 65, SPOT, 25700.0, 13.0))
        con = lambda k: (k["strike"], k["option_type"])
        self.assertEqual((con(m["up"]["buy"]), con(m["up"]["sell"])), ((25700.0, "CE"), (25600.0, "PE")))
        self.assertEqual((con(m["down"]["buy"]), con(m["down"]["sell"])), ((25700.0, "PE"), (25800.0, "CE")))
        self.assertEqual(m["up"]["sell"]["why"], "the put open-interest wall, 2 strikes below the money")
        self.assertGreater(m["up"]["buy"]["delta"], 0.5)
        self.assertLess(m["up"]["sell"]["delta"], 0)

    def test_expiry_day_prices_come_from_the_premium_not_from_nses_iv(self):
        now = datetime(2026, 12, 8, 10, 1, tzinfo=IST)                            # NSE's IV of that morning explains no premium
        t = greeks.years_to(ch.expiry_dt(EXP), now)
        con = {"symbol": "NIFTY", "expiry": "2026-12-08", "strike": 25900.0, "option_type": "PE", "iv": 10.7}
        self.assertAlmostEqual(greeks.price(25985.65, 25900, t, greeks.implied_iv(25985.65, 25900, t, 20.65, "PE"), "PE"), 20.65, places=3)
        self.assertLess(greeks.price(25985.65, 25900, t, 10.7, "PE"), 5)
        self.assertLess(option_orders.standing_still(con, 25985.65, now, 20.65), 0.5)                      # it expires worthless at 15:30
        self.assertAlmostEqual(option_orders.premium_at(con, 25985.65, 25985.65, t, 20.65), 20.65, places=3)
        self.assertEqual(greeks.implied_iv(25985.65, 26100, t, 100.0, "PE"), None)                         # under the intrinsic value
        self.assertEqual(option_orders._iv({**con, "strike": 26100.0}, 25985.65, t, 100.0), 10.7)          # so NSE's

    def test_the_first_strike_beyond_the_money_without_open_interest(self):
        started(self, *nse(oi={}))
        m = option_orders.menu("NIFTY", NOW)
        self.assertEqual((m["up"]["sell"]["strike"], m["up"]["sell"]["why"]), (25650.0, "the first strike below the money"))
        self.assertEqual(m["down"]["sell"]["strike"], 25750.0)

    def test_a_wall_too_far_away_is_not_used(self):
        started(self, *nse(oi={(25300, "PE"): 900000, (25650, "PE"): 2000}))
        self.assertEqual(option_orders.menu("NIFTY", NOW)["up"]["sell"]["strike"], 25650.0)

    def test_the_next_expiry_on_expiry_afternoon_and_no_prices(self):
        started(self, *nse())
        at = lambda h: datetime(2026, 12, 8, h, 30, tzinfo=IST)
        self.assertEqual(option_orders._expiry("NIFTY", at(11)), EXP)
        self.assertEqual(option_orders._expiry("NIFTY", at(14)), EXP + timedelta(days=7))
        with mock.patch.object(ch, "chain", return_value={**chain(), "rows": []}):
            with self.assertRaisesRegex(ValueError, "no prices"):
                option_orders.menu("NIFTY", NOW)


# ==========================================================================
class RecommendationTests(SimpleTestCase):
    """finish(): the Judge's view -> the planner, both option trades, the Risk Manager and the Exposure agent."""

    def setUp(self):
        started(self, *nse())

    def test_both_ways_to_trade_a_view_with_a_clear_path(self):
        out = finish(style="SELL")
        self.assertEqual((out["status"], out["orders"], len(out["option_recs"])), ("decided", 0, 1))
        r = out["option_recs"][0]
        self.assertEqual((r["side"], r["view"], r["confidence"], r["conviction"], r["plan_valid"]), ("BUY", "up", 72, "Medium", True))
        self.assertEqual((r["stop"], r["target_1"]), (25584.0, 25932.0))         # just beyond the VWAP, then twice the risk
        sell, buy = r["trades"]                                                   # the Judge's pick comes first
        self.assertEqual((sell["style"], sell["preferred"], buy["style"], buy["preferred"]), ("SELL", True, "BUY", False))
        self.assertTrue(buy["approved"] and sell["approved"])
        k = chain()
        ce = next(x for x in k["rows"] if x["strike"] == 25700)["CE"]
        pe = next(x for x in k["rows"] if x["strike"] == 25600)["PE"]
        tick = option_orders._tick
        self.assertEqual((buy["entry"], sell["entry"]), (tick(ce["ask"]), tick(pe["bid"])))      # buy at the ask, sell at the bid
        self.assertTrue(buy["stop"] < buy["entry"] < buy["target"])
        self.assertTrue(sell["target"] < sell["entry"] < sell["stop"])
        self.assertEqual((buy["stop_level"], buy["target_level"]), (25584.0, 25932.0))
        self.assertEqual((sell["stop_level"], sell["target_level"]), (25594.0, 25932.0))         # just beyond its own strike
        self.assertLess(buy["flat"], buy["entry"])                                # standing still costs the buyer ...
        self.assertLess(sell["flat"], sell["entry"])                              # ... and pays the writer
        t = greeks.years_to(ch.expiry_dt(EXP), NOW)                               # the premium at the stop: Black-Scholes
        move = greeks.price(25584.0, 25700, t, 13.0, "CE") - greeks.price(SPOT, 25700, t, 13.0, "CE")
        self.assertAlmostEqual(buy["stop"], ce["ask"] + move, delta=0.06)

    def test_the_risk_managers_lots(self):
        r = finish()["option_recs"][0]
        for t in r["trades"]:
            per_lot = abs(t["entry"] - t["stop"]) * 65
            self.assertEqual(t["lots"], int(10000 // per_lot))                    # 1% of Rs 10,00,000
            self.assertAlmostEqual(t["risk_amount"], t["lots"] * per_lot, places=1)
            self.assertLessEqual(t["risk_amount"], 10000)
            self.assertEqual(t["quantity"], t["lots"] * 65)
        buy, sell = r["trades"]
        self.assertIsNone(buy["margin"])
        self.assertAlmostEqual(sell["margin"], sell["lots"] * float(osvc.short_margin("NIFTY", SPOT, 25600, "PE", 65)), places=1)
        self.assertEqual(r["lots"], buy["lots"])

    def test_a_range_bound_day_leaves_only_option_selling(self):
        s = nifty("RANGE_BOUND", day_high=25780.0, day_low=25560.0)
        out = finish(s, style="SELL")
        sell, buy = out["option_recs"][0]["trades"]
        self.assertFalse(out["option_recs"][0]["plan_valid"])
        self.assertEqual((buy["approved"], buy["vetoed_by"]), (False, "planner"))
        self.assertIn("The day high 25780.00 is in the way", buy["veto_reason"])
        self.assertTrue(sell["approved"], sell["veto_reason"])
        self.assertEqual((sell["stop_level"], sell["target_level"]), (25594.0, 25780.0))
        self.assertEqual((out["stocks"][0]["final"]["decision"], out["option_recs"][0]["lots"]), ("BUY", sell["lots"]))

    def test_a_down_view_mirrors_it(self):
        s = nifty("TRENDING_DOWN", vwap=25810.0)
        r = finish(s, "SELL", style="BUY")["option_recs"][0]
        buy, sell = r["trades"]
        self.assertEqual((r["view"], buy["contract"]["option_type"], sell["contract"]["option_type"]), ("down", "PE", "CE"))
        self.assertEqual((buy["action"], sell["action"], sell["contract"]["strike"]), ("BUY", "SELL", 25800.0))
        self.assertEqual((buy["stop_level"], sell["stop_level"]), (25816.0, 25806.0))
        self.assertLess(r["target_1"], SPOT)

    def test_the_planner_refuses_a_poor_or_tiny_premium_and_a_view_already_over(self):
        s = nifty("RANGE_BOUND", day_high=25745.0, day_low=25560.0)               # 45 points to gain, 106 to lose
        out = finish(s, style="SELL")
        self.assertEqual(out["option_recs"], [])
        f = out["stocks"][0]["final"]
        self.assertEqual((f["decision"], f["vetoed_by"]), ("NO_TRADE", "planner"))
        self.assertIn("Option selling: It would gain", f["reason"])
        self.assertIn("1:0.5 needed", f["reason"])
        self.assertIn("Option buying: The day high 25745.00", f["reason"])
        with mock.patch.dict(config.DEFAULTS, option_min_premium=500.0):
            sell = finish(style="SELL")["option_recs"][0]["trades"][0]
        self.assertIn("too little to be worth writing", sell["veto_reason"])
        f = finish(index_price=lambda st: 26000.0)["stocks"][0]["final"]          # the chain's NIFTY is below the plan's stop
        self.assertEqual(f["vetoed_by"], "planner")
        self.assertIn("is already at or below the stop level", f["reason"])

    def test_the_judges_gate_and_a_chain_that_cannot_be_read(self):
        for kw, who, word in (({"confidence": 55}, "judge", "below 60"), ({"s": nifty(event_risk="HIGH")}, "news", "HIGH event risk")):
            out = finish(**kw)
            f = out["stocks"][0]["final"]
            self.assertEqual((f["decision"], f["vetoed_by"], out["option_recs"]), ("NO_TRADE", who, []))
            self.assertIn(word, f["reason"])
        out = finish(decision="NO_TRADE", style="NONE")
        self.assertEqual((out["stocks"][0]["final"]["vetoed_by"], out["stocks"][0]["final"]["reason"], out["stocks"][0]["plan"]),
                         (None, "s", None))
        with mock.patch.object(ch, "chain", side_effect=ch.ChainError("NSE unreachable")):
            f = finish()["stocks"][0]["final"]
        self.assertEqual((f["vetoed_by"], f["reason"]), ("planner", "No option prices to trade it with: NSE unreachable"))

    def test_risk_manager_vetoes(self):
        last = lambda **over: finish(oacct=account(**over))["stocks"][0]["final"]
        f = last(day_pnl=-31000.0)
        self.assertEqual((f["decision"], f["vetoed_by"]), ("NO_TRADE", "risk"))
        self.assertIn("Daily loss limit", f["reason"])
        three = [position(k, "CE", 65) for k in (25900, 25950, 26000)]
        self.assertIn("3 option positions already open", last(positions=three)["reason"])
        self.assertIn("over the Rs 1,000 limit", last(capital=100000.0)["reason"])
        r = finish(oacct=account(available=15000.0))["option_recs"][0]            # enough to buy a lot, none to write
        buy, sell = r["trades"]
        self.assertEqual((buy["lots"], buy["risk"]["capped_by_cash"]), (int(15000 // (buy["entry"] * 65)), True))
        self.assertIn("one lot blocks a margin of", sell["veto_reason"])

    def test_exposure_vetoes(self):
        ce = {"symbol": "NIFTY", "expiry": EXP.isoformat(), "strike": 25700.0, "option_type": "CE"}
        check = lambda view, *pos: option_orders.exposure(ce, view, account(positions=list(pos)))
        self.assertTrue(check("up")["approved"])
        self.assertIn("NIFTY 08 Dec 25700 CE is already open", check("up", position(25700, "CE", 65))["veto_reason"])
        self.assertIn("100% of the open option positions would bet on NIFTY going up",
                      check("up", position(25600, "PE", -65))["veto_reason"])         # a written put also bets on up
        self.assertTrue(check("up", position(25700, "PE", 65))["approved"])           # the other way: half and half
        self.assertIn("position 3 (max 2)", check("up", position(25700, "PE", 65), position(25600, "PE", -65))["veto_reason"])

    def test_the_journal_entry_replays_the_view_on_nifty(self):
        out = finish(style="SELL")
        r, e = out["option_recs"][0], learning.journal_entry(out, out["stocks"][0])
        self.assertEqual(e["order"], {"side": "BUY", "stop_pct": round((SPOT - 25594) / SPOT * 100, 2),
                                      "target_pct": round((25932 - SPOT) / SPOT * 100, 2), "qty": r["lots"]})
        self.assertIn("options", e["tags"])
        none = finish(confidence=50)
        self.assertIsNone(learning.journal_entry(none, none["stocks"][0])["order"])


# ==========================================================================
class ClaudeOptionTests(SimpleTestCase):
    def test_the_judge_must_give_the_option_style(self):
        ok = lambda a, options=True: cl.accept_all(a, ["NIFTY.IDX"], options=options)[1]
        self.assertEqual(ok(judged()), [])
        self.assertIn("a BUY or SELL needs option_style", " ".join(ok(judged(style="NONE"))))
        self.assertTrue(ok(judged(style="HOLD")))
        missing = answers(["NIFTY.IDX"], [("BUY", 70)])
        self.assertIn("option_style", " ".join(ok(missing)))
        self.assertEqual(ok(missing, options=False), [])                          # the stock runs don't have it ...
        self.assertTrue(ok(judged(), options=False))                              # ... and refuse it
        out, errors = cl.accept_all(judged("NO_TRADE", 40, "BUY"), ["NIFTY.IDX"], options=True)
        self.assertEqual((errors, out["judge"]["NIFTY.IDX"]["option_style"]), ([], "NONE"))

    def test_the_prompts_and_the_brief(self):
        for text in (cl.BULL_OPTIONS, cl.BEAR_OPTIONS, cl.DEVIL_OPTIONS, cl.judge_system(options=True)):
            self.assertIn("THIS RUN IS FOR NIFTY OPTIONS", text)
        self.assertIn("also give option_style", cl.judge_system(options=True))
        self.assertNotIn("option_style", cl.judge_system())
        s = {**nifty(), "price": SPOT, "option_menu": {"expiry": "2026-12-08"}}
        self.assertEqual(cl.brief({**option_run(s), "macro": {}, "global": {}})["stocks"][0]["option_menu"], {"expiry": "2026-12-08"})

    def test_the_api_run_uses_the_option_prompts_and_tool(self):
        asked = {}

        def ask(job, lock, who, system, text, tool, accept, max_turns=4):
            asked[who] = (system, tool)
            key = next(k for k in ("bull", "bear", "devil", "judge") if config.NAMES[k] == who)
            out, errors = accept(judged()[key])
            self.assertEqual(errors, [])
            return out, 0.01

        run = {**option_run(), "macro": {}, "global": {}}
        with mock.patch.object(cl, "ask", side_effect=ask):
            out, cost = cl.run_api(run, {}, mock.MagicMock(), lambda t: None, options=True)
        self.assertEqual((out["judge"]["NIFTY.IDX"]["option_style"], cost), ("BUY", 0.04))
        self.assertIs(asked[config.NAMES["judge"]][1], cl.OPTION_JUDGE_TOOL)
        self.assertEqual(asked[config.NAMES["bull"]][0], cl.BULL_OPTIONS)


# ==========================================================================
class RunTests(TempDirMixin, SimpleTestCase):
    def setUp(self):
        self.temp_dirs()
        started(self, *nse(), mock.patch.object(option_orders, "_keep"))          # no database here

    def test_the_code_agents_run_on_nifty_only(self):
        b = bundle(candles(lambda i: 25000 + 4 * i, vol=0), kind="index", code="NIFTY.IDX", symbol="NIFTY", name="NIFTY 50")
        mk = {**MARKET, "missing": [], "summary": "m", "deals": []}
        with mock.patch("paper_trading.claude_debate.Day"), mock.patch.object(pipeline.data, "market", return_value=mk), \
                mock.patch.object(pipeline.data, "depth_many") as depth, mock.patch.object(pipeline.ix, "bundle", return_value=b) as read:
            run = option_orders.analyse(now=NOW, stage=lambda t: None)
        read.assert_called_once_with("NIFTY", NOW)
        depth.assert_not_called()
        self.assertEqual((run["id"], run["mode"], run["status"], run["option_recs"]), ("20261202-110000-opt", "options", "analysed", []))
        self.assertEqual([s["code"] for s in run["stocks"]], ["NIFTY.IDX"])
        self.assertEqual(run["stocks"][0]["option_menu"]["up"]["buy"]["strike"], 25700.0)
        self.assertEqual(pipeline.load_run(mode="options")["id"], run["id"])
        self.assertIsNone(pipeline.load_run())                                    # the stock runs are not touched

    def test_unreadable_contracts_are_noted(self):
        with mock.patch.object(pipeline, "analyse", return_value=option_run()):
            run = option_orders.analyse(now=NOW, stage=lambda t: None, menu_fn=mock.Mock(side_effect=ValueError("no open NIFTY expiry")))
        self.assertIsNone(run["stocks"][0]["option_menu"])
        self.assertEqual(run["stocks"][0]["missing"], ["option contracts: no open NIFTY expiry"])

    def test_the_recommendations_stand_until_the_next_decision(self):
        pipeline.save_run(option_run())
        self.assertIsNone(option_orders.decided())
        with mock.patch.object(option_orders, "options_account", return_value=account()), \
                mock.patch.object(pipeline, "_index_price", return_value=SPOT):
            run, errors = option_orders.decide_from(judged(), now=NOW)
            self.assertEqual((errors, len(run["option_recs"])), ([], 1))
            self.assertEqual(len(learning.load_journal(NOW.date())), 1)
            later = option_run(now=NOW + timedelta(minutes=20))
            pipeline.save_run(later)                                              # the analysts alone: nothing decided
            self.assertEqual(pipeline.load_run(mode="options")["id"], later["id"])
            self.assertEqual((option_orders.decided()["id"], len(option_orders.decided()["option_recs"])), (run["id"], 1))
            dry, _ = option_orders.decide_from(judged("NO_TRADE", 30, "NONE"), now=NOW, dry_run=True)
            self.assertEqual((dry["status"], option_orders.decided()["id"]), ("decided", run["id"]))      # a dry run saves nothing
            option_orders.decide_from(judged("NO_TRADE", 30, "NONE"), now=NOW + timedelta(minutes=25))
        self.assertEqual((option_orders.decided()["id"], option_orders.decided()["option_recs"]), (later["id"], []))
        self.assertIsNone(pipeline.load_run())

    def test_decide_needs_a_run_and_a_debate(self):
        self.assertIn("analyse --options", option_orders.decide_from(judged())[1][0])
        pipeline.save_run(option_run({**nifty(), "debated": False}))
        self.assertIn("did not pass the gatekeepers", option_orders.decide_from(judged())[1][0])
        pipeline.save_run(option_run())
        self.assertTrue(any("option_style" in e for e in option_orders.decide_from(answers(["NIFTY.IDX"], [("BUY", 70)]))[1]))

    def test_the_command(self):
        def out(*args):
            f = io.StringIO()
            call_command("agent_orders", *args, "--options", stdout=f)
            return f.getvalue()

        with self.assertRaisesRegex(CommandError, "analyse --options"):
            out("show")
        started(self, mock.patch.object(option_orders, "options_account", return_value=account()),
                mock.patch.object(pipeline, "_index_price", return_value=SPOT), mock.patch.object(option_orders, "datetime", Frozen))
        s = {**nifty(), "price": SPOT, "option_menu": option_orders.menu("NIFTY", NOW)}
        pipeline.save_run({**option_run(s), "macro": {}, "global": {}})
        text = out("show")
        self.assertIn("write 25600 PE", text)
        self.assertNotIn("recommendation(s)", text)                               # not decided yet
        self.assertIn('"option_menu"', out("show", "--json"))
        skeleton = json.loads(out("show", "--template"))
        self.assertEqual(skeleton["judge"]["decisions"][0]["option_style"], "NONE")
        self.assertIn("option_style", skeleton["_rules"])
        f = Path(tempfile.mkdtemp()) / "answers.json"
        f.write_text(json.dumps({**judged(style="SELL"), "_rules": {}}), encoding="utf-8")
        text = out("decide", str(f), "--dry-run")
        self.assertIn("DRY RUN - nothing saved.", text)
        self.assertIn("Option selling  SELL NIFTY 2026-12-08 25600 PE @", text)
        self.assertIn("Option buying   BUY NIFTY 2026-12-08 25700 CE @", text)
        self.assertIsNone(option_orders.decided())
        self.assertIn("1 recommendation(s)", out("decide", str(f)))
        self.assertEqual(len(option_orders.decided()["option_recs"]), 1)
        text = out("show")
        self.assertIn("final BUY", text)
        self.assertIn("Option selling  SELL NIFTY 2026-12-08 25600 PE @", text)   # and, once decided, the trades
        f.write_text(json.dumps(judged(style="NONE")), encoding="utf-8")
        with self.assertRaisesRegex(CommandError, "fix the file"):
            out("decide", str(f))


# ==========================================================================
class ApiTests(TempDirMixin, BaseCase):
    def setUp(self):
        super().setUp()
        self.temp_dirs()
        svc.add_to_wallet(svc.get_account(2), "500000")
        self.spot, self.status = SPOT, "OPEN"

        def quote(symbol, expiry, strike, option_type, max_age=3):
            c = chain(spot=self.spot)
            return next((r[option_type] for r in c["rows"] if r["strike"] == float(strike)), None), self.spot, c

        started(self, *nse(), mock.patch.object(ch, "quote", side_effect=quote),
                mock.patch.object(osvc, "get_market_status", side_effect=lambda now=None: self.status),
                mock.patch.object(osvc, "now_ist", return_value=NOW), mock.patch.object(option_orders, "datetime", Frozen))
        self.url = reverse("paper_trading:claude_orders_options_place")

    def decide(self, **kw):
        """A decided options run saved as the recommendations in force."""
        run = finish(**kw)
        pipeline.save_run(run)
        return run["option_recs"][0]

    def state(self):
        r = self.client.get(reverse("paper_trading:claude_orders_options_state"))
        self.assertEqual(r.status_code, 200)
        return r.json()

    def refused(self, body):
        r = self.post(self.url, body)
        self.assertEqual(r.status_code, 400, r.content)
        return r.json()["error"]

    def test_the_state_before_and_after_a_decision(self):
        st = self.state()
        self.assertEqual((st["run"], st["recs"], st["is_today"], st["recs_today"], st["decided"]), (None, [], False, False, None))
        self.assertEqual(st["funds"], {"capital": 500000.0, "available": 500000.0, "open_positions": 0})
        self.assertEqual(st["config"]["option_sell_min_rr"], 0.5)
        rec = self.decide()
        st = self.state()
        self.assertEqual((st["is_today"], st["recs_today"], st["decided"]["id"], st["decided"]["by"]), (True, True, rec["run_id"], "test"))
        self.assertEqual([(t["placed"], t["product"]) for t in st["recs"][0]["trades"]], [(None, MIS), (None, MIS)])     # intraday only
        self.assertNotIn("option_recs", st["run"])

    def test_four_samples_while_there_is_no_recommendation(self):
        self.assertEqual(self.state()["samples"], [])                             # nothing read yet
        s = {**nifty(), "option_menu": option_orders.menu("NIFTY", NOW)}
        pipeline.save_run(finish(s, decision="NO_TRADE", confidence=40, style="NONE"))
        st = self.state()
        xs = st["samples"]
        self.assertEqual((st["recs"], [(x["label"], x["action"], x["contract"]["strike"], x["contract"]["option_type"]) for x in xs]),
                         ([], [("Call buy", "BUY", 25700.0, "CE"), ("Call sell", "SELL", 25800.0, "CE"),
                               ("Put buy", "BUY", 25700.0, "PE"), ("Put sell", "SELL", 25600.0, "PE")]))
        for x in xs:
            lo, hi = ("stop", "target") if x["action"] == "BUY" else ("target", "stop")
            self.assertTrue(x[lo] < x["entry"] < x[hi], x["label"])
            self.assertEqual((x["margin"] is None, x["sample"], x["quantity"], x["product"]), (x["action"] == "BUY", True, 65, MIS))
            self.assertEqual((x["placed"], x["lots"]), (None, 1))
        self.assertEqual(option_orders.samples(pipeline.load_run(mode="options"), now=NOW + timedelta(days=7)), [])   # expired
        self.assertEqual(OptionOrder.objects.count(), 0)
        self.decide()
        self.assertEqual((len(self.state()["recs"]), self.state()["samples"]), (1, []))

    def no_trade(self):
        """A decided run without a recommendation; its four samples by label."""
        run = finish({**nifty(), "option_menu": option_orders.menu("NIFTY", NOW)}, decision="NO_TRADE", confidence=40, style="NONE")
        pipeline.save_run(run)
        return {x["label"]: x for x in self.state()["samples"]}

    def test_placing_the_samples(self):
        xs = self.no_trade()
        self.spot = 25900.0                                                       # past the sample's own levels: NIFTY's distances move along
        r = self.post(self.url, {"id": xs["Call buy"]["id"], "lots": 2})
        self.assertEqual(r.status_code, 200, r.content)
        d, o = r.json(), OptionOrder.objects.get()
        self.assertEqual((o.side, o.product, o.quantity, float(o.strike), o.option_type), ("BUY", MIS, 130, 25700.0, "CE"))
        self.assertTrue(d["stop"] < float(o.price) < d["target"])
        self.assertLess(svc.get_account(2).balance, 500000)                       # Paper Trading 2 paid for it
        self.assertEqual([p["name"] for p in svc.account_snapshot(svc.get_account(2), svc.LIVE)["options"]["positions"]], [o.name])
        got = {x["label"]: x["placed"] for x in d["state"]["samples"]}
        self.assertEqual((got["Call buy"]["lots"], got["Call buy"]["closed"], got["Put buy"]), (2, False, None))
        self.assertIn("already placed", self.refused({"id": xs["Call buy"]["id"]}))
        self.spot = SPOT
        for label in ("Call sell", "Put buy", "Put sell"):
            r = self.post(self.url, {"id": xs[label]["id"]})
            self.assertEqual(r.status_code, 200, r.content)
            self.assertTrue(min(r.json()["stop"], r.json()["target"]) < r.json()["order"]["price"] < max(r.json()["stop"], r.json()["target"]))
        self.assertEqual(sorted(OptionPosition.objects.values_list("quantity", flat=True)), [-65, -65, 65, 130])

    def test_which_samples_cannot_be_placed(self):
        xs = self.no_trade()
        osvc.place_order(osvc.get_account(), symbol="NIFTY", expiry=EXP, strike=25700, option_type="CE", side="SELL", lots=1, product=MIS)
        self.assertIn("already open in Paper Trading 2, sold: this order would only close it", self.refused({"id": xs["Call buy"]["id"]}))
        self.status = "CLOSED"
        self.assertIn("The market is closed", self.refused({"id": xs["Put buy"]["id"]}))
        self.status = "OPEN"
        old = {**pipeline.load_run(mode="options"), "started": (NOW - timedelta(days=1)).isoformat()}
        pipeline.save_run(old)
        self.assertIn("earlier day", self.refused({"id": xs["Put buy"]["id"]}))
        self.decide()                                                             # a recommendation replaces the samples
        self.assertEqual(self.state()["samples"], [])
        self.assertIn("no longer in the list", self.refused({"id": xs["Put buy"]["id"]}))
        self.assertEqual(OptionOrder.objects.count(), 1)

    def test_every_decision_is_in_the_claude_orders_history_under_options(self):
        stock = {"id": "s1", "code": "TST.NS", "side": "BUY", "stop_pct": 1, "target_pct": 2}
        ClaudeOrderList.objects.create(generated=NOW, session=NOW.date(), count=1, payload={"source": "Signal board", "orders": [stock]})
        xs = self.no_trade()                                                      # made in the same second as the stock list
        self.state()
        row = ClaudeOrderList.objects.get(payload__category="options")            # once, however often the tab is read
        self.assertEqual((row.payload["kind"], row.payload["decision"], row.count, row.session), ("samples", "NO_TRADE", 4, NOW.date()))
        self.assertEqual([(o["id"], o["sample"], o["product"]) for o in row.payload["orders"]], [(x["id"], True, MIS) for x in xs.values()])
        self.post(self.url, {"id": xs["Call buy"]["id"]})
        self.spot = 25900.0
        osvc.exit_position(osvc.get_account(), OptionPosition.objects.get().pk, reason="target")
        p = {x["label"]: x["placed"] for x in self.state()["samples"]}["Call buy"]
        self.assertEqual((p["closed"], p["exit_reason"]), (True, "target"))
        self.assertGreater(p["pnl"], 0)
        self.assertAlmostEqual(p["pnl"], float(svc.get_account(2).balance) - 500000, places=1)                 # after charges

        rec = self.decide()
        self.state()
        new = ClaudeOrderList.objects.get(payload__kind="recommended")
        self.assertEqual([o["id"] for o in new.payload["orders"]], [t["id"] for t in rec["trades"] if t["approved"]])
        self.assertEqual({(o["confidence"], o["sample"]) for o in new.payload["orders"]}, {(72, False)})

        url = reverse("paper_trading:claude_orders_history")
        with mock.patch.object(svc, "today_ist", return_value=NOW.date()):
            pages = {c: self.client.get(url, {"category": c}) for c in ("", "stocks", "options", "x")}
        self.assertEqual({c: [x["options"] for x in r.context["lists"]] for c, r in pages.items()},
                         {"": [True, True, False], "stocks": [False], "options": [True, True], "x": [True, True, False]})
        html = pages["options"].content.decode()
        for text in ("NIFTY 08 Dec 25700 CE", "SAMPLES", "No trade recommended", "(target)", "Judge's pick"):
            self.assertIn(text, html)
        self.assertNotIn("TST", html)
        self.assertEqual([r["id"] for _, r in claude_record.recommendations()], ["s1"])                        # the stock record leaves them out

    def test_a_decision_is_saved_without_the_page(self):
        ans, _ = cl.accept_all(judged(), ["NIFTY.IDX"], options=True)
        option_orders.finish(option_run(), ans, by="test", now=NOW, oacct=account(), index_price=lambda st: SPOT)
        self.assertEqual(ClaudeOrderList.objects.get().payload["kind"], "recommended")

    def test_run_needs_a_key_for_the_claude_agents(self):
        url = reverse("paper_trading:claude_orders_options_run")
        self.assertEqual(self.client.get(url).status_code, 405)
        self.assertEqual(self.post(url, {"what": "everything"}).status_code, 400)
        self.assertEqual(self.client.post(url, "[1]", content_type="application/json").status_code, 400)
        with mock.patch("paper_trading.agents.views.agent.has_credentials", return_value=False):
            for what in ("all", "decide"):
                r = self.post(url, {"what": what})
                self.assertEqual(r.status_code, 400)
                self.assertIn("/option-orders", r.json()["error"])
        with mock.patch.object(option_orders, "start", return_value=True) as start:
            self.assertEqual(self.post(url, {"what": "analyse"}).status_code, 202)
            with mock.patch("paper_trading.agents.views.agent.has_credentials", return_value=True):
                self.assertEqual(self.post(url, {"what": "all"}).status_code, 202)
        self.assertEqual([c.args for c in start.call_args_list], [("analyse",), ("all",)])
        with mock.patch.object(option_orders, "start", return_value=False):
            self.assertEqual(self.post(url, {}).status_code, 409)

    def test_the_whole_process_through_the_api(self):
        """The job behind "Run all agents": the analysts, the four Claude agents, then the recommendations."""
        self.addCleanup(option_orders._job.update, error=None, cost_usd=0, run_id=None, steps=[])
        ans, _ = cl.accept_all(judged(), ["NIFTY.IDX"], options=True)
        with mock.patch.object(option_orders, "analyse", return_value=option_run()), \
                mock.patch.object(option_orders, "close_old_connections"), \
                mock.patch.object(option_orders.agent, "has_credentials", return_value=True), \
                mock.patch.object(option_orders.cl, "run_api", return_value=(ans, 0.21)) as api, \
                mock.patch.object(pipeline, "_index_price", return_value=SPOT):
            option_orders._work("all")
        self.assertTrue(api.call_args.kwargs["options"])
        st = self.state()
        self.assertEqual((st["job"]["error"], st["job"]["cost_usd"], len(st["recs"])), (None, 0.21, 1))
        self.assertEqual(st["decided"]["cost_usd"], 0.21)
        with mock.patch.object(option_orders, "close_old_connections"), self.assertLogs(option_orders.log, "ERROR"):
            option_orders._work("decide")                                         # that run is already decided
        self.assertIn("Run the analysts first", self.state()["job"]["error"])

    def test_placing_a_written_option_then_one_trade_per_view(self):
        sell, buy = self.decide(style="SELL")["trades"]
        r = self.post(self.url, {"id": sell["id"], "lots": 2})
        self.assertEqual(r.status_code, 200, r.content)
        d, o = r.json(), OptionOrder.objects.get()
        self.assertEqual((o.side, o.product, o.quantity, o.status, float(o.strike), o.option_type), ("SELL", MIS, 130, "COMPLETE", 25600.0, "PE"))
        self.assertEqual((float(o.stop_loss), float(o.target)), (d["stop"], d["target"]))
        self.assertTrue(d["target"] < float(o.price) < d["stop"])
        self.assertEqual(o.message, f"Claude Agent Option Orders {sell['id']}")
        pos = OptionPosition.objects.get()
        self.assertEqual((pos.quantity, float(pos.stop_loss), float(pos.target)), (-130, d["stop"], d["target"]))
        got = {t["id"]: t["placed"] for t in d["state"]["recs"][0]["trades"]}
        self.assertEqual((got[sell["id"]]["lots"], got[sell["id"]]["side"], got[buy["id"]]), (2, "SELL", None))
        self.assertIn("One trade per view: the option selling trade (NIFTY 08 Dec 25600 PE) is already placed", self.refused({"id": buy["id"]}))
        self.assertIn("One trade per view", self.refused({"id": sell["id"]}))
        self.assertEqual(OptionOrder.objects.count(), 1)

    def test_an_order_of_your_own_in_the_same_contract_is_not_taken_for_the_recommendation(self):
        rec = self.decide()
        osvc.place_order(osvc.get_account(), symbol="NIFTY", expiry=EXP, strike=25700, option_type="CE", side="BUY", lots=1, product=MIS)
        self.assertEqual([t["placed"] for t in self.state()["recs"][0]["trades"]], [None, None])
        self.assertEqual(self.post(self.url, {"id": rec["trades"][0]["id"]}).status_code, 200)

    def test_the_stop_and_target_follow_nifty_until_the_order(self):
        buy = self.decide()["trades"][0]
        self.spot = 25750.0                                                       # NIFTY has gone 50 points its way
        d = self.post(self.url, {"id": buy["id"]}).json()
        o = OptionOrder.objects.get()
        self.assertEqual(o.quantity, buy["quantity"])                             # no lots sent: the Risk Manager's
        self.assertGreater(float(o.price), buy["entry"])
        self.assertAlmostEqual(d["stop"], buy["stop"], delta=1.0)                 # the same NIFTY levels, so about the same premiums
        self.assertAlmostEqual(d["target"], buy["target"], delta=1.0)

    def test_what_cannot_be_placed(self):
        s = nifty("RANGE_BOUND", day_high=25780.0, day_low=25560.0)
        sell, buy = self.decide(s=s, style="SELL")["trades"]
        self.assertIn("Send", self.refused({}))
        self.assertIn("no longer in the list", self.refused({"id": "opt-x"}))
        self.assertIn("Not approved: The day high 25780.00 is in the way", self.refused({"id": buy["id"]}))
        for lots in ("two", -1, 101):
            self.assertIn("Lots must be", self.refused({"id": sell["id"], "lots": lots}))
        self.spot = 25790.0
        self.assertIn("already reached the target level 25,780.00", self.refused({"id": sell["id"]}))
        self.spot = 25590.0
        self.assertIn("already at or below the stop level 25,594.00", self.refused({"id": sell["id"]}))
        self.spot, self.status = SPOT, "CLOSED"
        self.assertIn("The market is closed", self.refused({"id": sell["id"]}))
        self.status = "OPEN"
        with mock.patch.object(ch, "quote", side_effect=ch.ChainError("NSE unreachable")):
            self.assertIn("No option prices right now: NSE unreachable", self.refused({"id": sell["id"]}))
        self.assertIn("Insufficient funds", self.refused({"id": sell["id"], "lots": 100}))
        pipeline.save_run({**option_orders.decided(), "started": (NOW - timedelta(days=1)).isoformat()})
        self.assertIn("earlier day", self.refused({"id": sell["id"]}))
        self.assertFalse(self.state()["recs_today"])
        self.assertEqual(OptionOrder.objects.count(), 0)

    def test_the_options_account_the_agents_see(self):
        acct = osvc.get_account()
        for strike, side in ((25700, "BUY"), (25800, "SELL")):
            osvc.place_order(acct, symbol="NIFTY", expiry=EXP, strike=strike, option_type="CE", side=side, lots=1, product=MIS)
        osvc.exit_position(acct, OptionPosition.objects.get(strike=25800).pk)
        a = option_orders.options_account()
        self.assertEqual([(p["strike"], p["direction"]) for p in a["positions"]], [(25700.0, "up")])       # the closed one is left out
        self.assertAlmostEqual(a["available"], float(svc.get_account(2).balance), places=1)
        self.assertAlmostEqual(a["capital"], 500000 + a["realized_today"], places=1)                       # the premium paid is still capital
        self.assertEqual(ix.options_capital(), (float(svc.capital(svc.get_account(2))), float(svc.get_account(2).balance)))
        self.assertAlmostEqual(a["day_pnl"], a["realized_today"] + a["unrealized"], places=2)
        self.assertLess(a["day_pnl"], 0)                                          # bought at the ask, marked at the last price
        stock = pipeline.risk.account_state()                                     # the stock Risk Manager sees the same account
        self.assertEqual((stock["capital"], stock["day_pnl"], stock["positions"]), (a["capital"], a["day_pnl"], []))


# ==========================================================================
class TabTests(TempDirMixin, BaseCase):
    """Every Claude Orders page has the Stocks and Options tabs; Stocks is what the page showed before."""

    def setUp(self):
        super().setUp()
        d = self.temp_dirs()
        files = [(claude_orders, "ORDERS_FILE"), (claude_orders2, "ORDERS_FILE"), (claude_chat, "ORDERS_FILE"),
                 (claude_chat, "CHAT_FILE"), (claude_debate, "DEBATE_FILE")]
        started(self, mock.patch("paper_trading.surveillance.nse_lists", return_value={}),
                mock.patch("paper_trading.claude_chat.tools.get_live_quote", return_value={"ltp": 100.0}),
                mock.patch("market.index_membership.constituents", side_effect=OSError("offline")),
                *[mock.patch.object(m, name, d / f"{i}.json") for i, (m, name) in enumerate(files)])

    def test_all_five_pages(self):
        for name in ("claude_orders", "claude_orders2", "claude_orders_chat", "claude_orders_debate", "claude_orders_agents"):
            with self.subTest(page=name):
                r = self.client.get(reverse(f"paper_trading:{name}"))
                self.assertEqual(r.status_code, 200)
                html = r.content.decode()
                self.assertEqual((html.count('data-tab="stocks"'), html.count('data-tab="options"')), (1, 1))
                self.assertEqual((html.count('id="stocksPane" data-pane="stocks"'), html.count('id="optPane" data-pane="options"')), (1, 1))
                self.assertIn(f'{reverse("paper_trading:claude_orders_history")}?category=options', html)
                for url in ("state", "run", "place"):
                    self.assertIn(f'"{reverse(f"paper_trading:claude_orders_options_{url}")}"', html)
                tabs, stocks, bar = html.index('class="otabs"'), html.index('id="stocksPane"'), html.index('<div class="bar">')
                self.assertTrue(tabs < stocks < bar)                              # the page's own content is the Stocks pane
                self.assertIn("csrftoken", r.cookies)                             # the tab posts with it

    def test_the_learning_card_of_version_2_belongs_to_stocks(self):
        html = self.client.get(reverse("paper_trading:claude_orders2")).content.decode()
        self.assertIn('<div class="wrap" style="padding-top:0" data-pane="stocks">', html)
