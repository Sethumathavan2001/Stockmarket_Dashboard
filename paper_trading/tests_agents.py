"""Tests of Claude Agent Orders (paper_trading/agents/): the sixteen code agents, the checks on the four Claude
agents' answers, the run's finish (vetoes, plans, sizes, publishing), learning, and the page."""
import json
import tempfile
from datetime import date, datetime, time, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from django.test import SimpleTestCase
from django.urls import reverse

from prediction.market_time import IST

from . import services as svc
from .agents import analysts, config, data, gates, learning, missed, pipeline, risk, watch
from .agents import claude as cl
from .agents import indicators as ind
from .agents import regime as rg
from .tests import BaseCase

NOW = datetime(2026, 12, 2, 11, 0, tzinfo=IST)          # a Wednesday


def candles(path, days=3, last_day=date(2026, 12, 2), per_day=75, vol=1000, spread=0.4):
    """5-minute candles over `days` sessions ending on last_day; close i = path(i)."""
    rows, i = [], 0
    d0 = last_day - timedelta(days=days - 1)
    for k in range(days):
        d = d0 + timedelta(days=k)
        n = per_day if d != last_day else per_day
        for j in range(n):
            t = datetime.combine(d, time(9, 15)) + timedelta(minutes=5 * j)
            c = float(path(i))
            o = float(path(i - 1)) if i else c
            rows.append({"timestamp": t, "open": o, "high": max(o, c) + spread, "low": min(o, c) - spread, "close": c,
                         "volume": float(vol)})
            i += 1
    return pd.DataFrame(rows)


def bundle(df, **over):
    day = ind.today(df)
    prev = df[df["timestamp"].dt.date < day["timestamp"].dt.date.iloc[0]]
    pdc = float(prev["close"].iloc[-1]) if len(prev) else float(day["open"].iloc[0])
    ltp = float(day["close"].iloc[-1])
    q = {"ltp": ltp, "day_open": float(day["open"].iloc[0]), "day_high": float(day["high"].max()),
         "day_low": float(day["low"].min()), "vwap": float(ind.session_vwap(df).iloc[-1]),
         "volume_so_far": int(day["volume"].sum()), "change_pct": round((ltp / pdc - 1) * 100, 2),
         "gap_pct": round((float(day["open"].iloc[0]) / pdc - 1) * 100, 2),
         "previous_day": {"close": pdc, "high": float(prev["high"].max()) if len(prev) else pdc,
                          "low": float(prev["low"].min()) if len(prev) else pdc},
         "last_candle_time": day["timestamp"].iloc[-1].strftime("%H:%M")}
    b = {"code": "TST", "symbol": "TST", "name": "Test Co", "sector": "Tech", "why": [], "missing": [], "quote": q,
         "candles": df, "board": {}, "daily": {"atr14_pct": 2.0, "avg_volume_20d": 75000.0},
         "depth": {"ltp": ltp, "exch_time": (NOW - timedelta(seconds=20)).isoformat(), "upper_circuit": ltp * 1.2,
                   "lower_circuit": ltp * 0.8, "bid": ltp - 0.05, "ask": ltp + 0.05, "tot_buy_qty": 5000.0,
                   "tot_sell_qty": 5000.0, "volume": 500000.0, "high": q["day_high"], "low": q["day_low"]},
         "options": {"fno": False}, "news": {"fresh": [], "since": "2026-12-01T15:30:00+05:30"}, "deals": [], "delivery": None}
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(b.get(k), dict):
            b[k] = {**b[k], **v}
        else:
            b[k] = v
    return b


MARKET = {"nifty": {"day_pct": -0.8, "last30_pct": -0.05}, "events": [], "indices_today": {"INDIA VIX": {"last": 16.2}},
          "backdrop": {"breadth": {"up": 2, "down": 40, "total": 44, "vix_pct": 2.5},
                       "global_markets": {"dir": 1, "up": 3, "down": 2, "total": 5, "detail": "GIFT Nifty -0.6%"}}}


# ==========================================================================
class IndicatorTests(SimpleTestCase):
    def test_rsi_ema_and_macd_on_a_steady_rise(self):
        s = pd.Series(np.arange(1, 80, dtype=float))
        self.assertEqual(ind.last(ind.rsi(s)), 100.0)
        self.assertEqual(ind.last(ind.rsi(pd.Series(np.arange(80, 1, -1, dtype=float)))), 0.0)
        self.assertGreater(ind.last(ind.ema(s, 9)), ind.last(ind.ema(s, 21)))
        line, sig, _ = ind.macd(s)
        self.assertGreater(ind.last(line), 0)

    def test_adx_and_supertrend_follow_the_trend(self):
        up = candles(lambda i: 100 + 0.3 * i, days=2)
        adx, pdi, mdi = ind.adx(ind.resample_15m(up))
        self.assertGreater(ind.last(adx), 25)
        self.assertGreater(ind.last(pdi), ind.last(mdi))
        self.assertEqual(int(ind.supertrend(up)[1].iloc[-1]), 1)
        down = candles(lambda i: 200 - 0.3 * i, days=2)
        self.assertEqual(int(ind.supertrend(down)[1].iloc[-1]), -1)

    def test_15_minute_candles_session_vwap_opening_range_and_pivots(self):
        df = candles(lambda i: 100 + i, days=1)
        m15 = ind.resample_15m(df)
        self.assertEqual(len(m15), 25)
        first = m15.iloc[0]
        self.assertEqual((first["open"], first["close"], first["volume"]), (100.0, 102.0, 3000.0))
        self.assertEqual(ind.opening_range(df), (102.4, 99.6))
        p = ind.pivots(110, 90, 100)
        self.assertEqual((p["P"], p["R1"], p["S1"]), (100, 110, 90))
        two = candles(lambda i: 100.0, days=2)
        vw = ind.session_vwap(two)
        self.assertAlmostEqual(vw.iloc[75], 100.0)          # restarts each session

    def test_swings_and_structure(self):
        zig = [100, 102, 104, 103, 101, 103, 106, 105, 102, 104, 108, 107, 104]
        t0 = datetime(2026, 12, 2, 9, 15)
        df = pd.DataFrame({"timestamp": [t0 + timedelta(minutes=5 * i) for i in range(len(zig))], "open": zig,
                           "high": [z + 0.5 for z in zig], "low": [z - 0.5 for z in zig], "close": zig, "volume": 1000.0})
        highs, lows = ind.swings(df)
        self.assertEqual([h for _, h in highs], [104.5, 106.5, 108.5])
        self.assertEqual([lo for _, lo in lows], [100.5, 101.5])
        self.assertEqual(ind.structure(highs, lows), "UP")
        self.assertEqual(ind.structure(highs[:1], lows), "MIXED")


# ==========================================================================
class GateTests(SimpleTestCase):
    def test_timing_blocks_the_open_the_close_and_high_events(self):
        at = lambda h, m: NOW.replace(hour=h, minute=m)
        t = gates.timing(at(9, 20), [])
        self.assertFalse(t["allowed"])
        self.assertEqual(t["next_allowed_time"], at(9, 30).isoformat())
        self.assertTrue(gates.timing(at(10, 0), [])["allowed"])
        t = gates.timing(at(15, 5), [])
        self.assertFalse(t["allowed"])
        self.assertTrue(t["next_allowed_time"].startswith("2026-12-03T09:30"))
        ev = [{"title": "RBI policy", "time": "11:00", "impact": "HIGH", "symbols": []}]
        t = gates.timing(at(10, 50), ev)
        self.assertFalse(t["allowed"])
        self.assertIn("RBI policy", t["reason"])
        self.assertEqual(t["next_allowed_time"], at(11, 16).isoformat())
        self.assertTrue(gates.timing(at(11, 30), ev)["allowed"])
        mine = [{"title": "Results", "time": "11:00", "impact": "HIGH", "symbols": ["OTH.NS"]}]
        self.assertTrue(gates.timing(at(11, 0), mine, "TST.NS")["allowed"])
        self.assertFalse(gates.timing(at(11, 0), mine, "OTH.NS")["allowed"])
        self.assertTrue(gates.timing(at(11, 0), [{**ev[0], "impact": "MEDIUM"}])["allowed"])
        self.assertFalse(gates.timing(datetime(2026, 12, 5, 11, 0, tzinfo=IST), [])["allowed"])     # Saturday

    def test_sanity_passes_clean_data_and_flags_each_problem(self):
        b = bundle(candles(lambda i: 100 + 0.01 * i))
        self.assertEqual(gates.sanity(b, NOW), {"allowed": True, "issues": [], "notes": []})
        cases = {
            "Stale data": {"depth": {"exch_time": (NOW - timedelta(minutes=5)).isoformat()}},
            "upper circuit": {"depth": {"upper_circuit": b["quote"]["ltp"] * 1.005}},
            "Low liquidity": {"depth": {"volume": 500.0}},
            "Abnormal spread": {"depth": {"bid": b["quote"]["ltp"] - 1, "ask": b["quote"]["ltp"] + 1}},
            "best ask": {"depth": {"bid": b["quote"]["ltp"] + 1, "ask": b["quote"]["ltp"] - 1}},
            "outside today's range": {"quote": {"ltp": 500.0}, "depth": {"ltp": 500.0}},
            "No previous close": {"quote": {"previous_day": {}}},
        }
        for word, over in cases.items():
            r = gates.sanity(bundle(candles(lambda i: 100 + 0.01 * i), **over), NOW)
            self.assertFalse(r["allowed"], word)
            self.assertTrue(any(word in x for x in r["issues"]), (word, r["issues"]))
        old = bundle(candles(lambda i: 100.0, last_day=date(2026, 12, 1)))
        self.assertIn("No 5-minute candles today.", gates.sanity(old, NOW)["issues"])

    def test_liquidity_is_measured_in_rupees_not_shares(self):
        c = config.cfg()
        dear = bundle(candles(lambda i: 50000 + i), depth={"volume": 11000.0})            # Rs 55 crore in 11,000 shares
        self.assertTrue(gates.sanity(dear, NOW, c)["allowed"])
        cheap = bundle(candles(lambda i: 60 + 0.01 * i), depth={"volume": 200000.0})      # Rs 1.2 crore in 2,00,000 shares
        self.assertIn("Low liquidity: Rs 1.2 crore traded today (200,000 shares), under the Rs 3 crore minimum.",
                      gates.sanity(cheap, NOW, c)["issues"])
        self.assertTrue(gates.sanity(cheap, NOW, {**c, "min_turnover_cr": 1.0})["allowed"])


# ==========================================================================
class RegimeTests(SimpleTestCase):
    def test_trend_range_and_volatility(self):
        up = bundle(candles(lambda i: 100 + 0.25 * i), daily={"atr14_pct": 80.0})
        r = rg.classify(up, MARKET)
        self.assertEqual(r["regime"], "TRENDING_UP")
        self.assertEqual(r["recommended_strategy"], "trend-following")
        down = bundle(candles(lambda i: 300 - 0.25 * i), daily={"atr14_pct": 80.0})
        self.assertEqual(rg.classify(down, MARKET)["regime"], "TRENDING_DOWN")
        flat = bundle(candles(lambda i: 100 + 0.3 * np.sin(i)), daily={"atr14_pct": 5.0})
        r = rg.classify(flat, MARKET)
        self.assertIn(r["regime"], ("RANGE_BOUND", "LOW_VOLATILITY_CHOP"))
        self.assertIn("trend-following", r["avoid_strategies"])
        wild = bundle(candles(lambda i: 100 + 0.25 * i), daily={"atr14_pct": 1.0})
        self.assertEqual(rg.classify(wild, MARKET)["regime"], "HIGH_VOLATILITY")
        self.assertEqual(rg.classify(bundle(candles(lambda i: 100.0, days=1, per_day=20)), MARKET)["recommended_strategy"], "avoid")


# ==========================================================================
class AnalystTests(SimpleTestCase):
    def test_common_schema(self):
        r = analysts.report("technical", 150, -5, "x")
        self.assertEqual((r["score"], r["confidence"], r["direction"], r["name"]), (100, 0, "BULLISH", "Technical Analyst"))
        self.assertEqual(analysts.report("news", -19, 50, "x")["direction"], "NEUTRAL")

    def test_technical_agrees_on_a_steady_rise(self):
        r = analysts.technical(bundle(candles(lambda i: 100 + 0.1 * i)), NOW)
        self.assertEqual(r["direction"], "BULLISH")
        self.assertTrue(r["timeframes_agree"])
        self.assertGreater(r["confidence"], 55)
        self.assertIn("VWAP", r["evidence"][0])
        self.assertIn("vwap", r["levels"])
        self.assertEqual(analysts.technical(bundle(candles(lambda i: 100.0, days=1, per_day=30)))["confidence"], 0)

    def test_price_action_sees_a_confirmed_breakdown_and_a_failed_breakout(self):
        # day 1 flat at 100; today (to 10:55) falls through the previous-day low 99.6, the break candle on heavy volume
        df = candles(lambda i: 100.0 if i < 75 else 100 - 0.05 * (i - 74), days=2)
        df = df[df["timestamp"] <= datetime(2026, 12, 2, 10, 55)].reset_index(drop=True)
        first_below = df.index[(df["timestamp"].dt.date == date(2026, 12, 2)) & (df["close"] < 99.6)][0]
        df.loc[first_below, "volume"] = 5000.0
        r = analysts.price_action(bundle(df), NOW)
        self.assertEqual(r["direction"], "BEARISH")
        brk = next(x for x in r["breakouts"] if x["level"] == "previous-day low")
        self.assertEqual(brk["status"], "confirmed")
        status, _ = analysts._breakout(df.tail(5).assign(close=[101.0, 101.2, 100.6, 100.2, 100.1]), 100.5, 1, 1000)
        self.assertEqual(status, "failed")

    def test_volume_flags_a_weak_move(self):
        df = candles(lambda i: 100 + 0.02 * i, vol=100)
        b = bundle(df, quote={"change_pct": 2.5, "volume_so_far": 1000}, daily={"avg_volume_20d": 10_000_000.0})
        r = analysts.volume(b, NOW)
        self.assertTrue(any("Weak move" in w for w in r["warnings"]))
        self.assertIn("delivery % (NSE)", r["missing"])
        b = bundle(df, depth={"tot_buy_qty": 9000.0, "tot_sell_qty": 1000.0}, delivery={"pct": 55.0, "as_of": "2026-12-01"})
        r = analysts.volume(b, NOW)
        self.assertTrue(any("90% buy side" in e for e in r["evidence"]))
        self.assertTrue(any("Delivery 55.0%" in e for e in r["evidence"]))

    def test_options_reads_pcr_writers_walls_and_the_build_up(self):
        self.assertEqual(analysts.options(bundle(candles(lambda i: 100.0)))["missing"], ["not an F&O stock"])
        o = {"fno": True, "spot": 100.0, "pcr": 1.4, "pe_oi": 140000, "ce_oi": 100000, "near_ce_chg_oi": 1000,
             "near_pe_chg_oi": 9000, "resistance": {"strike": 110, "oi": 50000}, "support": {"strike": 99.8, "oi": 80000},
             "max_pain": 100, "expiry": "2026-12-29", "days_to_expiry": 27, "atm_iv": 18.5, "iv_change": 1.2}
        board = {"signals": [{"signal": "Open interest", "points": "up", "counts": True,
                              "detail": "OI +12% with the price +1.5%: long build-up"}]}
        r = analysts.options(bundle(candles(lambda i: 100.0), options=o, board=board))
        self.assertEqual((r["direction"], r["buildup"]), ("BULLISH", "long build-up"))
        self.assertEqual(r["levels"]["support"], 99.8)
        self.assertTrue(any("Put wall" in w for w in r["warnings"]))
        r = analysts.options(bundle(candles(lambda i: 100.0), options={**o, "expiry_today": True}))
        self.assertTrue(any("Expiry day" in w for w in r["warnings"]))

    def test_market_context_alignment(self):
        board = {"signals": [{"signal": "Sector index", "points": "down", "counts": True, "detail": "NIFTY IT -2.36%"},
                             {"signal": "Stock Behaviour", "points": "down", "counts": True, "detail": "NIFTYIT down days: down 90%"}]}
        falling = bundle(candles(lambda i: 200 - 0.1 * i), board=board)
        r = analysts.market_context(falling, MARKET)
        self.assertEqual((r["direction"], r["market_alignment"]), ("BEARISH", "WITH"))
        rising = bundle(candles(lambda i: 100 + 0.1 * i), board=board)
        self.assertEqual(analysts.market_context(rising, MARKET)["market_alignment"], "AGAINST")

    def test_news_event_risk(self):
        b = bundle(candles(lambda i: 100.0))
        self.assertEqual(analysts.news(b, MARKET, NOW)["event_risk"], "LOW")
        mk = {**MARKET, "events": [{"title": "Q3 results", "time": "", "impact": "HIGH", "symbols": ["TST"]}]}
        self.assertEqual(analysts.news(b, mk, NOW)["event_risk"], "HIGH")
        filing = {"kind": "filing", "title": "Outcome of Board Meeting - Financial Results", "time": NOW.isoformat(),
                  "label": "neutral", "score": 0, "important": True}
        self.assertEqual(analysts.news(bundle(candles(lambda i: 100.0), news={"fresh": [filing]}), MARKET, NOW)["event_risk"], "HIGH")
        good = [{"kind": "news", "title": "Broker upgrade", "time": NOW.isoformat(), "label": "positive", "score": 2.5}] * 3
        r = analysts.news(bundle(candles(lambda i: 100.0), news={"fresh": good}), MARKET, NOW)
        self.assertEqual((r["direction"], r["event_risk"]), ("BULLISH", "MEDIUM"))
        deal = bundle(candles(lambda i: 100.0), deals=[{"kind": "block", "client": "X", "side": "BUY", "qty": 1e6, "price": 100}])
        self.assertEqual(analysts.news(deal, MARKET, NOW)["event_risk"], "MEDIUM")

    def test_macro_bias_and_risk_windows(self):
        mk = {"fiidii": {"fii": {"net": -2500.0, "buy": 1, "sell": 2, "date": "01-Dec-2026"}, "dii": {"net": 3000.0, "date": "01-Dec-2026"}},
              "participant_oi": {"long_pct": 24.0, "index_futures_long": 24, "index_futures_short": 76, "date": "2026-12-01"},
              "events": [{"title": "US CPI", "time": "19:00", "impact": "HIGH", "symbols": []},
                         {"title": "RBI minutes", "time": "", "impact": "MEDIUM", "symbols": []}]}
        r = analysts.macro(mk, NOW)
        self.assertEqual(r["direction"], "BEARISH")
        self.assertEqual(r["risk_windows"], [{"from": "18:45", "to": "19:15", "event": "US CPI", "impact": "HIGH"}])
        self.assertTrue(any("RBI minutes" in w for w in r["warnings"]))
        self.assertIn("FII/DII cash flows (NSE)", analysts.macro({}, NOW)["missing"])

    def test_weighted_score_skips_analysts_without_data(self):
        reps = {a: analysts.report(a, 0, 0, "") for a in config.ANALYSTS}
        reps["technical"] = analysts.report("technical", -80, 50, "")
        reps["volume"] = analysts.report("volume", -40, 100, "")
        w = analysts.weighted(reps, "TRENDING_DOWN", {"TRENDING_DOWN": {"technical": 1.0, "volume": 0.5}})
        self.assertEqual(w["score"], round((1.0 * -40 + 0.5 * -40) / 1.5, 1))
        self.assertEqual((w["direction"], sorted(w["weights"])), ("BEARISH", ["technical", "volume"]))


# ==========================================================================
def stock_for_plan(price=100.0, **levels):
    t = {"vwap": levels.get("vwap"), "or_high": levels.get("or_high"), "or_low": levels.get("or_low"), "pivots": {}}
    p = {k: levels.get(k) for k in ("pdh", "pdl", "day_high", "day_low", "swing_high", "swing_low")}
    return {"code": "TST.NS", "price": price, "atr_15m": levels.get("atr", 0.4),
            "analysts": {"technical": {"levels": t}, "price_action": {"levels": p}, "options": {"levels": {}}}}


class RiskTests(SimpleTestCase):
    def test_plan_with_a_clear_path_and_one_blocked_by_resistance(self):
        p = risk.plan("BUY", 100.0, stock_for_plan(vwap=99.0, day_low=98.5))
        self.assertTrue(p["valid"])
        self.assertEqual(p["stop_loss"], 98.96)                     # just beyond VWAP 99.0 (0.1 x ATR)
        self.assertEqual(p["target_1"], round(100 + 2 * p["risk_per_share"], 2))
        self.assertEqual(p["risk_reward"], 2.0)
        self.assertIn("VWAP", p["invalidation"])
        p = risk.plan("BUY", 100.0, stock_for_plan(vwap=99.0, pdh=101.0))
        self.assertFalse(p["valid"])
        self.assertIn("previous-day high 101.00 is in the way", p["reject_reason"])
        p = risk.plan("SELL", 100.0, stock_for_plan(atr=0.1))
        self.assertEqual(p["stop_loss"], 100.8)                     # ATR stop widened to the 0.8% minimum
        self.assertEqual(p["target_1"], 98.4)

    def test_minor_levels_block_only_outside_a_trend(self):
        s = stock_for_plan(vwap=101.0, swing_low=99.0)
        s["regime"] = {"regime": "TRENDING_DOWN"}
        self.assertTrue(risk.plan("SELL", 100.0, s)["valid"])        # a trend runs through the last 5m swing low
        s["regime"] = {"regime": "RANGE_BOUND"}
        p = risk.plan("SELL", 100.0, s)
        self.assertFalse(p["valid"])
        self.assertIn("5m swing low 99.00", p["reject_reason"])
        s = stock_for_plan(vwap=101.0, pdl=99.0)
        s["regime"] = {"regime": "TRENDING_DOWN"}
        self.assertFalse(risk.plan("SELL", 100.0, s)["valid"])       # the previous-day low always counts

    def acct(self, **over):
        return {"capital": 100000.0, "balance": 100000.0, "realized_today": 0.0, "day_pnl": 0.0, "positions": [], **over}

    def test_risk_manager_sizes_and_vetoes(self):
        plan = {"entry": 100.0, "risk_per_share": 1.0}
        r = risk.risk_check(plan, self.acct(), [])
        self.assertEqual((r["approved"], r["position_size_qty"], r["risk_amount"]), (True, 1000, 1000.0))
        r = risk.risk_check(plan, self.acct(balance=50000.0), [])
        self.assertEqual((r["position_size_qty"], r["capped_by_cash"]), (500, True))
        self.assertIn("Daily loss limit", risk.risk_check(plan, self.acct(day_pnl=-3500.0), [])["veto_reason"])
        three = [{"code": c, "value": 1.0} for c in "ABC"]
        self.assertIn("3 trades already open", risk.risk_check(plan, self.acct(), three)["veto_reason"])

    def test_exposure_sector_and_direction(self):
        pos = [{"code": "A.NS", "sector": "Tech", "side": "SHORT", "value": 50000.0},
               {"code": "B.NS", "sector": "Tech", "side": "LONG", "value": 50000.0}]
        acct = {"positions": pos}
        self.assertIn("in Tech", risk.exposure_check("C.NS", "Tech", "SELL", 10000.0, acct, [])["veto_reason"])
        self.assertIn("already open", risk.exposure_check("A.NS", "Bank", "SELL", 1.0, acct, [])["veto_reason"])
        self.assertIn("would be short", risk.exposure_check("C.NS", "Bank", "SELL", 90000.0, acct, [])["veto_reason"])
        self.assertTrue(risk.exposure_check("C.NS", "Bank", "SELL", 10000.0, acct, [])["approved"])
        self.assertTrue(risk.exposure_check("C.NS", "Bank", "SELL", 1e6, {"positions": []}, [])["approved"])   # the first trade


# ==========================================================================
def case(code, conv=60):
    return {"company_code": code, "thesis": "t", "supporting_points": [{"point": "p", "source_agent": "technical"}],
            "biggest_weakness": "w", "conviction": conv}


def answers(codes, decisions):
    return {"bull": {"cases": [case(c) for c in codes]}, "bear": {"cases": [case(c) for c in codes]},
            "devil": {"reviews": [{"company_code": c, "stronger_side": "BEAR", "challenges": ["x"], "does_case_survive": True}
                                  for c in codes]},
            "judge": {"decisions": [{"company_code": c, "decision": d, "confidence": conf, "summary": "s",
                                     "deciding_factors": ["f"], "agents_agreeing": ["technical"], "agents_disagreeing": []}
                                    for c, (d, conf) in zip(codes, decisions)]}}


class ClaudeCheckTests(SimpleTestCase):
    def test_answers_are_checked(self):
        codes = ["AAA.NS", "BBB.NS"]
        ok, errors = cl.accept_all(answers(codes, [("BUY", 70), ("NO_TRADE", 40)]), codes)
        self.assertEqual(errors, [])
        self.assertEqual(set(ok["judge"]), set(codes))
        bad = answers(codes, [("BUY", 170), ("SELL", 70)])
        bad["bull"]["cases"][0]["company_code"] = "ZZZ.NS"
        bad["bear"]["cases"][1]["supporting_points"] = []
        bad["judge"]["decisions"][1]["deciding_factors"] = []
        _, errors = cl.accept_all(bad, codes)
        text = " | ".join(errors)
        for word in ("'ZZZ.NS' is not one of the stocks", "bull: cases: no entry for AAA.NS", "at least one supporting point",
                     "AAA.NS confidence: must be a whole number 0-100", "needs its deciding factors"):
            self.assertIn(word, text)
        short = answers(["AAA"], [("SELL", 70)])                     # codes without .NS are matched
        self.assertEqual(cl.accept_all(short, ["AAA.NS"])[1], [])
        self.assertIn("devil: missing", cl.accept_all({k: v for k, v in short.items() if k != "devil"}, ["AAA.NS"])[1])

    def test_brief_holds_only_debated_stocks_without_candles(self):
        run = {"id": "r", "started": NOW.isoformat(), "market": {"summary": "m"}, "macro": {"direction": "NEUTRAL", "score": 0},
               "stocks": [{"code": "A.NS", "debated": True, "gates": {"timing": {"reason": "ok"}, "sanity": {"notes": []}},
                           "regime": {"regime": "RANGE_BOUND"}, "weighted": {"score": 1},
                           "analysts": {"technical": {"direction": "NEUTRAL", "score": 0, "confidence": 50,
                                                      "levels": {"vwap": 1}, "x": 1},
                                        "ml": {"direction": "NEUTRAL", "score": 0, "confidence": 0},
                                        "macro": {"confidence": 60}}},
                          {"code": "B.NS", "debated": False}]}
        b = cl.brief(run)
        self.assertEqual([s["company_code"] for s in b["stocks"]], ["A.NS"])
        self.assertEqual(b["stocks"][0]["analysts"],
                         {"technical": {"direction": "NEUTRAL", "score": 0, "confidence": 50, "levels": {"vwap": 1}}})
        self.assertEqual(b["stocks"][0]["silent_analysts"], ["ml"])           # nothing to go on: named, not sent
        self.assertIn("NO TRADE", cl.judge_system())
        self.assertIn("history", cl.SOURCES)


# ==========================================================================
class FinishTests(SimpleTestCase):
    def run_record(self):
        def stock(code, sector, risk_level="LOW"):
            s = stock_for_plan(100.0, vwap=101.0, day_high=101.2)
            s.update({"code": code, "name": code, "sector": sector, "debated": True, "final": None,
                      "regime": {"regime": "TRENDING_DOWN", "strength": 60, "recommended_strategy": "trend-following"},
                      "weighted": {"score": -30, "direction": "BEARISH"}})
            s["analysts"]["news"] = {"event_risk": risk_level}
            s["analysts"]["price_action"]["breakouts"] = [{"kind": "breakdown below", "level": "previous-day low", "status": "confirmed"}]
            return s
        return {"id": "20261202-110000", "started": NOW.isoformat(), "status": "analysed",
                "stocks": [stock("AAA.NS", "Tech"), stock("BBB.NS", "Bank"), stock("CCC.NS", "Auto", "HIGH"),
                           stock("DDD.NS", "Tech"), {"code": "EEE.NS", "debated": False,
                                                     "final": {"decision": "NO_TRADE", "vetoed_by": "sanity"}}]}

    def test_vetoes_plans_and_sizes(self):
        run = self.run_record()
        codes = ["AAA.NS", "BBB.NS", "CCC.NS", "DDD.NS"]
        ans, errors = cl.accept_all(answers(codes, [("SELL", 75), ("BUY", 55), ("SELL", 90), ("SELL", 85)]), codes)
        self.assertEqual(errors, [])
        acct = {"capital": 100000.0, "balance": 100000.0, "realized_today": 0.0, "day_pnl": 0.0, "positions": []}
        out = pipeline.finish(run, ans, by="test", publish=False, save=False, now=NOW, acct=acct, price=lambda c, f: 100.0)
        final = {s["code"]: s["final"] for s in out["stocks"]}
        # Rs 1,000 risk (1% of 1,00,000) / Rs 1.04 a share (stop 101.04 beyond VWAP 101.0) = 961 shares
        self.assertEqual((final["AAA.NS"]["decision"], out["stocks"][0]["order"]["risk_qty"]), ("SELL", 961))
        self.assertEqual(final["BBB.NS"]["vetoed_by"], "judge")             # confidence 55 < 60
        self.assertEqual(final["CCC.NS"]["vetoed_by"], "news")              # HIGH event risk
        self.assertEqual(final["DDD.NS"]["vetoed_by"], "exposure")          # a second short: 100% short
        self.assertEqual(final["EEE.NS"]["vetoed_by"], "sanity")
        self.assertEqual((out["status"], out["orders"], out["would_order"]), ("decided", 0, 1))
        plan = out["stocks"][0]["plan"]
        self.assertEqual((plan["stop_loss"], plan["valid"]), (101.04, True))   # beyond VWAP 101.0
        self.assertEqual(pipeline.conviction(75), "Medium")
        self.assertEqual((pipeline.conviction(80), pipeline.conviction(64)), ("Higher", "Low"))


# ==========================================================================
class TempDirMixin:
    def temp_dirs(self):
        d = Path(tempfile.mkdtemp())
        for name in ("ORDERS_FILE", "RUNS_DIR", "LATEST_FILE", "EVENTS_FILE", "WEIGHTS_FILE", "SUGGESTIONS_FILE",
                     "JOURNAL_DIR", "REVIEWS_DIR", "CACHE_DIR", "OPTIONS_RUNS_DIR", "OPTIONS_LATEST_FILE",
                     "OPTIONS_DECIDED_FILE"):
            p = mock.patch.object(config, name, d / name.lower().replace("_file", ".json").replace("_dir", ""))
            p.start()
            self.addCleanup(p.stop)
        return d


class LearningTests(TempDirMixin, SimpleTestCase):
    def setUp(self):
        self.temp_dirs()

    def entry(self, signals, decision="SELL", order=True, regime="TRENDING_DOWN", t=NOW):
        return {"run_id": "r1", "time": t.isoformat(), "code": "AAA.NS", "regime": regime, "setup_type": "trend-following short",
                "decision": decision, "signals": {k: {"direction": v} for k, v in signals.items()},
                "judge": {"decision": decision}, "order": {"side": decision, "stop_pct": 1.0, "target_pct": 2.0} if order else None}

    def bars(self, closes):
        start = datetime.combine(NOW.date(), time(11, 5), tzinfo=IST)
        return [(start + timedelta(minutes=5 * i), c, c + 0.1, c - 0.1, c) for i, c in enumerate(closes)]

    def test_review_scores_the_journal_and_the_agents(self):
        learning.add_journal(NOW.date(), [self.entry({"technical": "BEARISH", "news": "BULLISH", "volume": "NEUTRAL"})])
        rev = learning.review_day(NOW.date(), bars=lambda code, day: self.bars([100.0, 99.5, 99.0, 97.9, 97.5]))
        e = learning.load_journal(NOW.date())[0]
        self.assertEqual(e["outcome"]["actual"], "DOWN")
        self.assertEqual((e["outcome"]["trade"]["how"], e["outcome"]["trade"]["r"]), ("target", 2.0))
        acc = {(r["agent"], r["regime"]): (r["matches"], r["signals"]) for r in rev["per_agent_accuracy"]}
        self.assertEqual(acc[("technical", "ALL")], (1, 1))
        self.assertEqual(acc[("news", "TRENDING_DOWN")], (0, 1))
        self.assertEqual(acc[("judge", "ALL")], (1, 1))
        self.assertNotIn(("volume", "ALL"), acc)
        self.assertEqual((rev["daily_stats"]["trades"], rev["daily_stats"]["wins"], rev["daily_stats"]["avg_r"]), (1, 1, 2.0))
        self.assertIsNone(learning.review_day(date(2026, 1, 1)))

    def test_missed_days_are_reviewed_when_the_server_next_runs(self):
        mon, tue, wed = date(2026, 11, 30), date(2026, 12, 1), NOW.date()
        for d in (mon, tue, wed):
            learning.add_journal(d, [self.entry({"technical": "BEARISH"}, t=datetime.combine(d, time(11, 0), tzinfo=IST))])
        self.assertEqual(learning.days_to_review(NOW), [mon, tue])                   # today isn't over at 11:00
        evening = NOW.replace(hour=15, minute=40)
        self.assertEqual(learning.days_to_review(evening), [mon, tue, wed])
        has = {tue, wed}                                                             # Monday's candles can't be read

        def bars(code, day):
            start = datetime.combine(day, time(11, 5), tzinfo=IST)
            return [(start + timedelta(minutes=5 * i), x, x, x, x) for i, x in enumerate([100.0, 99.0])] if day in has else []
        review = learning.review_day
        with mock.patch.object(pipeline, "_review_tried", {}), \
             mock.patch.object(learning, "review_day", side_effect=lambda d: review(d, bars=bars)) as rv, \
             mock.patch.object(learning, "reviewed", side_effect=lambda d: learning.load_review(d) is not None):
            self.assertEqual(pipeline.maybe_review(evening), tue)                     # one day a round, Monday skipped
            self.assertEqual(pipeline.maybe_review(evening), wed)
            self.assertIsNone(pipeline.maybe_review(evening))
            self.assertEqual(rv.call_count, 3)                                        # Monday isn't tried again at once
            self.assertIsNone(learning.load_review(mon))                              # and no empty review was saved for it
            has.add(mon)
            self.assertEqual(pipeline.maybe_review(evening + timedelta(minutes=31)), mon)
        self.assertEqual(learning.load_suggestions()["date"], wed.isoformat())        # suggested from all of them, as of today

    def test_a_review_made_during_the_day_is_not_the_days_review(self):
        day = NOW.date()
        learning.add_journal(day, [self.entry({"technical": "BEARISH"})])
        path = config.REVIEWS_DIR / f"{day.isoformat()}.json"
        learning._write(path, {"made": NOW.replace(hour=13).isoformat()})
        self.assertEqual(learning.days_to_review(NOW.replace(hour=16)), [day])
        learning._write(path, {"made": NOW.replace(hour=15, minute=36).isoformat()})
        self.assertEqual(learning.days_to_review(NOW.replace(hour=16)), [])
        with mock.patch("paper_trading.claude_record.saved_candles", return_value=["kept"]), \
             mock.patch("paper_trading.claude_record.day_candles", return_value=["not kept"]):
            with mock.patch.object(learning, "closed", return_value=False):
                self.assertEqual(learning._bars("AAA.NS", day), ["not kept"])         # half a day is never kept on disk
            with mock.patch.object(learning, "closed", return_value=True):
                self.assertEqual(learning._bars("AAA.NS", day), ["kept"])

    def test_suggestions_need_samples_move_at_most_0_1_and_wait_for_approval(self):
        rows = [{"agent": "technical", "regime": "TRENDING_DOWN", "signals": 10, "matches": 9},
                {"agent": "news", "regime": "TRENDING_DOWN", "signals": 10, "matches": 2},
                {"agent": "volume", "regime": "TRENDING_DOWN", "signals": 3, "matches": 3}]
        learning._write(config.REVIEWS_DIR / f"{NOW.date().isoformat()}.json", {"per_agent_accuracy": rows})
        s = learning.suggest(NOW.date())
        got = {x["agent_id"]: (x["old_weight"], x["new_weight"]) for x in s["suggested_weights"]}
        self.assertEqual(got, {"news": (1.0, 0.9)})          # technical is already at the 1.0 cap; volume has 3 signals
        self.assertEqual(learning.load_weights()["TRENDING_DOWN"]["news"], 1.0)          # not applied by itself
        sid = s["suggested_weights"][0]["id"]
        done = learning.decide_suggestions({sid}, True, now=NOW)
        self.assertEqual(done[0]["status"], "approved")
        self.assertEqual(learning.load_weights()["TRENDING_DOWN"]["news"], 0.9)
        again = learning.suggest(NOW.date())                       # 20% again: suggests 0.8, but 0.1 moved today already
        done = learning.decide_suggestions({again["suggested_weights"][0]["id"]}, True, now=NOW)
        self.assertEqual(done[0]["status"], "blocked")
        self.assertEqual(learning.load_weights()["TRENDING_DOWN"]["news"], 0.9)
        nxt = learning.decide_suggestions({again["suggested_weights"][0]["id"]}, True, now=NOW + timedelta(days=1))
        self.assertEqual(nxt, [])                                  # a blocked suggestion is no longer pending
        r = learning.suggest(NOW.date())
        learning.decide_suggestions({r["suggested_weights"][0]["id"]}, False, now=NOW)
        self.assertEqual(learning.load_suggestions()["suggested_weights"][0]["status"], "rejected")

    def test_journal_entry(self):
        run = {"id": "r9", "started": NOW.isoformat()}
        s = {"code": "AAA.NS", "name": "A", "sector": "Tech", "price": 100.0,
             "regime": {"regime": "TRENDING_DOWN", "recommended_strategy": "trend-following"},
             "analysts": {"technical": {"direction": "BEARISH", "score": -60, "confidence": 70},
                          "price_action": {"breakouts": [{"kind": "breakdown below", "level": "previous-day low", "status": "confirmed"}]}},
             "weighted": {"score": -30, "direction": "BEARISH"}, "judge": {"decision": "SELL", "confidence": 75, "summary": "Bears win."},
             "final": {"decision": "SELL"}, "plan": {"invalidation": "A 15-minute close above 101."},
             "order": {"stop_pct": 1.0, "target_pct": 2.0, "risk_qty": 10}}
        e = learning.journal_entry(run, s)
        self.assertEqual(e["setup_type"], "trend-following short - breakdown below the previous-day low")
        self.assertEqual((e["summary"], e["invalidation"]), ("Bears win.", "A 15-minute close above 101."))
        self.assertIn("TRENDING_DOWN", e["tags"])
        self.assertEqual(e["order"], {"side": "SELL", "stop_pct": 1.0, "target_pct": 2.0, "qty": 10})


class LiveListTests(TempDirMixin, SimpleTestCase):
    """The stocks of a run come from all of the Live page's lists."""
    def setUp(self):
        self.temp_dirs()
        five = mock.Mock()                                         # every stock has 5x margin, except NOMARGIN
        five.filter.side_effect = lambda code__in: mock.Mock(
            values_list=lambda *a, **k: [x for x in code__in if x != "NOMARGIN.NS"])
        p = mock.patch("paper_trading.claude_board.five_x_stocks", return_value=five)
        p.start()
        self.addCleanup(p.stop)

    def day(self):
        mover = lambda s, pct, cr="50 Cr": {"symbol": s, "net_price": pct, "ltp": 100.0, "turnover": cr}
        active = lambda s, pct, price=100.0: {"symbol": s, "pChange": pct, "lastPrice": price, "value_cr": 500}
        scan = lambda s, pct: {"nsecode": s, "scan-column-default-close": 500.0, "scan-column-default-percent-change": pct}
        live = {"gainers": [mover("ROCKET", 12.0), mover("CLIMB", 3.9), mover("NOMARGIN", 3.8), mover("THIN", 3.7, "2 Cr"), mover("UP", 1.0)],
                "loosers": [mover("CRASH", -9.0), mover("SLIP", -2.5)],
                "most_active_value": [active("BIG", 5.2), active("HEAVY", 0.4), active("UP", 1.0)],
                "most_active_volume": [active("PENNY", 1.0, 15.0), active("BUSY", -1.0)],
                "pdh_data": [scan("BIG", 5.2), scan("BREAK", 2.0)], "pdl_data": [scan("DROP", -1.5)],
                "open_intrest": [{"symbol": "BUILD", "avgInOI": 20, "underlyingValue": 250.0}]}
        why = {"ROCKET": ["top gainer +12.00%"], "CRASH": ["top loser -9.00%"], "BIG": ["most active by value", "PDH scan"],
               "HEAVY": ["most active by value"], "UP": ["most active by value"], "PENNY": ["most active by volume"],
               "BUSY": ["most active by volume"], "BREAK": ["PDH scan"], "DROP": ["PDL scan"], "BUILD": ["open interest +20%"]}
        return mock.Mock(live=live, codes=[f"{k}.NS" for k in why], why={f"{k}.NS": [f"Live: {x}" for x in v] for k, v in why.items()})

    def test_every_list_gives_a_stock_and_the_far_gone_come_last(self):
        day = self.day()
        lists = data.live_lists(day)
        got = {x["key"]: ([c.removesuffix(".NS") for c in x["codes"]], x["near"]) for x in lists}
        self.assertEqual(got["pdh"], (["BREAK", "BIG"], 1))                      # BIG is on two lists, but +5.2%
        self.assertEqual(got["value"], (["UP", "HEAVY", "BIG"], 2))              # UP is a top gainer too
        self.assertEqual(got["volume"], (["BUSY"], 1))                           # PENNY is under Rs 50
        self.assertEqual(got["gainers"], (["UP", "CLIMB", "ROCKET"], 2))         # CLIMB wasn't among Day's own movers
        self.assertEqual(got["losers"], (["SLIP", "CRASH"], 1))
        self.assertEqual((got["pdl"], got["oi"]), ((["DROP"], 1), (["BUILD"], 1)))
        self.assertEqual(day.why["CLIMB.NS"], ["Live: top gainer +3.90%"])       # the Live Page Agent reads it
        self.assertEqual([c.removesuffix(".NS") for c in data.rank(lists)],
                         ["BREAK", "DROP", "BUILD", "UP", "BUSY", "CLIMB", "SLIP", "HEAVY", "BIG", "ROCKET", "CRASH"])
        wide = data.live_lists(self.day(), {**config.cfg(), "chase_pct": 6.0})
        self.assertEqual(wide[0]["codes"][0], "BIG.NS")

    def test_empty_lists_are_passed_over(self):
        day = mock.Mock(live={"pdh_data": []}, codes=["AAA.NS"], why={"AAA.NS": ["Live: below previous-day low & VWAP (PDL scan)"]})
        lists = data.live_lists(day)
        self.assertEqual([(x["key"], x["near"]) for x in lists if x["codes"]], [("pdl", 1)])
        self.assertEqual(data.rank(lists), ["AAA.NS"])
        self.assertEqual(data.rank([]), [])

    def test_a_run_keeps_its_lists_and_every_pick_of_the_2_0_board(self):
        lists = [{"key": "pdh", "name": "PDH", "codes": [f"P{i}.NS" for i in range(6)], "near": 6},
                 {"key": "pdl", "name": "PDL", "codes": ["Q0.NS"], "near": 1}]
        mk = {"events": [], "missing": [], "backdrop": {}}
        rep = {"direction": "NEUTRAL", "score": 0, "confidence": 0}
        with mock.patch("paper_trading.claude_debate.Day"), mock.patch.object(pipeline.data, "market", return_value=mk), \
             mock.patch.object(pipeline.data, "live_lists", return_value=lists), \
             mock.patch.object(pipeline.data, "depth_many", return_value={}), \
             mock.patch.object(pipeline.data, "stock", side_effect=lambda d, code, *a: {"code": code, "why": [], "quote": {"ltp": 100.0}}), \
             mock.patch.object(pipeline, "_analyse_stock", side_effect=lambda b, *a: {"code": b["code"], "why": b["why"], "debated": True}), \
             mock.patch.object(pipeline.analysts, "macro", return_value=rep), \
             mock.patch.object(pipeline.cp, "global_markets", return_value=rep), \
             mock.patch.object(pipeline, "_board2_picks", return_value=["P3.NS", "P0.NS", "NEW.NS"]):
            run = pipeline.analyse(count=3, now=NOW, stage=lambda t: None, indices=[])
        self.assertEqual([s["code"] for s in run["stocks"]], ["P0.NS", "Q0.NS", "P1.NS", "P3.NS", "NEW.NS"])   # P3: lower on the list
        self.assertEqual(run["live_lists"], [{"key": "pdh", "name": "PDH", "stocks": 6, "near": 6, "checked": ["P0.NS", "P1.NS", "P3.NS"]},
                                             {"key": "pdl", "name": "PDL", "stocks": 1, "near": 1, "checked": ["Q0.NS"]}])


class WatchTests(TempDirMixin, SimpleTestCase):
    def setUp(self):
        self.temp_dirs()

    def stock(self, code, decision="NO_TRADE", confidence=40, side="BEAR", vetoed=None, plan=None, final="NO_TRADE"):
        return {"code": code, "name": code, "kind": "stock", "price": 100.0, "debated": True, "plan": plan,
                "judge": {"decision": decision, "confidence": confidence, "summary": f"{code} summary"},
                "devil": {"stronger_side": side}, "weighted": {"direction": "BEARISH"},
                "final": {"decision": final, "vetoed_by": vetoed, "reason": "why" if vetoed else None}}

    def blocked(self, code, issues, direction="BEARISH", by="sanity"):
        return {"code": code, "debated": False, "price": 100.0, "gates": {"sanity": {"issues": issues}},
                "weighted": {"direction": direction}, "final": {"decision": "NO_TRADE", "vetoed_by": by, "reason": " ".join(issues)}}

    def save(self, hour, stocks, status="decided", orders=0):
        t = NOW.replace(hour=hour)
        pipeline.save_run({"id": t.strftime("%Y%m%d-%H%M%S"), "started": t.isoformat(), "finished": t.isoformat(),
                           "status": status, "orders": orders, "stocks": stocks})

    def test_near_misses_of_a_run(self):
        wall = {"valid": False, "entry": 99.8, "stop_loss": 101.0, "target_1": 99.0, "target_2": None}
        far = {"valid": False, "entry": 99.8, "stop_loss": 101.0, "target_1": 97.4, "target_2": 96.2}   # past the day's range
        low = ["Low liquidity: Rs 1.2 crore traded today (200,000 shares), under the Rs 3 crore minimum."]
        self.save(10, [
            self.stock("WALL.NS", "SELL", 61, vetoed="planner", plan=wall), self.stock("FAR.NS", "SELL", 64, vetoed="planner", plan=far),
            self.stock("UNSURE.NS", "BUY", 52, "BULL", vetoed="judge"), self.stock("CLOSE.NS", confidence=55, side="BULL"),
            self.stock("WEAK.NS", confidence=54), self.stock("NEITHER.NS", confidence=58, side="NEITHER"),
            self.stock("DONE.NS", "SELL", 70, final="SELL"),
            self.blocked("THIN.NS", low), self.blocked("FLAT.NS", low, "NEUTRAL"), self.blocked("STALE.NS", low + ["Stale data: x"]),
            self.blocked("EARLY.NS", [], by="timing")])
        w = watch.today(NOW)
        self.assertEqual([(r["code"], r["side"], r["stopped_by"], r["level"]) for r in w["watch"]],
                         [("FAR.NS", "SELL", "planner", None), ("WALL.NS", "SELL", "planner", 99.0),
                          ("UNSURE.NS", "BUY", "judge", None), ("CLOSE.NS", "BUY", "judge", None), ("THIN.NS", "SELL", "sanity", None)])
        self.assertEqual((w["runs"], w["orders"], w["last_orders"]), (1, 0, 0))
        self.assertEqual((w["watch"][1]["price"], w["watch"][1]["stop"], w["watch"][3]["reason"]), (99.8, 101.0, "CLOSE.NS summary"))

    def test_the_newest_decided_run_of_the_day_counts(self):
        self.assertEqual(watch.today(NOW), {"date": "2026-12-02", "runs": 0, "last": None, "last_orders": 0, "orders": 0, "watch": []})
        self.save(10, [self.stock("AAA.NS", confidence=58), self.stock("BBB.NS", confidence=57), self.stock("CCC.NS", confidence=56)])
        self.save(11, [self.stock("AAA.NS", confidence=30), self.stock("BBB.NS", "SELL", 70, final="SELL")], orders=1)
        self.save(12, [self.stock("CCC.NS", confidence=20)], status="analysed")            # not decided yet
        w = watch.today(NOW)
        self.assertEqual([r["code"] for r in w["watch"]], ["CCC.NS"])
        self.assertEqual((w["runs"], w["orders"], w["last_orders"], w["last"]), (2, 1, 1, NOW.isoformat()))
        self.assertEqual(watch.today(NOW + timedelta(days=1))["watch"], [])


class MissedOrderTests(TempDirMixin, BaseCase):
    """The near misses kept in the database, their replay and the Missed Orders page."""
    WALL = {"valid": False, "entry": 100.0, "stop_loss": 101.0, "target_1": 99.0, "target_2": None, "stop_pct": 1.0}

    def setUp(self):
        super().setUp()
        self.temp_dirs()
        missed._tried.update(key=None, at=None)

    stock = WatchTests.stock

    def run_at(self, hour, *stocks, minute=0, **over):
        t = NOW.replace(hour=hour, minute=minute)
        run = {"id": t.strftime("%Y%m%d-%H%M%S"), "started": t.isoformat(), "finished": t.isoformat(), "status": "decided",
               "orders": 0, "stocks": list(stocks), **over}
        missed.record(run)
        return run

    def row(self, code="AAA.NS", side="SELL"):
        from .models import MissedOrder
        return MissedOrder.objects.get(code=code, side=side)

    def bars(self, *closes, start=time(10, 0)):
        t0 = datetime.combine(NOW.date(), start, tzinfo=IST)
        return [(t0 + timedelta(minutes=5 * i), c, c + 0.1, c - 0.1, c) for i, c in enumerate(closes)]

    def test_a_row_keeps_every_run_and_the_closest_call(self):
        self.run_at(10, self.stock("AAA.NS", confidence=57), self.stock("FAR.NS", confidence=30))
        self.run_at(11, self.stock("AAA.NS", "SELL", 61, vetoed="planner", plan=self.WALL))
        self.run_at(12, self.stock("AAA.NS", confidence=55))
        r = self.row()
        self.assertEqual((r.day, r.first_at, r.first_price), (NOW.date(), NOW.replace(hour=10), 100.0))
        self.assertEqual((r.judge, r.confidence, r.stopped_by, r.level, r.best_at), ("SELL", 61, "planner", 99.0, NOW))
        self.assertEqual((r.status, len(r.sightings)), (r.LISTED, 3))
        self.assertEqual((r.planned, r.stop_pct, r.target_pct), (False, 0.8, 1.6))       # no plan yet when it was first listed
        self.assertEqual(type(r).objects.count(), 1)

    def test_dropped_then_ordered(self):
        self.run_at(10, self.stock("AAA.NS", confidence=57), self.stock("BBB.NS", confidence=57))
        self.run_at(11, self.stock("AAA.NS", confidence=40), self.stock("BBB.NS", "SELL", 66, final="SELL"))
        self.run_at(12, self.stock("AAA.NS", confidence=30), self.stock("BBB.NS", confidence=56))
        a, b = self.row(), self.row("BBB.NS")
        self.assertEqual((a.status, a.status_at), (a.DROPPED, NOW))                        # when it first fell off
        self.assertEqual((b.status, b.status_at), (b.ORDERED, NOW))                        # ordered stays ordered
        self.run_at(13, self.stock("AAA.NS", confidence=58))
        self.assertEqual(self.row().status, a.LISTED)                                      # back on the list
        out = missed.history(NOW.date(), NOW.date())
        self.assertEqual([x.code for x in out["days"][0]["rows"]], ["AAA.NS"])             # an ordered one wasn't missed

    def test_recording_again_changes_nothing_and_a_new_decision_replaces_the_old(self):
        runs = [self.run_at(10, self.stock("AAA.NS", confidence=57)), self.run_at(11, self.stock("AAA.NS", confidence=40))]
        before = {f.name: getattr(self.row(), f.name) for f in self.row()._meta.fields}
        for r in runs:
            missed.record(r)
        self.assertEqual({f.name: getattr(self.row(), f.name) for f in self.row()._meta.fields}, before)
        self.run_at(10, self.stock("AAA.NS", confidence=20))                               # the first run decided again
        self.assertEqual(type(self.row_or_none()), type(None))

    def row_or_none(self, code="AAA.NS"):
        from .models import MissedOrder
        return MissedOrder.objects.filter(code=code).first()

    def test_undecided_and_option_runs_are_left_out(self):
        self.run_at(10, self.stock("AAA.NS", confidence=57), status="analysed")
        self.run_at(11, self.stock("AAA.NS", confidence=57), mode="options")
        self.assertIsNone(self.row_or_none())

    def test_replayed_from_the_first_listing(self):
        self.run_at(10, self.stock("AAA.NS", confidence=57), self.stock("BBB.NS", "SELL", 62, vetoed="planner", plan=self.WALL),
                    self.stock("NONE.NS", confidence=57), self.stock("IDX.IDX", confidence=57, side="BULL") | {"kind": "index"}, minute=2)
        data_ = {"AAA.NS": self.bars(90, 100, 99, 98, 97), "BBB.NS": self.bars(90, 100, 101.2, 95), "NONE.NS": [],
                 "IDX.IDX": self.bars(90, 100, 100.2, 100.3)}
        asked = []

        def bars(code, day):
            asked.append((code, day))
            return data_[code]
        self.assertEqual(missed.score(NOW.replace(hour=15, minute=34), bars=bars), {"scored": 0, "left": 0})    # not closed yet
        done = missed.score(NOW.replace(hour=15, minute=36), bars=bars)
        self.assertEqual((done, len(asked)), ({"scored": 3, "left": 1}, 4))
        a, b, i = self.row(), self.row("BBB.NS"), self.row("IDX.IDX", "BUY")
        self.assertEqual((a.result, a.how, a.entry, a.exit, a.pct, a.move_pct), ("profit", "target", 100, 98.4, 1.6, 3.0))
        self.assertEqual((b.result, b.how, b.pct, b.move_pct, b.planned), ("loss", "stop loss", -1.0, 5.0, True))
        self.assertEqual((i.result, i.how, i.stop_pct, i.target_pct), ("profit", "square-off", 0.35, 0.7))
        self.assertEqual(self.row("NONE.NS").result, "")                                   # tried again later
        self.assertEqual(missed.score(NOW.replace(hour=15, minute=40), bars=bars), {"scored": 0, "left": 1})
        self.run_at(9, self.stock("AAA.NS", confidence=55), minute=40)                     # an earlier first listing: replay again
        self.assertEqual((self.row().result, self.row().pct, self.row().scored_at), ("", None, None))

    def test_a_decided_run_is_saved_and_a_failure_does_not_stop_it(self):
        run = {"id": "20261202-110000", "started": NOW.isoformat(), "status": "analysed", "stocks": []}
        answers_ = {"bull": {}, "bear": {}, "devil": {}, "judge": {}}
        with mock.patch.object(pipeline.missed, "record", side_effect=RuntimeError("locked")) as rec, self.assertLogs(pipeline.log, "ERROR"):
            out = pipeline.finish(run, answers_, by="test", now=NOW, acct={"positions": []})
        rec.assert_called_once_with(out)
        self.assertEqual(pipeline.load_run()["status"], "decided")
        rec.reset_mock()
        with mock.patch.object(pipeline.missed, "record") as rec:
            pipeline.finish(run, answers_, by="test", publish=False, save=False, now=NOW, acct={"positions": []})
        rec.assert_not_called()                                                            # a dry run

    def test_after_the_close_the_day_is_read_again_and_scored_once(self):
        run = self.run_at(10, self.stock("AAA.NS", confidence=57))
        pipeline.save_run(run)
        self.row().delete()                                                                # as if the save had failed
        with mock.patch.object(missed, "score", return_value={"scored": 1, "left": 0}) as score:
            self.assertEqual(missed.maybe_score(NOW.replace(hour=15, minute=36)), {"scored": 1, "left": 0})
            self.assertIsNone(missed.maybe_score(NOW.replace(hour=15, minute=50)))
            self.assertIsNotNone(missed.maybe_score(NOW.replace(hour=16, minute=10)))
        self.assertEqual(score.call_count, 2)
        self.assertIsNotNone(self.row_or_none())
        self.assertFalse(missed.scoring())

    def test_the_page_its_filters_and_the_score_button(self):
        url = reverse("paper_trading:claude_orders_missed")
        with mock.patch.object(svc, "today_ist", return_value=NOW.date()):
            self.assertContains(self.client.get(url), "Nothing saved yet")
            self.run_at(10, self.stock("AAA.NS", confidence=57), self.stock("BBB.NS", "BUY", 62, "BULL", vetoed="planner", plan=self.WALL),
                        self.stock("GONE.NS", "SELL", 70, vetoed="planner", plan=self.WALL))
            self.run_at(11, self.stock("GONE.NS", "SELL", 70, final="SELL"))
            r = self.client.get(url)
            self.assertContains(r, "Missed Orders")
            self.assertEqual([x.code for x in r.context["days"][0]["rows"]], ["BBB.NS", "AAA.NS"])
            self.assertEqual([(a["id"], a["count"]) for a in r.context["agents"]], [("judge", 1), ("planner", 1)])
            self.assertEqual((r.context["range"], r.context["total"]["count"]), ("month", 2))
            for q, codes in (("side=SELL", ["AAA.NS"]), ("by=planner", ["BBB.NS"]), ("side=SELL&by=planner", []),
                             ("range=week&side=x&by=y", ["BBB.NS", "AAA.NS"]), ("range=custom&from=2026-11-01&to=2026-11-30", []),
                             ("range=custom&from=oops&to=oops", ["BBB.NS", "AAA.NS"])):
                r = self.client.get(f"{url}?{q}")
                self.assertEqual(r.status_code, 200, q)
                self.assertEqual([x.code for d in r.context["days"] for x in d["rows"]], codes, q)
        score_url = reverse("paper_trading:claude_orders_missed_score")
        self.assertEqual(self.client.get(score_url).json(), {"started": False, "running": False})
        with mock.patch.object(missed, "start_score", return_value=True) as start:
            self.assertTrue(self.client.post(score_url).json()["started"])
        start.assert_called_once_with()

    def test_the_command_reads_the_saved_runs(self):
        from io import StringIO

        from django.core.management import CommandError, call_command
        pipeline.save_run(self.run_at(10, self.stock("AAA.NS", confidence=57)))
        self.row().delete()
        out = StringIO()
        with mock.patch.object(missed, "score", return_value={"scored": 0, "left": 1}):
            call_command("missed_orders", "--date", "2026-12-02", stdout=out)
            call_command("missed_orders", stdout=out)
        self.assertIn("Runs read: 1 | missed orders kept: 1", out.getvalue())
        with self.assertRaises(CommandError):
            call_command("missed_orders", "--date", "yesterday")


class EventTests(TempDirMixin, SimpleTestCase):
    def setUp(self):
        self.temp_dirs()

    def test_the_calendar_is_checked_and_saved(self):
        saved = data.save_events([{"date": "2026-12-02", "time": "10:00", "title": "RBI policy", "impact": "high"},
                                  {"date": "2026-12-02", "title": "TCS results", "symbols": "tcs, infy.ns"}])
        self.assertEqual([e["title"] for e in saved], ["RBI policy", "TCS results"])
        self.assertEqual((saved[0]["impact"], saved[1]["symbols"]), ("HIGH", ["INFY.NS", "TCS.NS"]))
        self.assertEqual(len(data.events_on(date(2026, 12, 2))), 2)
        for bad, word in (({"date": "02-12-2026", "title": "x"}, "YYYY-MM-DD"), ({"date": "2026-12-02", "title": ""}, "title"),
                          ({"date": "2026-12-02", "title": "x", "time": "25:00"}, "not a time"),
                          ({"date": "2026-12-02", "title": "x", "impact": "HUGE"}, "impact")):
            with self.assertRaisesRegex(ValueError, word):
                data.clean_event(bad)


# ==========================================================================
class PageTests(TempDirMixin, BaseCase):
    def setUp(self):
        super().setUp()
        self.temp_dirs()
        for target, kw in (("paper_trading.surveillance.nse_lists", {"return_value": {}}),
                           ("paper_trading.claude_chat.tools.get_live_quote", {"return_value": {"ltp": 100.0}}),
                           ("market.index_membership.constituents", {"side_effect": OSError("offline")})):
            p = mock.patch(target, **kw)
            p.start()
            self.addCleanup(p.stop)
        svc.add_to_wallet(svc.get_account(2), "100000")

    def test_the_page_and_its_state(self):
        r = self.client.get(reverse("paper_trading:claude_orders_agents"))
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "<title>Claude Agent Orders</title>")
        self.assertContains(r, "window.AgentsPanel")
        r = self.client.get(reverse("paper_trading:claude_orders_agents_state"))
        a = r.json()["agents"]
        self.assertEqual(len(a["registry"]), 29)
        self.assertEqual(len(a["analysts"]), 16)
        self.assertEqual(sum(x["can_veto"] for x in a["registry"]), 4)
        self.assertEqual([x["id"] for x in a["registry"] if x["engine"] == "claude"], ["bull", "bear", "devil", "judge"])

    def test_an_old_list_is_named_but_not_shown_as_todays(self):
        run = {"id": "20261202-110000", "stocks": [{"debated": True}]}
        orders = [{"company_code": "TST", "side": "SELL", "conviction": "Low", "stop_loss": 101.0, "target": 98.0,
                   "reasons": [{"signal": "Judge", "detail": "SELL at 64%"}], "risk_qty": 5,
                   "plan": {"target_2": None, "risk_reward": 2.0, "trailing_rule": "t", "invalidation": "i", "stop_basis": "b"}}]
        now = datetime.now(IST).replace(microsecond=0)
        self.assertEqual(pipeline._publish(run, orders, now)[:2], (1, []))
        url = reverse("paper_trading:claude_orders_agents_state")
        d = self.client.get(url).json()
        self.assertEqual((d["is_today"], len(d["orders"]), d["earlier"]), (True, 1, None))
        saved = json.loads(config.ORDERS_FILE.read_text(encoding="utf-8"))
        saved["session"] = (now.date() - timedelta(days=4)).isoformat()
        config.ORDERS_FILE.write_text(json.dumps(saved), encoding="utf-8")
        d = self.client.get(url).json()
        code = saved["orders"][0]["code"]
        self.assertEqual((d["is_today"], d["orders"]), (False, []))
        self.assertEqual(d["earlier"], {"session": saved["session"], "orders": [{"code": code, "side": "SELL"}]})
        self.assertEqual((d["agents"]["today"]["runs"], d["agents"]["today"]["watch"]), (0, []))
        self.assertContains(self.client.get(reverse("paper_trading:claude_orders_agents")), 'id="agWatch"')
        self.assertNotContains(self.client.get(reverse("paper_trading:claude_orders")), 'id="agWatch"')

    def test_run_needs_a_key_for_the_claude_agents_and_validates_input(self):
        with mock.patch("paper_trading.agents.views.agent.has_credentials", return_value=False):
            r = self.post(reverse("paper_trading:claude_orders_agents_run"), {"what": "all"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("/agent-orders", r.json()["error"])
        r = self.post(reverse("paper_trading:claude_orders_agents_run"), {"what": "analyse", "count": 40})
        self.assertEqual(r.status_code, 400)
        with mock.patch.object(pipeline, "start", return_value=True) as start:
            r = self.post(reverse("paper_trading:claude_orders_agents_run"), {"what": "analyse", "count": 5, "codes": "tcs, infy"})
        self.assertEqual(r.status_code, 202)
        start.assert_called_once_with("analyse", count=5, codes=["TCS", "INFY"])

    def test_events_and_weights_endpoints(self):
        r = self.post(reverse("paper_trading:claude_orders_agents_events"),
                      {"events": [{"date": "2026-12-02", "title": "US CPI", "time": "19:00"}]})
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(r.json()["events"][0]["impact"], "HIGH")
        r = self.post(reverse("paper_trading:claude_orders_agents_events"), {"events": [{"date": "x", "title": "y"}]})
        self.assertEqual(r.status_code, 400)
        r = self.post(reverse("paper_trading:claude_orders_agents_weights"), {"action": "approve", "ids": ["nope"]})
        self.assertEqual((r.status_code, r.json()["done"]), (200, []))

    def test_published_orders_land_in_the_agents_list_and_can_be_placed(self):
        run = {"id": "20261202-110000", "stocks": [{"debated": True}]}
        orders = [{"company_code": "TST", "side": "BUY", "conviction": "Medium", "stop_loss": 99.0, "target": 102.0,
                   "reasons": [{"signal": "Judge", "detail": "BUY at 70%"}], "risk_qty": 12,
                   "plan": {"target_2": 103.0, "risk_reward": 2.0, "trailing_rule": "t", "invalidation": "i", "stop_basis": "b"}}]
        now = datetime.now(IST).replace(microsecond=0)
        n, errors, built = pipeline._publish(run, orders, now)
        self.assertEqual((n, errors), (1, []))
        saved = json.loads(config.ORDERS_FILE.read_text(encoding="utf-8"))
        o = saved["orders"][0]
        self.assertEqual((saved["source"], o["risk_qty"], o["stop_pct"], o["target_pct"]), (config.SOURCE, 12, 1.0, 2.0))
        self.assertTrue(o["id"].startswith("agents-") and o["id"].endswith("-TST-BUY"))
        from .models import ClaudeOrderList
        self.assertEqual(ClaudeOrderList.objects.get().payload["source"], config.SOURCE)
        from .tests import live_frame
        with mock.patch.object(svc, "get_market_status", return_value="OPEN"), \
             mock.patch.object(svc, "fetch_live_today", return_value=live_frame(1, close=100.1)):
            r = self.post(reverse("paper_trading:claude_orders_agents_place"), {"id": o["id"], "quantity": 12})
        self.assertEqual(r.status_code, 200, r.content)


# ==========================================================================
from .agents import components as cp
from .agents import indexes as ix


def past_session(day, m1, m2, n=75):
    """One 5-minute session from 100: m1 % by 11:00, then m2 % more by 15:15."""
    rows, o = [], 100.0
    for j in range(n):
        t = datetime.combine(day, time(9, 15)) + timedelta(minutes=5 * j)
        c = 100 + m1 * j / 21 if j <= 21 else (100 + m1) * (1 + m2 / 100 * min(1.0, (j - 21) / 51))
        rows.append({"timestamp": t, "open": o, "high": max(o, c) + 0.05, "low": min(o, c) - 0.05, "close": c, "volume": 1000.0})
        o = c
    return rows


def weekdays_before(day, n):
    out, d = [], day
    while len(out) < n:
        d -= timedelta(days=1)
        if d.weekday() < 5:
            out.append(d)
    return out[::-1]


class ComponentTests(SimpleTestCase):
    def test_historical_pattern_reads_how_similar_days_went_on(self):
        days = weekdays_before(NOW.date(), 40)
        rows = []
        for k, d in enumerate(days):
            m1, m2 = ((-1.0, -0.5) if k < 24 else (-0.8, 0.4) if k < 30 else (1.0, 0.3))
            rows += past_session(d, m1, m2)
        hist = pd.DataFrame(rows)
        today = pd.DataFrame(past_session(NOW.date(), -1.0, 0, n=22))
        st = cp.same_time_study(hist, today)
        self.assertEqual((st["sessions"], st["n"], st["clock"]), (40, 30, "11:00"))
        self.assertAlmostEqual(st["cont"], 0.8)
        self.assertAlmostEqual(st["base"], 0.6)
        r = cp.history({"candles": today, "history5": hist}, NOW)
        self.assertEqual(r["direction"], "BEARISH")                 # 80% kept falling vs 60% of all sessions
        self.assertEqual(r["score"], -60)
        self.assertIn("kept going its way 80% of the time (all sessions: 60%)", r["evidence"][0])
        few = cp.history({"candles": today, "history5": hist.iloc[:75 * 10]}, NOW)
        self.assertEqual(few["confidence"], 0)

    def ranges(self):
        r = [9.9] + [1.0, 2.0, 3.0, 4.0] * 25                       # the first day has no previous close: not counted
        d0 = date(2026, 6, 1)
        return pd.DataFrame({"date": [d0 + timedelta(days=i) for i in range(len(r))], "open": 100.0,
                             "high": [100 + x / 2 for x in r], "low": [100 - x / 2 for x in r], "close": 100.0})

    def test_day_range_room_and_projection(self):
        q = {"ltp": 98.3, "day_high": 101.0, "day_low": 98.0, "day_open": 100.0, "previous_day": {"close": 100.0}}
        r = cp.day_range({"daily_rows": self.ranges(), "quote": q}, NOW)
        self.assertEqual((r["median_pct"], r["p90_pct"], r["used_pct"]), (2.5, 4.0, 3.0))
        self.assertEqual((r["proj_low"], r["proj_high"], r["x90_low"]), (97.0, 102.0, 97.0))   # past the median: a p90 day
        self.assertEqual(r["direction"], "BULLISH")                 # range spent, sitting at the low
        self.assertTrue(any("Range spent at the low" in w for w in r["warnings"]))
        wide = cp.day_range({"daily_rows": self.ranges(), "quote": {**q, "day_high": 102.0}}, NOW)
        self.assertEqual((wide["room_up_pct"], wide["room_down_pct"]), (3.76, 0.31))   # only today's own range is left
        self.assertIn("wider than a 90th-percentile day", " ".join(wide["evidence"]))

    def test_stock_behaviour_profile_and_tested_conditions(self):
        line = lambda up, days=200: {"days": days, "up": up, "avg": (up - 50) / 100, "range": 2.0}
        prof = {"weekdays": [{"label": x, **line(50)} for x in ("Mon", "Tue")] + [{"label": "Wed", **line(30, 146)}],
                "sessions": [{"name": "morning", "label": "Morning", "time": "09:15-11:30", **line(50)}],
                "indices": [{"index": "NIFTY", "up": line(70), "down": line(26, 217)}]}
        board = {"signals": [{"signal": "Stock Behaviour", "points": "down", "counts": True, "detail": "NIFTY down days: down 82%"}]}
        r = cp.behaviour({"behaviour": prof, "board": board}, MARKET, NOW)
        self.assertEqual((r["direction"], r["score"], r["confidence"]), ("BEARISH", -74, 65))
        self.assertTrue(any(e.startswith("Wed (3 years): up 30% of 146 days") for e in r["evidence"]))
        self.assertTrue(any("NIFTY down days: up 26% of 217 days" in e for e in r["evidence"]))
        self.assertEqual(cp.behaviour({}, MARKET, NOW)["confidence"], 0)

    def test_ml_candles_board_record_live_and_global(self):
        f = lambda p, edge: {"in": "15 min", "direction": "UP", "ret_pct": 0.1, "p_up": p, "edge": edge, "dir_acc": 0.56,
                             "baseline_acc": 0.5, "model": "XGBoost"}
        r = cp.ml({"ml": {"intraday": {"available": True, "forecasts": [f(0.7, True), f(0.2, False)]},
                          "daily": {"available": False, "reason": "x"}}})
        self.assertEqual((r["direction"], r["score"], r["confidence"]), ("BULLISH", 40, 45))
        self.assertEqual(cp.ml({"ml": {"intraday": {"available": True, "forecasts": [f(0.9, False)]}}})["confidence"], 0)
        p = {"active": [{"pattern": "Morning star", "direction": "Bullish", "reliable": True, "samples": 50, "win_pct": 62.0},
                        {"pattern": "Doji", "direction": "Bearish", "reliable": False, "samples": 10, "win_pct": 50.0}],
             "analog": [{"in": "15 min", "p_up": 0.65, "ret_pct": 0.05, "accuracy": 0.56, "baseline": 0.5},
                        {"in": "30 min", "p_up": 0.9, "ret_pct": 0.1, "accuracy": 0.5, "baseline": 0.52}],
             "reliable_library": [], "neighbors": 60}
        r = cp.candles({"patterns": p})
        self.assertEqual((r["score"], r["confidence"]), (22, 60))          # 10 - 3 + 15; the untested 30 min is ignored
        # the two tools that didn't hold up on unseen sessions weigh a quarter of an analyst whose record did
        self.assertEqual([learning.load_weights()["RANGE_BOUND"][x] for x in ("ml", "candles", "behaviour")], [0.25, 0.25, 1.0])
        sig = lambda n, pts: {"signal": n, "points": pts, "counts": True}
        r = cp.board({"board": {"board_decision": "SELL", "board_conviction": "Medium", "board_score": -0.8,
                                "signals": [sig("News", "down"), sig("Global markets", "up")]}})
        self.assertEqual((r["score"], r["direction"]), (-60, "BEARISH"))
        self.assertIn("SELL Medium, score -0.80", r["evidence"][0])
        r = cp.record({"record": {"both_ways": {"BUY": {"n": 6, "avg": -0.42, "win": 17}, "SELL": {"n": 6, "avg": 0.42, "win": 83}},
                                  "record": {"profit": 0, "loss": 6, "flat": 0}}})
        self.assertEqual((r["score"], r["direction"]), (-25, "BEARISH"))
        r = cp.live({"why": ["top loser -3.70%", "below previous-day low & VWAP (PDL scan)", "open interest +17%"],
                     "quote": {"change_pct": -3.7}})
        self.assertEqual(r["score"], -50)
        self.assertEqual(cp.live({"why": []})["confidence"], 0)
        self.assertEqual(cp.global_markets(MARKET)["direction"], "NEUTRAL")
        up = {"backdrop": {"global_markets": {"dir": 1, "up": 5, "down": 0, "total": 5, "detail": "GIFT Nifty +1.5%"}}}
        self.assertEqual(cp.global_markets(up)["score"], 60)

    def test_an_index_skips_what_doesnt_apply_to_it(self):
        b = bundle(candles(lambda i: 100.0), kind="index")
        out = analysts.run_all(b, MARKET, NOW, {"macro": analysts.report("macro", 0, 0, ""),
                                                "global": analysts.report("global", 0, 0, "")})
        self.assertEqual(sorted(out), sorted(config.ANALYSTS))
        for key in ("volume", "news", "behaviour", "board", "record", "live"):
            self.assertEqual((out[key]["confidence"], out[key]["missing"]), (0, ["not for an index"]))

    def test_the_planner_refuses_a_target_past_a_90th_percentile_day(self):
        s = stock_for_plan()
        s["analysts"]["day_range"] = {"x90_low": 99.0, "x90_high": 101.0}
        p = risk.plan("SELL", 100.0, s)
        self.assertFalse(p["valid"])
        self.assertIn("beyond where a 90th-percentile day would reach (99.00)", p["reject_reason"])
        s["analysts"]["day_range"] = {"x90_low": 98.0}
        self.assertTrue(risk.plan("SELL", 100.0, s)["valid"])


class IndexTests(SimpleTestCase):
    def test_quote_sanity_and_size(self):
        df = candles(lambda i: 25000 + i, days=2, vol=0)
        daily = pd.DataFrame({"date": [date(2026, 11, 30)], "open": [24900.0], "high": [25100.0], "low": [24800.0], "close": [25000.0]})
        q = ix.quote_from(df, daily, NOW)
        self.assertEqual((q["previous_day"]["close"], q["day_open"], q["volume_so_far"]), (25000.0, 25074.0, None))
        self.assertTrue(q["twap"])
        self.assertEqual(q["vwap"], round(float(ind.session_vwap(df).iloc[-1]), 2))       # no volume: a time average
        b = {"quote": {**q, "last_candle_time": "10:55"}, "candles": df}
        self.assertEqual(ix.sanity(b, NOW)["issues"], [])
        self.assertTrue(any("Stale" in x for x in ix.sanity({**b, "quote": {**q, "last_candle_time": "10:00"}}, NOW)["issues"]))
        plan = {"risk_per_share": 100.0}
        con = {"delta": -0.5, "lot_size": 75, "lot_value": 15000.0}
        r = ix.size(plan, con, 500000.0, 100000.0)
        self.assertEqual((r["approved"], r["lots"], r["risk_amount"], r["premium_outlay"]), (True, 1, 3750.0, 15000.0))
        self.assertIn("over the Rs 2,000 limit", ix.size(plan, con, 200000.0, 100000.0)["veto_reason"])
        self.assertIn("more than the free cash", ix.size(plan, con, 5_000_000.0, 1000.0)["veto_reason"])

    def test_an_index_decision_becomes_an_option_idea(self):
        s = stock_for_plan(25000.0, vwap=25100.0)
        s.update({"code": "NIFTY.IDX", "kind": "index", "symbol": "NIFTY", "name": "NIFTY 50", "sector": "Index",
                  "debated": True, "final": None, "regime": {"regime": "TRENDING_DOWN", "recommended_strategy": "trend-following"},
                  "weighted": {"score": -20}})
        s["analysts"]["news"] = {"event_risk": "LOW"}
        run = {"id": "r", "started": NOW.isoformat(), "stocks": [s]}
        ans, errors = cl.accept_all(answers(["NIFTY.IDX"], [("SELL", 70)]), ["NIFTY.IDX"])
        self.assertEqual(errors, [])
        con = {"symbol": "NIFTY", "expiry": "2026-12-08", "strike": 25000.0, "option_type": "PE", "premium": 150.0, "iv": 14.0,
               "delta": -0.5, "lot_size": 75, "lot_value": 11250.0, "stale": False}
        acct = {"capital": 100000.0, "balance": 100000.0, "realized_today": 0.0, "day_pnl": 0.0, "positions": []}
        out = pipeline.finish(run, ans, by="test", publish=False, save=False, now=NOW, acct=acct, opt_acct=(500000.0, 400000.0),
                              contract_fn=lambda sym, side, spot: con, index_price=lambda st: 25000.0)
        rec = out["index_recs"][0]
        self.assertEqual((rec["side"], rec["view"], rec["lots"], rec["stop"]), ("SELL", "down", 1, 25100.04))
        self.assertEqual((rec["contract"]["option_type"], rec["options_url"]), ("PE", "/options/?symbol=NIFTY&product=MIS"))
        self.assertEqual((out["would_order"], out["stocks"][0]["final"]["decision"]), (0, "SELL"))      # not on the stock list
        e = learning.journal_entry(out, out["stocks"][0])
        self.assertEqual(e["order"], {"side": "SELL", "stop_pct": rec["stop_pct"], "target_pct": rec["target_pct"], "qty": 1})
