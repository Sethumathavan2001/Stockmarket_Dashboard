"""Claude Agent Option Orders: the Claude Agent Orders process on NIFTY options - the Options tab of every Claude
Orders page (API: /api/paper/claude-orders-options/).

  analyse()  the code agents on NIFTY only - Timing Agent, Sanity Checker, Market Regime Agent and the analysts that
             apply to an index - plus the option chain's candidate contracts ("option_menu") -> an options run
  finish()   the four Claude agents' answers (the Judge also gives option_style) -> the Entry/Exit Planner on the NIFTY
             level -> both ways to trade the view, priced on the chain at that moment: buy the at-the-money option (needs
             the planner's clear path to its 1:2 target), or write the out-of-the-money one at the open-interest wall
             (needs NIFTY only to stay on its side of the strike) -> the Risk Manager (lots from the premium risk a lot;
             the margin for a write) -> the Portfolio / Exposure agent (the open option positions) -> the
             recommendations -> the Trade Journal
  place()    one recommendation -> a MIS market order with Paper Trading 2's wallet (it shows there and on the Options
             page), its stop and target on the premium worked out again from the plan's NIFTY levels at that moment
  samples()  without a recommendation: a call and a put, bought and written, that the user can place the same way
  save_list()  every decision -> the Claude Orders history, category "options" (the recommended trades, else the samples)
Runs are kept apart from the stock runs, in logs/agents/options/ (pipeline.save_run with mode "options"). The last decided
run's recommendations stay on the tab until the agents decide again: running the analysts alone doesn't remove them.
"""
import copy
import logging
import math
import threading
from datetime import date, datetime, time, timedelta

from django.db import close_old_connections

from ai_prediction import agent
from prediction.market_time import IST, get_market_status

from . import claude as cl
from . import config, learning, pipeline, risk

log = logging.getLogger(__name__)
MODE = "options"
STYLE_LABEL = {"BUY": "Option buying", "SELL": "Option selling"}
_lock = threading.Lock()
_place_lock = threading.Lock()
_job = {"running": False, "kind": None, "started": None, "stage": None, "steps": [], "error": None, "cost_usd": 0,
        "run_id": None}


class PlaceError(Exception):
    """Why a recommendation can't be placed - shown to the user as it is."""


def _stage(text):
    with _lock:
        _job["stage"] = text
        _job["steps"].append({"t": datetime.now(IST).strftime("%H:%M:%S"), "kind": "stage", "who": "Pipeline", "text": text})
        del _job["steps"][:-200]


def _tick(v):
    return round(round(float(v) / 0.05) * 0.05, 2)


def _name(con):
    return f"{con['symbol']} {date.fromisoformat(con['expiry']):%d %b} {con['strike']:g} {con['option_type']}"


def _years(con, now):
    from options import chain as ch
    from options import greeks

    return greeks.years_to(ch.expiry_dt(date.fromisoformat(con["expiry"])), now)


# ---------------------------------------------------------------- the option chain: what a view can be traded with
def _expiry(symbol, now):
    """The nearest expiry - after 14:00 on expiry day, the next one (as the index ideas of the stock runs)."""
    from options import chain as ch

    exps = ch.expiries(symbol)
    if not exps:
        raise ValueError(f"no open {symbol} expiry")
    if exps[0] == now.date() and now.time() >= time(14, 0) and len(exps) > 1:
        return exps[1]
    return exps[0]


def _leg(symbol, exp, row, kind, spot, t, lot, why):
    from options import greeks

    x = (row or {}).get(kind) or {}
    if not x.get("ltp"):
        return None
    iv = x.get("iv") and (greeks.implied_iv(spot, row["strike"], t, x["ltp"], kind) or x["iv"])              # as _iv()
    g = greeks.greeks(spot, row["strike"], t, iv, kind)
    return {"symbol": symbol, "expiry": exp.isoformat(), "strike": float(row["strike"]), "option_type": kind,
            "premium": round(x["ltp"], 2), "bid": x.get("bid") or None, "ask": x.get("ask") or None, "iv": x.get("iv") or None,
            "delta": round(g["delta"], 3) if g.get("delta") is not None else None, "oi": x.get("oi"),
            "chg_oi": x.get("chg_oi"), "lot_size": lot, "lot_value": round(x["ltp"] * lot, 2), "why": why}


def _write_strike(rows, spot, kind, steps):
    """The strike to write for a view: the biggest open interest among the first `steps` strikes beyond the money (the
    wall the writers defend), else the first of them. Returns (row, why)."""
    beyond = [r for r in rows if (r["strike"] < spot if kind == "PE" else r["strike"] > spot) and (r.get(kind) or {}).get("ltp")]
    beyond = sorted(beyond, key=lambda r: abs(r["strike"] - spot))[:steps]
    if not beyond:
        return None, None
    oi = lambda r: (r.get(kind) or {}).get("oi") or 0
    side, where = ("put", "below") if kind == "PE" else ("call", "above")
    wall = max(beyond, key=oi)                                   # the first of equals: the nearest
    if oi(wall) <= 0:
        return beyond[0], f"the first strike {where} the money"
    if wall is beyond[0]:
        return wall, f"the first strike {where} the money, also the {side} open-interest wall"
    return wall, f"the {side} open-interest wall, {beyond.index(wall) + 1} strikes {where} the money"


def menu(symbol, now, c=None, price=None):
    """The contracts a view on the index can be traded with, priced now: for "up" and "down", the at-the-money option to
    buy and the out-of-the-money one to write."""
    from options import chain as ch
    from options import greeks

    c = c or config.cfg()
    exp = _expiry(symbol, now)
    chain = ch.chain(symbol, exp, max_age=30)
    spot = chain.get("spot") or price
    rows = [r for r in chain["rows"] if r.get("CE") or r.get("PE")]
    if not rows or not spot:
        raise ValueError(f"the {symbol} {exp:%d %b} chain has no prices")
    t = greeks.years_to(ch.expiry_dt(exp), now)
    lot = ch.lot_size(symbol, exp)
    atm = min(rows, key=lambda r: abs(r["strike"] - spot))
    ivs = [x for x in ((atm.get("CE") or {}).get("iv"), (atm.get("PE") or {}).get("iv")) if x]
    put_w, put_why = _write_strike(rows, spot, "PE", c["option_wall_steps"])
    call_w, call_why = _write_strike(rows, spot, "CE", c["option_wall_steps"])
    leg = lambda row, kind, why: _leg(symbol, exp, row, kind, spot, t, lot, why) if row else None
    return {"symbol": symbol, "expiry": exp.isoformat(), "expiry_today": exp == now.date(), "days_to_expiry": round(t * 365, 2),
            "lot_size": lot, "spot": round(float(spot), 2), "atm": float(atm["strike"]),
            "atm_iv": round(sum(ivs) / len(ivs), 2) if ivs else None, "stale": bool(chain.get("stale")),
            "chain_time": chain.get("timestamp"),
            "up": {"buy": leg(atm, "CE", "at the money"), "sell": leg(put_w, "PE", put_why)},
            "down": {"buy": leg(atm, "PE", "at the money"), "sell": leg(call_w, "CE", call_why)}}


def _iv(con, spot, t, entry):
    """The IV that explains the option's own price. NSE's doesn't in the last hours before expiry (on 8 Dec 2026 a put at
    Rs 20.65 had an IV of 10.7%, which is worth Rs 3.7); it is used only when no IV gives the price."""
    from options import greeks

    if not con.get("iv"):
        raise ValueError(f"no implied volatility for the {con['strike']:g} {con['option_type']}")
    return greeks.implied_iv(spot, con["strike"], t, entry, con["option_type"]) or con["iv"]


def premium_at(con, level, spot, t, entry):
    """The option's premium were NIFTY at `level` now: the price paid, moved by the Black-Scholes change on the IV of that
    price (the time decay during the trade isn't counted)."""
    from options import greeks

    iv = _iv(con, spot, t, entry)
    k, kind = con["strike"], con["option_type"]
    move = greeks.price(level, k, t, iv, kind) - greeks.price(spot, k, t, iv, kind)
    return max(0.05, entry + move)


def standing_still(con, spot, now, entry):
    """The premium at the 15:20 square-off were NIFTY to stand still until then (what time decay alone does), or None."""
    from options import greeks
    from options import services as osvc

    end = datetime.combine(now.date(), osvc.SQUAREOFF, tzinfo=IST)
    if not con.get("iv") or now >= end:
        return None
    iv = _iv(con, spot, _years(con, now), entry)
    at = lambda when: greeks.price(spot, con["strike"], _years(con, when), iv, con["option_type"])
    return _tick(max(0.05, entry + at(end) - at(now)))


def _levels(style, con, rec, c):
    """The NIFTY stop and target of one way to trade the view: the plan's - but a written option is wrong as soon as NIFTY
    breaks its strike, so its stop is just beyond the strike when that is nearer (never under the smallest index stop)."""
    stop, target = rec["stop"], rec["target_1"]
    if style == "SELL":
        sign = 1 if rec["view"] == "up" else -1
        wall = con["strike"] - sign * 0.1 * rec["atr"]
        if (wall - stop) * sign > 0 and (rec["spot"] - wall) * sign >= rec["spot"] * c["index_min_stop_pct"] / 100:
            stop = round(wall, 2)
    return stop, target


def _outside(view, spot, stop, target):
    """Why the view can't be traded with NIFTY at `spot` (already past the trade's stop or target level), or None."""
    if view == "up" and spot <= stop:
        return f"NIFTY {spot:,.2f} is already at or below the stop level {stop:,.2f}."
    if view == "up" and spot >= target:
        return f"NIFTY {spot:,.2f} has already reached the target level {target:,.2f}."
    if view == "down" and spot >= stop:
        return f"NIFTY {spot:,.2f} is already at or above the stop level {stop:,.2f}."
    if view == "down" and spot <= target:
        return f"NIFTY {spot:,.2f} has already reached the target level {target:,.2f}."
    return None


# ---------------------------------------------------------------- the account, the Risk Manager and the Exposure agent
def _direction(option_type, quantity):
    """The NIFTY view a position bets on: a bought call or a written put = up; a bought put or a written call = down."""
    return "up" if (option_type == "CE") == (quantity > 0) else "down"


def options_account():
    """Paper Trading 2 as the option trades see it: the capital, free cash and today's P&L of the whole account (its
    stocks and the options), and the open option positions."""
    from options import services as osvc

    acct = risk.account_state(osvc.WALLET_BOOK)
    snap = osvc.snapshot(osvc.get_account())
    positions = [{"symbol": p["symbol"], "expiry": p["expiry"], "strike": p["strike"], "option_type": p["option_type"],
                  "product": p["product"], "quantity": p["quantity"], "lots": p["lots"],
                  "direction": _direction(p["option_type"], p["quantity"])} for p in snap["positions"] if p["quantity"]]
    return {"capital": acct["capital"], "available": acct["balance"],
            "blocked_margin": round(snap["funds"]["blocked_margin"], 2),
            **{k: acct[k] for k in ("realized_today", "unrealized", "day_pnl")}, "positions": positions}


def _margin(con, spot):
    """The margin one written lot blocks (the Options page's SPAN + exposure estimate)."""
    from options import services as osvc

    return float(osvc.short_margin(con["symbol"], spot, con["strike"], con["option_type"], con["lot_size"]))


def size(style, entry, risk_unit, lot, margin, oacct, c=None):
    """The Risk Manager for one option trade: lots so that the premium stop risks at most risk_per_trade_pct of the
    Paper Trading 2 capital; a bought option is paid in cash, a written one needs its margin free. Vetoes past the daily
    loss limit (of the whole account) and at max_open_trades open option positions."""
    from options import services as osvc

    c = c or config.cfg()
    cap = oacct["capital"]
    loss_limit = (cap - oacct["realized_today"]) * c["max_daily_loss_pct"] / 100
    risk_limit = cap * c["risk_per_trade_pct"] / 100
    per_lot = risk_unit * lot
    open_n = len(oacct["positions"])
    info = {"capital": round(cap, 2), "risk_limit": round(risk_limit, 2), "risk_per_lot": round(per_lot, 2),
            "open_trades": open_n, "day_pnl": round(oacct["day_pnl"], 2), "daily_loss_limit": round(-loss_limit, 2)}

    def veto(reason):
        return {"approved": False, "lots": 0, "veto_reason": reason, **info}

    if oacct["day_pnl"] <= -loss_limit:
        return veto(f"Daily loss limit reached: today's P&L Rs {oacct['day_pnl']:,.0f} in Paper Trading 2 is beyond "
                    f"-Rs {loss_limit:,.0f} ({c['max_daily_loss_pct']:g}% of capital).")
    if open_n >= c["max_open_trades"]:
        return veto(f"{open_n} option positions already open (max {c['max_open_trades']}).")
    if per_lot <= 0:
        return veto("The plan has no stop distance.")
    lots = math.floor(risk_limit / per_lot)
    cash = max(oacct["available"], 0)
    each = entry * lot if style == "BUY" else (margin or 0)
    afford = math.floor(cash / each) if each else 0
    n = min(lots, afford, osvc.MAX_LOTS)
    if n < 1:
        why = (f"one lot risks Rs {per_lot:,.0f}, over the Rs {risk_limit:,.0f} limit" if lots < 1 else
               f"one lot {'costs' if style == 'BUY' else 'blocks a margin of'} Rs {each:,.0f}, more than the free cash "
               f"Rs {cash:,.0f}")
        return veto(f"Under one lot: {why}.")
    return {"approved": True, "lots": n, "veto_reason": None, "capped_by_cash": n < lots, **info}


def exposure(con, view, oacct, c=None):
    """The Portfolio / Exposure agent on the open option positions: not the same contract twice, at most max_sector_positions
    positions on one index, and not over max_direction_pct of the positions betting the same way."""
    c = c or config.cfg()
    pos = oacct["positions"]
    ups = sum(p["direction"] == "up" for p in pos)
    summary = f"{len(pos)} open option position(s): {ups} up, {len(pos) - ups} down." if pos else "No open option position."

    def veto(reason):
        return {"approved": False, "current_exposure_summary": summary, "veto_reason": reason}

    key = (con["symbol"], con["expiry"], float(con["strike"]), con["option_type"])
    if any((p["symbol"], p["expiry"], float(p["strike"]), p["option_type"]) == key for p in pos):
        return veto(f"{_name(con)} is already open in the account.")
    same = sum(p["symbol"] == con["symbol"] for p in pos)
    if same + 1 > c["max_sector_positions"]:
        return veto(f"It would be {con['symbol']} option position {same + 1} (max {c['max_sector_positions']}).")
    share = (sum(p["direction"] == view for p in pos) + 1) / (len(pos) + 1) * 100
    if pos and share > c["max_direction_pct"]:
        return veto(f"{share:.0f}% of the open option positions would bet on NIFTY going {view} "
                    f"(max {c['max_direction_pct']:g}%).")
    return {"approved": True, "current_exposure_summary": summary, "veto_reason": None}


# ---------------------------------------------------------------- both ways to trade a view
def _trade(style, con, rec, oacct, c, now, margin_fn):
    """One way to trade the view: the contract; its NIFTY stop and target levels and what the premium is worth there; the
    Risk Manager's lots and the Exposure check."""
    out = {"id": None, "style": style, "label": STYLE_LABEL[style], "action": style, "product": "MIS", "contract": con, "approved": False,
           "vetoed_by": None, "veto_reason": None}

    def veto(who, why):
        out.update(vetoed_by=who, veto_reason=why)
        return out

    if not con:
        return veto("planner", f"No {'at-the-money' if style == 'BUY' else 'out-of-the-money'} contract with a price on "
                               "the chain.")
    out["id"] = f"opt-{rec['run_id']}-{con['symbol']}-{style}-{con['strike']:g}{con['option_type']}"
    long_ = style == "BUY"
    if long_ and not rec["plan_valid"]:                          # a bought option needs the move: the planner's clear path
        return veto("planner", rec["plan_reason"])
    stop_at, target_at = _levels(style, con, rec, c)
    out.update(stop_level=stop_at, target_level=target_at)
    why = _outside(rec["view"], rec["spot"], stop_at, target_at)
    if why:                                                     # the chain's NIFTY has already moved past the plan
        return veto("planner", why)
    entry = (con.get("ask") if long_ else con.get("bid")) or con["premium"]
    t = _years(con, now)
    try:
        stop = premium_at(con, stop_at, rec["spot"], t, entry)
        target = premium_at(con, target_at, rec["spot"], t, entry)
    except ValueError as exc:
        return veto("planner", f"Can't price the stop and target: {exc}.")
    entry, stop, target = _tick(entry), _tick(stop), _tick(target)
    if (stop >= entry or target <= entry) if long_ else (stop <= entry or target >= entry):
        return veto("planner", "The plan's NIFTY levels barely move this option's price - no room for a stop and a target.")
    risk_unit, reward_unit = abs(entry - stop), abs(target - entry)
    rr = reward_unit / risk_unit
    out.update(entry=entry, stop=stop, target=target, rr=round(rr, 2), flat=standing_still(con, rec["spot"], now, entry),
               stop_pct=round(risk_unit / entry * 100, 1), target_pct=round(reward_unit / entry * 100, 1))
    if not long_ and entry < c["option_min_premium"]:
        return veto("planner", f"The premium Rs {entry:.2f} is under Rs {c['option_min_premium']:g} - too little to be "
                               "worth writing.")
    if not long_ and rr < c["option_sell_min_rr"]:
        return veto("planner", f"It would gain Rs {reward_unit:.2f} a unit at NIFTY {target_at:,.2f} and lose Rs "
                               f"{risk_unit:.2f} at {stop_at:,.2f}: 1:{rr:.2f}, 1:{c['option_sell_min_rr']:g} needed.")
    lot = con["lot_size"]
    margin = None if long_ else margin_fn(con, rec["spot"])
    out["risk"] = rk = size(style, entry, risk_unit, lot, margin, oacct, c)
    if not rk["approved"]:
        return veto("risk", rk["veto_reason"])
    out["exposure"] = ex = exposure(con, rec["view"], oacct, c)
    if not ex["approved"]:
        return veto("exposure", ex["veto_reason"])
    n = rk["lots"]
    out.update(approved=True, lots=n, quantity=n * lot, premium_value=round(n * lot * entry, 2),
               margin=round(n * margin, 2) if margin else None, risk_amount=round(n * lot * risk_unit, 2),
               reward_amount=round(n * lot * reward_unit, 2))
    return out


def recommend(s, decision, j, plan, m, oacct, run_id, now, c=None, margin_fn=_margin):
    """The Judge's view on the index -> the recommendation with both ways to trade it, the Judge's pick first."""
    c = c or config.cfg()
    view = "up" if decision == "BUY" else "down"
    style = j.get("option_style") if j.get("option_style") in STYLE_LABEL else "BUY"
    rec = {"id": f"{run_id}-{s['symbol']}", "run_id": run_id, "code": s["code"], "symbol": s["symbol"], "name": s.get("name"),
           "side": decision, "view": view, "confidence": j["confidence"], "conviction": pipeline.conviction(j["confidence"]),
           "option_style": style, "level": plan["entry"], "spot": m["spot"], "atr": s.get("atr_15m") or plan["entry"] * 0.004,
           "plan_valid": plan["valid"], "plan_reason": plan["reject_reason"], "stop": plan["stop_loss"],
           "target_1": plan["target_1"], "target_2": plan["target_2"], "stop_basis": plan["stop_basis"],
           "invalidation": plan["invalidation"], "trailing_rule": plan["trailing_rule"], "summary": j["summary"],
           "deciding_factors": j.get("deciding_factors") or [], "expiry": m["expiry"], "expiry_today": m["expiry_today"],
           "days_to_expiry": m["days_to_expiry"], "lot_size": m["lot_size"], "atm_iv": m["atm_iv"], "stale": m["stale"],
           "made": now.isoformat()}
    rec["trades"] = [_trade("BUY", m[view]["buy"], rec, oacct, c, now, margin_fn),
                     _trade("SELL", m[view]["sell"], rec, oacct, c, now, margin_fn)]
    rec["trades"].sort(key=lambda t: t["style"] != style)
    for t in rec["trades"]:
        t["preferred"] = t["style"] == style
    lead = next((t for t in rec["trades"] if t["approved"]), None)
    pct = lambda level: round(abs(level - rec["spot"]) / rec["spot"] * 100, 2)
    rec.update(lots=lead["lots"] if lead else None,              # stop_pct / target_pct: what the journal replays on NIFTY
               stop_pct=pct(lead["stop_level"]) if lead else None, target_pct=pct(lead["target_level"]) if lead else None)
    return rec


# ---------------------------------------------------------------- 1. analyse, 3. finish
def analyse(now=None, stage=_stage, menu_fn=None):
    """The code agents on NIFTY, with the contracts it can be traded with. Returns the saved options run."""
    c = config.cfg()
    now = (now or datetime.now(IST)).replace(microsecond=0)
    run = pipeline.analyse(now=now, stage=stage, indices=c["option_indices"], stocks=False, mode=MODE)
    for s in run["stocks"]:
        stage(f"{s['symbol']}: the option contracts to buy and to write")
        try:
            s["option_menu"] = (menu_fn or menu)(s["symbol"], now, c, s.get("price"))
        except Exception as exc:                                  # noqa: BLE001 - the agents still debate the index
            s["option_menu"] = None
            s["missing"] = list(s.get("missing") or []) + [f"option contracts: {exc}"]
    run["option_recs"] = []
    pipeline.save_run(run)
    return run


def finish(run, answers, by, cost=None, save=True, now=None, oacct=None, index_price=None, menu_fn=None, margin_fn=_margin):
    """The Claude agents' answers -> the planner, both option trades, the Risk Manager, the Exposure check -> the
    recommendations on the run (saved as the latest options run when save) -> the journal."""
    c = config.cfg()
    now = (now or datetime.now(IST)).replace(microsecond=0)
    index_price = index_price or pipeline._index_price
    c_ix = {**c, "min_stop_pct": c["index_min_stop_pct"], "max_stop_pct": c["index_max_stop_pct"]}
    recs = []
    for s in run["stocks"]:
        if not s.get("debated"):
            continue
        code = s["code"]
        s["bull"], s["bear"] = answers["bull"][code], answers["bear"][code]
        s["devil"], s["judge"] = answers["devil"][code], answers["judge"][code]
        j = s["judge"]
        s["plan"] = s["option_rec"] = None
        decision, vetoed, reason = pipeline.judge_gate(s, j, c)
        if decision != "NO_TRADE":
            s["plan"] = plan = risk.plan(decision, float(index_price(s)), s, c_ix)
            try:
                m = (menu_fn or menu)(s["symbol"], now, c, s.get("price"))
            except Exception as exc:                              # noqa: BLE001 - no option prices, no trade
                decision, vetoed, reason = "NO_TRADE", "planner", f"No option prices to trade it with: {exc}"
        if decision != "NO_TRADE":
            if oacct is None:
                oacct = options_account()
            s["option_rec"] = rec = recommend(s, decision, j, plan, m, oacct, run["id"], now, c, margin_fn)
            if rec["lots"]:
                recs.append(rec)
            else:
                decision, vetoed = "NO_TRADE", rec["trades"][0]["vetoed_by"]
                reason = " ".join(f"{t['label']}: {t['veto_reason']}" for t in rec["trades"])
        s["final"] = {"decision": decision, "side": decision if decision != "NO_TRADE" else None, "vetoed_by": vetoed,
                      "reason": reason or j["summary"]}
    run["option_recs"] = recs
    run["account"] = oacct
    run["claude"] = {"by": by, "cost_usd": cost, "at": now.isoformat()}
    run["status"], run["finished"] = "decided", now.isoformat()
    run["orders"], run["publish_errors"] = 0, []
    if save:
        learning.add_journal(datetime.fromisoformat(run["started"]).date(),
                             [learning.journal_entry(run, s) for s in run["stocks"] if s.get("debated")])
        pipeline.save_run(run)
        _keep(run)
    return run


def decide_from(answers_json, run_id=None, dry_run=False, now=None):
    """Check a chat-written answers file against the latest options run and finish it. Returns (run, errors)."""
    run = pipeline.load_run(run_id, mode=MODE)
    if run is None:
        return None, ["No analysed options run - run `python manage.py agent_orders analyse --options` first."]
    codes = pipeline.debated_codes(run)
    if not codes:
        return None, ["NIFTY did not pass the gatekeepers in this run - nothing to decide."]
    answers, errors = cl.accept_all(answers_json, codes, options=True)
    if errors:
        return None, errors
    target = copy.deepcopy(run) if dry_run else run
    return finish(target, answers, by="Claude Code chat", save=not dry_run, now=now), []


# ---------------------------------------------------------------- placing a recommendation (the Options tab)
def decided():
    """The last decided options run - the recommendations in force."""
    return pipeline.read_run(config.OPTIONS_DECIDED_FILE)


def _is_today(run, now):
    return bool(run) and run["started"][:10] == now.date().isoformat()


def _shown_samples(run, dec, now):
    """The samples on the tab: none while the last decision has a recommendation for today."""
    return [] if _is_today(dec, now) and dec.get("option_recs") else samples(run, now)


def _find(trade_id, now):
    """(run, recommendation, trade) of a trade on the tab; the recommendation is None for a sample."""
    dec = decided()
    for r in (dec or {}).get("option_recs") or []:
        for t in r["trades"]:
            if t.get("id") and t["id"] == trade_id:
                return dec, r, t
    run = pipeline.load_run(mode=MODE)
    t = next((t for t in _shown_samples(run, dec, now) if t["id"] == trade_id), None)
    return (run, None, t) if t else (None, None, None)


def _note(trade_id):
    """The note on a placed trade's order: shown in the Options page's order list, and how placed() finds it again."""
    return f"{config.OPTIONS_SOURCE} {trade_id}"


def placed(ids, note=None):
    """{trade id: its order, and how it ended once closed} - the trades already placed, of these ids. note: how a trade's
    order is marked (this module's _note by default; the stock option trades of claude_options.py have their own)."""
    from options import services as osvc
    from options.models import OptionOrder

    notes = {(note or _note)(i): i for i in ids if i}
    if not notes:
        return {}
    acct = osvc.get_account()
    orders = list(OptionOrder.objects.filter(account=acct, message__in=list(notes))
                  .exclude(status__in=(OptionOrder.REJECTED, OptionOrder.CANCELLED)).order_by("-created_at"))
    log_ = osvc.trade_log(acct, limit=None) if orders else []
    out = {}
    for o in orders:
        rows = [r for r in log_ if r["entry_order"] == o.pk]
        done = bool(rows) and all(r["status"] == "CLOSED" for r in rows)
        out[notes[o.message]] = {
            "order_id": o.pk, "name": o.name, "side": o.side, "lots": o.quantity // o.lot_size, "quantity": o.quantity,
            "price": float(o.price) if o.price is not None else None, "status": o.status,
            "stop": float(o.stop_loss) if o.stop_loss is not None else None,
            "target": float(o.target) if o.target is not None else None, "time": osvc.to_ist(o.created_at).isoformat(),
            "closed": done, "pnl": round(sum(r["pnl"] for r in rows), 2) if done else None,
            "exit_price": rows[0]["exit_price"] if done else None, "exit_reason": rows[0]["exit_reason"] if done else None}
    return out


def _trade_ids(run):
    return [t["id"] for r in (run or {}).get("option_recs") or [] for t in r["trades"] if t.get("id")]


def place(trade_id, lots=None, now=None):
    """Place one trade of the tab with Paper Trading 2's wallet: MIS (squared off at 15:20) at market, its stop and target
    on the premium worked out at this moment - from the plan's NIFTY levels for a recommended trade (one trade per view),
    from the same distances to NIFTY now for a sample (each of them once)."""
    from options import chain as ch
    from options import services as osvc
    from options.models import MIS

    with _place_lock:
        now = now or datetime.now(IST)
        run, rec, t = _find(trade_id, now)
        if t is None:
            raise PlaceError("This recommendation is no longer in the list - reload the page.")
        if not _is_today(run, now):
            raise PlaceError("This recommendation is from an earlier day - run the agents again.")
        if rec:
            if not t.get("approved"):
                raise PlaceError(f"Not approved: {t.get('veto_reason')}")
            done = placed(_trade_ids(run))
            hit = next((x for x in rec["trades"] if x.get("id") in done), None)
            if hit:
                raise PlaceError(f"One trade per view: the {hit['label'].lower()} trade ({_name(hit['contract'])}) is already placed.")
        elif placed([t["id"]]):
            raise PlaceError(f"The {t['label'].lower()} sample ({_name(t['contract'])}) is already placed.")
        try:
            lots = int(lots or t["lots"])
        except (TypeError, ValueError):
            raise PlaceError("Lots must be a whole number.") from None
        if not 1 <= lots <= osvc.MAX_LOTS:
            raise PlaceError(f"Lots must be between 1 and {osvc.MAX_LOTS}.")
        k, long_ = t["contract"], t["action"] == "BUY"
        expiry, acct = date.fromisoformat(k["expiry"]), osvc.get_account()
        held = acct.positions.filter(symbol=k["symbol"], expiry=expiry, strike=k["strike"], option_type=k["option_type"],
                                     product=MIS).exclude(quantity=0).first()
        if held and (held.quantity > 0) != long_:
            raise PlaceError(f"{_name(k)} is already open in Paper Trading 2, {'bought' if held.quantity > 0 else 'sold'}: this order "
                             "would only close it. Exit it there first.")
        try:
            q, spot, _ = ch.quote(k["symbol"], expiry, k["strike"], k["option_type"], max_age=5)
        except ch.ChainError as exc:
            raise PlaceError(f"No option prices right now: {exc}") from None
        if not q or not q.get("ltp"):
            raise PlaceError(f"{_name(k)} has no price on NSE right now.")
        if rec:
            stop_at, target_at = t["stop_level"], t["target_level"]
            why = _outside(rec["view"], spot, stop_at, target_at)
            if why:
                raise PlaceError(why)
        else:
            stop_at, target_at = _sample_levels(t["view"], long_, spot, config.cfg())
        entry = osvc.fill_price(t["action"], q)
        con = {**k, "iv": q.get("iv") or k.get("iv")}
        try:
            stop = _tick(premium_at(con, stop_at, spot, _years(con, now), entry))
            target = _tick(premium_at(con, target_at, spot, _years(con, now), entry))
        except ValueError as exc:
            raise PlaceError(f"Can't price the stop and target: {exc}.") from None
        if (stop >= entry or target <= entry) if long_ else (stop <= entry or target >= entry):
            raise PlaceError("The plan's NIFTY levels no longer move this option's price enough for a stop and a target.")
        try:
            o = osvc.place_order(acct, symbol=k["symbol"], expiry=expiry, strike=k["strike"],
                                 option_type=k["option_type"], side=t["action"], lots=lots, product=MIS,
                                 order_type="MARKET", stop_loss=stop, target=target, message=_note(t["id"]))
        except osvc.TradeError as exc:
            raise PlaceError(str(exc)) from None
        _keep(run)                                                 # a sample can be placed before the agents decide
        return {"trade_id": t["id"], "order": osvc.serialize_order(o), "stop": stop, "target": target}


# ---------------------------------------------------------------- sample trades: shown while there is no recommendation
SAMPLES = (("Call buy", "up", "buy"), ("Call sell", "down", "sell"), ("Put buy", "down", "buy"), ("Put sell", "up", "sell"))


def _sample_levels(view, buy, spot, c):
    """A sample's NIFTY stop and target: plain distances (the smallest index stop; min_rr times it for a bought option,
    the same distance for a written one), not a plan."""
    sign, step = 1 if view == "up" else -1, spot * c["index_min_stop_pct"] / 100
    return spot - sign * step, spot + sign * step * (c["min_rr"] if buy else 1)


def samples(run, now=None, margin_fn=_margin):
    """Four example trades for a tab without a recommendation: a call and a put, bought and written, one lot each, from
    the contracts and prices the last run read, with _sample_levels. No agent recommends or sizes them and they are not
    journalled, but the user can place them."""
    c, now, out = config.cfg(), now or datetime.now(IST), []
    for s in (run or {}).get("stocks") or []:
        m = s.get("option_menu")
        if not m or date.fromisoformat(m["expiry"]) < now.date():
            continue
        made, spot = datetime.fromisoformat(run["started"]), m["spot"]
        for label, view, way in SAMPLES:
            con = m[view][way]
            if not con or not con.get("iv"):
                continue
            buy, lot = way == "buy", con["lot_size"]
            entry = _tick((con.get("ask") if buy else con.get("bid")) or con["premium"])
            stop_at, target_at = _sample_levels(view, buy, spot, c)
            t = _years(con, made)
            stop, target = (_tick(premium_at(con, level, spot, t, entry)) for level in (stop_at, target_at))
            out.append({"id": f"opt-{run['id']}-{con['symbol']}-SAMPLE-{way.upper()}-{con['strike']:g}{con['option_type']}",
                        "sample": True, "label": label, "view": view, "action": way.upper(), "product": "MIS", "contract": con,
                        "entry": entry, "stop": stop, "target": target, "stop_level": round(stop_at, 2), "target_level": round(target_at, 2),
                        "stop_pct": round(abs(entry - stop) / entry * 100, 1), "target_pct": round(abs(target - entry) / entry * 100, 1),
                        "lots": 1, "quantity": lot, "premium_value": round(entry * lot, 2),
                        "margin": None if buy else round(margin_fn(con, spot), 2),
                        "risk_amount": round(abs(entry - stop) * lot, 2), "reward_amount": round(abs(target - entry) * lot, 2),
                        "made": run["started"]})
    return out


# ---------------------------------------------------------------- the Claude Orders history
def order_list(run):
    """The run as a list of the Claude Orders history, category "options": the approved trades of its recommendations or,
    without one, the samples. Prices are premiums; stop_level / target_level are the NIFTY levels behind them."""
    recs = run.get("option_recs") or []
    rows = [(r, t) for r in recs for t in r["trades"] if t["approved"]]
    kind = "recommended" if rows else "samples"
    at = datetime.fromisoformat(run["finished"] if rows else run["started"])
    if not rows:
        rows = [({}, t) for t in samples(run, at)]
    final = next((s["final"] for s in run.get("stocks") or [] if s.get("final")), None) or {}
    keys = ("id", "label", "product", "stop", "target", "stop_pct", "target_pct", "stop_level", "target_level", "lots", "quantity",
            "premium_value", "margin", "risk_amount", "reward_amount", "contract")
    orders = [{**{k: t.get(k) for k in keys}, "category": "options", "sample": kind == "samples", "code": t["contract"]["symbol"],
               "name": _name(t["contract"]), "side": t["action"], "price_at": t["entry"], "view": r.get("view") or t.get("view"),
               "conviction": r.get("conviction"), "confidence": r.get("confidence"), "preferred": bool(t.get("preferred"))}
              for r, t in rows]
    # `generated` is unique over all the lists: some microseconds keep clear of a stock list made in the same second
    made = at.replace(microsecond=0) + timedelta(microseconds=1 if kind == "recommended" else 2)
    return {"source": config.OPTIONS_SOURCE, "category": "options", "kind": kind, "run": run["id"], "generated": made.isoformat(),
            "session": made.date().isoformat(), "decision": final.get("decision"), "reason": final.get("reason"),
            "counts": {side: sum(o["side"] == side for o in orders) for side in ("BUY", "SELL")}, "orders": orders}


def save_list(run):
    """Keep the run's list in the history (once: a list already there stays as it is). Returns the row or None."""
    from paper_trading import claude_board

    data = order_list(run)
    return claude_board.archive(data) if data["orders"] else None


def _keep(run):
    try:
        save_list(run)
    except Exception:                                              # noqa: BLE001 - the history is best effort
        log.exception("Claude Agent Option Orders: the list is not in the history")


# ---------------------------------------------------------------- the page's background job and state
def start(kind):
    with _lock:
        if _job["running"]:
            return False
        _job.update(running=True, kind=kind, started=datetime.now(IST).isoformat(timespec="seconds"), stage=None,
                    steps=[], error=None, cost_usd=0, run_id=None)
    threading.Thread(target=_work, args=(kind,), daemon=True, name="claude-agents-options").start()
    return True


def _work(kind):
    try:
        if kind in ("analyse", "all"):
            run = analyse()
            with _lock:
                _job["run_id"] = run["id"]
            if kind == "all":
                _decide_api(run)
        elif kind == "decide":
            _decide_api(pipeline.load_run(mode=MODE))
    except Exception as exc:                                       # noqa: BLE001 - shown on the page
        log.exception("Claude Agent Option Orders: %s failed", kind)
        with _lock:
            _job["error"] = str(exc) if isinstance(exc, agent.AgentError) else f"{type(exc).__name__}: {exc}"
    finally:
        with _lock:
            _job["running"] = False
            _job["stage"] = None
        close_old_connections()


def _decide_api(run):
    if run is None or run.get("status") != "analysed":
        raise agent.AgentError("Run the analysts first - there is no fresh NIFTY analysis to decide on.")
    if datetime.now(IST) - datetime.fromisoformat(run["started"]) > pipeline.MAX_RUN_AGE:
        raise agent.AgentError("The analysis is more than 30 minutes old - run the analysts again.")
    if not agent.has_credentials():
        raise agent.AgentError("No ANTHROPIC_API_KEY in .env - run /option-orders in Claude Code instead.")
    if not pipeline.debated_codes(run):
        _stage("NIFTY did not pass the gatekeepers - nothing for the Claude agents to decide.")
        return
    answers, cost = cl.run_api(run, _job, _lock, _stage, options=True)
    with _lock:
        _job["cost_usd"] = cost
    _stage("Pricing both option trades, sizing them and checking exposure")
    finish(run, answers, by=agent.MODEL, cost=cost)
    _stage(f"Done - {len(run['option_recs'])} option recommendation(s)")


def state():
    """What the Options tab shows: the job, the latest options run, the recommendations in force (of the last decided run,
    with what is placed) and Paper Trading 2's wallet, which they use."""
    from options import services as osvc

    c = config.cfg()
    with _lock:
        job = {k: _job[k] for k in ("running", "kind", "started", "stage", "error", "cost_usd", "run_id")}
        job["steps"] = list(_job["steps"][-30:])
    run, dec, now = pipeline.load_run(mode=MODE), decided(), datetime.now(IST)
    if dec:
        _keep(dec)                                                 # decisions made before the history had options
    recs, examples, done = (dec or {}).get("option_recs") or [], [], {}
    try:
        examples = _shown_samples(run, dec, now)
    except Exception:                                              # noqa: BLE001 - the tab works without them
        log.exception("options tab: no sample trades")
    try:
        done = placed(_trade_ids(dec) + [x["id"] for x in examples])
    except Exception:                                              # noqa: BLE001 - the tab still shows the ideas
        log.exception("options tab: placed orders unreadable")
    for t in [t for r in recs for t in r["trades"]] + examples:
        t["placed"] = done.get(t.get("id"))
    funds = None
    try:
        acct = osvc.get_account()
        funds = {"capital": round(float(osvc.capital(acct)), 2), "available": round(float(osvc.available(acct)), 2),
                 "open_positions": acct.positions.exclude(quantity=0).count()}
    except Exception:                                              # noqa: BLE001
        log.exception("options tab: the wallet is unreadable")
    return {"job": job, "run": {k: v for k, v in run.items() if k != "option_recs"} if run else None,
            "is_today": _is_today(run, now), "recs": recs, "recs_today": _is_today(dec, now), "samples": examples,
            "decided": {"id": dec["id"], **dec["claude"]} if dec else None,
            "today": now.date().isoformat(), "funds": funds,
            "has_key": agent.has_credentials(), "model": agent.MODEL, "market_status": get_market_status(),
            "names": config.NAMES, "config": {k: c[k] for k in ("min_confidence", "risk_per_trade_pct", "max_daily_loss_pct",
                                                                 "max_open_trades", "max_sector_positions",
                                                                 "max_direction_pct", "option_indices", "min_rr",
                                                                 "option_min_premium", "option_sell_min_rr",
                                                                 "last_entry")}}
