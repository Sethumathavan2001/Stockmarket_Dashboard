"""Risk & Execution: the Entry/Exit Planner, the Risk Manager (veto) and the Portfolio / Exposure agent (veto).

They run on each BUY / SELL the Judge gives, in that order; a stock that fails any of them is not ordered."""
import math

from . import config

# levels that stand in the way of a target (pivots and Supertrend only place stops): the major ones always; the
# minor ones only in a range-bound or choppy day - in a trend or a breakout the price runs through them
MAJOR_BLOCKERS = {"opening-range high", "opening-range low", "previous-day high", "previous-day low", "call OI wall",
                  "put OI wall"}
MINOR_BLOCKERS = {"VWAP", "day high", "day low", "5m swing high", "5m swing low"}
TRENDING = {"TRENDING_UP", "TRENDING_DOWN", "HIGH_VOLATILITY"}


def blockers(regime):
    return MAJOR_BLOCKERS if regime in TRENDING else MAJOR_BLOCKERS | MINOR_BLOCKERS


def levels(stock):
    """[(price, name)] - the significant levels the analysts found."""
    a = stock.get("analysts") or {}
    t = (a.get("technical") or {}).get("levels") or {}
    p = (a.get("price_action") or {}).get("levels") or {}
    o = (a.get("options") or {}).get("levels") or {}
    out = []

    def add(v, name):
        if v:
            out.append((float(v), name))

    add(t.get("vwap"), "VWAP")
    add(t.get("or_high"), "opening-range high")
    add(t.get("or_low"), "opening-range low")
    for k, v in (t.get("pivots") or {}).items():
        add(v, f"pivot {k}")
    add(t.get("supertrend_15m"), "15m Supertrend")
    for key, name in (("pdh", "previous-day high"), ("pdl", "previous-day low"), ("day_high", "day high"),
                      ("day_low", "day low"), ("swing_high", "5m swing high"), ("swing_low", "5m swing low")):
        add(p.get(key), name)
    add(o.get("resistance"), "call OI wall")
    add(o.get("support"), "put OI wall")
    return out


def plan(side, entry, stock, c=None):
    """The trade plan: entry zone, stop (structure or ATR, whichever is more logical), target 1 and 2, trailing rule,
    invalidation; valid only when the path to a 1:min_rr target is clear."""
    c = c or config.cfg()
    sign = 1 if side == "BUY" else -1
    atr = stock.get("atr_15m") or entry * 0.004
    lv = levels(stock)
    lo_d, hi_d = entry * c["min_stop_pct"] / 100, entry * c["max_stop_pct"] / 100
    behind = sorted((abs(entry - v), v, n) for v, n in lv if (v < entry if sign > 0 else v > entry))
    struct = next((x for x in behind if x[0] >= max(lo_d * 0.75, 0.5 * atr)), None)
    used = None
    if struct and struct[0] <= max(3 * atr, lo_d * 1.5) and struct[0] + 0.1 * atr <= hi_d:
        stop = struct[1] - sign * 0.1 * atr
        basis = f"structure: just beyond the {struct[2]} {struct[1]:.2f}"
        used = struct
    else:
        stop = entry - sign * min(max(2 * atr, lo_d), hi_d)
        basis = f"ATR: 2 x ATR(14, 15m) of {atr:.2f}"
    risk = abs(entry - stop)
    if risk < lo_d:
        stop, risk = entry - sign * lo_d, lo_d
        basis += f" - widened to the {c['min_stop_pct']}% minimum"
    elif risk > hi_d:
        stop, risk = entry - sign * hi_d, hi_d
        basis += f" - capped at {c['max_stop_pct']}%"
    need = c["min_rr"] * risk
    block_set = blockers((stock.get("regime") or {}).get("regime"))
    ahead = sorted((abs(v - entry), v, n) for v, n in lv
                   if n in block_set and (v > entry if sign > 0 else v < entry) and abs(v - entry) > 0.25 * risk)
    inv_price, inv_name = (used[1], used[2]) if used else next(((v, n) for v, n in lv if n == "VWAP"), (stop, "the stop"))
    base = {"side": side, "entry": round(entry, 2),
            "entry_zone": [round(entry * 0.999, 2), round(entry * 1.001, 2)],
            "stop_loss": round(stop, 2), "stop_basis": basis, "risk_per_share": round(risk, 2),
            "stop_pct": round(risk / entry * 100, 2),
            "invalidation": f"A 15-minute close {'below' if sign > 0 else 'above'} {inv_price:.2f} ({inv_name}).",
            "trailing_rule": f"After target 1, move the stop to the entry {entry:.2f}, then trail it {atr:.2f} "
                             "(1 x ATR 15m) behind the best price."}
    block = next((x for x in ahead if x[0] < need), None)
    if block:
        rr = block[0] / risk
        return {**base, "target_1": round(block[1], 2), "target_2": None, "risk_reward": round(rr, 2), "valid": False,
                "reject_reason": f"The {block[2]} {block[1]:.2f} is in the way: only 1:{rr:.1f} before it, 1:{c['min_rr']:g} "
                                 "needed."}
    t1 = entry + sign * need
    beyond = next((x for x in ahead if x[0] >= need), None)
    t2 = beyond[1] if beyond and beyond[0] <= 4 * risk else entry + sign * 3 * risk
    out = {**base, "target_1": round(t1, 2), "target_2": round(t2, 2), "risk_reward": round(need / risk, 2),
           "target_pct": round(need / entry * 100, 2), "valid": True, "reject_reason": None}
    # the Day Range Agent: a target past where even a 90th-percentile day would reach is not a plan
    dr = (stock.get("analysts") or {}).get("day_range") or {}
    cap = dr.get("x90_high") if sign > 0 else dr.get("x90_low")
    if cap and (t1 > cap if sign > 0 else t1 < cap):
        return {**out, "valid": False,
                "reject_reason": f"Target 1 {t1:.2f} is beyond where a 90th-percentile day would reach ({cap:.2f}) - the "
                                 "day's range can't carry it."}
    return out


# ---------------------------------------------------------------- the account (Paper Trading 2)
def _price(code):
    from ai_prediction import tools
    try:
        return tools.get_live_quote(code).get("ltp")
    except Exception:                                           # noqa: BLE001 - the average price stands in
        return None


def account_state(book=None, price=_price):
    """Capital, today's P&L and the open intraday stock positions of the Claude Orders paper account (book 2). The option
    orders use the same wallet, so their money and their P&L today (after charges) are in the capital and the P&L."""
    from django.db.models import Sum

    from paper_trading import claude_orders
    from paper_trading import services as svc
    from paper_trading.models import PaperOrder, PaperPosition

    acc = svc.get_account(book or claude_orders.BOOK)
    opt, opt_realized, opt_unreal = svc.options_of(acc), 0.0, 0.0
    if opt:
        from options import services as osvc

        f = osvc.snapshot(opt)["funds"]                         # may settle expired contracts: the wallet is read after it
        opt_realized, opt_unreal = f["realized_today"] - f["charges_today"], f["unrealized"]
        acc.refresh_from_db()
    opened = list(PaperPosition.objects.filter(account=acc).exclude(quantity=0).select_related("company"))
    capital = float(svc.capital(acc))
    start, end = svc._day_bounds_db(svc.today_ist())
    realized = float(PaperOrder.objects.filter(account=acc, created_at__gte=start, created_at__lt=end)
                     .aggregate(s=Sum("realized_pnl"))["s"] or 0) + opt_realized
    positions, unreal = [], opt_unreal
    for p in opened:
        if p.mode != svc.LIVE or p.product != svc.INTRADAY:
            continue
        avg = float(p.avg_price)
        ltp = price(p.company.code) or avg
        u = (ltp - avg) * p.quantity
        unreal += u
        positions.append({"code": p.company.code, "sector": p.company.sector or "", "side": "LONG" if p.quantity > 0 else "SHORT",
                          "qty": abs(p.quantity), "avg": round(avg, 2), "ltp": round(ltp, 2), "value": round(abs(p.quantity) * ltp, 2),
                          "unrealized": round(u, 2)})
    return {"book": book or claude_orders.BOOK, "balance": round(float(acc.balance), 2), "capital": round(capital, 2),
            "realized_today": round(realized, 2), "unrealized": round(unreal, 2), "day_pnl": round(realized + unreal, 2),
            "positions": positions}


def risk_check(plan_, acct, approved, c=None):
    """Risk Manager: {approved, position_size_qty, risk_amount, veto_reason, ...} for one planned trade."""
    c = c or config.cfg()
    cap = acct["capital"]
    start_cap = cap - acct["realized_today"]
    loss_limit = start_cap * c["max_daily_loss_pct"] / 100
    risk_limit = cap * c["risk_per_trade_pct"] / 100
    open_n = len(acct["positions"]) + len(approved)
    info = {"capital": round(cap, 2), "risk_limit": round(risk_limit, 2), "open_trades": open_n,
            "day_pnl": acct["day_pnl"], "daily_loss_limit": round(-loss_limit, 2)}

    def veto(reason):
        return {"approved": False, "position_size_qty": 0, "risk_amount": 0, "veto_reason": reason, **info}

    if acct["day_pnl"] <= -loss_limit:
        return veto(f"Daily loss limit reached: today's P&L Rs {acct['day_pnl']:,.0f} is beyond -Rs {loss_limit:,.0f} "
                    f"({c['max_daily_loss_pct']:g}% of capital).")
    if open_n >= c["max_open_trades"]:
        return veto(f"{open_n} trades already open or approved (max {c['max_open_trades']}).")
    per_share = plan_["risk_per_share"]
    if not per_share or per_share <= 0:
        return veto("The plan has no stop distance.")
    qty = math.floor(risk_limit / per_share)
    cash = acct["balance"] - sum(a["value"] for a in approved)
    afford = math.floor(max(cash, 0) / plan_["entry"])
    size = min(qty, afford)
    if size < 1:
        return veto(f"Position size under one share: risk budget Rs {risk_limit:,.0f} / Rs {per_share:.2f} a share, "
                    f"cash Rs {cash:,.0f}.")
    return {"approved": True, "position_size_qty": size, "risk_amount": round(size * per_share, 2), "veto_reason": None,
            "capped_by_cash": size < qty, **info}


def exposure_check(code, sector, side, value, acct, approved, c=None):
    """Portfolio / Exposure: {approved, current_exposure_summary, veto_reason}."""
    c = c or config.cfg()
    book = [(p["code"], p["sector"], p["side"], p["value"]) for p in acct["positions"]]
    book += [(a["code"], a["sector"], a["dir"], a["value"]) for a in approved]
    long_v = sum(v for _, _, d, v in book if d == "LONG")
    short_v = sum(v for _, _, d, v in book if d == "SHORT")
    sectors = {}
    for _, s, _, _ in book:
        sectors[s or "?"] = sectors.get(s or "?", 0) + 1
    summary = (f"{len(book)} open: long Rs {long_v:,.0f}, short Rs {short_v:,.0f}" +
               (" - " + ", ".join(f"{k} {v}" for k, v in sorted(sectors.items())) if sectors else ""))

    def veto(reason):
        return {"approved": False, "current_exposure_summary": summary, "veto_reason": reason}

    if any(x[0] == code for x in book):
        return veto(f"{code} is already open in the account.")
    same = sum(1 for x in book if sector and x[1] == sector)
    if sector and same + 1 > c["max_sector_positions"]:
        return veto(f"It would be position {same + 1} in {sector} (max {c['max_sector_positions']}).")
    new_dir = "LONG" if side == "BUY" else "SHORT"
    total = long_v + short_v + value
    share = ((long_v if new_dir == "LONG" else short_v) + value) / total * 100 if total else 0
    if book and share > c["max_direction_pct"]:
        return veto(f"{share:.0f}% of the exposure would be {new_dir.lower()} (max {c['max_direction_pct']:g}%).")
    return {"approved": True, "current_exposure_summary": summary, "veto_reason": None}
