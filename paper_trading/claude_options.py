"""
Option trades for the stocks of a Claude Orders page: the top of the Options tab on every Claude Orders page.

Each stock recommendation in the page's list of today that has options on NSE becomes one option trade, always bought
(the most it can lose is the premium):

  BUY  (the stock should rise)  -> buy the at-the-money call of the nearest expiry
  SELL (the stock should fall)  -> buy the at-the-money put

The stop and target are the stock's own: its percentages, from the stock price at the moment, turned into premiums -
what the option would be worth with the stock there now (Black-Scholes on the IV of the option's own price, time decay
not counted: option_orders.premium_at). Lots: as many as keep the loss at the stop within risk_per_trade_pct of Paper
Trading 2's capital and the cost within its free cash; at least one, marked when one lot is over the limit.

  GET  /api/paper/claude-orders-options/stocks/?page=board|v2|chat|debate|agents
  POST /api/paper/claude-orders-options/stocks/place/    {"page", "id", "lots"}

Prices come from one NSE option chain per stock, read in the background (NSE answers one request at a time) and kept
PRICE_SECONDS; the tab asks again while it is open. Placing prices the trade again on the chain at that moment: a MIS
market order with Paper Trading 2's wallet, its stop and target on the premium, squared off at 15:20; once per
recommendation, and not once the stock has passed the recommendation's stop or target. Every list is saved once in the
Claude Orders history, category "options", kind "stock options", when its trades are first priced: after each
half-hourly refresh of the two signal boards, or when the tab is opened.
"""
import json
import logging
import math
import threading
from datetime import date, datetime, timedelta

from django.db import close_old_connections
from django.http import JsonResponse
from django.views.decorators.http import require_GET, require_POST

from prediction.market_time import IST, get_market_status

log = logging.getLogger(__name__)

SOURCE = "Claude Orders options"            # the note on a placed order: "<SOURCE> <trade id>"
PRICE_SECONDS = 60                          # how long a pricing of the list stands
PAGES = ("board", "v2", "chat", "debate", "agents")
LIST_OF = {"debate": "chat"}                # the debate publishes the Judge's orders to the chat page's list
MICROS = {"board": 3, "v2": 4, "chat": 5, "agents": 6}      # keeps the saved list's time apart from every other list's

_lock = threading.Lock()
_place_lock = threading.Lock()
_cache = {}                                 # list key -> the last pricing (see _blank)
_saved = set()                              # (list key, list time) already in the history


class PlaceError(Exception):
    """Why a trade can't be placed - shown to the user as it is."""


def list_key(page):
    page = page if page in PAGES else "board"
    return LIST_OF.get(page, page)


def orders_file(key):
    from . import claude_chat, claude_orders, claude_orders2
    from .agents import config

    return {"board": claude_orders.ORDERS_FILE, "v2": claude_orders2.ORDERS_FILE, "chat": claude_chat.ORDERS_FILE,
            "agents": config.ORDERS_FILE}[key]


def load_list(key):
    from . import claude_orders

    return claude_orders.load_orders(orders_file(key))


def _today():
    return datetime.now(IST).date().isoformat()


def _note(trade_id):
    return f"{SOURCE} {trade_id}"


def trade_id(key, rec):
    return f"sopt-{key}-{rec['id']}"


def placed(ids):
    """{trade id: its order, and how it ended once closed} - the trades of these ids already placed."""
    from .agents import option_orders

    return option_orders.placed(ids, note=_note)


# ---------------------------------------------------------------- one stock -> one option trade
def _f(v):
    return float(v) if v not in (None, "") else None


def levels(rec, spot):
    """The stock's stop and target at `spot`: the recommendation's percentages from the price now."""
    sign = 1 if rec["side"] == "BUY" else -1
    return spot * (1 - sign * float(rec["stop_pct"]) / 100), spot * (1 + sign * float(rec["target_pct"]) / 100)


def missed(rec, spot):
    """Why the recommendation is over with the stock at `spot` (past its stop, or at its target), or None."""
    stop, target, buy = _f(rec.get("stop")), _f(rec.get("target")), rec["side"] == "BUY"
    name = rec["code"].removesuffix(".NS")
    if stop and (spot <= stop if buy else spot >= stop):
        return f"{name} ₹{spot:,.2f} has already passed the stop loss ₹{stop:,.2f} - skip this one."
    if target and (spot >= target if buy else spot <= target):
        return f"{name} ₹{spot:,.2f} has already reached the target ₹{target:,.2f} - the move is gone."
    return None


def size(entry, stop, lot, funds, c):
    """Lots: the loss at the stop within risk_per_trade_pct of the capital, the cost within the free cash, at least one."""
    from options import services as osvc

    limit = funds["capital"] * c["risk_per_trade_pct"] / 100
    per_lot, cost = (entry - stop) * lot, entry * lot
    by_risk = math.floor(limit / per_lot) if per_lot > 0 else 0
    by_cash = math.floor(max(funds["available"], 0) / cost) if cost > 0 else 0
    return {"lots": max(1, min(by_risk, by_cash, osvc.MAX_LOTS)), "risk_limit": round(limit, 2),
            "over_risk": by_risk < 1, "over_cash": by_cash < 1}


def trade_for(key, rec, now, funds, c, max_age=PRICE_SECONDS, shared=None):
    """One stock recommendation -> its option trade, priced now. status: ok | missed | no_options | no_room | error."""
    from options import chain as ch
    from options import greeks

    from .agents import option_orders as oo

    sym, buy = rec["code"].removesuffix(".NS"), rec["side"] == "BUY"
    kind = "CE" if buy else "PE"
    out = {"id": trade_id(key, rec), "rec_id": rec["id"], "code": rec["code"], "symbol": sym, "name": rec.get("name") or sym,
           "stock_side": rec["side"], "conviction": rec.get("conviction"), "action": "BUY", "product": "MIS",
           "label": "Call buy" if buy else "Put buy", "view": "up" if buy else "down",
           "stock": {k: rec.get(k) for k in ("price_at", "stop", "target", "stop_pct", "target_pct")},
           "status": "ok", "note": None, "contract": None}

    def stop_here(status, note):
        out.update(status=status, note=note)
        return out

    shared = {} if shared is None else shared
    try:
        if not shared.get("lots"):
            shared["lots"] = ch._lots()
        u = shared["lots"].get(sym)
        if not u or u.get("kind") != "stock":
            return stop_here("no_options", f"{sym} has no options on NSE.")
        exp = shared.get("expiry")
        if exp is None or exp < now.date():
            exp = shared["expiry"] = oo._expiry(sym, now)       # stock options share their monthly expiries
        chain = ch.chain(sym, exp, max_age=max_age)
        spot = float(chain.get("spot") or 0)
        rows = [r for r in chain["rows"] if (r.get(kind) or {}).get("ltp")]
        if not spot or not rows:
            return stop_here("error", f"The {sym} {exp:%d %b} option chain has no prices.")
        t = greeks.years_to(ch.expiry_dt(exp), now)
        lot = ch.lot_size(sym, exp)
        atm = min(rows, key=lambda r: abs(r["strike"] - spot))
        con = oo._leg(sym, exp, atm, kind, spot, t, lot, "at the money")
    except Exception as exc:                                      # noqa: BLE001 - one stock never stops the list
        return stop_here("error", f"No option prices for {sym}: {exc}")
    stop_at, target_at = levels(rec, spot)
    entry = oo._tick(con.get("ask") or con["premium"])
    bid, ask = con.get("bid"), con.get("ask")
    out.update(contract=con, spot=round(spot, 2), stop_level=round(stop_at, 2), target_level=round(target_at, 2),
               entry=entry, chain_time=chain.get("timestamp"), stale=bool(chain.get("stale")),
               spread_pct=round((ask - bid) / ask * 100, 1) if bid and ask and ask > bid else None)
    why = missed(rec, spot)
    if why:
        return stop_here("missed", why)
    try:
        stop = oo._tick(oo.premium_at(con, stop_at, spot, t, entry))
        target = oo._tick(oo.premium_at(con, target_at, spot, t, entry))
    except ValueError as exc:
        return stop_here("error", f"Can't price the stop and target: {exc}.")
    if not stop < entry < target:
        return stop_here("no_room", "The stock's stop and target barely move this option's price - no room for a stop "
                                    "and a target.")
    flat = oo.standing_still(con, spot, now, entry)
    sz = size(entry, stop, lot, funds, c)
    n = sz["lots"]
    one = {"cost": round(entry * lot, 2), "risk": round((entry - stop) * lot, 2), "reward": round((target - entry) * lot, 2),
           "flat": round((flat - entry) * lot, 2) if flat is not None else None}
    out.update(stop=stop, target=target, stop_pct=round((entry - stop) / entry * 100, 1),
               target_pct=round((target - entry) / entry * 100, 1), rr=round((target - entry) / (entry - stop), 2),
               lot_size=lot, lots=n, quantity=n * lot, one=one, premium_value=round(one["cost"] * n, 2),
               risk_amount=round(one["risk"] * n, 2), reward_amount=round(one["reward"] * n, 2),
               **{k: v for k, v in sz.items() if k != "lots"})
    return out


# ---------------------------------------------------------------- pricing a page's list (in the background)
def _blank(key, data):
    return {"key": key, "generated": data.get("generated"), "session": data.get("session"), "source": data.get("source"),
            "running": False, "done": 0, "total": 0, "started": None, "built_at": None, "rows": [], "error": None}


def funds_now():
    """Paper Trading 2 as the option trades see it: capital and free cash."""
    from options import services as osvc

    acct = osvc.get_account()
    return {"capital": round(float(osvc.capital(acct)), 2), "available": round(float(osvc.available(acct)), 2),
            "open_positions": acct.positions.exclude(quantity=0).count()}


def build(key, data=None, now=None, funds=None):
    """Price every recommendation of the list (one after the other, the rows shown as they come); save the list in the
    history the first time. Returns the pricing."""
    from .agents import config

    data = data or load_list(key)
    now = now or datetime.now(IST)
    c = config.cfg()
    orders = data["orders"] if data.get("session") == now.date().isoformat() else []
    with _lock:
        st = _cache.get(key)
        if not st or st["generated"] != data.get("generated"):
            st = _cache[key] = _blank(key, data)
        st.update(running=True, done=0, total=len(orders), started=now.isoformat(), error=None)
    rows, shared = [], {}
    try:
        funds = funds or funds_now()
        for i, rec in enumerate(orders):
            rows.append(trade_for(key, rec, now, funds, c, shared=shared))
            with _lock:
                st.update(done=i + 1, rows=rows + st["rows"][i + 1:] if len(st["rows"]) == len(orders) else list(rows))
        with _lock:
            st.update(rows=rows, built_at=datetime.now(IST).isoformat(), funds=funds)
        _keep(key, data, rows, now)
    except Exception as exc:                                      # noqa: BLE001 - shown on the tab
        log.exception("Claude Orders options: pricing %s failed", key)
        with _lock:
            st["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with _lock:
            st["running"] = False
    return st


def start(key, data=None):
    """Price the list in a thread; False when it is already being priced."""
    data = data or load_list(key)
    with _lock:
        st = _cache.get(key)
        if st and st["running"] and st["generated"] == data.get("generated"):
            return False
        if not st or st["generated"] != data.get("generated"):
            st = _cache[key] = _blank(key, data)
        st["running"] = True                                      # until the thread takes over

    def work():
        try:
            build(key, data)
        finally:
            close_old_connections()

    threading.Thread(target=work, daemon=True, name=f"claude-options-{key}").start()
    return True


def after_refresh(path):
    """A signal board wrote a new list to `path`: price its option trades (in the background), so the list is in the
    history even if nobody opens the tab."""
    try:
        key = next((k for k in MICROS if orders_file(k) == path), None)
        if key:
            start(key)
    except Exception:                                             # noqa: BLE001 - the stock list is what matters
        log.exception("Claude Orders options: after the refresh of %s", path)


def _stale(st, now):
    if not st or not st["built_at"]:
        return True
    return (now - datetime.fromisoformat(st["built_at"])).total_seconds() > PRICE_SECONDS


# ---------------------------------------------------------------- the Claude Orders history
def order_list(key, data, rows):
    """The priced list as a list of the Claude Orders history, category "options", kind "stock options"."""
    keep = ("id", "label", "product", "stop", "target", "stop_pct", "target_pct", "stop_level", "target_level", "lots",
            "quantity", "premium_value", "risk_amount", "reward_amount", "contract", "view", "conviction")
    orders = [{**{k: r.get(k) for k in keep}, "category": "options", "sample": False, "margin": None, "confidence": None,
               "preferred": False, "code": r["symbol"], "name": _name(r["contract"]), "side": "BUY", "price_at": r["entry"],
               "stock_side": r["stock_side"], "stock_code": r["code"], "rec_id": r["rec_id"]}
              for r in rows if r["status"] == "ok"]
    made = datetime.fromisoformat(str(data["generated"]))
    made = (made if made.tzinfo else made.replace(tzinfo=IST)).replace(microsecond=0) + timedelta(microseconds=MICROS[key])
    left = {s: [r["symbol"] for r in rows if r["status"] == s] for s in ("no_options", "missed", "no_room", "error")}
    return {"source": SOURCE, "category": "options", "kind": "stock options", "for": data.get("source") or key, "page": key,
            "stock_list": str(data["generated"]), "generated": made.isoformat(), "session": made.date().isoformat(),
            "counts": {"BUY": len(orders)}, "calls": sum(o["contract"]["option_type"] == "CE" for o in orders),
            "puts": sum(o["contract"]["option_type"] == "PE" for o in orders), "left_out": {k: v for k, v in left.items() if v},
            "orders": orders}


def _name(con):
    from .agents import option_orders as oo

    return oo._name(con)


def _keep(key, data, rows, now):
    """Save the list in the history once (the first pricing of it that has a trade)."""
    from . import claude_board

    mark = (key, str(data.get("generated")))
    if mark in _saved or not any(r["status"] == "ok" for r in rows):
        return
    try:
        claude_board.archive(order_list(key, data, rows))
        _saved.add(mark)
    except Exception:                                             # noqa: BLE001 - the history is best effort
        log.exception("Claude Orders options: the list is not in the history")


# ---------------------------------------------------------------- what the tab shows
def state(page, now=None):
    """The option trades of the page's list: priced (again in the background when older than PRICE_SECONDS), with what
    is placed, and Paper Trading 2's money."""
    from .agents import config

    key = list_key(page)
    now = now or datetime.now(IST)
    data = load_list(key)
    is_today = data.get("session") == now.date().isoformat()
    market = get_market_status()
    with _lock:
        st = _cache.get(key)
        mine = st if st and st["generated"] == data.get("generated") else None
    if is_today and data["orders"] and (mine is None or (not mine["running"] and _stale(mine, now)
                                                          and (market == "OPEN" or not mine["built_at"]))):
        start(key, data)
    with _lock:
        st = _cache.get(key)
        st = json.loads(json.dumps(st, default=str)) if st and st["generated"] == data.get("generated") else _blank(key, data)
    try:
        done = placed([r["id"] for r in st["rows"]])
    except Exception:                                             # noqa: BLE001 - the tab still shows the trades
        log.exception("Claude Orders options: placed orders unreadable")
        done = {}
    for r in st["rows"]:
        r["placed"] = done.get(r["id"])
    funds = st.get("funds")
    try:
        funds = funds_now()
    except Exception:                                             # noqa: BLE001
        log.exception("Claude Orders options: the wallet is unreadable")
    c = config.cfg()
    return {**st, "page": page, "is_today": is_today, "count": len(data["orders"]), "today": now.date().isoformat(),
            "market_status": market, "funds": funds, "price_seconds": PRICE_SECONDS,
            "config": {"risk_per_trade_pct": c["risk_per_trade_pct"]}}


# ---------------------------------------------------------------- placing one
def place(page, tid, lots=None, now=None):
    """Place one trade of the tab: a MIS market order with Paper Trading 2's wallet, its stop and target priced on the
    chain now. Once per recommendation."""
    from options import services as osvc
    from options.models import MIS

    from .agents import config

    key = list_key(page)
    with _place_lock:
        now = now or datetime.now(IST)
        data = load_list(key)
        rec = next((o for o in data["orders"] if trade_id(key, o) == tid), None)
        if rec is None:
            raise PlaceError("This recommendation is no longer in the list - reload the page.")
        if data.get("session") != now.date().isoformat():
            raise PlaceError(f"These recommendations are from {data.get('session')}. Only today's can be placed.")
        hit = placed([tid]).get(tid)
        if hit:
            raise PlaceError(f"Already placed: {hit['side']} {hit['lots']} lot(s) of {hit['name']} at ₹{hit['price']:,.2f}.")
        acct = osvc.get_account()
        t = trade_for(key, rec, now, funds_now(), config.cfg(), max_age=5)
        if t["status"] != "ok":
            raise PlaceError(t["note"])
        try:
            lots = int(lots or t["lots"])
        except (TypeError, ValueError):
            raise PlaceError("Lots must be a whole number.") from None
        if not 1 <= lots <= osvc.MAX_LOTS:
            raise PlaceError(f"Lots must be between 1 and {osvc.MAX_LOTS}.")
        k = t["contract"]
        held = acct.positions.filter(symbol=k["symbol"], expiry=date.fromisoformat(k["expiry"]), strike=k["strike"],
                                     option_type=k["option_type"], product=MIS).exclude(quantity=0).first()
        if held and held.quantity < 0:
            raise PlaceError(f"{_name(k)} is already open in Paper Trading 2, sold: this order would only close it. "
                             "Exit it there first.")
        try:
            o = osvc.place_order(acct, symbol=k["symbol"], expiry=date.fromisoformat(k["expiry"]), strike=k["strike"],
                                 option_type=k["option_type"], side="BUY", lots=lots, product=MIS, order_type="MARKET",
                                 stop_loss=t["stop"], target=t["target"], message=_note(tid))
        except osvc.TradeError as exc:
            raise PlaceError(str(exc)) from None
        return {"trade_id": tid, "order": osvc.serialize_order(o), "stop": t["stop"], "target": t["target"]}


# ---------------------------------------------------------------- views
@require_GET
def state_view(request):
    return JsonResponse(state(request.GET.get("page") or "board"))


@require_POST
def place_view(request):
    try:
        body = json.loads(request.body or b"{}")
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return JsonResponse({"error": "Send JSON."}, status=400)
    page = body.get("page") or "board"
    try:
        out = place(page, str(body.get("id") or ""), body.get("lots"))
    except PlaceError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    return JsonResponse({**out, "state": state(page)})
