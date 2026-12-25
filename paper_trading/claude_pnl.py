"""
Profit and loss of the Claude Orders recommendations, for the calendar on /claude-orders/history/.

Every stock recommendation in a saved list (ClaudeOrderList) is taken as claude_record replays it: entry at the open of
the first 5-minute candle after its list, out at its stop loss, its target or 15:20.  Each counts as Rs 1,00,000 of
stock (the quantity rounded down) and pays Angel One's intraday charges (charges.py).  Percentages are of the money
put in (quantity x entry, just under Rs 1,00,000 an order): gross_pct before charges, net_pct after.  A stock recommended on the same
side in several lists of one source on one day counts once, from its first list - the later lists repeat it.

Option orders (lists with payload["category"] == "options": each page's stocks as option trades, and the option agents'
NIFTY trades) are replayed by claude_option_record on their contract's 1-minute candles, one lot each, with the options
charges of Paper Trading 2 (options/services.charges).  Money put in: the premium paid (lot x entry), or the margin of a
written option.  A stock's option trade repeated in later lists of one source on one day counts once, like the stock; a
NIFTY trade, its contract and side.  NIFTY samples (shown when the agents recommend nothing) are not counted.

  SOURCES          the select on the page - all, claude, claude2, agent, agent2
  CATEGORIES       stocks and options (""), stocks, options
  source_of()      which of them a saved list belongs to ("other" for Claude chat: in All only)
  trades()         [trade] of one source and category in a date range, scored or pending (window: only the lists made
                   between two times of the day)
  summarise()      totals, days, months, stocks and sources of those trades
  groups()         the same trades by exit, side, list time and conviction, for the analytics tables
  picks()          how every finished pick of a stock turned out: the profit / loss count beside it on the history page
  calendar()       one column per month, a row per week, a dot per weekday
"""
import calendar as _cal
from datetime import date, datetime, timedelta
from decimal import Decimal

from prediction.market_time import IST

from . import charges as fees
from . import claude_record

CAPITAL = 100000                       # rupees of stock per recommendation
BROKER = "angelone"

SOURCES = {"all": "All", "claude": "Claude Order", "claude2": "Claude Order 2.0", "agent": "Agent", "agent2": "Agent2"}
CATEGORIES = {"": "Stocks and options", "stocks": "Stocks", "options": "Options"}
PAGES = {"claude": "Claude Orders · the signal board", "claude2": "Claude Orders 2.0", "agent": "Claude Debate Orders · Bull vs Bear vs Judge",
         "agent2": "Claude Agent Orders · twenty agents", "other": "Claude Chat Orders and samples"}
_BY_NAME = {"Signal board": "claude", "Signal board 2.0": "claude2", "Bull vs Bear debate (Judge agent)": "agent",
            "Claude Agent Orders": "agent2", "Claude Agent Option Orders": "agent2"}


def _key(name):
    name = name or ""
    if name in _BY_NAME:
        return _BY_NAME[name]
    if name.startswith("Nifty 50 screen"):
        return "claude"
    if name.startswith("Claude Orders 2.0"):
        return "claude2"
    return "other"


def source_of(payload):
    """claude / claude2 / agent / agent2 / other.  An option list belongs to the page whose stocks it prices."""
    if payload.get("category") == "options" and payload.get("for"):
        return _key(payload["for"])
    return _key(payload.get("source"))


def page_name(source):
    """The page's name alone: "Claude Orders 2.0"."""
    return PAGES[source].split(" · ")[0].removesuffix(" and samples")


def wanted(payload, source):
    return source == "all" or source_of(payload) == source


# ---------------------------------------------------------------- one trade
def _money(side, qty, entry, exit_price):
    """(gross P&L, charges) of qty shares in and out, Angel One intraday."""
    gross = (exit_price - entry) * qty * (1 if side == "BUY" else -1)
    buy, sell = (entry, exit_price) if side == "BUY" else (exit_price, entry)
    buy_v, sell_v = Decimal(str(round(buy * qty, 2))), Decimal(str(round(sell * qty, 2)))
    c = fees.trade_charges(BROKER, "INTRADAY", buy_v, sell_v, [(buy_v, 1), (sell_v, 1)])
    return round(gross, 2), float(c["total"])


def _trade(row, rec, made, source, scored, now):
    t = {"id": rec["id"], "day": row.session, "made": made, "source": source, "kind": "stock", "code": rec["code"],
         "symbol": rec["code"].removesuffix(".NS"), "name": rec.get("name") or "", "side": rec["side"],
         "conviction": rec.get("conviction"), "stop_pct": rec.get("stop_pct"), "target_pct": rec.get("target_pct"),
         "status": "pending", "entry": None, "exit": None, "how": None, "qty": 0, "invested": 0.0, "gross": 0.0, "charges": 0.0,
         "net": 0.0, "gross_pct": None, "net_pct": None}
    try:                                                         # the %s its replay used (claude_record.score)
        t["rp_stop"], t["rp_target"] = float(rec["stop_pct"]), float(rec["target_pct"])
    except (KeyError, TypeError, ValueError):
        pass
    result = scored.get(rec["id"])
    if result is None and rec["id"] in scored:
        t["status"] = "no data"                                  # scored, but Angel One had no candles to replay
    elif result:
        settle_stock(t, result)
    if t["status"] == "pending":
        t["finished"] = claude_record.finished(made, now)       # its day is over: Score now can replay it
    return t


def settle_stock(t, result):
    """A stock trade's money from its replay: CAPITAL of stock, Angel One's charges ("no data" when one share costs more)."""
    t.update(pct=result["pct"], result=result["result"])        # counted by picks() even when one share costs over CAPITAL
    qty = int(CAPITAL // result["entry"]) if result["entry"] else 0
    if qty:
        gross, cost = _money(t["side"], qty, result["entry"], result["exit"])
        t.update(status="done", entry=result["entry"], exit=result["exit"], how=result["how"], qty=qty, gross=gross,
                 charges=cost, net=round(gross - cost, 2), invested=round(qty * result["entry"], 2))
        _rate(t)
    else:
        t.update(status="no data", qty=0, invested=0.0, gross=0.0, charges=0.0, net=0.0, gross_pct=None, net_pct=None)


def _option_money(side, qty, entry, exit_price):
    """(gross P&L, charges) of qty units of an option in and out, Paper Trading 2's option charges."""
    from options import services as osvc

    gross = (exit_price - entry) * qty * (1 if side == "BUY" else -1)
    other = "SELL" if side == "BUY" else "BUY"
    cost = osvc.charges(side, round(entry * qty, 2))["total"] + osvc.charges(other, round(exit_price * qty, 2))["total"]
    return round(gross, 2), float(cost)


def _lot(o):
    con = o.get("contract") or {}
    lot = con.get("lot_size") or (int(o["quantity"]) // int(o["lots"]) if o.get("quantity") and o.get("lots") else 0)
    return int(lot or 0)


def _option_trade(row, o, made, saved, source, scored, now):
    """One option order of a saved list, as a trade of one lot.  made: the list's time; saved: when its premiums were
    priced (the replay starts there)."""
    con, stock = o["contract"], (o.get("stock_code") or "").removesuffix(".NS")
    t = {"id": o["id"], "day": row.session, "made": made, "source": source, "kind": "option", "code": o.get("name") or o["code"],
         "symbol": o.get("name") or o["code"], "side": o["side"], "label": o.get("label") or "",
         "name": f"{o.get('label') or 'Option'} for {o['stock_side']} {stock}" if stock else (o.get("label") or "Option"),
         "conviction": o.get("conviction"), "stop_pct": o.get("stop_pct"), "target_pct": o.get("target_pct"),
         "status": "pending", "entry": None, "exit": None, "how": None, "qty": 0, "lots": 1, "invested": 0.0, "gross": 0.0,
         "charges": 0.0, "net": 0.0, "gross_pct": None, "net_pct": None, "underlying": con.get("symbol")}
    from . import claude_option_record

    margin = o.get("margin") if o["side"] == "SELL" else None
    t.update(lot=_lot(o), saved=saved, contract_file=claude_option_record.contract_name(con),
             margin_lot=float(margin) / max(int(o.get("lots") or 1), 1) if margin else None)
    try:                                                         # the %s its replay used (claude_option_record.score)
        t["rp_stop"], t["rp_target"] = claude_option_record._pcts(o)
    except (KeyError, TypeError, ValueError):
        pass
    result = scored.get(o["id"])
    if result is None and o["id"] in scored:
        t["status"] = "no data"                                  # Angel One had no candles of the contract
    elif result:
        settle_option(t, result)
    if t["status"] == "pending":
        t["finished"] = claude_record.finished(saved, now)
    return t


def settle_option(t, result):
    """An option trade's money from its replay: one lot, Paper Trading 2's option charges; put in: the premium paid, or
    the margin of a written option."""
    qty = t["lot"]
    if not qty:
        t["status"] = "no data"
        return
    gross, cost = _option_money(t["side"], qty, result["entry"], result["exit"])
    invested = t["margin_lot"] or qty * result["entry"]
    t.update(status="done", entry=result["entry"], exit=result["exit"], how=result["how"], qty=qty, gross=gross,
             charges=cost, net=round(gross - cost, 2), pct=result["pct"], result=result["result"], invested=round(invested, 2))
    _rate(t)


def trades(start, end, source="all", now=None, category="", window=None):
    """Every counted recommendation of this source from start to end (days), oldest first: the stocks (category
    "stocks"), the option orders ("options"), or both ("").  window: (from, to) times of the day - only the lists made
    then (a stock repeated in later lists then counts from the first of them)."""
    from . import claude_option_record
    from .models import ClaudeOrderList

    now = now or datetime.now(IST)
    scored = claude_record.load() if category != "options" else {}
    opt_scored = claude_option_record.load() if category != "stocks" else {}
    seen, out = set(), []
    rows = ClaudeOrderList.objects.filter(session__gte=start, session__lte=end).order_by("generated")
    for row in rows:
        p = row.payload
        if not wanted(p, source):
            continue
        src = source_of(p)
        made = row.generated.astimezone(IST)
        if window and not window[0] <= made.time().replace(tzinfo=None) <= window[1]:
            continue
        if p.get("category") == "options":
            if category == "stocks":
                continue
            saved = row.created_at.astimezone(IST)               # the premiums were priced when the list was saved
            for o in p.get("orders") or []:
                if o.get("sample") or not (o.get("id") and o.get("contract") and o.get("side") in ("BUY", "SELL")):
                    continue
                stock = o.get("stock_code")
                key = (src, "option", stock or o.get("name"), o.get("stock_side") if stock else o["side"], row.session)
                if key in seen:
                    continue
                seen.add(key)
                out.append(_option_trade(row, o, made, saved, src, opt_scored, now))
            continue
        if category == "options":
            continue
        for rec in p.get("orders") or []:
            if not (rec.get("id") and rec.get("code") and rec.get("side") in ("BUY", "SELL")):
                continue
            key = (src, rec["code"], rec["side"], row.session)
            if key in seen:
                continue
            seen.add(key)
            out.append(_trade(row, rec, made, src, scored, now))
    return out


# ---------------------------------------------------------------- totals
def _blank():
    return {"trades": 0, "won": 0, "lost": 0, "invested": 0.0, "gross": 0.0, "charges": 0.0, "net": 0.0, "pending": 0,
            "options": 0}


def _add(bucket, t):
    if t["status"] == "pending":
        bucket["pending"] += 1
        return
    if t["status"] != "done":
        return
    bucket["trades"] += 1
    bucket["options"] += t.get("kind") == "option"
    bucket["won" if t["net"] > 0 else "lost"] += 1
    for k in ("invested", "gross", "charges", "net"):
        bucket[k] = round(bucket[k] + t[k], 2)


def _pct(x, of):
    return round(100 * x / of, 3) if of else None


def _rate(b):
    """Adds the win rate and the P&L as a % of the money put in."""
    if "won" in b:
        b["win_rate"] = round(100 * b["won"] / b["trades"]) if b["trades"] else None
    for k in ("gross", "charges", "net"):
        b[f"{k}_pct"] = _pct(b[k], b["invested"])
    return b


def summarise(rows):
    """Totals, days, months, stocks and sources of these trades.  The totals, each day and each month also have
    "by_kind": {"stock": totals, "option": totals} of the kinds they have - the stocks and options apart, for the % view."""
    total, days, months, stocks, sources = _blank(), {}, {}, {}, {}
    kinds = {}                                       # {None (all) | day | (year, month): {"stock" | "option": totals}}
    for t in rows:
        _add(total, t)
        _add(days.setdefault(t["day"], _blank()), t)
        for at in (None, t["day"], (t["day"].year, t["day"].month)):
            _add(kinds.setdefault(at, {}).setdefault(t.get("kind", "stock"), _blank()), t)
        _add(months.setdefault((t["day"].year, t["day"].month), _blank()), t)
        if t["status"] == "done":
            s = stocks.setdefault(t["code"], {**_blank(), "symbol": t["symbol"], "name": t["name"], "buys": 0, "sells": 0,
                                              "kind": t.get("kind", "stock")})
            s["buys" if t["side"] == "BUY" else "sells"] += 1
            _add(s, t)
        src = sources.setdefault(t["source"], {**_blank(), "key": t["source"], "label": SOURCES.get(t["source"], "Other"),
                                               "page": PAGES[t["source"]], "kinds": {}})
        _add(src, t)
        _add(src["kinds"].setdefault(t.get("kind", "stock"), _blank()), t)
    done = [d for d in days.values() if d["trades"]]
    total["days"] = len(done)
    total["green_days"] = sum(1 for d in done if d["net"] > 0)
    total["best"] = max(((d, v["net"]) for d, v in days.items() if v["trades"]), key=lambda x: x[1], default=None)
    total["worst"] = min(((d, v["net"]) for d, v in days.items() if v["trades"]), key=lambda x: x[1], default=None)
    total["unscored"] = sum(1 for t in rows if t["status"] == "pending" and t.get("finished"))
    total["avg"] = round(total["net"] / total["trades"], 2) if total["trades"] else None
    order = list(SOURCES) + ["other"]
    split = lambda at: {k: _rate(v) for k, v in kinds.get(at, {}).items()}
    total["by_kind"] = split(None)
    return {"total": _rate(total),
            "days": {d: {**_rate(v), "by_kind": split(d)} for d, v in sorted(days.items(), reverse=True)},
            "months": [{"year": y, "month": m, "first": date(y, m, 1), "last": date(y, m, _cal.monthrange(y, m)[1]), **_rate(v),
                        "by_kind": split((y, m))}
                       for (y, m), v in sorted(months.items(), reverse=True)],
            "stocks": sorted((_rate(s) for s in stocks.values()), key=lambda s: (-s["net"], s["symbol"])),
            "sources": sorted((_source(s) for s in sources.values() if s["trades"] or s["pending"]), key=lambda s: order.index(s["key"]))}


HOW = {"target": "Target", "stop loss": "Stop loss", "square-off": "15:20 square-off"}
TIME_SLOTS = [("09:15", "10:00"), ("10:00", "11:00"), ("11:00", "12:00"), ("12:00", "13:00"), ("13:00", "14:00"), ("14:00", "15:30")]


def _slot(made):
    hm = made.strftime("%H:%M")
    for a, b in TIME_SLOTS:
        if a <= hm < b:
            return f"{a} - {b if b != '15:30' else '15:20'}"
    return "Before 09:15" if hm < "09:15" else "After 15:20"


def groups(rows):
    """{"exit", "side", "time", "conviction": [{"label", totals...}]} of these trades, for the analytics tables.  Exit counts
    the finished trades only; the others count the pending ones too, like the totals."""
    def by(key, order=None):
        out = {}
        for t in rows:
            k = key(t)
            if k is not None:
                _add(out.setdefault(k, _blank()), t)
        keys = sorted(out, key=lambda k: order.index(k) if order and k in order else len(order or []))
        return [{"label": k, **_rate(out[k])} for k in keys]

    slots = [f"{a} - {b if b != '15:30' else '15:20'}" for a, b in TIME_SLOTS]
    return {"exit": by(lambda t: HOW.get(t["how"], t["how"]) if t["status"] == "done" else None, list(HOW.values())),
            "side": by(lambda t: t["side"], ["BUY", "SELL"]),
            "time": by(lambda t: _slot(t["made"]), ["Before 09:15", *slots, "After 15:20"]),
            "conviction": by(lambda t: (t.get("conviction") or "—").title() if t.get("conviction") else "—",
                             ["Highest", "Very High", "High", "Higher", "Medium", "Low", "Lower", "—"])}


def pick_key(kind, code):
    return kind, str(code or "").removesuffix(".NS")


def picks(rows):
    """{pick_key(kind, stock): {"stock", "n", "profit", "loss", "flat", "avg", "pages": [{"page", "profit", "loss"}]}} -
    what every finished pick of a stock in these trades did.  Before charges, as the counts beside each stock on the order
    pages (claude_record), so one source's counts here are that page's.  Options count under their stock or index."""
    out = {}
    for t in rows:
        if not t.get("result"):                                  # not scored yet, or no candles to replay
            continue
        key = pick_key(t["kind"], t["underlying"] if t["kind"] == "option" else t["code"])
        p = out.setdefault(key, {"stock": key[1], "n": 0, "profit": 0, "loss": 0, "flat": 0, "sum": 0.0, "by": {}})
        page = p["by"].setdefault(t["source"], {"page": SOURCES.get(t["source"], "Other"), "profit": 0, "loss": 0, "flat": 0})
        p["n"] += 1
        p["sum"] += t["pct"]
        for counts in (p, page):
            counts[t["result"]] += 1
    order = list(PAGES)
    for p in out.values():
        p["avg"] = round(p.pop("sum") / p["n"], 2)
        p["pages"] = [page for _, page in sorted(p.pop("by").items(), key=lambda x: order.index(x[0]))]
    return out


def _source(s):
    """A source's totals, with its stocks and its options apart when it has both."""
    kinds = s.pop("kinds")
    s["parts"] = [{"label": "Stocks" if k == "stock" else "Options", **_rate(kinds[k])} for k in ("stock", "option") if k in kinds]
    if len(s["parts"]) < 2:
        s["parts"] = []
    return _rate(s)


# ---------------------------------------------------------------- the calendar
def _level(net, top):
    if not top:
        return 1
    r = abs(net) / top
    return 1 if r < 0.34 else 2 if r < 0.67 else 3


def calendar(start, end, days, today, selected=None):
    """[{label, first, net, weeks: [[cell | None] * 5]}] from start's month to end's month, Monday to Friday."""
    top = max((abs(v["net"]) for v in days.values() if v["trades"]), default=0)
    months, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        weeks, row = [], [None] * 5
        net, invested, traded = 0.0, 0.0, False
        for d in range(1, _cal.monthrange(y, m)[1] + 1):
            day = date(y, m, d)
            wd = day.weekday()
            if wd < 5:
                v = days.get(day)
                cell = {"date": day, "in_range": start <= day <= end, "future": day > today, "today": day == today,
                        "selected": day == selected, "data": v, "tone": "none", "level": 0}
                if v and v["trades"] and cell["in_range"]:
                    cell["tone"] = "up" if v["net"] > 0 else "down" if v["net"] < 0 else "flat"
                    cell["level"] = _level(v["net"], top)
                    net, invested, traded = net + v["net"], invested + v.get("invested", 0), True
                elif v and v["pending"] and cell["in_range"]:
                    cell["tone"] = "pending"
                row[wd] = cell
            if wd == 4 or d == _cal.monthrange(y, m)[1]:
                if any(row):
                    weeks.append(row)
                row = [None] * 5
        months.append({"first": date(y, m, 1), "last": date(y, m, _cal.monthrange(y, m)[1]), "net": round(net, 2) if traded else None,
                       "net_pct": _pct(net, invested) if traded else None, "weeks": weeks})
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return months
