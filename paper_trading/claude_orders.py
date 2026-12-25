"""
Claude recommended orders: the BUY / SELL picks of the Intraday Signal Board (claude_orders.json next to
this file), placed on request into Paper Trading 2 (book 2) and / or the real Angel One accounts in
angel.ACCOUNTS (Vivek, Sethu - see broker.py).

  GET  /claude-orders/                       the page
  GET  /api/paper/claude-orders/             the orders + what was already placed today, per account
  GET  /api/paper/claude-orders/wallets/     Paper Trading 2 balance and each Angel One account's funds
  POST /api/paper/claude-orders/place/       {"id", "account": "paper" | "vivek" | "sethu", "quantity",
                                              "stop_pct"?, "target_pct"?, "ratio"?}
  POST /api/paper/claude-orders/refresh/     rebuild the list from current data (background, see claude_board)
  POST /api/paper/claude-orders/connect/     Connect IP: check each account's connection and log in again
  POST /api/paper/claude-orders/totp/        6-digit code: each account's current Angel One TOTP code
  GET  /claude-orders/history/               the P&L calendar of every recommendation (claude_pnl.py) and the lists
                                             made on one day: ?range=week | 15d | month | 3m | year | custom (&from=&to=),
                                             &source=all | claude | claude2 | agent | agent2, &day=, &format=csv,
                                             &category=stocks | options for only those orders, in the calendar, the
                                             totals and the lists (options: each page's stocks as option trades and the
                                             option agents' decisions, one lot each - claude_option_record.py)
  GET|POST /api/paper/claude-orders/history/score/   Score now: replay the finished recommendations not scored yet

Stop loss / target are percentages from the actual fill (editable on the page; the recommendation's by
default), so the reward-to-risk holds even if the price moved.  Paper: a live market order in book 2
tagged reason="claude".  Refused when: the recommendations are from an earlier day, the stock + side was
already placed today in that account, or the live price has already passed the recommendation's stop or
target.

The Ratio button places a recommendation the other way round: BUY for SELL, with stop loss and target swapped.  One
recommendation can be placed in only one direction: the second would cancel the first and strand its stop-loss order.

Each order carries its stock's track record from the earlier lists of the same page (claude_record.py): how many past
recommendations ended in profit and in loss.  The page shows it beside the stock and puts the best records first.  The
history page counts every page's lists, or one page's with ?source=.
"""
import json
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from market.models import Company

from . import angel, broker, claude_board, claude_pnl, claude_record, netroute, surveillance
from . import services as svc
from .models import BrokerOrder, ClaudeOrderList, PaperOrder

ORDERS_FILE = Path(__file__).resolve().parent / "claude_orders.json"
BOOK = 2
REASON = "claude"


def load_orders(path=None):
    try:
        data = json.loads((path or ORDERS_FILE).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        data = {}
    data.setdefault("orders", [])
    data.setdefault("session", None)
    data.setdefault("generated", None)
    return data


def reversed_order(rec):
    """The Ratio button's order: the opposite side, the same two prices, each now the other's job."""
    return {**rec, "side": "SELL" if rec["side"] == "BUY" else "BUY", "stop_pct": rec["target_pct"], "target_pct": rec["stop_pct"],
            "stop": rec["target"], "target": rec["stop"]}


def _list_time(data):
    made = datetime.fromisoformat(data["generated"]) if data.get("generated") else None
    return made.replace(tzinfo=broker.IST) if made and made.tzinfo is None else made


def paper_done(placed, rec, made):
    """This recommendation's paper order: on its own side, or the other way round since the list was made."""
    other = placed.get((rec["code"], reversed_order(rec)["side"]))
    return placed.get((rec["code"], rec["side"])) or (other if other and made and other.created_at >= made else None)


def real_done(real, acc, rec):
    """This recommendation's real order in this account: on its own side, or the other way round."""
    other = real.get((acc, rec["code"], reversed_order(rec)["side"]))
    return real.get((acc, rec["code"], rec["side"])) or (other if other and other.rec_id == rec["id"] else None)


def placed_today(account):
    """{(code, side): order} for today's Claude entries in this book."""
    start, end = svc._day_bounds_db(svc.today_ist())
    qs = (PaperOrder.objects.filter(account=account, reason=REASON, mode=svc.LIVE, created_at__gte=start, created_at__lt=end)
          .select_related("company").order_by("created_at"))
    return {(o.company.code, o.side): o for o in qs}


def _indices(code):
    """[{name, group}] of the NSE indices the stock is in (niftyindices.com lists, read once a day); [] if unknown."""
    from market.index_membership import indices_for

    try:
        return [{"name": i["name"], "group": i["group"]} for i in indices_for(code)["indices"]]
    except Exception:                                            # the list still works without the tags
        return []


def _state(account, path=None, board=claude_board):
    data = load_orders(path)
    try:
        claude_board.archive(data)                               # lists made before the history existed
    except Exception:
        pass
    placed = placed_today(account)
    real = broker.placed_today(svc.today_ist())
    nse, refused = surveillance.nse_lists(), surveillance.refused_recently()
    made = _list_time(data)
    source = claude_pnl.source_of(data)                          # the page this list belongs to: its own past lists count
    try:
        record = claude_record.records(source)
    except Exception:                                            # the list still works without its track record
        record = {}
    data["record_page"] = claude_pnl.page_name(source)
    for o in data["orders"]:
        o["record"] = record.get(o["code"])
        o["indices"] = _indices(o["code"])
        o["caution"] = surveillance.caution(o["code"], nse, refused)
        hit = paper_done(placed, o, made)
        o["placed"] = None if not hit else {
            "order_id": hit.pk, "price": float(hit.price), "quantity": hit.quantity, "side": hit.side,
            "time": svc.to_ist(hit.created_at).isoformat()}
        o["broker"] = {}
        for acc in angel.ACCOUNTS:
            bo = real_done(real, acc, o)
            o["broker"][acc] = broker.serialize(bo) if bo else None
    data["accounts"] = [{"key": k, "name": v, "missing": angel.config(k)[1]} for k, v in angel.ACCOUNTS.items()]
    data["live_trading"] = angel.live_enabled()
    data["max_order_value"] = angel.max_order_value()
    data["today"] = svc.today_ist().isoformat()
    data["is_today"] = data["session"] == data["today"]
    data["balance"] = float(account.balance)
    data["refresh"] = board.progress()
    return data


HISTORY_RANGES = {"week": ("Week", 7), "15d": ("15 Days", 15), "month": ("Month", 30), "3m": ("3 Months", 91), "year": ("Year", 365)}
_OLD_DAYS = {1: "week", 7: "week", 30: "month", 90: "3m", 365: "year"}       # links made before ?range=


def _day(text):
    try:
        return date.fromisoformat(text or "")
    except ValueError:
        return None


def _history_range(get, today):
    """(range key, start, end) from ?range=week|15d|month|3m|year|custom (&from=&to=); the end is never after today."""
    rng = get.get("range")
    if rng not in HISTORY_RANGES and rng != "custom":
        try:
            rng = _OLD_DAYS.get(int(get.get("days") or 0), "year")
        except ValueError:
            rng = "year"
    end = min(_day(get.get("to")) or today, today)
    if rng == "custom":
        start = _day(get.get("from")) or end - timedelta(days=29)
        start, end = min(start, end), max(start, end)
        start = max(start, end - timedelta(days=730))                # two years at most
    else:
        start = end - timedelta(days=HISTORY_RANGES[rng][1] - 1)
    return rng, start, end


def _history_csv(rows, start, end, source, category=""):
    import csv
    from django.http import HttpResponse

    resp = HttpResponse(content_type="text/csv; charset=utf-8")
    resp["Content-Disposition"] = f'attachment; filename="claude_orders_pnl_{start}_{end}_{source}{"_" + category if category else ""}.csv"'
    resp.write("﻿")                                         # Excel reads the rupee sign as UTF-8
    w = csv.writer(resp)
    w.writerow(["Day", "List made", "Source", "Type", "Stock / option", "Name", "Side", "Conviction", "Stop %", "Target %",
                "Status", "Qty", "Entry", "Exit", "Exit by", "Put in", "Realised P&L", "Realised %", "Charges", "Net P&L", "Net %"])
    for t in rows:
        w.writerow([t["day"].isoformat(), t["made"].strftime("%H:%M"), claude_pnl.SOURCES.get(t["source"], "Other"),
                    "Option, 1 lot" if t.get("kind") == "option" else "Stock",
                    t["symbol"], t["name"], t["side"], t["conviction"] or "", t["stop_pct"], t["target_pct"], t["status"],
                    t["qty"] or "", t["entry"] or "", t["exit"] or "", t["how"] or "",
                    *((t["invested"], t["gross"], t["gross_pct"], t["charges"], t["net"], t["net_pct"]) if t["status"] == "done"
                      else ("",) * 6)])
    return resp


def _history_xlsx(rows, start, end, source, category, scenario):
    from django.http import HttpResponse

    from . import claude_history_xlsx, claude_whatif

    claude_whatif.details(rows)                                  # the entry and exit times, best and worst moves
    data = claude_history_xlsx.build(
        rows, start=start, end=end, source_label=claude_pnl.SOURCES.get(source, "All"),
        category_label=claude_pnl.CATEGORIES[category], scenario=scenario.chips(), capital=claude_pnl.CAPITAL,
        sources={k: v for k, v in claude_pnl.SOURCES.items() if k != "all"})
    resp = HttpResponse(data, content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    name = f"claude_orders_pnl_{start}_{end}_{source}{'_' + category if category else ''}{'_whatif' if scenario.active else ''}"
    resp["Content-Disposition"] = f'attachment; filename="{name}.xlsx"'
    return resp


def _compare(base, now):
    """The what-if against the recommendations as made: [(label, as made, what-if, kind)] for the page."""
    def exits(g):
        return {x["label"]: x["trades"] for x in g["exit"]}

    b, n = base["total"], now["total"]
    be, ne = exits(base["groups"]), exits(now["groups"])
    rows = [("Orders", b["trades"], n["trades"], "n"), ("Net P&L", b["net"], n["net"], "inr"),
            ("Net %", b["net_pct"], n["net_pct"], "pct"), ("Win rate", b["win_rate"], n["win_rate"], "rate"),
            ("Target hits", be.get("Target", 0), ne.get("Target", 0), "n"),
            ("Stop loss hits", be.get("Stop loss", 0), ne.get("Stop loss", 0), "n"),
            ("15:20 exits", be.get("15:20 square-off", 0), ne.get("15:20 square-off", 0), "n")]
    return [{"label": label, "a": a, "b": x, "kind": kind,
             "d": round(x - a, 3) if a is not None and x is not None else None} for label, a, x, kind in rows]


def _pct_view(summary):
    """What the % view of the history page adds: each day's bar (its net % against the biggest day's), the stocks and
    options by their net %, and the best and worst day by %."""
    def bars(items):
        top = max((abs(x["net_pct"]) for x in items), default=0)
        for x in items:
            x["bar"] = max(2, round(100 * abs(x["net_pct"]) / top)) if top and x["net_pct"] else 0
        return items

    scored = [(d, v) for d, v in summary["days"].items() if v["trades"] and v["net_pct"] is not None]
    bars([v for _, v in scored])
    scored = [(d, v["net_pct"]) for d, v in scored]
    return {"stocks": bars(sorted(({**s} for s in summary["stocks"] if s["net_pct"] is not None), key=lambda s: -s["net_pct"])),
            "best": max(scored, key=lambda x: x[1], default=None), "worst": min(scored, key=lambda x: x[1], default=None)}


@require_GET
@ensure_csrf_cookie
def history(request):
    """The P&L calendar of the Claude Orders recommendations (claude_pnl.py) and the saved lists of one day."""
    from urllib.parse import urlencode

    from . import claude_option_record, claude_options, claude_whatif
    from .agents import option_orders                            # not at the top: its views import this module
    get, today = request.GET, svc.today_ist()
    rng, start, end = _history_range(get, today)
    source = get.get("source") if get.get("source") in claude_pnl.SOURCES else "all"
    category = get.get("category") if get.get("category") in ("stocks", "options") else ""
    scenario, scenario_errors = claude_whatif.Scenario.from_query(get)     # a what-if: worked out here, never saved
    rows = claude_pnl.trades(start, end, source, category=category, window=scenario.window)
    base = None
    if scenario.active:                                          # the recommendations as made, to compare with
        base_rows = claude_pnl.trades(start, end, source, category=category) if scenario.window else rows
        base = {"total": claude_pnl.summarise(base_rows)["total"], "groups": claude_pnl.groups(base_rows)}
        claude_whatif.apply(rows, scenario)
    if get.get("format") == "csv":
        return _history_csv(rows, start, end, source, category)
    if get.get("format") == "xlsx":
        return _history_xlsx(rows, start, end, source, category, scenario)
    summary = claude_pnl.summarise(rows)
    groups = claude_pnl.groups(rows)
    past = claude_pnl.picks(rows)                                # {stock: what its finished picks did}, for the counts beside it
    for t in rows:
        t["past"] = past.get(claude_pnl.pick_key(t["kind"], t["underlying"] if t["kind"] == "option" else t["code"]))

    lists_qs = ClaudeOrderList.objects.filter(session__gte=start, session__lte=end)
    if category == "options":
        lists_qs = lists_qs.filter(payload__category="options")    # (stock lists have no "category" key: picked below)
    day = _day(get.get("day"))
    if not day or not start <= day <= end:                       # the latest day with results, else the latest with orders
        day = max((d for d, v in summary["days"].items() if v["trades"]), default=None) or max(summary["days"], default=None)
        day = day or lists_qs.order_by("-session").values_list("session", flat=True).first()

    lists = []
    if day:
        by_id = {t["id"]: t for t in rows if t["day"] == day}
        scored = claude_record.load()
        opt_scored = claude_option_record.load()
        day_rows = [row for row in lists_qs.filter(session=day) if claude_pnl.wanted(row.payload, source)
                    and not (category == "stocks" and row.payload.get("category") == "options")]
        ids = [o.get("id") for row in day_rows if row.payload.get("category") == "options" for o in row.payload.get("orders") or []]
        paper = {**option_orders.placed(ids), **claude_options.placed(ids)}     # each finds only its own trades' orders
        for row in day_rows:
            opt = row.payload.get("category") == "options"
            kind = "option" if opt else "stock"
            orders = [{**o, "paper": paper.get(o.get("id")), "trade": by_id.get(o.get("id")),
                       "past": past.get(claude_pnl.pick_key(kind, (o.get("contract") or {}).get("symbol") if opt else o.get("code"))),
                       "replay": (opt_scored if opt else scored).get(o.get("id"))} for o in row.payload.get("orders") or []]
            lists.append({"row": row, "orders": orders, "counts": row.payload.get("counts") or {},
                          "checked": row.payload.get("checked"), "options": opt,
                          "source": claude_pnl.SOURCES.get(claude_pnl.source_of(row.payload), "Other"),
                          "placed": sum(1 for o in orders if o["paper"]) if opt else 0})

    what_if = scenario.query()                                   # kept by every link and filter of the page
    plain = {"range": rng, "source": source, **({"category": category} if category else {})}
    keep_plain = {**plain, **({"from": start.isoformat()} if rng == "custom" else {}), "to": end.isoformat()}
    keep = {**keep_plain, **what_if}
    span = (end - start).days + 1

    def link(**kw):
        return "?" + urlencode({k: v for k, v in {**keep, **kw}.items() if v is not None})

    day_trades = [t for t in rows if t["day"] == day] if day else []
    claude_whatif.details(day_trades)                            # entry / exit times and best / worst moves of the day

    prev_end, next_end = start - timedelta(days=1), min(end + timedelta(days=span), today)
    custom = rng == "custom"
    return render(request, "paper_trading/claude_orders_history.html", {
        "range": rng, "start": start, "end": end, "today": today, "source": source, "category": category,
        "sources": claude_pnl.SOURCES, "source_page": claude_pnl.PAGES.get(source), "capital": claude_pnl.CAPITAL,
        "ranges": [(k, label, "?" + urlencode({**plain, **what_if, "range": k}), k == rng) for k, (label, _) in HISTORY_RANGES.items()],
        "prev_url": link(to=prev_end.isoformat(), **({"from": (start - timedelta(days=span)).isoformat()} if custom else {})),
        "next_url": link(to=next_end.isoformat(), **({"from": (next_end - timedelta(days=span - 1)).isoformat()} if custom else {}))
        if end < today else None,
        "day_link": link(day=""), "csv_url": link(format="csv"), "xlsx_url": link(format="xlsx"), "keep": keep,
        "keep_plain": {**keep_plain, **({"day": day.isoformat()} if day else {})}, "what_if": what_if,
        "wq": "&" + urlencode(what_if) if what_if else "",
        "scenario": scenario, "scenario_errors": scenario_errors,
        "reset_url": "?" + urlencode({**keep_plain, **({"day": day.isoformat()} if day else {})}) + "#whatif",
        "compare": _compare(base, {"total": summary["total"], "groups": groups}) if base else None, "groups": groups,
        "category_links": [(c, label, link(category=c or None, day=day.isoformat() if day else None))
                           for c, label in claude_pnl.CATEGORIES.items()],
        "category_label": claude_pnl.CATEGORIES[category],
        "summary": summary, "total": summary["total"], "pv": _pct_view(summary),
        "calendar": claude_pnl.calendar(start, end, summary["days"], today, day),
        "day": day, "day_summary": summary["days"].get(day) if day else None,
        "day_trades": day_trades, "lists": lists,
        "scoring": claude_record._running.locked()})


@require_http_methods(["GET", "POST"])
def history_score(request):
    """Score now on the history page: POST replays the finished recommendations not scored yet (claude_record, in the
    background); GET says whether that is still running."""
    started = claude_record.start_update() if request.method == "POST" else False
    return JsonResponse({"started": started, "running": claude_record._running.locked()})


@require_GET
@ensure_csrf_cookie
def page(request):
    return render(request, "paper_trading/claude_orders.html", {"state": _state(svc.get_account(BOOK))})


@require_GET
def state(request):
    return JsonResponse(_state(svc.get_account(BOOK)))


@require_GET
def wallets(request):
    """Funds of each Angel One account (cached 30 s - the page polls this) and the paper wallet."""
    out = {"paper": {"configured": True, "available": float(svc.get_account(BOOK).balance), "error": None}}
    for acc in angel.ACCOUNTS:
        out[acc] = angel.funds(acc, use_cache=request.GET.get("fresh") != "1")
        out[acc]["route"] = netroute.describe(acc)            # which connection / public IP Angel One sees
    return JsonResponse(out)


def _refused_on(account, ip):
    """The last day Angel One refused an order because of this IP, or None."""
    row = BrokerOrder.objects.filter(account=account, message__contains=f"{ip} is not a registered").order_by("-created_at").first()
    return row.session.isoformat() if row else None


@require_POST
def connect_ip(request):
    """The Connect IP button: each account's connection, public IP and a fresh Angel One login."""
    out = {}
    for acc in angel.ACCOUNTS:
        out[acc] = angel.connect(acc)
        ip = out[acc]["route"].get("public_ip")
        out[acc]["refused_on"] = _refused_on(acc, ip) if ip else None
    return JsonResponse({"accounts": out})


@require_POST
def totp(request):
    """The 6-digit code button: Vivek's and Sethu's current Angel One TOTP codes (no network call - instant)."""
    resp = JsonResponse({"accounts": angel.totp_codes()})
    resp["Cache-Control"] = "no-store"
    return resp


@require_POST
def exit_trades(request):
    """Exit one real Angel One trade now: {"id": <trade>}."""
    try:
        body = json.loads(request.body or b"{}")
    except ValueError:
        body = {}
    try:
        bo = broker.exit_trade(int(body.get("id")))
    except (broker.BrokerError, TypeError, ValueError) as exc:
        return _error(str(exc))
    angel._funds.pop(bo.account, None)
    return JsonResponse({"ok": bo.status == "closed", "results": [{**broker.serialize(bo), "error": None}]})


@require_POST
def refresh(request):
    started = claude_board.start_refresh(ORDERS_FILE)
    return JsonResponse({"started": started, "refresh": claude_board.progress()}, status=202 if started else 409)


def _given(body, key, default):
    v = body.get(key)
    return default if v in (None, "") else v


def _error(msg, status=400, code=None):
    return JsonResponse({"error": msg, **({"code": code} if code else {})}, status=status)


@require_POST
def place(request):
    return place_from(request, load_orders())


def place_from(request, data):
    try:
        body = json.loads(request.body or b"{}")
    except ValueError:
        body = {}
    rec = next((o for o in data["orders"] if o.get("id") == body.get("id")), None)
    if rec is None:
        return _error("Unknown recommendation.", 404)
    if data["session"] != svc.today_ist().isoformat():
        return _error(f"These recommendations are from {data['session']}. Only today's can be placed - press Refresh "
                      "for a fresh list.")
    if body.get("ratio"):
        rec = reversed_order(rec)
    acc = str(body.get("account") or "paper").lower()
    if acc in angel.ACCOUNTS:
        done = real_done(broker.placed_today(svc.today_ist()), acc, rec)
        if done:
            return _error(f"Already placed today on {broker.name(acc)}: {done.side} {done.quantity} {rec['code']} ({done.status}).",
                          409, "already_placed")
        try:
            bo = broker.place(acc, rec_id=rec["id"], code=rec["code"], side=rec["side"], quantity=body.get("quantity"),
                              stop_pct=_given(body, "stop_pct", rec["stop_pct"]),
                              target_pct=_given(body, "target_pct", rec["target_pct"]),
                              guard=(rec["stop"], rec["target"]), consent=bool(body.get("consent")))
        except broker.BrokerError as exc:
            return _error(str(exc), 409 if exc.code else 400, exc.code)
        angel._funds.pop(acc, None)                              # the wallet changed
        return JsonResponse({"ok": bo.status not in ("rejected", "error"), "broker": broker.serialize(bo)})
    if acc != "paper":
        return _error("Unknown account.")
    company = Company.objects.filter(code=rec["code"]).first()
    if company is None:
        return _error(f"{rec['code']} is not in the company list.", 404)
    try:
        quantity = svc.parse_quantity(body.get("quantity"))
        account = svc.get_account(BOOK)
        with svc.ORDER_LOCK:                                     # check + place as one step (double clicks, two tabs)
            done = paper_done(placed_today(account), rec, _list_time(data))
            if done:
                return _error(f"Already placed today: {done.side} {done.quantity} {rec['code']} @ ₹{done.price:.2f}.",
                              409, "already_placed")
            price, market_time = svc.resolve_live_execution(company)
            try:
                sl_pct = Decimal(str(_given(body, "stop_pct", rec["stop_pct"])))
                tp_pct = Decimal(str(_given(body, "target_pct", rec["target_pct"])))
            except ArithmeticError:
                return _error("Stop loss and target must be percentages.")
            if not (broker.MIN_PCT <= sl_pct <= broker.MAX_PCT and broker.MIN_PCT <= tp_pct <= broker.MAX_PCT):
                return _error(f"Stop loss and target must be between {broker.MIN_PCT}% and {broker.MAX_PCT}%.")
            p, stop, target = float(price), rec["stop"], rec["target"]
            if rec["side"] == "BUY" and p <= stop or rec["side"] == "SELL" and p >= stop:
                return _error(f"The price (₹{p:.2f}) has already passed the stop loss (₹{stop:.2f}) since the "
                              "recommendation - skip this one.", 409, "missed")
            if rec["side"] == "BUY" and p >= target or rec["side"] == "SELL" and p <= target:
                return _error(f"The price (₹{p:.2f}) has already reached the target (₹{target:.2f}) since the "
                              "recommendation - the move is gone.", 409, "missed")
            order, position, account = svc.execute_order(
                account=account, company=company, side=rec["side"], quantity=quantity, price=price,
                mode=svc.LIVE, replay_date=None, market_time=market_time, product=svc.INTRADAY,
                levels={"sl_percent": sl_pct, "target_percent": tp_pct},
                reason=REASON,
            )
    except svc.TradeError as exc:
        return _error(str(exc))
    order.company = company
    position.company = company
    return JsonResponse({"ok": True, "order": svc.serialize_order(order), "position": svc.serialize_position(position),
                         "balance": float(account.balance)})
