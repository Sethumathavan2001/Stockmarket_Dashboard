"""Claude Agent Orders: the page (the Claude Orders page with the agents' panel) and its API.

  GET  /claude-orders-agents/                          the page
  GET  /api/paper/claude-orders-agents/                orders (as every Claude Orders page) + "agents" (runs, job, ...)
  POST /api/paper/claude-orders-agents/place/          place one order (as /api/paper/claude-orders/place/)
  POST /api/paper/claude-orders-agents/run/            {"what": "analyse" | "all", "count": 1-12, "codes": "A,B"}
  POST /api/paper/claude-orders-agents/events/         {"events": [...]} - save the event calendar
  POST /api/paper/claude-orders-agents/weights/        {"action": "approve" | "reject", "ids": [...]}
  POST /api/paper/claude-orders-agents/review/         run the end-of-day review now
  GET  /claude-orders-agents/missed/                   the Missed Orders page: every near miss, day by day, and how it did
                                                       (?range=week|15d|month|3m|year|custom&from=&to=&side=&by=)
  POST /api/paper/claude-orders-agents/missed/score/   replay the finished ones now (GET: is that still running?)

Claude Agent Option Orders - the same agents on NIFTY options, shown on the Options tab of every Claude Orders page:
  GET  /api/paper/claude-orders-options/               the latest options run, its recommendations, the job
  POST /api/paper/claude-orders-options/run/           {"what": "analyse" | "all" | "decide"}
  POST /api/paper/claude-orders-options/place/         {"id": a recommended trade's or a sample's, "lots": n} - with
                                                       Paper Trading 2's wallet
"""
import json
import re
from datetime import timedelta
from urllib.parse import urlencode

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from ai_prediction import agent
from paper_trading import claude_chat, claude_orders
from paper_trading import services as svc

from . import config, data, learning, missed, option_orders, pipeline

COUNT_MIN, COUNT_MAX = 1, 12


def _state():
    out = claude_orders._state(svc.get_account(claude_orders.BOOK), config.ORDERS_FILE, claude_chat._NO_REFRESH)
    out["agents"] = pipeline.state()
    out["earlier"] = None
    if not out["is_today"] and out["orders"]:                 # an old list is not a recommendation: only named
        out["earlier"] = {"session": out["session"], "orders": [{"code": o["code"], "side": o["side"]} for o in out["orders"]]}
        out["orders"] = []
    return out


def _body(request):
    try:
        body = json.loads(request.body or b"{}")
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def _error(msg, status=400):
    return JsonResponse({"error": msg}, status=status)


@require_GET
@ensure_csrf_cookie
def page(request):
    return render(request, "paper_trading/claude_orders.html", {"state": _state(), "agents": True})


@require_GET
def state(request):
    return JsonResponse(_state())


@require_POST
def place(request):
    return claude_orders.place_from(request, claude_orders.load_orders(config.ORDERS_FILE))


@require_POST
def run(request):
    body = _body(request)
    if body is None:
        return _error("Send a JSON object.")
    what = str(body.get("what") or "analyse")
    if what not in ("analyse", "all", "decide"):
        return _error("what must be analyse, all or decide.")
    try:
        count = int(body.get("count") or config.cfg()["candidates"])
    except (TypeError, ValueError):
        return _error("count must be a number.")
    if not COUNT_MIN <= count <= COUNT_MAX:
        return _error(f"Choose {COUNT_MIN} to {COUNT_MAX} stocks.")
    codes = [c for c in re.split(r"[,\s]+", str(body.get("codes") or "").strip().upper()) if c][:COUNT_MAX]
    if what in ("all", "decide") and not agent.has_credentials():
        return _error("No ANTHROPIC_API_KEY in .env - the Claude agents can't run from the page. Run the analysts here, "
                      "then type /agent-orders in Claude Code.")
    if not pipeline.start(what, count=count, codes=codes or None):
        return _error("Agents are already running.", 409)
    return JsonResponse({"started": True, **_state()}, status=202)


@require_POST
def events(request):
    body = _body(request)
    if body is None or not isinstance(body.get("events"), list):
        return _error("Send {\"events\": [...]}.")
    if len(body["events"]) > 200:
        return _error("Keep the calendar under 200 events.")
    try:
        saved = data.save_events(body["events"])
    except ValueError as exc:
        return _error(str(exc))
    return JsonResponse({"events": saved})


@require_POST
def weights(request):
    body = _body(request)
    if body is None or body.get("action") not in ("approve", "reject") or not isinstance(body.get("ids"), list):
        return _error("Send {\"action\": \"approve\" | \"reject\", \"ids\": [...]}.")
    done = learning.decide_suggestions({str(i) for i in body["ids"]}, body["action"] == "approve")
    return JsonResponse({"done": done, "weights": learning.load_weights(), "suggestions": learning.load_suggestions()})


@require_POST
def review(request):
    if not pipeline.start("review"):
        return _error("Agents are already running.", 409)
    return JsonResponse({"started": True}, status=202)


# ---------------------------------------------------------------- Missed Orders
@require_GET
@ensure_csrf_cookie
def missed_orders(request):
    get, today = request.GET, svc.today_ist()
    rng, start, end = claude_orders._history_range(get if get.get("range") else {"range": "month", "to": get.get("to")}, today)
    side = get.get("side") if get.get("side") in ("BUY", "SELL") else ""
    by = get.get("by") if get.get("by") in config.NAMES else ""
    keep = {"range": rng, **({"from": start.isoformat()} if rng == "custom" else {}), "to": end.isoformat(), "side": side, "by": by}
    span, custom = (end - start).days + 1, rng == "custom"

    def link(**kw):
        return "?" + urlencode({k: v for k, v in {**keep, **kw}.items() if v})

    def at(last):                                              # the same length of time, ending on `last`
        return link(to=last.isoformat(), **({"from": (last - timedelta(days=span - 1)).isoformat()} if custom else {}))

    out = missed.history(start, end, side, by)
    return render(request, "paper_trading/missed_orders.html", {
        **out, "range": rng, "start": start, "end": end, "today": today, "side": side, "by": by,
        "by_name": config.NAMES.get(by), "closed_today": learning.closed(today),
        "ranges": [(label, link(range=k, to=None, **{"from": None}), k == rng)
                   for k, (label, _) in claude_orders.HISTORY_RANGES.items()],
        "sides": [(label, link(side=k), k == side) for k, label in (("", "Both"), ("BUY", "BUY"), ("SELL", "SELL"))],
        "agents": [{**a, "url": link(by=None if a["id"] == by else a["id"]), "on": a["id"] == by} for a in out["agents"]],
        "all_url": link(by=None), "prev_url": at(start - timedelta(days=1)),
        "next_url": at(min(end + timedelta(days=span), today)) if end < today else None,
        "unscored": missed.unscored().filter(day__gte=start, day__lte=end).count(), "scoring": missed.scoring(),
        "cfg": config.cfg()})


@require_http_methods(["GET", "POST"])
def missed_score(request):
    started = missed.start_score() if request.method == "POST" else False
    return JsonResponse({"started": started, "running": missed.scoring()})


# ---------------------------------------------------------------- NIFTY options (the Options tab)
@require_GET
def options_state(request):
    return JsonResponse(option_orders.state())


@require_POST
def options_run(request):
    body = _body(request)
    if body is None:
        return _error("Send a JSON object.")
    what = str(body.get("what") or "analyse")
    if what not in ("analyse", "all", "decide"):
        return _error("what must be analyse, all or decide.")
    if what in ("all", "decide") and not agent.has_credentials():
        return _error("No ANTHROPIC_API_KEY in .env - the Claude agents can't run from the page. Type /option-orders in "
                      "Claude Code instead: it runs the whole process and fills the Options tab.")
    if not option_orders.start(what):
        return _error("The NIFTY option agents are already running.", 409)
    return JsonResponse({"started": True, **option_orders.state()}, status=202)


@require_POST
def options_place(request):
    body = _body(request)
    if body is None or not body.get("id"):
        return _error("Send {\"id\": the recommendation's trade id, \"lots\": n}.")
    try:
        out = option_orders.place(str(body["id"]), lots=body.get("lots"))
    except option_orders.PlaceError as exc:
        return _error(str(exc))
    return JsonResponse({"ok": True, **out, "state": option_orders.state()})
