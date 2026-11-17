"""
Claude Chat Orders: the Claude Orders page with a list Claude builds on request in a chat.

The user writes what they want ("5 SELL picks from NIFTY BANK with 5x margin"); Claude (Messages API, streaming,
adaptive thinking) researches with this app's data tools, the Claude Orders lists, the stock universe and web search,
then calls publish_orders.  The published list is validated against live prices, saved to claude_orders_chat.json in
the same format as the other Claude Orders lists and placed through the same code (claude_orders.place_from) - into
Paper Trading 2 or the real Angel One accounts, each order confirmed on the page.

  GET  /claude-orders-chat/                        the page
  GET  /api/paper/claude-orders-chat/              the orders + what was placed today + the chat
  POST /api/paper/claude-orders-chat/place/        as /api/paper/claude-orders/place/
  POST /api/paper/claude-orders-chat/send/         {"message"}: start Claude's answer (background)
  POST /api/paper/claude-orders-chat/clear/        forget the conversation (the order list stays)

The conversation is kept in claude_chat.json (text only); each reply shows what it cost.
Credentials: ANTHROPIC_API_KEY, as for the AI Prediction page.
"""
import json
import logging
import threading
import traceback
import types
import uuid
from datetime import datetime
from pathlib import Path

from django.db import close_old_connections
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_POST

from ai_prediction import agent, tools
from prediction.market_time import IST, get_market_status

from . import broker, claude_orders
from . import services as svc

log = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
ORDERS_FILE = HERE / "claude_orders_chat.json"
CHAT_FILE = HERE / "claude_chat.json"
MAX_TURNS = 20                  # model round trips per reply
MAX_DATA_CALLS = 40
MAX_SEARCHES = 6
HISTORY = 16                    # earlier chat messages sent with each new one
MAX_ORDERS = 30
MAX_MESSAGE = 4000

_lock = threading.Lock()
_job = {"running": False, "id": None, "steps": [], "started": None, "error": None, "cost_usd": 0, "usage": {}}


# ==========================================================================
# prompt
# ==========================================================================
SYSTEM = """You are Claude inside the user's personal NSE (India) intraday dashboard, on its "Claude Chat Orders" page.
The user chats with you to get lists of intraday orders. A list you publish with publish_orders appears on the page
as order rows (Paper Trading 2 practice account and the user's two real Angel One accounts); the user then decides
which to place. Orders are INTRADAY market orders at the live price when placed, with your stop loss and target as
percentages from the fill, squared off at 15:20 IST.

How to work:
- Understand the request (side, count, index or sector, style). If it is a question, answer it; publish only when the
  user asks for orders / stocks / a list, or clearly wants the current list changed.
- Use this app's data. list_stocks gives the universe (by default only stocks with 5x intraday margin at Angel One -
  the user's accounts need that; say so if the user asks for others). get_claude_orders gives the latest lists of the
  app's own signal boards (Claude Orders 1.0 and 2.0), already scored from many signals - a strong starting point.
  screen_stocks ranks the database by daily metrics; get_live_quote, get_intraday_candles, get_candle_pattern_signals,
  get_ml_forecast and get_market_context check today's picture; web_search finds fresh news.
- Call independent tools together in one turn. Check today's price action (get_live_quote at least) of every stock
  before you publish it.
- Levels: the stop loss at a real level (VWAP, opening range, day high/low, previous-day levels) and usually 0.3-1.5%
  from the current price; target at least 1.5x the stop distance. A BUY needs stop < current price < target, a SELL
  target < current price < stop. Prices in INR.
- Be honest: short-term moves are close to coin flips after costs (~0.08% round trip). Prefer fewer, better-supported
  picks to a long weak list; say when the evidence is thin. Never promise profit.
- publish_orders replaces the list on the page (or adds to it with mode "add"). Use codes exactly as the tools return
  them (e.g. RELIANCE.NS). Give each order 2-5 short, specific reasons (numbers and levels).
- After publishing, reply in a few lines: what you published and why, the main risk. Plain text, short lines, no tables."""


def _now_line():
    now = datetime.now(IST)
    return f"[Now: {now:%A %d %B %Y, %H:%M} IST. NSE market: {get_market_status()}.]"


def _list_line():
    data = claude_orders.load_orders(ORDERS_FILE)
    if not data["orders"] or data["session"] != svc.today_ist().isoformat():
        return "[The page has no order list for today yet.]"
    rows = ", ".join(f"{o['side']} {o['code']}" for o in data["orders"])
    return f"[The page currently shows {len(data['orders'])} orders made {data['generated'][11:16]}: {rows}.]"


# ==========================================================================
# tools of this page
# ==========================================================================
def list_stocks(index=None, sector=None, five_x_only=True, limit=80):
    from market.index_membership import stocks_in
    from market.models import LEVERAGE_MIN, Company

    qs = Company.objects.exclude(sector="ETF")
    if five_x_only:
        qs = qs.filter(leverage__gte=LEVERAGE_MIN)
    if sector:
        qs = qs.filter(sector__iexact=sector.strip())
    note = None
    if index:
        got = stocks_in(index)
        if not got["known"]:
            raise tools.ToolError(got.get("reason") or f"No constituent list for {index}.")
        qs = qs.filter(code__in=[s["code"] for s in got["stocks"] if s["code"]])
        note = f"{got['count']} stocks in {got['name']}; {qs.count()} of them match the other filters."
    limit = max(5, min(int(limit or 80), 300))
    rows = [{"code": c.code, "name": c.name, "sector": c.sector, "industry": c.industry,
             "leverage": c.leverage} for c in qs.order_by("code")[:limit]]
    sectors = sorted({c for c in Company.objects.exclude(sector="").exclude(sector="ETF").values_list("sector", flat=True)})
    return {"matches": qs.count(), "returned": len(rows), "note": note, "stocks": rows, "all_sectors": sectors}


def get_claude_orders(version="2.0"):
    path = claude_orders.ORDERS_FILE if version == "1" else HERE / "claude_orders2.json"
    data = claude_orders.load_orders(path)
    return {
        "version": version, "session": data["session"], "made": data["generated"],
        "is_today": data["session"] == svc.today_ist().isoformat(), "method": data.get("method"),
        "counts": data.get("counts"),
        "orders": [{"code": o["code"], "side": o["side"], "conviction": o.get("conviction"), "price_at": o["price_at"],
                    "stop": o["stop"], "target": o["target"],
                    "reasons": "; ".join(f"{r['signal']}: {r['detail']}" for r in o.get("reasons", []))[:500]}
                   for o in data["orders"][:60]],
    }


LOCAL_TOOLS = {
    "list_stocks": (list_stocks, tools._tool(
        "list_stocks", "The stocks in this app the user can trade intraday: code, name, sector, industry and Angel One "
        "intraday leverage. Filter by an NSE index (e.g. NIFTY BANK, NIFTY 50, NIFTY IT, NIFTY MIDCAP SELECT) and / or a "
        "sector. By default only stocks with 5x intraday margin.",
        {"index": {"type": "string", "description": "NSE index name, e.g. NIFTY BANK."},
         "sector": {"type": "string", "description": "Sector, e.g. Financial Services, Technology."},
         "five_x_only": {"type": "boolean", "description": "Only stocks with 5x intraday margin (default true)."},
         "limit": {"type": "integer", "description": "Rows to return, 5-300 (default 80)."}})),
    "get_claude_orders": (get_claude_orders, tools._tool(
        "get_claude_orders", "The latest list of this app's own signal board: Claude Orders 2.0 (every page, all indices, "
        "global markets; default) or 1.0. Each order with side, conviction, levels and the signals behind it.",
        {"version": {"type": "string", "enum": ["2.0", "1"]}})),
}
LABELS = {**tools.TOOL_LABELS, "list_stocks": "Stock list", "get_claude_orders": "Claude Orders list"}

_REASON = {"type": "object", "additionalProperties": False, "required": ["signal", "detail"],
           "properties": {"signal": {"type": "string"}, "detail": {"type": "string"}}}
PUBLISH = tools._tool(
    "publish_orders", "Show an order list on the page for the user to place. Replaces the current list unless mode is "
    "\"add\". Prices are checked against the live price; a problem comes back as an error to fix.",
    {"mode": {"type": "string", "enum": ["replace", "add"]},
     "summary": {"type": "string", "description": "One or two sentences: what this list is and how it was chosen."},
     "orders": {"type": "array", "items": {
         "type": "object", "additionalProperties": False,
         "required": ["company_code", "side", "conviction", "stop_loss", "target", "reasons"],
         "properties": {
             "company_code": {"type": "string"},
             "side": {"type": "string", "enum": ["BUY", "SELL"]},
             "conviction": {"type": "string", "enum": ["Higher", "Medium", "Low"]},
             "stop_loss": {"type": "number", "description": "Stop-loss price in INR."},
             "target": {"type": "number", "description": "Target price in INR."},
             "reasons": {"type": "array", "items": _REASON}}}}},
    ["summary", "orders"])
PUBLISH_SCHEMA = PUBLISH["input_schema"]


def _orders_from(data):
    """Validate publish_orders input against live prices. Returns (orders, errors)."""
    errors = []
    tools._check(data, PUBLISH_SCHEMA, "", errors)
    if errors:
        return [], errors
    if not data["orders"]:
        return [], ["orders: give at least one order (or don't publish)"]
    if len(data["orders"]) > MAX_ORDERS:
        return [], [f"orders: at most {MAX_ORDERS}"]
    now = datetime.now(IST)
    out, seen = [], set()
    for i, o in enumerate(data["orders"]):
        try:
            c = tools.find_company(o["company_code"])
        except tools.ToolError as exc:
            errors.append(f"orders[{i}]: {exc}")
            continue
        if (c.code, o["side"]) in seen:
            errors.append(f"orders[{i}]: {c.code} {o['side']} is listed twice")
            continue
        seen.add((c.code, o["side"]))
        try:
            q = tools.get_live_quote(c.code)
        except Exception as exc:                             # noqa: BLE001 - reported back to Claude
            errors.append(f"orders[{i}] {c.code}: no live price ({exc})")
            continue
        p = q.get("ltp") or (q.get("previous_day") or {}).get("close")
        if not p:
            errors.append(f"orders[{i}] {c.code}: no price today or yesterday")
            continue
        sl, tp = o["stop_loss"], o["target"]
        if o["side"] == "BUY" and not sl < p < tp:
            errors.append(f"orders[{i}] {c.code}: a BUY needs stop_loss < price ({p}) < target")
            continue
        if o["side"] == "SELL" and not tp < p < sl:
            errors.append(f"orders[{i}] {c.code}: a SELL needs target < price ({p}) < stop_loss")
            continue
        sl_pct, tp_pct = abs(sl - p) / p * 100, abs(tp - p) / p * 100
        if not (float(broker.MIN_PCT) <= sl_pct <= 5 and float(broker.MIN_PCT) <= tp_pct <= 10):
            errors.append(f"orders[{i}] {c.code}: stop {sl_pct:.2f}% / target {tp_pct:.2f}% from {p} - keep the stop "
                          "0.05-5% and the target 0.05-10% away for intraday")
            continue
        if not o["reasons"]:
            errors.append(f"orders[{i}] {c.code}: give at least one reason")
            continue
        out.append({
            "id": f"chat-{now:%Y%m%d-%H%M%S}-{c.code.removesuffix('.NS')}-{o['side']}",
            "code": c.code, "name": c.name, "sector": c.sector, "side": o["side"], "product": "INTRADAY",
            "conviction": o["conviction"], "score": None, "price_at": round(float(p), 2),
            "price_time": now.replace(second=0, microsecond=0).isoformat(),
            "stop": round(float(sl), 2), "target": round(float(tp), 2),
            "stop_pct": round(sl_pct, 2), "target_pct": round(tp_pct, 2),
            "reasons": [{"signal": r["signal"][:60], "detail": r["detail"][:300]} for r in o["reasons"][:6]],
            "news": [], "square_off_by": "15:20",
        })
    return out, errors


def publish(data, source="Claude chat"):
    """Save a validated list to claude_orders_chat.json. Returns (count, errors)."""
    orders, errors = _orders_from(data)
    if errors:
        return 0, errors
    today = svc.today_ist().isoformat()
    old = claude_orders.load_orders(ORDERS_FILE)
    if data.get("mode") == "add" and old["session"] == today:
        new = {(o["code"], o["side"]) for o in orders}
        orders = [o for o in old["orders"] if (o["code"], o["side"]) not in new] + orders
    payload = {
        "generated": datetime.now(IST).replace(microsecond=0).isoformat(), "session": today,
        "source": source, "source_url": None, "method": data["summary"][:600], "checked": None,
        "counts": {"BUY": sum(o["side"] == "BUY" for o in orders), "SELL": sum(o["side"] == "SELL" for o in orders)},
        "orders": orders,
    }
    tmp = ORDERS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(ORDERS_FILE)
    return len(orders), []


# ==========================================================================
# the conversation
# ==========================================================================
def load_chat():
    try:
        data = json.loads(CHAT_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        data = {}
    data.setdefault("messages", [])
    return data


def _save_chat(data):
    tmp = CHAT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(CHAT_FILE)


def _add_message(role, text, **extra):
    with _lock:
        data = load_chat()
        data["messages"].append({"role": role, "text": text, "t": datetime.now(IST).isoformat(timespec="seconds"), **extra})
        _save_chat(data)


def chat_state():
    with _lock:
        job = {k: _job[k] for k in ("running", "started", "error", "cost_usd")}
        job["steps"] = [s for s in _job["steps"] if s["kind"] != "text"][-12:]
    return {"messages": load_chat()["messages"][-200:], "job": job, "model": agent.MODEL,
            "has_key": agent.has_credentials()}


def _api_messages(text):
    """Earlier messages (text only, alternating) + the new one with the time and the page's list."""
    past = [m for m in load_chat()["messages"] if m["role"] in ("user", "assistant")][-HISTORY:]
    msgs = []
    for m in past:
        if msgs and msgs[-1]["role"] == m["role"]:
            msgs[-1]["content"] += "\n\n" + m["text"]
        else:
            msgs.append({"role": m["role"], "content": m["text"]})
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    new = f"{_now_line()}\n{_list_line()}\n\n{text}"
    if msgs and msgs[-1]["role"] == "user":
        msgs[-1]["content"] += "\n\n" + new
    else:
        msgs.append({"role": "user", "content": new})
    return msgs


def start(text):
    """Start Claude's answer to `text` in the background. False when an answer is already being written."""
    with _lock:
        if _job["running"]:
            return False
        _job.update(running=True, id=uuid.uuid4().hex, steps=[], started=datetime.now(IST).isoformat(), error=None,
                    cost_usd=0, usage={})
    messages = _api_messages(text)                             # before the new message is stored
    _add_message("user", text)
    threading.Thread(target=_work, args=(messages,), name="claude-chat", daemon=True).start()
    return True


def clear():
    with _lock:
        if _job["running"]:
            return False
        _save_chat({"messages": []})
    return True


def _run_tool(run, b):
    if b.name in tools.DATA_TOOLS:
        run.data_calls += 1
        if run.data_calls > MAX_DATA_CALLS:
            return {"error": "Data-call budget for this reply is used up - publish or answer now."}, True
        return tools.run_data_tool(b.name, b.input)
    fn = LOCAL_TOOLS[b.name][0]
    args = b.input if isinstance(b.input, dict) else {}
    detail = ", ".join(f"{k}={v}" for k, v in args.items())
    run.step("tool", LABELS[b.name] + (f" ({detail})" if detail else ""))
    try:
        with tools.DATA_LOCK:
            return fn(**args), False
    except tools.ToolError as exc:
        return {"error": str(exc)}, True
    except TypeError as exc:
        return {"error": f"Bad arguments: {exc}"}, True


def converse(run, messages):
    """The tool loop. Returns (reply text, orders published)."""
    import anthropic

    client = agent._client()
    tool_defs = ([{"type": "web_search_20260209", "name": "web_search", "max_uses": MAX_SEARCHES,
                   "user_location": {"type": "approximate", "country": "IN", "timezone": "Asia/Kolkata"}}]
                 + [d for _, d in tools.DATA_TOOLS.values()] + [d for _, d in LOCAL_TOOLS.values()] + [PUBLISH])
    published, json_retries = 0, 0
    for _ in range(MAX_TURNS):
        try:
            with client.beta.messages.stream(
                model=agent.MODEL, max_tokens=32000, system=SYSTEM, tools=tool_defs, messages=messages,
                thinking={"type": "adaptive", "display": "summarized"},
                output_config={"effort": agent.EFFORT}, cache_control={"type": "ephemeral"},
                betas=[agent.FALLBACK_BETA], fallbacks="default",
            ) as stream:
                for event in stream:
                    if event.type == "content_block_stop":
                        agent._describe_block(run, event.content_block)
                response = stream.get_final_message()
            json_retries = 0
        except ValueError:                                     # an unreadable tool input: re-issue the turn
            json_retries += 1
            if json_retries > 2:
                raise agent.AgentError("Claude produced an unreadable tool call three times in a row.")
            continue
        except anthropic.AuthenticationError:
            raise agent.AgentError("The Anthropic API key was rejected. Check ANTHROPIC_API_KEY in the .env file.")
        except anthropic.RateLimitError:
            raise agent.AgentError("Anthropic rate limit reached - wait a minute and try again.")
        except anthropic.BadRequestError as exc:
            raise agent.AgentError(f"Request rejected by the API: {exc.message}")
        except anthropic.APIStatusError as exc:
            raise agent.AgentError(f"Anthropic API error {exc.status_code}: {exc.message}")
        except anthropic.APIConnectionError:
            raise agent.AgentError("Could not reach the Anthropic API - check the internet connection.")

        run.add_usage(response)
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "refusal":
            raise agent.AgentError("Claude declined this request.")
        if response.stop_reason == "pause_turn":
            continue
        if response.stop_reason == "max_tokens":
            raise agent.AgentError("The answer was cut off (output limit reached).")
        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if not tool_uses:
            text = "\n\n".join(b.text.strip() for b in response.content if b.type == "text" and b.text.strip())
            return text or ("Published the list above." if published else "(no answer)"), published

        results = []
        for b in tool_uses:
            if b.name == "publish_orders":
                n, errors = publish(b.input) if isinstance(b.input, dict) else (0, ["input must be a JSON object"])
                if errors:
                    run.step("info", "The list failed the checks, Claude is fixing it: " + "; ".join(errors[:3]))
                    results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                    "content": "Nothing was published. Fix these and call again:\n- " + "\n- ".join(errors[:20])})
                else:
                    published = n
                    run.step("publish", f"Published {n} orders to the page")
                    results.append({"type": "tool_result", "tool_use_id": b.id,
                                    "content": f"Published: the page now shows {n} orders. Reply to the user briefly."})
            elif b.name in tools.DATA_TOOLS or b.name in LOCAL_TOOLS:
                payload, err = _run_tool(run, b)
                if err:
                    run.step("error", f"{LABELS.get(b.name, b.name)}: {payload['error']}")
                results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": err,
                                "content": json.dumps(payload, default=str, separators=(",", ":"))})
            else:
                results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                "content": f"Unknown tool {b.name}."})
        messages.append({"role": "user", "content": results})
    raise agent.AgentError(f"No answer after {MAX_TURNS} rounds.")


def _work(messages):
    run = agent.Run(_job)
    try:
        if not agent.has_credentials():
            raise agent.AgentError("No Anthropic API key. Add ANTHROPIC_API_KEY=... to the .env file next to manage.py "
                                   "and restart the server.")
        run.step("info", f"Claude ({agent.MODEL}) is working on it...")
        text, published = converse(run, messages)
        _add_message("assistant", text, published=published, cost_usd=round(run.cost, 4))
    except agent.AgentError as exc:
        _job["error"] = str(exc)
        _add_message("error", str(exc), cost_usd=round(run.cost, 4))
    except Exception as exc:                                   # never leave the page waiting on a dead job
        log.error("Claude chat failed:\n%s", traceback.format_exc())
        _job["error"] = f"{type(exc).__name__}: {exc}"
        _add_message("error", _job["error"], cost_usd=round(run.cost, 4))
    finally:
        with _lock:
            _job.update(running=False, cost_usd=round(run.cost, 4))
        close_old_connections()


# ==========================================================================
# views
# ==========================================================================
_NO_REFRESH = types.SimpleNamespace(progress=lambda: {"running": False})


def _state():
    data = claude_orders._state(svc.get_account(claude_orders.BOOK), ORDERS_FILE, _NO_REFRESH)
    data["chat"] = chat_state()
    return data


@require_GET
@ensure_csrf_cookie
def page(request):
    return render(request, "paper_trading/claude_orders.html", {"state": _state(), "chat": True})


@require_GET
def state(request):
    return JsonResponse(_state())


@require_POST
def place(request):
    return claude_orders.place_from(request, claude_orders.load_orders(ORDERS_FILE))


@require_POST
def send(request):
    try:
        text = str(json.loads(request.body or b"{}").get("message") or "").strip()
    except ValueError:
        text = ""
    if not text:
        return JsonResponse({"error": "Write a message first."}, status=400)
    if len(text) > MAX_MESSAGE:
        return JsonResponse({"error": f"Keep the message under {MAX_MESSAGE} characters."}, status=400)
    if not start(text):
        return JsonResponse({"error": "Claude is still answering the last message."}, status=409)
    return JsonResponse({"started": True, "chat": chat_state()}, status=202)


@require_POST
def clear_chat(request):
    if not clear():
        return JsonResponse({"error": "Wait for Claude to finish first."}, status=409)
    return JsonResponse({"chat": chat_state()})
