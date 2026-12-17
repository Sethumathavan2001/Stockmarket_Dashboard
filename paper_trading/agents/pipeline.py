"""One run of Claude Agent Orders, and the page's background job.

  analyse()   code agents on the Live page's best-ranked stocks -> a run record (status "analysed")
  finish()    the Claude agents' answers -> planner, risk manager, exposure -> orders published -> journal
              (status "decided")
Runs are kept in logs/agents/runs/<day>/<id>.json; the latest one also in logs/agents/latest.json. The NIFTY options
runs (option_orders.py, mode "options") are kept apart, in logs/agents/options/.
"""
import copy
import json
import logging
import threading
from datetime import datetime, timedelta

from django.db import close_old_connections

from ai_prediction import agent
from prediction.market_time import IST, get_market_status

from . import analysts, config, data, gates, learning, missed, risk, watch
from . import claude as cl
from . import components as cp
from . import indexes as ix
from . import indicators as ind
from . import regime as rg

log = logging.getLogger(__name__)
_lock = threading.Lock()
_job = {"running": False, "kind": None, "started": None, "stage": None, "steps": [], "error": None, "cost_usd": 0,
        "run_id": None}
MAX_RUN_AGE = timedelta(minutes=30)                   # the Claude agents only decide on a fresh analysis
REVIEW_RETRY = timedelta(minutes=30)                  # a day whose candles couldn't be read is tried again after this
_review_tried = {}                                    # day -> when its review was last tried


def _stage(text):
    with _lock:
        _job["stage"] = text
        _job["steps"].append({"t": datetime.now(IST).strftime("%H:%M:%S"), "kind": "stage", "who": "Pipeline", "text": text})
        del _job["steps"][:-200]


# ---------------------------------------------------------------- storage
def _store(mode=None):
    """(runs folder, latest file): the stock runs, or the NIFTY options runs."""
    if mode == "options":
        return config.OPTIONS_RUNS_DIR, config.OPTIONS_LATEST_FILE
    return config.RUNS_DIR, config.LATEST_FILE


def run_path(run_id, mode=None):
    d = run_id[:8]
    return _store(mode)[0] / f"{d[:4]}-{d[4:6]}-{d[6:]}" / f"{run_id}.json"


def save_run(run):
    text = json.dumps(run, indent=1, ensure_ascii=False, default=str)
    mode = run.get("mode")
    paths = [run_path(run["id"], mode), _store(mode)[1]]
    if mode == "options" and run["status"] == "decided":      # its recommendations stand until the next decision
        paths.append(config.OPTIONS_DECIDED_FILE)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)


def read_run(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


def load_run(run_id=None, mode=None):
    return read_run(run_path(run_id, mode) if run_id else _store(mode)[1])


# ---------------------------------------------------------------- 1. analyse (code)
def _analyse_stock(b, mk, now, shared, weights, c):
    q, d = b.get("quote") or {}, b.get("depth") or {}
    kind = b.get("kind", "stock")
    df = b.get("candles")
    if df is not None and not df.empty and df["timestamp"].dt.date.iloc[-1] != now.date():
        b = {**b, "candles": df.iloc[0:0]}                    # old candles only: the candle agents stay silent
        b["missing"] = b["missing"] + ["no 5-minute candles today"]
    timing = gates.timing(now, mk["events"], b["code"], c)
    sanity = ix.sanity(b, now, c) if kind == "index" else gates.sanity(b, now, c)
    reg = rg.classify(b, mk)
    reports = analysts.run_all(b, mk, now, shared)
    w = analysts.weighted(reports, reg["regime"], weights)
    df = b.get("candles")
    atr15 = ind.last(ind.atr(ind.resample_15m(df))) if df is not None and len(df) > 30 else None
    debated = timing["allowed"] and sanity["allowed"]
    final = None
    if not debated:
        who = "timing" if not timing["allowed"] else "sanity"
        final = {"decision": "NO_TRADE", "side": None, "vetoed_by": who,
                 "reason": timing["reason"] if who == "timing" else " ".join(sanity["issues"])}
    return {"code": b["code"], "kind": kind, "symbol": b.get("symbol"), "name": b["name"], "sector": b["sector"],
            "why": b["why"], "price": q.get("ltp") or d.get("ltp"), "change_pct": q.get("change_pct"), "vwap": q.get("vwap"),
            "missing": b["missing"], "gates": {"timing": timing, "sanity": sanity}, "regime": reg, "analysts": reports,
            "weighted": w, "atr_15m": round(atr15, 2) if atr15 else None, "debated": debated, "final": final}


def _board2_picks(today, limit):
    """Claude Orders 2.0's own list of today (its codes, best first), to add to the Live page's candidates."""
    from paper_trading import claude_orders, claude_orders2

    if limit <= 0:
        return []
    lst = claude_orders.load_orders(claude_orders2.ORDERS_FILE)
    if lst.get("session") != today.isoformat():
        return []
    return [o["code"] for o in lst["orders"]][:limit]


def analyse(count=None, codes=None, now=None, stage=_stage, indices=None, stocks=True, mode=None):
    """Run the code agents on the stocks and the indices (stocks=False: the indices only). Returns the saved run
    record; mode "options" saves it with the NIFTY options runs."""
    from ai_prediction import tools
    from paper_trading.claude_debate import Day

    c = config.cfg()
    count = int(count or c["candidates"])
    now = (now or datetime.now(IST)).replace(microsecond=0)
    stage("Reading the Live page and the market")
    day = Day()
    mk = data.market(day, now)
    shared = {"macro": analysts.macro(mk, now), "global": cp.global_markets(mk, now)}
    weights = learning.load_weights()
    extra, lists = [], []
    if not stocks:
        pool = []
    elif codes:
        pool = []
        for x in codes:
            try:
                pool.append(tools.find_company(x).code)
            except tools.ToolError as exc:
                raise ValueError(str(exc)) from None
    else:
        lists = data.live_lists(day, c)
        pool = data.rank(lists)[:max(count * 2, count + 4)]
        extra = [x for x in data._try(mk["missing"], "Claude Orders 2.0 list", lambda: _board2_picks(now.date(), c["extra_from_board2"]), [])
                 if x not in pool[:count]]
        pool = [x for x in pool if x not in extra] + extra
    depth = {}
    if pool:
        stage(f"Reading market depth for {len(pool)} stocks")
        depth = data._try(mk["missing"], "market depth (Angel One)", lambda: data.depth_many(pool), {}) or {}
    stocks, skipped = [], []
    for code in pool:
        if not codes and code not in extra and sum(1 for s in stocks if s["code"] not in extra) >= count:
            continue
        stage(f"{code}: reading its data (quote, candles, history, Stock Behaviour, models, patterns, options, news)")
        b = data.stock(day, code, now, depth, mk.get("deals"))
        if code in extra:
            b["why"] = b["why"] + ["picked by Claude Orders 2.0 today"]
        price = (b.get("quote") or {}).get("ltp") or ((b.get("depth") or {}).get("ltp"))
        if not codes and (not price or price < c["min_price"]):
            skipped.append({"code": code, "reason": f"price {price} under Rs {c['min_price']:g}" if price else "no price"})
            continue
        stage(f"{code}: gatekeepers, regime and {len(config.ANALYSTS)} analysts")
        stocks.append(_analyse_stock(b, mk, now, shared, weights, c))
    for key in (c["indices"] if indices is None else indices):
        stage(f"{key}: reading the index and its option chain")
        try:
            b = ix.bundle(key, now)
        except Exception as exc:                                  # noqa: BLE001 - the stocks go on without it
            skipped.append({"code": key + ix.SUFFIX, "reason": f"index unreadable: {exc}"})
            continue
        stocks.append(_analyse_stock(b, mk, now, shared, weights, c))
    macro = shared["macro"]
    bd = mk.get("backdrop") or {}
    run = {
        # an options run's id is marked, so it never shares an id (and a journal slot) with a stock run of the same second
        "id": now.strftime("%Y%m%d-%H%M%S") + ("-opt" if mode == "options" else ""), "mode": mode or "stocks",
        "started": now.isoformat(), "status": "analysed", "finished": None,
        "market": {"summary": mk.get("summary"), "nifty": mk.get("nifty"), "breadth": bd.get("breadth"),
                   "global": bd.get("global_markets"), "session": bd.get("session"), "fiidii": mk.get("fiidii"),
                   "participant_oi": mk.get("participant_oi"), "events": mk.get("events"), "missing": mk.get("missing"),
                   "timing": gates.timing(now, mk["events"], None, c), "status": get_market_status(now)},
        "macro": macro, "global": shared["global"], "stocks": stocks, "skipped": skipped, "config": c, "claude": None,
        "orders": 0, "index_recs": [],
        "live_lists": [{"key": x["key"], "name": x["name"], "stocks": len(x["codes"]), "near": x["near"],
                        "checked": [s["code"] for s in stocks if s["code"] in x["codes"]]} for x in lists],
    }
    save_run(run)
    n_ix = sum(1 for s in stocks if s.get("kind") == "index")
    stage(f"Analysed {len(stocks) - n_ix} stocks and {n_ix} indices - {sum(s['debated'] for s in stocks)} passed the gatekeepers")
    return run


# ---------------------------------------------------------------- 3. finish (code)
def conviction(confidence):
    return "Higher" if confidence >= 80 else "Medium" if confidence >= 65 else "Low"


def judge_gate(s, j, c):
    """The Judge's decision after its two rules: under min_confidence and against a HIGH event risk it is NO_TRADE.
    Returns (decision, vetoed_by, reason)."""
    decision = j["decision"]
    if decision != "NO_TRADE" and j["confidence"] < c["min_confidence"]:
        return "NO_TRADE", "judge", f"Confidence {j['confidence']} is below {c['min_confidence']}."
    risk_level = ((s.get("analysts") or {}).get("news") or {}).get("event_risk")
    if decision != "NO_TRADE" and risk_level == "HIGH":
        return "NO_TRADE", "news", "HIGH event risk - never traded against."
    return decision, None, None


def _reasons(s, plan, rk):
    j, w, reg = s["judge"], s.get("weighted") or {}, s.get("regime") or {}
    names = lambda ids: ", ".join(config.NAMES.get(i, i).replace(" Agent", "") for i in ids) or "none"
    out = [{"signal": "Judge", "detail": f"{j['decision']} at {j['confidence']}% confidence. {j['summary']}"},
           {"signal": "Regime", "detail": f"{reg.get('regime')} (strength {reg.get('strength')}) - {reg.get('recommended_strategy')}."},
           {"signal": "Analysts", "detail": f"Weighted score {w.get('score', 0):+.0f}. Agreeing: {names(j.get('agents_agreeing') or [])}. "
                                            f"Disagreeing: {names(j.get('agents_disagreeing') or [])}."}]
    for f in (j.get("deciding_factors") or [])[:1]:
        out.append({"signal": "Deciding factor", "detail": f})
    out.append({"signal": "Plan", "detail": f"Stop {plan['stop_loss']} ({plan['stop_basis']}); target 1 {plan['target_1']}, "
                                           f"target 2 {plan['target_2']}; R:R 1:{plan['risk_reward']:g}. {plan['trailing_rule']} "
                                           f"Invalid on: {plan['invalidation']}"})
    out.append({"signal": "Risk", "detail": f"{rk['position_size_qty']} shares = Rs {rk['risk_amount']:,.0f} at risk "
                                           f"(limit Rs {rk['risk_limit']:,.0f}, {config.cfg()['risk_per_trade_pct']:g}% of "
                                           f"Rs {rk['capital']:,.0f}) - Paper Trading 2."})
    return out


def _live_price(code, fallback):
    from ai_prediction import tools
    try:
        return tools.get_live_quote(code).get("ltp") or fallback
    except Exception:                                          # noqa: BLE001 - the analysis price stands in
        return fallback


def _publish(run, orders, now):
    """Validate against live prices (claude_chat's checks) and replace the agents' order list. Returns (count, errors)."""
    from paper_trading import claude_board, claude_chat

    summary = (f"{config.SOURCE}: run {run['id']} - {len(orders)} order(s) from {sum(s['debated'] for s in run['stocks'])} "
               f"debated stocks, after the planner, risk manager and exposure checks.")
    built, errors = claude_chat._orders_from({"mode": "replace", "summary": summary,
                                              "orders": [{k: o[k] for k in ("company_code", "side", "conviction",
                                                                             "stop_loss", "target", "reasons")} for o in orders]})
    if errors:
        return 0, errors, []
    extra = {o["company_code"]: o for o in orders}
    for o in built:
        x = extra[o["code"]]
        o["id"] = f"agents-{now:%Y%m%d-%H%M%S}-{o['code'].removesuffix('.NS')}-{o['side']}"
        o["risk_qty"] = x["risk_qty"]
        o["plan"] = x["plan"]
        o["run_id"] = run["id"]
    payload = {"generated": now.isoformat(), "session": now.date().isoformat(), "source": config.SOURCE,
               "source_url": "/claude-orders-agents/", "method": summary, "checked": None, "run_id": run["id"],
               "counts": {"BUY": sum(o["side"] == "BUY" for o in built), "SELL": sum(o["side"] == "SELL" for o in built)},
               "orders": built}
    config.ORDERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = config.ORDERS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(config.ORDERS_FILE)
    try:
        claude_board.archive(payload)                         # the Claude Orders history and track record
    except Exception:                                          # noqa: BLE001 - the page archives it on its next load
        log.exception("agents: list not archived")
    return len(built), [], built


def _index_rec(s, decision, j, entry, c, opt_acct, contract_fn):
    """An index BUY / SELL -> plan on the index level -> the at-the-money option -> lots. (decision, vetoed, reason)."""
    c_ix = {**c, "min_stop_pct": c["index_min_stop_pct"], "max_stop_pct": c["index_max_stop_pct"]}
    s["plan"] = plan = risk.plan(decision, float(entry), s, c_ix)
    if not plan["valid"]:
        return "NO_TRADE", "planner", plan["reject_reason"]
    try:
        con = contract_fn(s["symbol"], decision, float(entry))
    except Exception as exc:                                   # noqa: BLE001 - no option price, no idea
        return "NO_TRADE", "planner", f"No option to trade it with: {exc}"
    capital, cash = opt_acct
    s["risk"] = rk = ix.size(plan, con, capital, cash, c)
    if not rk["approved"]:
        return "NO_TRADE", "risk", rk["veto_reason"]
    s["index_rec"] = {
        "code": s["code"], "symbol": s["symbol"], "name": s.get("name"), "side": decision, "view": "up" if decision == "BUY" else "down",
        "conviction": conviction(j["confidence"]), "confidence": j["confidence"], "level": plan["entry"],
        "stop": plan["stop_loss"], "target_1": plan["target_1"], "target_2": plan["target_2"], "stop_pct": plan["stop_pct"],
        "target_pct": plan.get("target_pct"), "contract": con, "lots": rk["lots"], "premium_outlay": rk["premium_outlay"],
        "risk_amount": rk["risk_amount"], "summary": j["summary"], "invalidation": plan["invalidation"],
        "trailing_rule": plan["trailing_rule"], "product": "MIS",       # intraday only: the order ticket opens on MIS
        "options_url": f"/options/?symbol={s['symbol']}&product=MIS"}
    return decision, None, None


def _index_price(s):
    """The index's latest level (Angel One's 5-minute candles), or the analysis level."""
    try:
        df = ix._candles(ix.asset(s["symbol"]))
        return float(df["close"].iloc[-1])
    except Exception:                                          # noqa: BLE001 - the analysis level stands in
        return s.get("price")


def _options_account():
    try:
        return ix.options_capital()
    except Exception:                                          # noqa: BLE001 - the index ideas are then not sized
        log.exception("agents: the wallet of the option orders is unreadable")
        return 0.0, 0.0


def finish(run, answers, by, cost=None, publish=True, save=True, now=None, acct=None, price=_live_price, opt_acct=None,
           contract_fn=None, index_price=_index_price):
    """The Claude agents' answers -> vetoes, plans, sizes -> the order list (when publish) -> the journal.
    Indices become option ideas on the run (index_recs), not orders on the Claude Orders list."""
    c = config.cfg()
    now = (now or datetime.now(IST)).replace(microsecond=0)
    acct = acct or risk.account_state()
    approved, orders, index_recs = [], [], []
    for s in run["stocks"]:
        if not s.get("debated"):
            continue
        code = s["code"]
        s["bull"], s["bear"] = answers["bull"][code], answers["bear"][code]
        s["devil"], s["judge"] = answers["devil"][code], answers["judge"][code]
        j = s["judge"]
        s["plan"] = s["risk"] = s["exposure"] = s["order"] = s["index_rec"] = None
        decision, vetoed, reason = judge_gate(s, j, c)
        if s.get("kind") == "index":
            if decision != "NO_TRADE":
                if opt_acct is None:
                    opt_acct = _options_account()
                decision, vetoed, reason = _index_rec(s, decision, j, index_price(s), c, opt_acct, contract_fn or ix.contract)
                if s.get("index_rec"):
                    index_recs.append(s["index_rec"])
            s["final"] = {"decision": decision, "side": decision if decision != "NO_TRADE" else None, "vetoed_by": vetoed,
                          "reason": reason or j["summary"]}
            continue
        if decision != "NO_TRADE":
            entry = price(code, s.get("price"))
            s["plan"] = plan = risk.plan(decision, float(entry), s, c)
            if not plan["valid"]:
                decision, vetoed, reason = "NO_TRADE", "planner", plan["reject_reason"]
        if decision != "NO_TRADE":
            s["risk"] = rk = risk.risk_check(plan, acct, approved, c)
            if not rk["approved"]:
                decision, vetoed, reason = "NO_TRADE", "risk", rk["veto_reason"]
        if decision != "NO_TRADE":
            value = rk["position_size_qty"] * plan["entry"]
            s["exposure"] = ex = risk.exposure_check(code, s.get("sector"), decision, value, acct, approved, c)
            if not ex["approved"]:
                decision, vetoed, reason = "NO_TRADE", "exposure", ex["veto_reason"]
        if decision != "NO_TRADE":
            approved.append({"code": code, "sector": s.get("sector") or "", "dir": "LONG" if decision == "BUY" else "SHORT",
                             "value": value})
            orders.append({"company_code": code, "side": decision, "conviction": conviction(j["confidence"]),
                           "stop_loss": plan["stop_loss"], "target": plan["target_1"], "reasons": _reasons(s, plan, rk),
                           "risk_qty": rk["position_size_qty"],
                           "plan": {k: plan[k] for k in ("target_2", "risk_reward", "trailing_rule", "invalidation", "stop_basis")}})
        s["final"] = {"decision": decision, "side": decision if decision != "NO_TRADE" else None, "vetoed_by": vetoed,
                      "reason": reason or j["summary"]}
    count, errors = 0, []
    if publish and orders:
        count, errors, built = _publish(run, orders, now)
        by_code = {o["code"]: o for o in built}
        for s in run["stocks"]:
            o = by_code.get(s["code"])
            if o:
                s["order"] = {"id": o["id"], "price_at": o["price_at"], "stop": o["stop"], "target": o["target"],
                              "stop_pct": o["stop_pct"], "target_pct": o["target_pct"], "risk_qty": o["risk_qty"],
                              "conviction": o["conviction"]}
    elif orders:                                              # dry run: what would be ordered
        for o in orders:
            s = next(x for x in run["stocks"] if x["code"] == o["company_code"])
            s["order"] = {"id": None, "price_at": s["plan"]["entry"], "stop": o["stop_loss"], "target": o["target"],
                          "stop_pct": s["plan"]["stop_pct"], "target_pct": s["plan"].get("target_pct"),
                          "risk_qty": o["risk_qty"], "conviction": o["conviction"]}
    run["account"] = acct
    run["index_recs"] = index_recs
    run["claude"] = {"by": by, "cost_usd": cost, "at": now.isoformat()}
    run["status"], run["finished"] = "decided", now.isoformat()
    run["orders"], run["publish_errors"] = count, errors
    run["would_order"] = len(orders)
    if save:
        learning.add_journal(datetime.fromisoformat(run["started"]).date(),
                             [learning.journal_entry(run, s) for s in run["stocks"] if s.get("debated")])
        save_run(run)
        try:
            missed.record(run)                                 # the near misses, for the Missed Orders page
        except Exception:                                      # noqa: BLE001 - read again from the run file after the close
            log.exception("agents: near misses not saved")
    return run


# ---------------------------------------------------------------- the chat path (manage.py agent_orders)
def debated_codes(run):
    return [s["code"] for s in run["stocks"] if s.get("debated")]


def decide_from(answers_json, run_id=None, dry_run=False, now=None):
    """Check a chat-written answers file against the run and finish it. Returns (run, errors)."""
    run = load_run(run_id)
    if run is None:
        return None, ["No analysed run - run `python manage.py agent_orders analyse` first."]
    codes = debated_codes(run)
    if not codes:
        return None, ["No stock of this run passed the gatekeepers - nothing to decide."]
    answers, errors = cl.accept_all(answers_json, codes)
    if errors:
        return None, errors
    target = copy.deepcopy(run) if dry_run else run
    return finish(target, answers, by="Claude Code chat", publish=not dry_run, save=not dry_run, now=now), []


# ---------------------------------------------------------------- the page's background job
def start(kind, **kw):
    with _lock:
        if _job["running"]:
            return False
        _job.update(running=True, kind=kind, started=datetime.now(IST).isoformat(timespec="seconds"), stage=None,
                    steps=[], error=None, cost_usd=0, run_id=None)
    threading.Thread(target=_work, args=(kind, kw), daemon=True, name="claude-agents").start()
    return True


def _work(kind, kw):
    try:
        if kind in ("analyse", "all"):
            run = analyse(count=kw.get("count"), codes=kw.get("codes"))
            with _lock:
                _job["run_id"] = run["id"]
            if kind == "all":
                _decide_api(run)
        elif kind == "decide":
            _decide_api(load_run())
        elif kind == "review":
            _stage("Reviewing today's journal and suggesting weights")
            learning.review_and_suggest()
            _stage("Review done")
    except Exception as exc:                                   # noqa: BLE001 - shown on the page
        log.exception("Claude Agent Orders: %s failed", kind)
        with _lock:
            _job["error"] = f"{type(exc).__name__}: {exc}" if not isinstance(exc, agent.AgentError) else str(exc)
    finally:
        with _lock:
            _job["running"] = False
            _job["stage"] = None
        close_old_connections()


def _decide_api(run):
    if run is None or run.get("status") != "analysed":
        raise agent.AgentError("Run the analysts first - there is no fresh analysis to decide on.")
    if datetime.now(IST) - datetime.fromisoformat(run["started"]) > MAX_RUN_AGE:
        raise agent.AgentError("The analysis is more than 30 minutes old - run the analysts again.")
    if not agent.has_credentials():
        raise agent.AgentError("No ANTHROPIC_API_KEY in .env - run /agent-orders in Claude Code instead.")
    if not debated_codes(run):
        _stage("No stock passed the gatekeepers - nothing for the Claude agents to decide.")
        return
    answers, cost = cl.run_api(run, _job, _lock, _stage)
    with _lock:
        _job["cost_usd"] = cost
    _stage("Planning, sizing and checking exposure")
    finish(run, answers, by=agent.MODEL, cost=cost)
    _stage(f"Done - {run['orders']} order(s) published")


def maybe_review(now=None):
    """Review one finished day that has no review yet (called by the auto-refresh thread): today after 15:35, and any
    earlier day the server was off for. Returns the day reviewed, or None."""
    now = now or datetime.now(IST)
    for day in learning.days_to_review(now):
        if day in _review_tried and now - _review_tried[day] < REVIEW_RETRY:
            continue
        _review_tried[day] = now
        if learning.review_day(day) is None:
            continue
        learning.suggest(now.date())                          # from every review so far, whichever day was missing
        return day
    return None


def state():
    with _lock:
        job = {k: _job[k] for k in ("running", "kind", "started", "stage", "error", "cost_usd", "run_id")}
        job["steps"] = list(_job["steps"][-30:])
    return {"job": job, "run": load_run(), "events": data.load_events(), "weights": learning.load_weights(),
            "weight_history": learning.weight_history()[-15:], "suggestions": learning.load_suggestions(),
            "review": learning.latest_review(), "today": watch.today(), "config": config.cfg(), "registry": config.registry(),
            "has_key": agent.has_credentials(), "model": agent.MODEL, "market_status": get_market_status(),
            "regimes": config.REGIMES, "analysts": config.ANALYSTS}
