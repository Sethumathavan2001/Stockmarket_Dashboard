"""Learning: the analysts' weights, the Trade Journal, the Performance Reviewer and the Weight Optimizer.

  weights          {regime: {analyst: 0-1}} in logs/agents/weights.json; every change is kept in its history
  journal          one entry per debated stock per run, logs/agents/journal/<day>.json
  review_day()     after the close: each journal entry is replayed on that day's 5-minute candles - how the stock
                   moved from the run to 15:20, how the order (if any) ended in R, and how often each agent's
                   direction matched the move; logs/agents/reviews/<day>.json
  suggest()        new weights per analyst and regime from the last review_days of reviews, at most
                   max_weight_step from the current weight - saved as suggestions for you to approve on the page;
                   nothing changes until you do
"""
import json
import logging
import threading
import uuid
from datetime import date, datetime, time

from prediction.market_time import IST

from . import config

log = logging.getLogger(__name__)
_lock = threading.Lock()
REVIEW_AFTER = time(15, 35)                           # the day's last candles are in


def _read(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return default


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------- weights
def load_weights():
    """{regime: {analyst: weight}} with the defaults filled in."""
    table = (_read(config.WEIGHTS_FILE, {}) or {}).get("weights") or {}
    return {r: {a: float((table.get(r) or {}).get(a, config.DEFAULT_WEIGHT.get(a, 1.0))) for a in config.ANALYSTS}
            for r in config.REGIMES}


def weight_history():
    return (_read(config.WEIGHTS_FILE, {}) or {}).get("history") or []


def _save_weights(weights, history):
    _write(config.WEIGHTS_FILE, {"weights": weights, "history": history[-500:]})


# ---------------------------------------------------------------- the journal
def setup_type(stock, decision):
    reg = stock.get("regime") or {}
    if decision not in ("BUY", "SELL"):
        return f"no trade ({reg.get('regime', 'unknown regime')})"
    strat = reg.get("recommended_strategy") or "discretionary"
    side = "long" if decision == "BUY" else "short"
    pa = ((stock.get("analysts") or {}).get("price_action") or {}).get("breakouts") or []
    lead = next((x for x in pa if x["status"] in ("confirmed", "at risk")
                 and (x["kind"].startswith("breakout") == (decision == "BUY"))), None)
    return f"{strat} {side}" + (f" - {lead['kind']} the {lead['level']}" if lead else "")


def journal_entry(run, stock):
    """Trade Journal Agent: {setup_type, summary, invalidation, tags} plus what the reviewer needs later."""
    final = stock.get("final") or {}
    judge = stock.get("judge") or {}
    decision = final.get("decision") or "NO_TRADE"
    reg = (stock.get("regime") or {}).get("regime")
    plan = stock.get("plan") or {}
    order = stock.get("order")
    if not order and stock.get("index_rec"):                  # an index idea is replayed on the index level
        r = stock["index_rec"]
        order = {"stop_pct": r["stop_pct"], "target_pct": r["target_pct"], "risk_qty": r["lots"]}
    if not order and stock.get("option_rec") and decision in ("BUY", "SELL"):     # a NIFTY options view, the same way
        r = stock["option_rec"]
        order = {"stop_pct": r["stop_pct"], "target_pct": r["target_pct"], "risk_qty": r.get("lots")}
    summary = judge.get("summary") or final.get("reason") or ""
    if final.get("vetoed_by"):
        summary = f"{summary} Vetoed by {config.NAMES.get(final['vetoed_by'], final['vetoed_by'])}: {final.get('reason')}".strip()
    if decision in ("BUY", "SELL"):
        invalidation = plan.get("invalidation") or "The stop loss."
    else:
        w = stock.get("weighted") or {}
        invalidation = (f"A clear {('rise' if (w.get('score') or 0) < 0 else 'fall')} with the analysts turning "
                        f"{'BULLISH' if (w.get('score') or 0) < 0 else 'BEARISH'} would have made it a trade.")
    tags = [t for t in (reg, decision, stock.get("sector"), final.get("vetoed_by") and f"veto:{final['vetoed_by']}",
                        f"judge:{judge.get('decision')}" if judge else None,
                        (stock.get("weighted") or {}).get("direction"),
                        "options" if run.get("mode") == "options" else None) if t]
    return {
        "run_id": run["id"], "time": run["started"], "code": stock["code"], "name": stock.get("name"),
        "sector": stock.get("sector"), "price": stock.get("price"), "regime": reg,
        "setup_type": setup_type(stock, decision), "decision": decision, "confidence": judge.get("confidence"),
        "summary": summary, "invalidation": invalidation, "tags": tags,
        "signals": {k: {"direction": v.get("direction"), "score": v.get("score"), "confidence": v.get("confidence")}
                    for k, v in (stock.get("analysts") or {}).items()},
        "weighted": (stock.get("weighted") or {}).get("score"),
        "judge": {"decision": judge.get("decision"), "confidence": judge.get("confidence")} if judge else None,
        "debate": {"bull": (stock.get("bull") or {}).get("conviction"), "bear": (stock.get("bear") or {}).get("conviction"),
                   "stronger": (stock.get("devil") or {}).get("stronger_side"),
                   "survives": (stock.get("devil") or {}).get("does_case_survive")},
        "order": {"side": decision, "stop_pct": order["stop_pct"], "target_pct": order["target_pct"],
                  "qty": order.get("risk_qty")} if order else None,
        "outcome": None,
    }


def journal_path(day):
    return config.JOURNAL_DIR / f"{day.isoformat()}.json"


def load_journal(day):
    return _read(journal_path(day), [])


def add_journal(day, entries):
    """Save this run's entries (an earlier copy of the same run is replaced)."""
    with _lock:
        runs = {e["run_id"] for e in entries}
        old = [e for e in load_journal(day) if e.get("run_id") not in runs]
        _write(journal_path(day), old + entries)


# ---------------------------------------------------------------- Performance Reviewer (end of day)
def closed(day, at=None):
    """True when `at` (default now) is after the day's session and its last candles."""
    return (at or datetime.now(IST)) >= datetime.combine(day, REVIEW_AFTER, tzinfo=IST)


def reviewed(day):
    """True when the day has a review made after its close (one made during the day covers only a part of it)."""
    made = (load_review(day) or {}).get("made")
    return bool(made) and closed(day, datetime.fromisoformat(made))


def days_to_review(now=None, c=None):
    """The finished days with journal entries and no review yet, oldest first - also the ones the server was off for."""
    now, c = now or datetime.now(IST), c or config.cfg()
    files = sorted(config.JOURNAL_DIR.glob("*.json")) if config.JOURNAL_DIR.exists() else []
    days = [date.fromisoformat(f.stem) for f in files[-c["review_days"]:]]
    return [d for d in days if closed(d, now) and not reviewed(d) and load_journal(d)]


def _bars(code, day):
    """[(start IST, o, h, l, c)] of one day: Angel One's candles for a stock (kept on disk once the day is over), the
    index's for an index."""
    if code.endswith(".IDX"):
        from prediction import indices
        a = indices.find(code)
        df = indices.recent(a) if a else None
        if df is None or df.empty:
            return []
        df = df[df["timestamp"].dt.date == day]
        return [(t.to_pydatetime(), float(o), float(h), float(lo), float(c))
                for t, o, h, lo, c in zip(df["timestamp"], df["open"], df["high"], df["low"], df["close"])]
    from paper_trading import claude_record
    if not closed(day):                                       # a review during the day: don't keep half a day's candles
        return claude_record.day_candles(code, day)
    return claude_record.saved_candles(code, day)


def review_day(day, bars=_bars):
    """Score the day's journal on its candles. Returns the review (also saved), or None without entries or candles."""
    from paper_trading import claude_record

    entries = load_journal(day)
    if not entries:
        return None
    cache = {}
    for e in entries:
        if e["code"] not in cache:
            try:
                cache[e["code"]] = bars(e["code"], day)
            except Exception as exc:                            # noqa: BLE001 - that stock stays unscored
                log.warning("agents review: no candles for %s on %s: %s", e["code"], day, exc)
                cache[e["code"]] = []
        made = datetime.fromisoformat(e["time"])
        after = claude_record.after(cache[e["code"]], made)
        if not after:
            e["outcome"] = None
            continue
        move = (after[-1][4] / after[0][1] - 1) * 100
        actual = "UP" if move > 0.05 else "DOWN" if move < -0.05 else "FLAT"
        trade = None
        if e.get("order"):
            res = claude_record.outcome(e["order"]["side"], after, e["order"]["stop_pct"], e["order"]["target_pct"])
            if res:
                trade = {**res, "r": round(res["pct"] / e["order"]["stop_pct"], 2) if e["order"]["stop_pct"] else None}
        e["outcome"] = {"entry": round(after[0][1], 2), "exit": round(after[-1][4], 2), "move_pct": round(move, 3),
                        "actual": actual, "trade": trade}
    with _lock:
        _write(journal_path(day), entries)
    scored = [e for e in entries if e.get("outcome")]
    if not scored:                                            # no candles could be read: not reviewed, tried again later
        return None
    trades = [e for e in scored if e["outcome"].get("trade")]
    rs = [e["outcome"]["trade"]["r"] for e in trades if e["outcome"]["trade"].get("r") is not None]
    wins = sum(1 for e in trades if e["outcome"]["trade"]["result"] == "profit")
    setups = {}
    for e in trades:
        if e["outcome"]["trade"].get("r") is not None:
            setups.setdefault(e["setup_type"], []).append(e["outcome"]["trade"]["r"])
    avg = {k: sum(v) / len(v) for k, v in setups.items()}
    acc = {}
    for e in scored:
        actual = e["outcome"]["actual"]
        if actual == "FLAT":
            continue
        calls = {k: v.get("direction") for k, v in (e.get("signals") or {}).items()}
        j = (e.get("judge") or {}).get("decision")
        if j in ("BUY", "SELL"):
            calls["judge"] = "BULLISH" if j == "BUY" else "BEARISH"
        for agent, d in calls.items():
            if d not in ("BULLISH", "BEARISH"):
                continue
            hit = (d == "BULLISH") == (actual == "UP")
            for reg in (e.get("regime") or "UNKNOWN", "ALL"):
                row = acc.setdefault((agent, reg), {"agent": agent, "regime": reg, "signals": 0, "matches": 0})
                row["signals"] += 1
                row["matches"] += int(hit)
    per_agent = sorted(({**r, "accuracy": round(r["matches"] / r["signals"], 3)} for r in acc.values()),
                       key=lambda r: (r["regime"] != "ALL", r["agent"], r["regime"]))
    overall = [r for r in per_agent if r["regime"] == "ALL"]
    lessons = []
    if trades:
        lessons.append(f"{len(trades)} order(s): {wins} won ({wins / len(trades):.0%}), average {sum(rs) / len(rs):+.2f}R."
                       if rs else f"{len(trades)} order(s), none could be replayed.")
    else:
        lessons.append("No orders today - only the analysts' directions were scored.")
    if overall:
        best = max(overall, key=lambda r: (r["accuracy"], r["signals"]))
        worst = min(overall, key=lambda r: (r["accuracy"], -r["signals"]))
        lessons.append(f"Best read: {config.NAMES.get(best['agent'], best['agent'])} matched {best['matches']} of "
                       f"{best['signals']} ({best['accuracy']:.0%}).")
        if worst is not best:
            lessons.append(f"Weakest read: {config.NAMES.get(worst['agent'], worst['agent'])} matched {worst['matches']} "
                           f"of {worst['signals']} ({worst['accuracy']:.0%}).")
    if avg:
        b_ = max(avg, key=avg.get)
        w_ = min(avg, key=avg.get)
        lessons.append(f"Best setup: {b_} ({avg[b_]:+.2f}R)." + (f" Worst: {w_} ({avg[w_]:+.2f}R)." if w_ != b_ else ""))
    review = {
        "date": day.isoformat(), "made": datetime.now(IST).isoformat(timespec="seconds"),
        "daily_stats": {"entries": len(entries), "scored": len(scored), "trades": len(trades), "wins": wins,
                        "win_rate": round(wins / len(trades), 3) if trades else None,
                        "avg_r": round(sum(rs) / len(rs), 2) if rs else None,
                        "best_setup": max(avg, key=avg.get) if avg else None,
                        "worst_setup": min(avg, key=avg.get) if avg else None},
        "per_agent_accuracy": per_agent, "lessons": lessons,
    }
    _write(config.REVIEWS_DIR / f"{day.isoformat()}.json", review)
    return review


def load_review(day):
    return _read(config.REVIEWS_DIR / f"{day.isoformat()}.json", None)


def latest_review():
    files = sorted(config.REVIEWS_DIR.glob("*.json")) if config.REVIEWS_DIR.exists() else []
    return _read(files[-1], None) if files else None


# ---------------------------------------------------------------- Weight Optimizer (end of day)
def suggest(today=None, c=None):
    """Suggested weights from the last review_days of reviews - saved as pending suggestions, never applied here."""
    c = c or config.cfg()
    today = today or datetime.now(IST).date()
    files = sorted(config.REVIEWS_DIR.glob("*.json")) if config.REVIEWS_DIR.exists() else []
    files = [f for f in files if f.stem <= today.isoformat()][-c["review_days"]:]
    agg = {}
    for f in files:
        for r in (_read(f, {}) or {}).get("per_agent_accuracy") or []:
            if r["agent"] not in config.ANALYSTS or r["regime"] not in config.REGIMES:
                continue
            a = agg.setdefault((r["agent"], r["regime"]), [0, 0])
            a[0] += r["signals"]
            a[1] += r["matches"]
    weights = load_weights()
    out = []
    step = c["max_weight_step"]
    for (agent, regime), (n, m) in sorted(agg.items()):
        if n < c["min_signals"]:
            continue
        acc = m / n
        old = weights[regime][agent]
        new = round(max(0.0, min(1.0, old + max(-step, min(step, acc - 0.5)))), 2)
        if abs(new - old) < 0.02:
            continue
        out.append({"id": uuid.uuid4().hex[:10], "agent_id": agent, "regime": regime, "old_weight": old, "new_weight": new,
                    "reason": f"Matched the move {m} of {n} times ({acc:.0%}) in {regime} over the last {len(files)} "
                              f"reviewed day(s).", "status": "pending"})
    data = {"date": today.isoformat(), "days": len(files), "suggested_weights": out}
    with _lock:
        _write(config.SUGGESTIONS_FILE, data)
    return data


def load_suggestions():
    return _read(config.SUGGESTIONS_FILE, {"date": None, "days": 0, "suggested_weights": []})


def decide_suggestions(ids, approve, now=None, c=None):
    """Approve (apply) or reject pending suggestions. A weight never moves more than max_weight_step in one day."""
    c = c or config.cfg()
    now = now or datetime.now(IST)
    today = now.date().isoformat()
    with _lock:
        data = load_suggestions()
        weights = load_weights()
        history = weight_history()
        moved = {}
        for h in history:
            if str(h.get("time", "")).startswith(today):
                k = (h["regime"], h["agent"])
                moved[k] = moved.get(k, 0) + abs(h["new"] - h["old"])
        done = []
        for s in data["suggested_weights"]:
            if s["id"] not in ids or s["status"] != "pending":
                continue
            if not approve:
                s["status"] = "rejected"
                done.append(s)
                continue
            k = (s["regime"], s["agent_id"])
            room = round(c["max_weight_step"] - moved.get(k, 0), 4)
            if room <= 0:
                s["status"], s["note"] = "blocked", f"Already moved {c['max_weight_step']} today."
                done.append(s)
                continue
            cur = weights[s["regime"]][s["agent_id"]]
            new = round(cur + max(-room, min(room, s["new_weight"] - cur)), 2)
            weights[s["regime"]][s["agent_id"]] = new
            moved[k] = moved.get(k, 0) + abs(new - cur)
            history.append({"time": now.isoformat(timespec="seconds"), "regime": s["regime"], "agent": s["agent_id"],
                            "old": cur, "new": new, "reason": s["reason"], "suggestion": s["id"]})
            s["status"], s["applied"] = "approved", new
            done.append(s)
        _save_weights(weights, history)
        _write(config.SUGGESTIONS_FILE, data)
    return done


def review_and_suggest(day=None):
    """The end-of-day job: review the day, then suggest weights."""
    day = day or datetime.now(IST).date()
    rev = review_day(day if isinstance(day, date) else date.fromisoformat(day))
    sug = suggest(day if isinstance(day, date) else date.fromisoformat(day)) if rev else load_suggestions()
    return rev, sug
