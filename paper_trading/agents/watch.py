"""Today's runs at a glance and the Watch list: the ideas that came close to an order today, and what stopped each one.

A near miss is
  - a BUY / SELL of the Judge that the confidence rule, the planner, the Risk Manager or the Exposure agent stopped;
  - a NO_TRADE within watch_margin points of the Judge's minimum confidence, on the side the Devil's Advocate found stronger;
  - a stock the Sanity Checker left out only because too little of it was traded, with the analysts clearly on one side.
The newest decided run of the day that looked at a stock counts: a stock it ordered, or dropped, leaves the list.
They are not recommendations and can't be placed. missed.py keeps every one in the database, for the Missed Orders page.
"""
from datetime import datetime

from prediction.market_time import IST

from . import config

_cache = {}                                               # run file -> (its change time, what the day needs from it)


def near_miss(run, s, c):
    """The Watch list row of one stock or index of a decided run, or None when it was ordered or wasn't close."""
    final, judge, plan = s.get("final") or {}, s.get("judge") or {}, s.get("plan") or {}
    if final.get("decision") in ("BUY", "SELL"):
        return None
    level = None
    if not s.get("debated"):
        issues = ((s.get("gates") or {}).get("sanity") or {}).get("issues") or []
        side = {"BULLISH": "BUY", "BEARISH": "SELL"}.get((s.get("weighted") or {}).get("direction"))
        if final.get("vetoed_by") != "sanity" or not side or not all(x.startswith("Low liquidity") for x in issues):
            return None
    elif judge.get("decision") in ("BUY", "SELL"):
        side = judge["decision"]
        if final.get("vetoed_by") == "planner" and plan and not plan.get("valid") and plan.get("target_2") is None:
            level = plan.get("target_1")                  # the level in the way (a plan rejected for it has no target 2)
    else:
        side = {"BULL": "BUY", "BEAR": "SELL"}.get((s.get("devil") or {}).get("stronger_side"))
        if not side or (judge.get("confidence") or 0) < c["min_confidence"] - c["watch_margin"]:
            return None
    return {"code": s["code"], "name": s.get("name"), "kind": s.get("kind") or "stock", "side": side,
            "price": plan.get("entry") or s.get("price"), "judge": judge.get("decision"),
            "confidence": judge.get("confidence"), "level": level, "stop": plan.get("stop_loss"),
            "target": plan.get("target_1") if plan.get("valid") else None,
            "stopped_by": final.get("vetoed_by") or "judge", "reason": final.get("reason") or judge.get("summary") or "",
            "run_id": run["id"], "time": run.get("finished") or run["started"]}


def _read(path, c):
    """{"finished", "orders", "rows": {code: row or None}} of a decided run file, None for one still waiting."""
    from .pipeline import read_run

    key = (path.stat().st_mtime_ns, c["min_confidence"], c["watch_margin"])
    hit = _cache.get(path)
    if hit and hit[0] == key:
        return hit[1]
    run, out = read_run(path), None
    if run and run.get("status") == "decided":
        out = {"finished": run.get("finished"), "orders": run.get("orders") or 0,
               "rows": {s["code"]: near_miss(run, s, c) for s in run["stocks"]}}
    _cache[path] = (key, out)
    return out


def today(now=None):
    """{"date", "runs", "last", "last_orders", "orders", "watch": [rows]} of the day's decided stock runs."""
    c = config.cfg()
    day = (now or datetime.now(IST)).date().isoformat()
    folder = config.RUNS_DIR / day
    files = sorted(folder.glob("*.json")) if folder.exists() else []
    for old in [p for p in _cache if p not in files]:
        _cache.pop(old, None)
    runs = [r for r in (_read(f, c) for f in files) if r]
    rows = {}
    for r in runs:
        rows.update(r["rows"])
    watch = sorted((x for x in rows.values() if x),
                   key=lambda x: (x["judge"] not in ("BUY", "SELL"), -(x["confidence"] or 0), x["code"]))
    return {"date": day, "runs": len(runs), "last": runs[-1]["finished"] if runs else None,
            "last_orders": runs[-1]["orders"] if runs else 0, "orders": sum(r["orders"] for r in runs), "watch": watch}
