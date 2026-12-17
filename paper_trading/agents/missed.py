"""Missed orders: every near miss of Claude Agent Orders, kept day by day in the database (MissedOrder) with how it did.

The Watch list (watch.py) shows today's near misses and is worked out from the day's run files. This keeps them:

  record()       after each decided run: one row per day, stock and side. A row holds every run that had the idea on the
                 Watch list ("sightings"), the closest call among them, and how it ended the day: still on the list,
                 dropped by a later run, or ordered by one (then it wasn't missed, and the page leaves it out)
  score()        after the close: what the order would have done, replayed on the day's 5-minute candles as the Claude
                 Orders track record does (claude_record.py) - in at the open of the first candle after the idea was
                 FIRST on the list, out at its stop loss, its target or 15:20. Charges aren't included
  sync()         record() again from the saved run files: python manage.py missed_orders fills in the earlier days

Stop loss and target: the Entry/Exit Planner's, when it had made a plan by then; else its smallest stop (min_stop_pct, for
an index index_min_stop_pct). A target the planner did not give is min_rr times the stop, the least it accepts.
"""
import logging
import threading
import time as _time
from datetime import datetime, timedelta

from django.db import transaction
from django.db.models import Max

from prediction.market_time import IST

from . import config, learning, watch

log = logging.getLogger(__name__)

RETRY = timedelta(minutes=30)                 # a day whose candles couldn't be read is tried again after this
RETRY_DAYS = 7                                # ... by itself only this far back; "Score now" and the command try every day
_running = threading.Lock()
_tried = {"key": None, "at": None}


# ---------------------------------------------------------------- saving a run's near misses
def _levels(near, c):
    """(stop %, target %, the planner's?) the idea is replayed with."""
    price, stop, target = near.get("price"), near.get("stop"), near.get("target")
    floor = c["index_min_stop_pct"] if near.get("kind") == "index" else c["min_stop_pct"]
    planned = bool(price and stop and price != stop)
    stop_pct = abs(stop / price - 1) * 100 if planned else floor
    target_pct = abs(target / price - 1) * 100 if planned and target else stop_pct * c["min_rr"]
    return round(stop_pct, 3), round(target_pct, 3), planned


def _sighting(run, near, c):
    stop_pct, target_pct, planned = _levels(near, c)
    return {"run_id": run["id"], "time": near["time"], "price": near["price"], "judge": near["judge"],
            "confidence": near["confidence"], "stopped_by": near["stopped_by"], "reason": near["reason"],
            "level": near["level"], "stop": near["stop"], "stop_pct": stop_pct, "target_pct": target_pct, "planned": planned}


def _closest(sightings):
    """The sighting nearest to an order: a BUY / SELL of the Judge first, then the highest confidence, then the earliest."""
    return max(sightings, key=lambda x: (x["judge"] in ("BUY", "SELL"), x["confidence"] or 0))


def _fill(row):
    """The row's own columns from its sightings. A changed first sighting clears the result: it was replayed from there."""
    row.sightings.sort(key=lambda x: x["time"])
    first, best = row.sightings[0], _closest(row.sightings)
    start = (datetime.fromisoformat(first["time"]), first["stop_pct"], first["target_pct"])
    if row.pk and (row.first_at, row.stop_pct, row.target_pct) != start:
        row.result, row.how, row.scored_at = "", "", None
        row.entry = row.exit = row.pct = row.move_pct = None
    row.first_at, row.stop_pct, row.target_pct = start
    row.first_price, row.planned = first["price"], first["planned"]
    row.best_at = datetime.fromisoformat(best["time"])
    row.judge, row.confidence = best["judge"] or "", best["confidence"]
    row.stopped_by, row.reason, row.level = best["stopped_by"], best["reason"], best["level"]


def record(run):
    """Keep a decided run's near misses and update the day's earlier ones it looked at again. Recording a run twice
    changes nothing. Returns how many of its ideas are near misses."""
    from paper_trading.models import MissedOrder

    if run.get("status") != "decided" or run.get("mode") == "options":
        return 0
    c = config.cfg()
    day = datetime.fromisoformat(run["started"]).date()
    at = datetime.fromisoformat(run.get("finished") or run["started"])
    count = 0
    with transaction.atomic():
        rows = {(r.code, r.side): r for r in MissedOrder.objects.filter(day=day)}
        for s in run["stocks"]:
            near = watch.near_miss(run, s, c)
            if near and not near["price"]:
                near = None                                   # no price: nothing to keep or replay
            if near:
                count += 1
                key = (near["code"], near["side"])
                if key not in rows:
                    rows[key] = MissedOrder(day=day, code=near["code"], side=near["side"], sightings=[])
            ordered = (s.get("final") or {}).get("decision")
            for side in ("BUY", "SELL"):
                row = rows.get((s["code"], side))
                if row is None:
                    continue
                here = bool(near) and near["side"] == side
                row.sightings = [x for x in row.sightings if x["run_id"] != run["id"]]        # this run decided again
                if here:
                    row.name, row.kind = near["name"] or "", near["kind"]
                    row.sightings.append(_sighting(run, near, c))
                if not row.sightings:
                    if row.pk:
                        row.delete()
                    rows.pop((s["code"], side))
                    continue
                if ordered == side:
                    row.status, row.status_at = MissedOrder.ORDERED, at
                elif here and row.status != MissedOrder.ORDERED:
                    row.status, row.status_at = MissedOrder.LISTED, at
                elif row.status == MissedOrder.LISTED:
                    row.status, row.status_at = MissedOrder.DROPPED, at
                _fill(row)
                row.save()
    return count


def sync(day=None):
    """record() every saved run of one day, or of every day with run files, oldest first. Returns the runs read."""
    from . import pipeline

    folders = [config.RUNS_DIR / day.isoformat()] if day else sorted(config.RUNS_DIR.glob("????-??-??"))
    n = 0
    for folder in folders:
        for path in sorted(folder.glob("*.json")):
            run = pipeline.read_run(path)
            if run and run.get("status") == "decided":
                record(run)
                n += 1
    return n


# ---------------------------------------------------------------- how each one did
def unscored(now=None, since=None):
    """The rows of finished days without a result, oldest first."""
    from paper_trading.models import MissedOrder

    now = now or datetime.now(IST)
    rows = MissedOrder.objects.filter(result="", day__lte=now.date()).order_by("day", "first_at")
    if since:
        rows = rows.filter(day__gte=since)
    if not learning.closed(now.date(), now):
        rows = rows.exclude(day=now.date())
    return rows


def _on_disk(code, day):
    from paper_trading import claude_record

    return (claude_record.CANDLES / day.isoformat() / f"{code}.json").exists()


def score(now=None, since=None, bars=learning._bars):
    """Replay the finished rows that have no result yet. Returns {"scored", "left"} (left: no candles yet, tried later)."""
    from paper_trading import claude_record

    done, left, candles, called = 0, 0, {}, False
    for row in unscored(now, since):
        key = (row.code, row.day)
        if key not in candles:
            if bars is learning._bars and row.kind == "stock" and not _on_disk(*key):
                if called:
                    _time.sleep(claude_record.CALL_GAP)       # only between calls that go to Angel One
                called = True
            try:
                candles[key] = bars(*key)
            except Exception as exc:                          # noqa: BLE001 - that stock is tried again later
                log.warning("missed orders: no candles for %s on %s: %s", row.code, row.day, exc)
                candles[key] = []
        after = claude_record.after(candles[key], row.first_at.astimezone(IST))
        res = claude_record.outcome(row.side, after, row.stop_pct, row.target_pct)
        if res is None:
            left += 1
            continue
        sign = 1 if row.side == "BUY" else -1
        row.result, row.how, row.pct = res["result"], res["how"], res["pct"]
        row.entry, row.exit = res["entry"], res["exit"]
        row.move_pct = round(sign * (after[-1][4] / after[0][1] - 1) * 100, 3)
        row.scored_at = datetime.now(IST)
        row.save(update_fields=["result", "how", "pct", "entry", "exit", "move_pct", "scored_at"])
        done += 1
    return {"scored": done, "left": left}


def scoring():
    return _running.locked()


def start_score():
    """score() in the background (the page's Score now); False when one is already running."""
    if not _running.acquire(blocking=False):
        return False

    def work():
        try:
            score()
        except Exception:                                      # noqa: BLE001 - logged; the button can be pressed again
            log.exception("missed orders: scoring failed")
        finally:
            from django.db import connection
            connection.close()
            _running.release()

    threading.Thread(target=work, name="missed-orders", daemon=True).start()
    return True


def maybe_score(now=None):
    """Called by the auto-refresh thread: once the day has closed, save what a run could not and score the last
    RETRY_DAYS days; what had no candles is tried again every half hour. Returns score()'s counts, or None."""
    now = now or datetime.now(IST)
    key = (now.date(), learning.closed(now.date(), now))
    if _tried["key"] == key and now - _tried["at"] < RETRY:
        return None
    if not _running.acquire(blocking=False):
        return None
    try:
        if _tried["key"] != key and key[1]:
            sync(now.date())
        _tried.update(key=key, at=now)
        return score(now, since=now.date() - timedelta(days=RETRY_DAYS))
    finally:
        _running.release()


# ---------------------------------------------------------------- the page
def _stats(rows):
    """Counts and averages of the replayed rows (before charges)."""
    scored = [r for r in rows if r.result]
    won = sum(r.result == "profit" for r in scored)
    lost = sum(r.result == "loss" for r in scored)
    return {"count": len(rows), "scored": len(scored), "won": won, "lost": lost,
            "win_rate": round(won / len(scored) * 100) if scored else None,
            "avg": round(sum(r.pct for r in scored) / len(scored), 2) if scored else None,
            "avg_move": round(sum(r.move_pct for r in scored) / len(scored), 2) if scored else None}


def history(start, end, side="", stopped_by=""):
    """What the Missed Orders page shows for start..end: the days (newest first) with their rows, the totals, and the
    totals per agent that stopped them - of every row in the range on that side, whichever agent is picked."""
    from paper_trading.models import MissedOrder

    rows = MissedOrder.objects.filter(day__gte=start, day__lte=end).exclude(status=MissedOrder.ORDERED)
    if side:
        rows = rows.filter(side=side)
    rows = list(rows)
    agents = []
    for key in config.NAMES:
        mine = [r for r in rows if r.stopped_by == key]
        if mine:
            agents.append({"id": key, "name": config.NAMES[key], **_stats(mine)})
    shown = [r for r in rows if not stopped_by or r.stopped_by == stopped_by]
    days = {}
    for r in shown:
        r.symbol = r.code.removesuffix(".NS").removesuffix(".IDX")
        r.stopped_name = config.NAMES.get(r.stopped_by, r.stopped_by)
        r.seen = len(r.sightings)
        days.setdefault(r.day, []).append(r)
    out = []
    for d in sorted(days, reverse=True):
        mine = sorted(days[d], key=lambda r: (r.judge not in ("BUY", "SELL"), -(r.confidence or 0), r.code))
        out.append({"date": d, "rows": mine, **_stats(mine)})
    return {"days": out, "total": _stats(shown), "agents": agents,
            "waiting": sum(1 for r in shown if not r.result),
            "latest": MissedOrder.objects.aggregate(d=Max("day"))["d"]}
