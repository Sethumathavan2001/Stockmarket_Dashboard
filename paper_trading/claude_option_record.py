"""
Replay of the option orders kept in the Claude Orders history (ClaudeOrderList with payload["category"] == "options"), for
the P&L calendar on /claude-orders/history/ (claude_pnl.py): each page's stocks as option trades (claude_options.py) and the
option agents' NIFTY trades (agents/option_orders.py).

Each order is replayed on its contract's 1-minute candles from Angel One: in at the open of the first candle that starts
after its list was saved (that is when its premiums were priced), out at its stop loss or target - the order's own
percentages from that entry, on the 0.05 tick - or at 15:20.  When one candle reaches both, the stop loss counts.

A day is replayed once it has closed (claude_record.finished), with claude_record.update(): after each Refresh, on Score now,
and once after 15:30 by the auto refresh - the same evening, while an expiring contract is still in Angel One's instrument
list.  Results are kept in logs/claude_option_outcomes.json ({order id: result, or None when there were no candles}) and the
candles in logs/claude_candles/<day>/options/<SYMBOL>_<expiry>_<strike><CE|PE>.json, so replaying again never needs Angel One.

  recommendations()  [(saved at, list row, order)] of every option list, oldest first
  outcome()          one order on its candles -> {"result", "entry", "exit", "how", "pct", "stop", "target"} or None
  update()           replay the finished orders not replayed yet
  load()             {order id: result | None}
"""
import json
import logging
import threading
import time as _time
from datetime import datetime
from pathlib import Path

from django.conf import settings

from prediction.market_time import IST

from . import claude_record

log = logging.getLogger(__name__)

FILE = Path(settings.BASE_DIR) / "logs" / "claude_option_outcomes.json"
CANDLES = claude_record.CANDLES                     # <day>/options/ beside the stocks' candles
TICK = 0.05
_lock = threading.Lock()


def contract_name(con):
    """NIFTY_2026-12-15_25900CE - the file name of a contract's candles."""
    return f"{con['symbol']}_{con['expiry']}_{float(con['strike']):g}{con['option_type']}"


def _tick(v):
    return round(round(v / TICK) * TICK, 2)


def outcome(side, bars, stop_pct, target_pct):
    """bars: [(start, open, high, low, close)] in time order -> the replay, or None without a first price."""
    if not bars or not bars[0][1]:
        return None
    sign = 1 if side == "BUY" else -1
    entry = bars[0][1]
    stop, target = _tick(entry * (1 - sign * stop_pct / 100)), _tick(entry * (1 + sign * target_pct / 100))
    exit_price, how, out_at = bars[-1][4], "square-off", None
    for start, _, high, low, _ in bars:
        stopped = low <= stop if sign > 0 else high >= stop
        reached = high >= target if sign > 0 else low <= target
        if stopped or reached:
            exit_price, how, out_at = (stop, "stop loss", start) if stopped else (target, "target", start)
            break
    pct = sign * (exit_price / entry - 1) * 100
    result = "profit" if pct > 1e-9 else "loss" if pct < -1e-9 else "flat"
    return {"result": result, "entry": round(entry, 2), "exit": round(exit_price, 2), "how": how, "pct": round(pct, 3),
            "stop": stop, "target": target, "in_at": bars[0][0].isoformat(), "out_at": out_at.isoformat() if out_at else None}


def _pcts(o):
    """The order's stop and target as % of its premium (older lists: from the prices)."""
    stop_pct, target_pct = o.get("stop_pct"), o.get("target_pct")
    price = float(o.get("price_at") or 0)
    if stop_pct is None and price and o.get("stop") is not None:
        stop_pct = abs(price - float(o["stop"])) / price * 100
    if target_pct is None and price and o.get("target") is not None:
        target_pct = abs(float(o["target"]) - price) / price * 100
    return float(stop_pct), float(target_pct)


def score(o, bars):
    stop_pct, target_pct = _pcts(o)
    return outcome(o["side"], bars, stop_pct, target_pct)


# ---------------------------------------------------------------- the saved lists
def recommendations():
    """[(saved at IST, row, order)] of every option list, oldest first."""
    from .models import ClaudeOrderList

    out = []
    for row in ClaudeOrderList.objects.filter(payload__category="options").order_by("generated"):
        at = row.created_at.astimezone(IST)
        for o in row.payload.get("orders") or []:
            if o.get("id") and (o.get("contract") or {}).get("expiry") and o.get("side") in ("BUY", "SELL"):
                out.append((at, row, o))
    return out


def load():
    try:
        return json.loads(FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def _save(scored):
    FILE.parent.mkdir(exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(scored, indent=0), encoding="utf-8")
    tmp.replace(FILE)


# ---------------------------------------------------------------- candles
def _file(name, day):
    return CANDLES / day.isoformat() / "options" / f"{name}.json"


def read_saved(name, day):
    """The candles kept on disk, or None."""
    try:
        return [(datetime.fromisoformat(b[0]), *b[1:]) for b in json.loads(_file(name, day).read_text(encoding="utf-8"))]
    except (FileNotFoundError, ValueError):
        return None


def keep(name, day, bars):
    f = _file(name, day)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps([[b[0].isoformat(), *b[1:]] for b in bars]), encoding="utf-8")


def _key(con):
    return con["symbol"], con["expiry"], float(con["strike"]), con["option_type"]


def tokens_for(contracts):
    """{(symbol, expiry, strike, CE|PE): Angel One token} of these contracts, from Angel One's instrument list (only the
    ones still listed: an expired contract leaves it the next morning)."""
    import requests

    from . import angel

    want = {_key(c) for c in contracts}
    r = requests.get(angel.SCRIP_URL, timeout=120)
    r.raise_for_status()
    out = {}
    for x in r.json():
        if x.get("exch_seg") != "NFO" or x.get("instrumenttype") not in ("OPTSTK", "OPTIDX"):
            continue
        try:
            k = (x["name"], datetime.strptime(x["expiry"].title(), "%d%b%Y").date().isoformat(), float(x["strike"]) / 100,
                 x["symbol"][-2:])
        except (KeyError, TypeError, ValueError):
            continue
        if k in want:
            out[k] = x["token"]
    return out


def day_candles(token, day):
    """[(start IST, o, h, l, c)] of one option contract's 1-minute candles on one day, from Angel One."""
    from . import angel

    params = {"exchange": "NFO", "symboltoken": token, "interval": "ONE_MINUTE",
              "fromdate": f"{day:%Y-%m-%d} 09:15", "todate": f"{day:%Y-%m-%d} 15:30"}
    res = angel.read_any(lambda sc: sc.getCandleData(dict(params)))[1]
    return [(datetime.fromisoformat(r[0]).astimezone(IST), float(r[1]), float(r[2]), float(r[3]), float(r[4]))
            for r in (res or {}).get("data") or []]


class Candles:
    """The candles of the contracts to replay: from disk, else from Angel One (then kept on disk).  The instrument list is
    read once, and only when a contract has no candles on disk."""

    def __init__(self, contracts):
        self.contracts, self.tokens, self.calls = contracts, None, 0

    def __call__(self, con, day):
        name = contract_name(con)
        bars = read_saved(name, day)
        if bars is not None:
            return bars
        if self.tokens is None:
            self.tokens = tokens_for(self.contracts)
        token = self.tokens.get(_key(con))
        if token is None:
            return []                                    # not in Angel One's list any more: nothing to replay
        if self.calls:
            _time.sleep(claude_record.CALL_GAP)
        self.calls += 1
        bars = day_candles(token, day)
        keep(name, day, bars)
        return bars


def update(now=None, candles=None):
    """Replay the finished option orders not replayed yet.  Returns {"scored", "kept_for_later"}."""
    now = now or datetime.now(IST)
    with _lock:
        scored = load()
    todo = [(at, o) for at, _, o in recommendations() if o["id"] not in scored and claude_record.finished(at, now)]
    if not todo:
        return {"scored": 0, "kept_for_later": 0}
    candles = candles or Candles([o["contract"] for _, o in todo])
    fetched, new, later = {}, {}, 0
    for at, o in todo:
        key = (contract_name(o["contract"]), at.date())
        if key not in fetched:
            try:
                fetched[key] = candles(o["contract"], at.date())
            except Exception as exc:                      # noqa: BLE001 - Angel One busy or down: try again next time
                fetched[key] = None
                log.warning("Claude option record: %s on %s not read: %s", key[0], key[1], exc)
        bars = fetched[key]
        if bars is None:
            later += 1
            continue
        try:
            new[o["id"]] = score(o, claude_record.after(bars, at))
        except (KeyError, TypeError, ValueError):
            new[o["id"]] = None
    if new:
        with _lock:
            _save({**load(), **new})
    return {"scored": len(new), "kept_for_later": later}
