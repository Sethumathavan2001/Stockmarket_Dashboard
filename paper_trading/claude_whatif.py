"""
What-if replays for the Claude Orders history (/claude-orders/history/): the same orders on the same candles, with other
stop loss and target percentages, a later entry, or only the lists made between two times of the day.

Worked out on the fly from the candles kept on disk (logs/claude_candles, saved when each day was scored) - nothing is
saved, Angel One is not called, and the recommendations' own results (logs/claude_outcomes.json and
logs/claude_option_outcomes.json) stay as they are.  The page without a what-if is the recommendations as made.

The rules are claude_record's (stocks) and claude_option_record's (options): in at the open of the first candle that starts
after the list was made (an option: after its premiums were priced), plus the delay; the stop loss and target that % from
that entry (an option's on the 0.05 tick); the stop loss first when one candle reaches both; out at 15:20.  A stock's
candles are 5 minutes long, so a delay moves its entry to the next 5-minute candle; an option's are 1 minute.

  Scenario.from_query()   the what-if of the page's query (?sl=&tp=&osl=&otp=&delay=&tfrom=&tto=), and its errors
  apply()                 the trades replayed under it, their money worked out again (claude_pnl.settle_*)
  details()               each finished trade's entry and exit times, the most it was up and down before its exit and the
                          day's range, from a replay as recommended - for the tables and the Excel file
"""
import json
from dataclasses import dataclass, fields
from datetime import time
from functools import lru_cache

from . import claude_record

TICK = 0.05
SQUARE_OFF_US = (15 * 60 + 20) * 60 * 1_000_000          # 15:20, microseconds of the day
LIMITS = {"sl": (0.05, 20.0), "tp": (0.05, 50.0), "osl": (1.0, 100.0), "otp": (1.0, 1000.0), "delay": (0, 300)}
LABELS = {"sl": "Stock stop loss", "tp": "Stock target", "osl": "Option stop loss", "otp": "Option target",
          "delay": "Entry delay", "tfrom": "From", "tto": "To"}
DETAIL_KEYS = ("in_at", "out_at", "held", "best", "worst", "best_at", "worst_at", "open_entry", "day_high", "day_low")


def _num(x):
    return f"{x:g}"


def _hm(text):
    try:
        h, m = (int(v) for v in (text or "").strip().split(":")[:2])
        return time(h, m)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class Scenario:
    sl: float = None          # a stock's stop loss %, None: as recommended
    tp: float = None          # a stock's target %
    osl: float = None         # an option's stop loss, % of the premium
    otp: float = None         # an option's target
    delay: int = 0            # minutes after the list
    tfrom: time = None        # only the lists made from ...
    tto: time = None          # ... to (that minute included)

    @classmethod
    def from_query(cls, get):
        """(Scenario, [error]) of a query dict; a value that is wrong is left out and named in the errors."""
        vals, errors = {}, []
        for k in ("sl", "tp", "osl", "otp", "delay"):
            raw = (get.get(k) or "").strip()
            if not raw:
                continue
            lo, hi = LIMITS[k]
            try:
                x = float(raw)
            except ValueError:
                errors.append(f"{LABELS[k]}: '{raw}' is not a number")
                continue
            if not lo <= x <= hi:
                unit = " minutes" if k == "delay" else "%"
                errors.append(f"{LABELS[k]} must be {_num(lo)} - {_num(hi)}{unit}")
                continue
            vals[k] = int(x) if k == "delay" else round(x, 3)
        for k in ("tfrom", "tto"):
            raw = (get.get(k) or "").strip()
            if raw:
                t = _hm(raw)
                if t is None:
                    errors.append(f"{LABELS[k]}: '{raw}' is not a time")
                else:
                    vals[k] = t
        if vals.get("tfrom") and vals.get("tto") and vals["tfrom"] > vals["tto"]:
            vals["tfrom"], vals["tto"] = vals["tto"], vals["tfrom"]
        return cls(**vals), errors

    @property
    def replays(self):
        """True when the orders are replayed again (other stops, or a later entry)."""
        return any(v is not None for v in (self.sl, self.tp, self.osl, self.otp)) or bool(self.delay)

    @property
    def active(self):
        return self.replays or bool(self.tfrom or self.tto)

    @property
    def window(self):
        """(from, to) times of the day for claude_pnl.trades(), or None."""
        if not (self.tfrom or self.tto):
            return None
        end = self.tto.replace(second=59, microsecond=999999) if self.tto else time(23, 59, 59, 999999)
        return self.tfrom or time(0, 0), end

    def query(self):
        """{param: text} of what is set, for the page's links."""
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if v in (None, 0) or (f.name == "delay" and not v):
                continue
            out[f.name] = v.strftime("%H:%M") if isinstance(v, time) else _num(v)
        return out

    def chips(self):
        """Short texts of what is changed, for the page and the Excel file."""
        out = []
        if self.sl is not None or self.tp is not None:
            out.append(f"Stocks: stop loss {_num(self.sl) + '%' if self.sl is not None else 'as recommended'}, "
                       f"target {_num(self.tp) + '%' if self.tp is not None else 'as recommended'}")
        if self.osl is not None or self.otp is not None:
            out.append(f"Options: stop loss {_num(self.osl) + '%' if self.osl is not None else 'as recommended'}, "
                       f"target {_num(self.otp) + '%' if self.otp is not None else 'as recommended'}")
        if self.delay:
            out.append(f"Entry {self.delay} min after the list")
        if self.tfrom or self.tto:
            out.append(f"Lists made {self.tfrom.strftime('%H:%M') if self.tfrom else 'any time'} - "
                       f"{self.tto.strftime('%H:%M') if self.tto else '15:30'}")
        return out

    def stops(self, t):
        """(stop %, target %) of a trade under this what-if."""
        if t["kind"] == "option":
            return (self.osl if self.osl is not None else t.get("rp_stop"),
                    self.otp if self.otp is not None else t.get("rp_target"))
        return (self.sl if self.sl is not None else t.get("rp_stop"),
                self.tp if self.tp is not None else t.get("rp_target"))


# ---------------------------------------------------------------- the candles and one replay
def _us(dt):
    return ((dt.hour * 60 + dt.minute) * 60 + dt.second) * 1_000_000 + dt.microsecond


def _clock(us):
    m = us // 60_000_000
    return f"{m // 60:02d}:{m % 60:02d}"


@lru_cache(maxsize=1024)
def _bars(path):
    """((start, o, h, l, c), ...) of one candles file, start in microseconds of the day (IST); None without the file."""
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except (FileNotFoundError, ValueError):
        return None
    out = []
    for b in raw:
        s = b[0]                                         # 2026-12-22T09:15:00+05:30
        out.append((((int(s[11:13]) * 60 + int(s[14:16])) * 60 + int(s[17:19])) * 1_000_000,
                    float(b[1]), float(b[2]), float(b[3]), float(b[4])))
    return tuple(out)


def _tick(v):
    return round(round(v / TICK) * TICK, 2)


def replay(bars, side, start_us, stop_pct, target_pct, tick=False):
    """One order on one day's candles: in at the first candle starting at start_us or later (before 15:20) -> the result
    as claude_record.outcome gives it, with the times, the most it was up ("best") and down ("worst") before its exit, and
    the day's range from its open; {"none": reason} when no candle is left to enter on."""
    trade = [b for b in bars if start_us <= b[0] < SQUARE_OFF_US]
    if not trade or not trade[0][1]:
        return {"none": "No entry before 15:20"}
    sign = 1 if side == "BUY" else -1
    entry = trade[0][1]
    stop, target = entry * (1 - sign * stop_pct / 100), entry * (1 + sign * target_pct / 100)
    if tick:
        stop, target = _tick(stop), _tick(target)

    def move(p):
        return sign * (p / entry - 1) * 100

    exit_price, how, out_us = trade[-1][4], "square-off", SQUARE_OFF_US
    best = worst = 0.0
    best_at = worst_at = trade[0][0]
    for start, _, high, low, _ in trade:
        fav, adv = (high, low) if sign > 0 else (low, high)
        stopped = low <= stop if sign > 0 else high >= stop
        reached = high >= target if sign > 0 else low <= target
        up, down = move(fav), move(adv)
        if stopped or reached:                             # the exit candle: no further than the exit levels
            up, down = min(up, move(target)), max(down, move(stop))
        if up > best:
            best, best_at = up, start
        if down < worst:
            worst, worst_at = down, start
        if stopped or reached:
            exit_price, how, out_us = (stop, "stop loss", start) if stopped else (target, "target", start)
            break
    pct = move(exit_price)
    day_open = bars[0][1]
    return {"result": "profit" if pct > 1e-9 else "loss" if pct < -1e-9 else "flat",
            "entry": round(entry, 2), "exit": round(exit_price, 2), "how": how, "pct": round(pct, 3),
            "in_at": _clock(trade[0][0]), "out_at": _clock(out_us), "held": (out_us - trade[0][0]) // 60_000_000,
            "best": round(best, 3), "worst": round(worst, 3), "best_at": _clock(best_at), "worst_at": _clock(worst_at),
            "open_entry": round((entry / day_open - 1) * 100, 3) if day_open else None,
            "day_high": round((max(b[2] for b in bars) / day_open - 1) * 100, 3) if day_open else None,
            "day_low": round((min(b[3] for b in bars) / day_open - 1) * 100, 3) if day_open else None}


@lru_cache(maxsize=12000)
def _replayed(path, side, start_us, stop_pct, target_pct, tick):
    bars = _bars(path)
    if not bars:
        return {"none": "No candles kept for this day"}
    return replay(bars, side, start_us, stop_pct, target_pct, tick)


def replay_trade(t, stop_pct, target_pct, delay=0):
    """A claude_pnl trade replayed on its saved candles (a new dict each time)."""
    if t["kind"] == "option":
        at = t["saved"]
        path = claude_record.CANDLES / at.date().isoformat() / "options" / f"{t['contract_file']}.json"
    else:
        at = t["made"]
        path = claude_record.CANDLES / at.date().isoformat() / f"{t['code']}.json"
    return dict(_replayed(str(path), t["side"], _us(at) + delay * 60_000_000, float(stop_pct), float(target_pct),
                          t["kind"] == "option"))


def _replayable(t):
    """Scored on candles (done, or a stock that costs more than the capital), with the %s its replay used."""
    return (t["status"] == "done" or (t["status"] == "no data" and "result" in t)) and t.get("rp_stop") is not None


def apply(rows, scenario):
    """The trades (claude_pnl.trades) replayed under the what-if, in place: the money worked out again, and the stop and
    target shown as used.  Pending trades and the ones without candles stay as they are."""
    from .claude_pnl import settle_option, settle_stock

    if not scenario.replays:
        return rows
    for t in rows:
        if not _replayable(t):
            continue
        stop, target = scenario.stops(t)
        res = replay_trade(t, stop, target, scenario.delay)
        t.update(stop_pct=stop, target_pct=target, whatif=True)
        if "none" in res:
            for k in ("result", "pct"):
                t.pop(k, None)
            t.update(status="no data", note=res["none"], entry=None, exit=None, how=None, qty=0, invested=0.0, gross=0.0,
                     charges=0.0, net=0.0, gross_pct=None, net_pct=None)
            continue
        (settle_option if t["kind"] == "option" else settle_stock)(t, res)
        t.update({k: res[k] for k in DETAIL_KEYS})
    return rows


def details(rows):
    """The entry and exit times, best and worst moves and the day's range of the finished trades that don't have them yet,
    from a replay as recommended (the same as the saved result; left out if it isn't)."""
    for t in rows:
        if t["status"] != "done" or "in_at" in t or t.get("rp_stop") is None:
            continue
        res = replay_trade(t, t["rp_stop"], t["rp_target"])
        if "none" not in res and abs(res["exit"] - t["exit"]) < 0.011 and abs(res["entry"] - t["entry"]) < 0.011:
            t.update({k: res[k] for k in DETAIL_KEYS})
    return rows
