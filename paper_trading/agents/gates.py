"""Gatekeepers (both can veto): the Timing Agent and the Sanity Checker. A stock either one blocks is not debated."""
from datetime import datetime, time, timedelta

from django.conf import settings

from prediction.market_time import IST, get_market_status

from . import config
from .data import when

OPEN = time(9, 15)


def _hm(text):
    hh, mm = str(text).split(":")
    return time(int(hh), int(mm))


def next_session(now):
    """The next trading day after `now`'s date (weekends and settings.MARKET_HOLIDAYS skipped)."""
    holidays = set(getattr(settings, "MARKET_HOLIDAYS", []) or [])
    d = now.date() + timedelta(days=1)
    while d.weekday() >= 5 or d.isoformat() in holidays:
        d += timedelta(days=1)
    return d


def timing(now, events, code=None, c=None):
    """Is now a safe time for a new intraday trade? {allowed, reason, next_allowed_time}.

    Blocked: outside market hours, the first minutes after the open, after the last-entry time, and within
    event_block_minutes of a HIGH-impact event of today's calendar (market-wide, or for this stock)."""
    c = c or config.cfg()
    now = now.astimezone(IST)
    first_ok = (datetime.combine(now.date(), OPEN) + timedelta(minutes=c["open_block_minutes"])).time()
    last = _hm(c["last_entry"])

    def blocked(reason, at):
        return {"allowed": False, "reason": reason, "next_allowed_time": at.isoformat() if at else None}

    def next_open():
        return datetime.combine(next_session(now), first_ok, tzinfo=IST)

    status = get_market_status(now)
    if status in ("WEEKEND", "HOLIDAY"):
        return blocked(f"No trading today ({status.lower()}).", next_open())
    t = now.time()
    if t < OPEN:
        return blocked("The market is not open yet.", datetime.combine(now.date(), first_ok, tzinfo=IST))
    if t < first_ok:
        return blocked(f"First {c['open_block_minutes']} minutes after the open (09:15-{first_ok:%H:%M}) - too noisy "
                       "for a new trade.", datetime.combine(now.date(), first_ok, tzinfo=IST))
    if t >= last:
        return blocked(f"No new entries after {last:%H:%M}.", next_open())
    gap = timedelta(minutes=c["event_block_minutes"])
    for e in events or []:
        if e.get("impact") != "HIGH" or not e.get("time") or (e.get("symbols") and code not in e["symbols"]):
            continue
        at = datetime.combine(now.date(), _hm(e["time"]), tzinfo=IST)
        if at - gap <= now <= at + gap:
            free = at + gap + timedelta(minutes=1)
            return blocked(f"Within {c['event_block_minutes']} minutes of a high-impact event: {e['title']} at {e['time']}.",
                           free if free.time() < last else next_open())
    return {"allowed": True, "reason": f"Inside trading hours ({first_ok:%H:%M}-{last:%H:%M}) and no high-impact event "
            f"within {c['event_block_minutes']} minutes.", "next_allowed_time": None}


def sanity(b, now, c=None):
    """Is this stock's data fit to analyse? {allowed, issues, notes} - any issue blocks the stock."""
    c = c or config.cfg()
    q, d, df = b.get("quote") or {}, b.get("depth") or {}, b.get("candles")
    issues, notes = [], []
    ltp = d.get("ltp") or q.get("ltp")
    pdc = (q.get("previous_day") or {}).get("close")
    hi = max(x for x in (q.get("day_high"), d.get("high"), 0) if x is not None) or None
    lo = min((x for x in (q.get("day_low"), d.get("low")) if x), default=None)
    if not ltp or ltp <= 0:
        issues.append("No live price.")
    if not pdc or pdc <= 0:
        issues.append("No previous close.")
    if hi and lo and hi < lo:
        issues.append(f"Impossible values: day high {hi} is below day low {lo}.")
    if ltp and hi and lo and not (lo * 0.995 <= ltp <= hi * 1.005):
        issues.append(f"Impossible values: price {ltp} is outside today's range {lo}-{hi}.")
    vwap = q.get("vwap")
    if vwap is not None and hi and lo and not (lo * 0.98 <= vwap <= hi * 1.02):
        issues.append(f"Impossible values: VWAP {vwap} is outside today's range {lo}-{hi}.")
    if df is None or df.empty or df["timestamp"].dt.date.iloc[-1] != now.date():
        issues.append("No 5-minute candles today.")
    # stale data
    traded = when(d.get("exch_time"))
    if traded:
        age = (now - traded).total_seconds()
        if age > c["stale_seconds"]:
            issues.append(f"Stale data: the last trade was {int(age)} s ago (limit {c['stale_seconds']} s).")
    elif q.get("last_candle_time"):
        start = datetime.combine(now.date(), time(*map(int, q["last_candle_time"].split(":"))), tzinfo=IST)
        age = (now - start - timedelta(minutes=5)).total_seconds()
        if age > c["stale_seconds"]:
            issues.append(f"Stale data: the last 5-minute candle ended {int(age)} s ago (limit {c['stale_seconds']} s).")
        notes.append("No exchange trade time (Angel One quote missing) - staleness checked on the candles.")
    else:
        issues.append("Missing fields: no trade time and no candle time.")
    # circuits
    uc, lc = d.get("upper_circuit"), d.get("lower_circuit")
    if ltp and uc and ltp >= uc * (1 - c["circuit_pct"] / 100):
        issues.append(f"Near the upper circuit: {ltp} vs {uc}.")
    if ltp and lc and ltp <= lc * (1 + c["circuit_pct"] / 100):
        issues.append(f"Near the lower circuit: {ltp} vs {lc}.")
    if not (uc and lc):
        notes.append("Circuit limits not available.")
    # liquidity
    vol = d.get("volume") if d.get("volume") is not None else q.get("volume_so_far")
    avg = vwap or ltp                                         # in rupees: a Rs 50,000 stock trades few shares
    if vol is not None and avg and vol * avg / 1e7 < c["min_turnover_cr"]:
        issues.append(f"Low liquidity: Rs {vol * avg / 1e7:.1f} crore traded today ({int(vol):,} shares), under the "
                      f"Rs {c['min_turnover_cr']:g} crore minimum.")
    elif vol is None:
        notes.append("Volume not available.")
    # spread
    bid, ask = d.get("bid"), d.get("ask")
    if bid and ask:
        if ask < bid:
            issues.append(f"Impossible values: best ask {ask} is below best bid {bid}.")
        else:
            spread = (ask - bid) / ((ask + bid) / 2) * 100
            if spread > c["max_spread_pct"]:
                issues.append(f"Abnormal spread: {spread:.2f}% between bid {bid} and ask {ask} (limit {c['max_spread_pct']}%).")
    else:
        notes.append("Best bid / ask not available - spread not checked.")
    return {"allowed": not issues, "issues": issues, "notes": notes}
