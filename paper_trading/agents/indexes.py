"""Index recommendations: NIFTY, BANK NIFTY, FIN NIFTY, MIDCAP SELECT and NIFTY NEXT 50 go through the same agents as
the stocks (those that apply to an index), and a BUY / SELL becomes an index-options idea: the at-the-money call for a
BUY, the put for a SELL, nearest expiry, sized in lots on Paper Trading 2's wallet. They are shown on the agents'
panel with a link to the Options page - the Claude Orders list places stocks only."""
import logging
import math
from datetime import datetime, time, timedelta

import pandas as pd

from prediction.market_time import IST

from . import config
from . import data as dt
from . import indicators as ind

log = logging.getLogger(__name__)
SUFFIX = ".IDX"


def asset(key):
    from prediction import indices
    a = indices.find(key + SUFFIX)
    if a is None:
        raise ValueError(f"No index {key}")
    return a


def _has_today(df, today):
    if df is None or df.empty:
        return False
    ts = pd.to_datetime(df["timestamp"])
    ts = ts.dt.tz_convert(IST) if ts.dt.tz is not None else ts
    return bool((ts.dt.date == today).any())


def _recent(a, today):
    """Today's index candles: Angel One (asked twice - it limits requests), else Yahoo's 5-minute candles."""
    import time as _time

    from django.core.cache import cache

    from options import chain as ch
    from prediction import indices
    from prediction.datasets import _yahoo, _yahoo_frame

    recent = indices.recent(a)
    if not _has_today(recent, today):
        cache.delete(f"prediction:index:{a.key}:FIVE_MINUTE")         # its empty answer is cached for 30 s
        _time.sleep(1.2)
        recent = indices.recent(a)
    if not _has_today(recent, today) and a.key in ch.YAHOO:
        y = _yahoo_frame(_yahoo(ch.YAHOO[a.key], cache_seconds=60, period="5d", interval="5m", prepost=False))
        if _has_today(y, today):
            log.info("agents: %s candles from Yahoo (Angel One had none today)", a.key)
            recent = y
    return recent


def _candles(a, today=None):
    """The last sessions of 5-minute candles: stored ones and today's (Angel One, else Yahoo), naive IST."""
    from prediction import indices

    parts = []
    recent = _recent(a, today or datetime.now(IST).date())
    if recent is not None and not recent.empty:
        parts.append(recent[["timestamp", "open", "high", "low", "close", "volume"]])
    hist = indices.history(a)
    if hist is not None and not hist.empty:
        parts.append(hist.tail(75 * 8)[["timestamp", "open", "high", "low", "close", "volume"]])
    if not parts:
        raise ValueError("no index candles")
    df = dt._naive(pd.concat(parts, ignore_index=True))
    df = df.dropna(subset=["open", "close"]).sort_values("timestamp").drop_duplicates("timestamp", keep="first")
    df["volume"] = 0.0
    days = sorted(df["timestamp"].dt.date.unique())[-dt.SESSIONS:]
    return df[df["timestamp"].dt.date.isin(days)].reset_index(drop=True)


def quote_from(df, daily, now):
    """A get_live_quote-like dict from the index's candles (indices have no volume: no VWAP, a TWAP instead)."""
    day = ind.today(df)
    if day.empty or day["timestamp"].dt.date.iloc[-1] != now.date():
        raise ValueError("no index candles today")
    prev = df[df["timestamp"].dt.date < day["timestamp"].dt.date.iloc[0]]
    d = daily[daily["date"].astype(str) < now.date().isoformat()] if daily is not None else None
    if d is not None and len(d):
        p = d.iloc[-1]
        prev_day = {"close": float(p["close"]), "high": float(p["high"]), "low": float(p["low"])}
    elif len(prev):
        pd_ = ind.today(prev)
        prev_day = {"close": float(pd_["close"].iloc[-1]), "high": float(pd_["high"].max()), "low": float(pd_["low"].min())}
    else:
        prev_day = {}
    ltp, op = float(day["close"].iloc[-1]), float(day["open"].iloc[0])
    pdc = prev_day.get("close")
    return {"ltp": round(ltp, 2), "day_open": round(op, 2), "day_high": round(float(day["high"].max()), 2),
            "day_low": round(float(day["low"].min()), 2), "vwap": round(float(ind.session_vwap(df).iloc[-1]), 2),
            "volume_so_far": None, "change_pct": round((ltp / pdc - 1) * 100, 2) if pdc else None,
            "gap_pct": round((op / pdc - 1) * 100, 2) if pdc else None, "previous_day": prev_day,
            "last_candle_time": day["timestamp"].iloc[-1].strftime("%H:%M"), "twap": True}


def bundle(key, now):
    """Everything the agents read about one index (the stock bundle's shape; what doesn't apply stays empty)."""
    missing = []
    a = asset(key)
    b = {"code": a.code, "symbol": key, "name": a.name, "sector": "Index", "why": [], "missing": missing, "kind": "index",
         "board": {}, "depth": None, "news": {}, "deals": [], "delivery": None, "record": None, "behaviour": None}
    b["candles"] = dt._try(missing, "5-minute candles", lambda: _candles(a, now.date()), pd.DataFrame())
    b["daily_rows"] = dt._try(missing, "daily history (ranges)", lambda: dt.daily_rows(a))
    b["quote"] = dt._try(missing, "index quote", lambda: quote_from(b["candles"], b["daily_rows"], now), {}) or {}
    if b["quote"].get("previous_day"):
        pdv = b["quote"]["previous_day"]
        b["board"] = {"levels": {"pdh": pdv.get("high"), "pdl": pdv.get("low"), "pdc": pdv.get("close")}}
    b["daily"] = {}
    if b["daily_rows"] is not None and len(b["daily_rows"]) > 15:
        d = b["daily_rows"]
        b["daily"] = {"atr14_pct": float(((d["high"] - d["low"]) / d["close"].shift(1) * 100).tail(14).mean())}
    b["history5"] = dt._try(missing, "stored 5-minute history", lambda: dt.history5(a))
    b["options"] = dt._try(missing, "option chain", lambda: dt.option_data(key, b["quote"].get("ltp"), now.date()))
    b["ml"] = dt._try(missing, "Stock Prediction models", lambda: dt.ml_forecast(a))
    b["patterns"] = dt._try(missing, "Candle Predictor", lambda: dt.candle_predict(a))
    return b


def sanity(b, now, c=None):
    """The Sanity Checker for an index: no volume, spread or circuits - fresh candles and sensible values."""
    c = c or config.cfg()
    q, df, issues, notes = b.get("quote") or {}, b.get("candles"), [], ["An index: volume, spread and circuit checks don't apply."]
    ltp, hi, lo = q.get("ltp"), q.get("day_high"), q.get("day_low")
    if not ltp:
        issues.append("No index level.")
    if not (q.get("previous_day") or {}).get("close"):
        issues.append("No previous close.")
    if ltp and hi and lo and not (lo * 0.999 <= ltp <= hi * 1.001):
        issues.append(f"Impossible values: {ltp} is outside today's range {lo}-{hi}.")
    if q.get("last_candle_time"):
        start = datetime.combine(now.date(), time(*map(int, q["last_candle_time"].split(":"))), tzinfo=IST)
        age = (now - start - timedelta(minutes=5)).total_seconds()
        if age > max(c["stale_seconds"], 300):
            issues.append(f"Stale data: the last 5-minute candle ended {int(age)} s ago.")
    if df is None or df.empty:
        issues.append("No 5-minute candles.")
    return {"allowed": not issues, "issues": issues, "notes": notes}


# ---------------------------------------------------------------- the option idea and its size
def contract(key, side, spot, now=None):
    """The at-the-money call (BUY) or put (SELL), nearest expiry - after 14:00 on expiry day, the next one."""
    from options import chain as ch
    from options import greeks

    now = now or datetime.now(IST)
    exps = ch.expiries(key)
    if not exps:
        raise ValueError(f"no open {key} expiry")
    exp = exps[0]
    if exp == now.date() and now.time() >= time(14, 0) and len(exps) > 1:
        exp = exps[1]
    c = ch.chain(key, exp, max_age=30)
    spot = spot or c.get("spot")
    rows = c["rows"]
    atm = min(rows, key=lambda r: abs(r["strike"] - spot))
    kind = "CE" if side == "BUY" else "PE"
    leg = atm.get(kind) or {}
    if not leg.get("ltp"):
        raise ValueError(f"no {kind} price at {atm['strike']:g}")
    t = greeks.years_to(ch.expiry_dt(exp), now)
    g = greeks.greeks(spot, atm["strike"], t, leg.get("iv"), kind)
    lot = ch.lot_size(key, exp)
    return {"symbol": key, "expiry": exp.isoformat(), "strike": atm["strike"], "option_type": kind,
            "premium": round(leg["ltp"], 2), "iv": leg.get("iv"), "delta": round(g["delta"], 3) if g.get("delta") is not None else None,
            "lot_size": lot, "lot_value": round(leg["ltp"] * lot, 2), "stale": bool(c.get("stale"))}


def options_capital():
    """Paper Trading 2, whose wallet the option orders use: (capital, free cash)."""
    from options import services as osvc

    acct = osvc.get_account()
    return float(osvc.capital(acct)), float(osvc.available(acct))


def size(plan, con, capital, cash, c=None):
    """The index Risk Manager: lots so that the stop (moved by the option's delta) risks at most risk_per_trade_pct."""
    c = c or config.cfg()
    risk_limit = capital * c["risk_per_trade_pct"] / 100
    delta = abs(con.get("delta") or 0.5)
    per_lot = delta * plan["risk_per_share"] * con["lot_size"]
    info = {"capital": round(capital, 2), "risk_limit": round(risk_limit, 2), "risk_per_lot": round(per_lot, 2)}
    if per_lot <= 0:
        return {"approved": False, "lots": 0, "veto_reason": "The plan has no stop distance.", **info}
    lots = math.floor(risk_limit / per_lot)
    afford = math.floor(max(cash, 0) / con["lot_value"]) if con["lot_value"] else 0
    n = min(lots, afford)
    if n < 1:
        why = (f"one lot risks Rs {per_lot:,.0f}, over the Rs {risk_limit:,.0f} limit" if lots < 1
               else f"one lot costs Rs {con['lot_value']:,.0f}, more than the free cash Rs {cash:,.0f}")
        return {"approved": False, "lots": 0, "veto_reason": f"Under one lot: {why}.", **info}
    return {"approved": True, "lots": n, "risk_amount": round(n * per_lot, 2), "premium_outlay": round(n * con["lot_value"], 2),
            "capped_by_cash": n < lots, "veto_reason": None, **info}
