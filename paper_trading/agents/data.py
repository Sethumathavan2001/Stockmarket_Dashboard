"""What the agents read (read-only).

The market, once a run: the Live page and the market around it (claude_debate.Day), NIFTY / BANK NIFTY / India VIX
today, FII/DII cash flows and FII index-futures positions (NSE), today's bulk / block deals (NSE) and the event
calendar you keep on the page.

Each stock: its 5-minute candles (several sessions), the live quote, Angel One's full quote (best bid / ask,
total buy / sell quantity, circuit limits, exchange trade time), the daily levels, the nearest-expiry option chain
(F&O stocks), delivery % (NSE, last session), its news and NSE filings, and the app's Claude Orders 2.0 signal board.

Anything that can't be read is listed in the bundle's "missing" and the agents that need it say so.
"""
import json
import logging
import re
import threading
import uuid
from datetime import date, datetime, time, timedelta

import pandas as pd

from prediction.market_time import IST

from . import config

log = logging.getLogger(__name__)
_cache_lock = threading.Lock()
SESSIONS = 6                       # 5-minute sessions kept for the indicators (EMA 50 on 15 minutes needs ~3)
WALL_PCT = 8                       # option-writer support / resistance: the biggest open interest within this % of the price


def _f(v):
    try:
        x = float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None
    return x if x == x else None                                   # NaN -> None


def _try(missing, label, fn, default=None):
    try:
        return fn()
    except Exception as exc:                                        # noqa: BLE001 - one missing input never stops a run
        log.info("agents: %s unavailable: %s", label, exc)
        missing.append(f"{label}: {str(exc)[:140] or type(exc).__name__}")
        return default


def when(text):
    """An ISO time string as an aware IST datetime, or None."""
    if not text:
        return None
    try:
        t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t.replace(tzinfo=IST) if t.tzinfo is None else t.astimezone(IST)


def last_close(now):
    """15:30 of the last session before `now` (weekends skipped; exchange holidays are not known here)."""
    d = now.date() if now.time() >= time(15, 30) else now.date() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return datetime.combine(d, time(15, 30), tzinfo=IST)


# ---------------------------------------------------------------- small file cache
def _cached(name, max_age, fn):
    """fn()'s result kept in logs/agents/cache/<name>.json for max_age seconds (the last good copy if fn fails)."""
    path = config.CACHE_DIR / f"{name}.json"
    old = None
    with _cache_lock:
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            old = None
    if old and (datetime.now(IST) - datetime.fromisoformat(old["fetched_at"])).total_seconds() <= max_age:
        return old["data"]
    try:
        data = fn()
    except Exception:
        if old:
            return {**old["data"], "stale": True} if isinstance(old["data"], dict) else old["data"]
        raise
    with _cache_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fetched_at": datetime.now(IST).isoformat(), "data": data}, default=str), encoding="utf-8")
        tmp.replace(path)
    return data


def _nse(path):
    from news.fetch import _nse_json
    return _nse_json(path)


# ---------------------------------------------------------------- market-wide
def fii_dii():
    """{"fii": {buy, sell, net, date}, "dii": {...}} - NSE's provisional cash-market figures, Rs crore."""
    def read():
        out = {}
        for r in _nse("/api/fiidiiTradeReact") or []:
            cat = str(r.get("category") or "").upper()
            key = "fii" if ("FII" in cat or "FPI" in cat) else "dii" if "DII" in cat else None
            if key:
                out[key] = {"buy": _f(r.get("buyValue")), "sell": _f(r.get("sellValue")), "net": _f(r.get("netValue")),
                            "date": r.get("date")}
        if not out:
            raise ValueError("NSE sent no FII/DII rows")
        return out
    return _cached("fiidii", 3 * 3600, read)


def participant_oi(today=None):
    """FII index-futures long / short contracts of the last session (NSE participant-wise open interest)."""
    from news.fetch import _get

    today = today or datetime.now(IST).date()

    def read():
        d = today - timedelta(days=1)
        for _ in range(7):
            while d.weekday() >= 5:
                d -= timedelta(days=1)
            url = f"https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{d:%d%m%Y}.csv"
            try:
                text = _get(url).text
            except Exception:                                       # noqa: BLE001 - try the session before
                d -= timedelta(days=1)
                continue
            lines = [ln for ln in text.splitlines() if ln.strip()]
            head = next((i for i, ln in enumerate(lines) if ln.lower().startswith("client type")), None)
            if head is None:
                d -= timedelta(days=1)
                continue
            cols = [c.strip().lower() for c in lines[head].split(",")]
            for ln in lines[head + 1:]:
                vals = [v.strip() for v in ln.split(",")]
                if vals and vals[0].upper() == "FII":
                    row = dict(zip(cols, vals))
                    long_, short = _f(row.get("future index long")), _f(row.get("future index short"))
                    if long_ is None or short is None:
                        break
                    return {"date": d.isoformat(), "index_futures_long": long_, "index_futures_short": short,
                            "long_pct": round(long_ / (long_ + short) * 100, 1) if long_ + short else None}
            d -= timedelta(days=1)
        raise ValueError("no participant-wise open interest file in the last week")
    return _cached(f"participant_oi_{today:%Y%m%d}", 12 * 3600, read)


def large_deals():
    """{"as_of", "deals": {symbol: [{kind: bulk|block, client, side, qty, price}]}} - today's NSE large deals."""
    def read():
        d = _nse("/api/snapshot-capital-market-largedeal") or {}
        out = {}
        for key, kind in (("BULK_DEALS_DATA", "bulk"), ("BLOCK_DEALS_DATA", "block")):
            for r in d.get(key) or []:
                out.setdefault(str(r.get("symbol") or ""), []).append({
                    "kind": kind, "client": r.get("clientName"), "side": r.get("buySell"), "qty": _f(r.get("qty")),
                    "price": _f(r.get("watp")), "date": r.get("date")})
        return {"as_of": d.get("as_on_date"), "deals": out}
    return _cached("large_deals", 600, read)


# ---------------------------------------------------------------- the event calendar (you keep it on the page)
IMPACTS = ("HIGH", "MEDIUM", "LOW")


def load_events():
    try:
        items = json.loads(config.EVENTS_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return []
    return items if isinstance(items, list) else []


def clean_event(e):
    """A checked event dict, or raises ValueError with what is wrong."""
    if not isinstance(e, dict):
        raise ValueError("each event must be an object")
    title = str(e.get("title") or "").strip()[:120]
    if not title:
        raise ValueError("an event needs a title")
    try:
        day = date.fromisoformat(str(e.get("date") or ""))
    except ValueError:
        raise ValueError(f"{title}: the date must be YYYY-MM-DD") from None
    at = str(e.get("time") or "").strip()
    if at:
        if not re.fullmatch(r"\d{2}:\d{2}", at):
            raise ValueError(f"{title}: the time must be HH:MM (24-hour IST) or empty for all day")
        hh, mm = int(at[:2]), int(at[3:])
        if hh > 23 or mm > 59:
            raise ValueError(f"{title}: {at} is not a time")
    impact = str(e.get("impact") or "HIGH").upper()
    if impact not in IMPACTS:
        raise ValueError(f"{title}: impact must be HIGH, MEDIUM or LOW")
    symbols = e.get("symbols") or []
    if isinstance(symbols, str):
        symbols = [s for s in re.split(r"[,\s]+", symbols) if s]
    symbols = sorted({(s.strip().upper() if s.upper().endswith(".NS") else s.strip().upper() + ".NS") for s in symbols if s.strip()})
    return {"id": str(e.get("id") or uuid.uuid4().hex[:10]), "date": day.isoformat(), "time": at, "title": title,
            "impact": impact, "symbols": symbols}


def save_events(items):
    """Check and save the whole list (sorted by date and time). Returns the saved list."""
    clean = sorted((clean_event(e) for e in items), key=lambda e: (e["date"], e["time"] or "99:99", e["title"]))
    config.EVENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = config.EVENTS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(config.EVENTS_FILE)
    return clean


def events_on(day, events=None):
    return [e for e in (load_events() if events is None else events) if e.get("date") == day.isoformat()]


# ---------------------------------------------------------------- one stock
def candles(company):
    """5-minute candles of the last SESSIONS sessions, timestamps naive IST, oldest first."""
    from patterns.engine import load_candles

    df = load_candles(company, "5m")
    if df is None or df.empty:
        raise ValueError("no 5-minute candles")
    df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert(IST).dt.tz_localize(None)
    df["timestamp"] = ts
    df["volume"] = df["volume"].fillna(0)
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("timestamp")
    df = df.drop_duplicates("timestamp", keep="last")
    days = sorted(df["timestamp"].dt.date.unique())[-SESSIONS:]
    return df[df["timestamp"].dt.date.isin(days)].reset_index(drop=True)


def depth_many(codes):
    """{code: Angel One full quote, trimmed} for several stocks in one call."""
    from paper_trading import angel

    tokens = {}
    for c in codes:
        try:
            tokens[str(angel.instrument(c)["token"])] = c
        except Exception as exc:                                    # noqa: BLE001 - that stock goes without
            log.info("agents: no Angel One instrument for %s: %s", c, exc)
    out = {}
    for tok, q in angel.quotes(list(tokens)).items():
        d = q.get("depth") or {}
        buy = [x for x in d.get("buy") or [] if _f(x.get("price"))]
        sell = [x for x in d.get("sell") or [] if _f(x.get("price"))]
        t = angel.trade_time(q)
        out[tokens[tok]] = {
            "ltp": _f(q.get("ltp")), "exch_time": t.isoformat() if t else None,
            "upper_circuit": _f(q.get("upperCircuit")), "lower_circuit": _f(q.get("lowerCircuit")),
            "bid": _f(buy[0].get("price")) if buy else None, "ask": _f(sell[0].get("price")) if sell else None,
            "bid_qty": _f(buy[0].get("quantity")) if buy else None, "ask_qty": _f(sell[0].get("quantity")) if sell else None,
            "tot_buy_qty": _f(q.get("totBuyQuan")), "tot_sell_qty": _f(q.get("totSellQuan")),
            "volume": _f(q.get("tradeVolume")), "avg_price": _f(q.get("avgPrice")),
            "open": _f(q.get("open")), "high": _f(q.get("high")), "low": _f(q.get("low")), "close": _f(q.get("close")),
        }
    return out


def option_data(symbol, spot, today=None):
    """The nearest-expiry option chain of an F&O stock, summarised; {"fno": False} for others."""
    from options import chain as ch

    today = today or datetime.now(IST).date()
    if not ch.is_index(symbol) and symbol not in {u["symbol"] for u in ch.underlyings() if u["kind"] == "stock"}:
        return {"fno": False}
    exps = ch.expiries(symbol)
    if not exps:
        return {"fno": True, "error": "no open expiry"}
    exp = exps[0]
    c = ch.chain(symbol, exp, max_age=60)
    s = ch.summary(c)
    rows = s["rows"]
    spot = spot or s.get("spot")
    ce = lambda r, k="oi": (r.get("CE") or {}).get(k) or 0
    pe = lambda r, k="oi": (r.get("PE") or {}).get(k) or 0
    near_money = [r for r in rows if spot and abs(r["strike"] - spot) <= spot * WALL_PCT / 100]
    above = [r for r in near_money if r["strike"] >= spot]
    below = [r for r in near_money if r["strike"] <= spot]
    res = max(above, key=ce) if above else None
    sup = max(below, key=pe) if below else None
    atm_i = min(range(len(rows)), key=lambda i: abs(rows[i]["strike"] - (spot or 0))) if rows else 0
    near = rows[max(0, atm_i - 5):atm_i + 6]
    atm = rows[atm_i] if rows else {}
    ivs = [x for x in ((atm.get("CE") or {}).get("iv"), (atm.get("PE") or {}).get("iv")) if x]
    atm_iv = round(sum(ivs) / len(ivs), 2) if ivs else None
    out = {
        "fno": True, "expiry": exp.isoformat(), "expiry_today": exp == today, "spot": s.get("spot"),
        "stale": bool(c.get("stale")), "timestamp": c.get("timestamp"), "pcr": s.get("pcr"), "max_pain": s.get("max_pain"),
        "atm": s.get("atm"), "ce_oi": s.get("ce_oi"), "pe_oi": s.get("pe_oi"),
        "resistance": {"strike": res["strike"], "oi": ce(res), "chg_oi": ce(res, "chg_oi")} if res else None,
        "support": {"strike": sup["strike"], "oi": pe(sup), "chg_oi": pe(sup, "chg_oi")} if sup else None,
        "near_ce_chg_oi": sum(ce(r, "chg_oi") for r in near), "near_pe_chg_oi": sum(pe(r, "chg_oi") for r in near),
        "atm_iv": atm_iv, "days_to_expiry": s.get("days_to_expiry"),
    }
    out["iv_change"] = _iv_change(symbol, today, atm_iv)
    return out


def _iv_change(symbol, today, atm_iv):
    """ATM IV now minus the first ATM IV the agents saw today (points), remembering today's first."""
    if atm_iv is None:
        return None
    path = config.CACHE_DIR / f"iv_{today:%Y%m%d}.json"
    with _cache_lock:
        try:
            seen = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            seen = {}
        first = seen.get(symbol)
        if first is None:
            seen[symbol] = atm_iv
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(seen), encoding="utf-8")
            return None
    return round(atm_iv - first, 2)


def delivery_table(today=None):
    """{symbol: {pct, as_of, delivery_qty, traded_qty}} of the last session - NSE's full bhavcopy (EQ series)."""
    from news.fetch import _get

    today = today or datetime.now(IST).date()

    def read():
        d = today - timedelta(days=1)
        for _ in range(7):
            while d.weekday() >= 5:
                d -= timedelta(days=1)
            url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d:%d%m%Y}.csv"
            try:
                text = _get(url).text
            except Exception:                                       # noqa: BLE001 - a holiday: the session before
                d -= timedelta(days=1)
                continue
            lines = text.splitlines()
            cols = [c.strip().upper() for c in lines[0].split(",")] if lines else []
            if "DELIV_PER" not in cols:
                d -= timedelta(days=1)
                continue
            out = {}
            for ln in lines[1:]:
                row = dict(zip(cols, (v.strip() for v in ln.split(","))))
                if row.get("SERIES") != "EQ":
                    continue
                pct = _f(row.get("DELIV_PER"))
                if pct is not None:
                    out[row["SYMBOL"]] = {"pct": pct, "as_of": d.isoformat(), "delivery_qty": _f(row.get("DELIV_QTY")),
                                          "traded_qty": _f(row.get("TTL_TRD_QNTY"))}
            return out
        raise ValueError("no NSE bhavcopy in the last week")
    return _cached(f"delivery_{today:%Y%m%d}", 12 * 3600, read)


def delivery(symbol, today=None):
    """Delivery % of the last session."""
    row = delivery_table(today).get(symbol)
    if row is None:
        raise ValueError(f"{symbol} is not in NSE's last bhavcopy")
    return row


def news(company, board, now):
    """The stock's NSE filings and news (30 days, with the app's sentiment), and which are fresh (since last close)."""
    from news import fetch

    sn = fetch.stock_news(company)
    since = last_close(now)
    items = []
    for a in sn.get("announcements") or []:
        s = a.get("sentiment") or {}
        items.append({"kind": "filing", "title": a.get("subject") or "", "time": a.get("time"), "label": s.get("label"),
                      "score": s.get("score"), "important": bool(a.get("important"))})
    for n in sn.get("news") or []:
        s = n.get("sentiment") or {}
        items.append({"kind": "news", "title": n.get("title") or "", "time": n.get("time"), "label": s.get("label"),
                      "score": s.get("score"), "source": n.get("source")})
    items.sort(key=lambda x: when(x["time"]) or datetime.min.replace(tzinfo=IST), reverse=True)
    fresh = [x for x in items if (when(x["time"]) or since) > since]
    return {"since": since.isoformat(), "fresh": fresh[:25], "older": [x for x in items if x not in fresh][:15],
            "board": [{"title": n.get("title"), "label": n.get("label")} for n in (board or {}).get("news") or []][:8],
            "errors": sn.get("errors") or []}


# ---------------------------------------------------------------- the app's other components (stocks and indices)
def _naive(df):
    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert(IST).dt.tz_localize(None)
    df = df.copy()
    df["timestamp"] = ts
    return df


def history5(asset):
    """The stored 5-minute candles (database: about a year for a stock, years for an index), naive IST, oldest first."""
    from prediction.data import load_historical_candles

    df = load_historical_candles(asset)
    if df is None or df.empty:
        raise ValueError("no stored 5-minute history")
    df = _naive(df[["timestamp", "open", "high", "low", "close", "volume"]])
    return df.dropna(subset=["open", "close"]).sort_values("timestamp").reset_index(drop=True)


def daily_rows(asset, n=260):
    """The last n daily candles (date, open, high, low, close), oldest first."""
    from prediction import indices

    if indices.is_index(asset):
        df = indices.daily(asset)
    else:
        from market.models import DailyData
        rows = list(DailyData.objects.filter(company=asset).order_by("-date")
                    .values_list("date", "open", "high", "low", "close")[:n])
        df = pd.DataFrame(rows[::-1], columns=["date", "open", "high", "low", "close"])
    if df.empty:
        raise ValueError("no daily history")
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    return df.tail(n).reset_index(drop=True)


def behaviour_profile(code):
    """The Stock Behaviour page's profile of one stock (3 years): every weekday, session and index up / down days."""
    from market import behaviour_data
    from market.stock_behaviour import Engine, Filters

    d = behaviour_data.load()
    if d is None:
        raise ValueError("Stock Behaviour data is not built (manage.py build_behaviour)")
    prof = Engine(d, Filters()).profile(code)
    if prof is None:
        raise ValueError(f"{code} is not in the Stock Behaviour data")
    return prof


def ml_forecast(asset):
    """The Stock Prediction page's walk-forward tested models: {"intraday": [...], "daily": [...]} or reasons."""
    from prediction import engine as ml

    out = {}
    for tf in ("intraday", "daily"):
        try:
            p = ml.predict_stock(asset, tf)
        except ml.NotTrained as exc:
            out[tf] = {"available": False, "reason": str(exc)[:160]}
            continue
        out[tf] = {"available": True, "forecasts": [
            {"in": f["label"], "direction": f["direction"], "ret_pct": _f(f["predicted_return_pct"]), "p_up": _f(f["p_up"]),
             "edge": bool(f["edge"]), "dir_acc": _f(f["dir_acc"]), "baseline_acc": _f(f["baseline_acc"]), "model": f["model"]}
            for f in p["forecasts"]]}
    return out


def candle_predict(asset):
    """The Candle Predictor page: patterns tested on this stock's own history, and the analog forecast."""
    from patterns import engine

    r = engine.predict(asset, "5m")
    main = engine.INTERVALS["5m"]["main"]

    def stat(s):
        m = s["horizons"].get(main, {})
        return {"pattern": s["name"], "direction": s["direction"], "reliable": bool(s["reliable"]), "samples": m.get("n", 0),
                "win_pct": _f(m.get("win_pct")), "t_stat": _f(m.get("t"))}

    f = r.get("forecast") or {}
    bt = (r.get("backtest") or {}).get("horizons", {})
    return {"active": [stat(s) for s in r["active"]], "vote": _f(r.get("pattern_vote")),
            "reliable_library": [stat(s) for s in r["library"] if s["reliable"]][:8],
            "analog": [{"in": h["label"], "p_up": _f(h["p_up"]), "ret_pct": _f(h["ret_pct"]),
                        "accuracy": _f(bt.get(h["bars"], {}).get("accuracy")),
                        "baseline": _f(bt.get(h["bars"], {}).get("baseline"))} for h in (f.get("horizons") or [])],
            "neighbors": f.get("neighbors")}


def track_record(code):
    """Claude Orders' past picks of this stock, replayed both ways (claude_learn), and the profit / loss count."""
    from paper_trading import claude_learn, claude_record

    both = (claude_learn.summary().get("stocks") or {}).get(code)
    return {"both_ways": both, "record": claude_record.records().get(code)}


# ---------------------------------------------------------------- the run's reads
# the Live page's lists the stocks are picked from: key, name, its tag in Day.why, what being on it counts
LIVE_LISTS = (("pdh", "PDH", "PDH scan", 3), ("pdl", "PDL", "PDL scan", 3), ("oi", "OI", "open interest", 2),
              ("value", "Most active by value", "most active by value", 2),
              ("volume", "Most active by volume", "most active by volume", 1),
              ("gainers", "Top gainers", "top gainer", 1), ("losers", "Top losers", "top loser", 1))


def live_quotes(live):
    """{code: (price, % from the previous close)} as the Live page's lists give them (open interest has no %)."""
    scan = ("nsecode", "scan-column-default-close", "scan-column-default-percent-change")
    out = {}
    for key, (sym, price, pct) in (("gainers", ("symbol", "ltp", "net_price")), ("loosers", ("symbol", "ltp", "net_price")),
                                   ("most_active_value", ("symbol", "lastPrice", "pChange")),
                                   ("most_active_volume", ("symbol", "lastPrice", "pChange")),
                                   ("pdh_data", scan), ("pdl_data", scan), ("open_intrest", ("symbol", "underlyingValue", None))):
        for r in live.get(key) or []:
            if r.get(sym):
                out.setdefault(f"{r[sym]}.NS", (r.get(price), r.get(pct) if pct else None))
    return out


def _tag_movers(day, c):
    """Day tags only the 12 biggest gainers and losers, on a strong day all of them far gone already: tag the 12 biggest
    still under chase_pct too."""
    from paper_trading import claude_board as board

    for key, word, sign in (("gainers", "top gainer", 1), ("loosers", "top loser", -1)):
        rows = [r for r in day.live.get(key) or [] if 0 < sign * (r.get("net_price") or 0) < c["chase_pct"]
                and board.turnover_lakh(r.get("turnover")) >= board.TURNOVER_MIN]
        known = set(board.five_x_stocks().filter(code__in=[f"{r['symbol']}.NS" for r in rows]).values_list("code", flat=True))
        rows = [r for r in sorted(rows, key=lambda r: -sign * r["net_price"]) if f"{r['symbol']}.NS" in known]
        for r in rows[:board.TOP_MOVERS]:
            code = f"{r['symbol']}.NS"
            if code not in day.codes:
                day.codes.append(code)
            why = day.why.setdefault(code, [])
            if not any(word in w for w in why):
                why.append(f"Live: {word} {r['net_price']:+.2f}%")


def live_lists(day, c=None):
    """The Live page's seven lists: [{"key", "name", "codes", "near"}]. codes: its stocks with 5x margin over min_price,
    the ones on several lists first; the first `near` of them are still under chase_pct from the previous close."""
    c = c or config.cfg()
    _tag_movers(day, c)
    quotes = live_quotes(day.live)
    far = lambda code: abs(quotes.get(code, (None, None))[1] or 0) >= c["chase_pct"]
    cheap = lambda code: 0 < (quotes.get(code, (None, None))[0] or 0) < c["min_price"]
    tags = {code: " ".join(day.why.get(code, [])) for code in day.codes if not cheap(code)}
    count = {code: sum(w for _, _, tag, w in LIVE_LISTS if tag in text) for code, text in tags.items()}
    out = []
    for key, name, tag, _ in LIVE_LISTS:
        codes = sorted((x for x in tags if tag in tags[x]), key=lambda x: (far(x), -count[x]))     # ties: the page's order
        out.append({"key": key, "name": name, "codes": codes, "near": sum(not far(x) for x in codes)})
    return out


def rank(lists):
    """The stocks to check, best first: the lists take turns, each giving its best stock not taken yet, so that every
    list is used. Stocks already chase_pct or more from their previous close come after all the others (that move has
    happened)."""
    out = []
    for part in (lambda x: x["codes"][:x["near"]], lambda x: x["codes"][x["near"]:]):
        queues = [list(part(x)) for x in lists]
        while any(queues):
            for q in queues:
                while q and q[0] in out:
                    q.pop(0)
                if q:
                    out.append(q.pop(0))
    return out


def market(day, now):
    """The market-wide inputs of one run."""
    from ai_prediction import tools

    missing = []
    ctx = _try(missing, "NIFTY / BANK NIFTY / VIX today", tools.get_market_context, {}) or {}
    return {
        "now": now.isoformat(), "summary": day.summary, "nifty": day.market, "backdrop": day.backdrop(),
        "indices_today": {k: (v or {}).get("today") for k, v in (ctx.get("indices") or {}).items()},
        "fiidii": _try(missing, "FII/DII flows (NSE)", fii_dii),
        "participant_oi": _try(missing, "FII index futures positions (NSE)", lambda: participant_oi(now.date())),
        "deals": _try(missing, "bulk / block deals (NSE)", large_deals, {}) or {},
        "events": events_on(now.date()),
        "missing": missing,
    }


def stock(day, code, now, depth=None, deals=None):
    """Everything the agents read about one stock."""
    from ai_prediction import tools

    missing = []
    c = tools.find_company(code)
    sym = c.code.removesuffix(".NS")
    b = {"code": c.code, "symbol": sym, "name": c.name, "sector": c.sector or "",
         "why": [w.removeprefix("Live: ") for w in day.why.get(c.code, [])], "missing": missing}
    b["quote"] = _try(missing, "live quote", lambda: tools.get_live_quote(c.code), {}) or {}
    b["candles"] = _try(missing, "5-minute candles", lambda: candles(c), pd.DataFrame())
    b["board"] = _try(missing, "signal board", lambda: day.signal_board(c.code), {}) or {}
    b["daily"] = _try(missing, "daily history", lambda: tools.get_daily_history(c.code, days=30).get("indicators"), {}) or {}
    b["depth"] = (depth or {}).get(c.code)
    if b["depth"] is None:
        missing.append("market depth (Angel One): no quote")
    price = b["quote"].get("ltp") or (b["depth"] or {}).get("ltp")
    b["options"] = _try(missing, "option chain", lambda: option_data(sym, price, now.date()))
    b["delivery"] = _try(missing, "delivery % (NSE)", lambda: delivery(sym, now.date()))
    b["news"] = _try(missing, "news", lambda: news(c, b["board"], now), {}) or {}
    b["deals"] = ((deals or {}).get("deals") or {}).get(sym, [])
    b["history5"] = _try(missing, "stored 5-minute history", lambda: history5(c))
    b["daily_rows"] = _try(missing, "daily history (ranges)", lambda: daily_rows(c))
    b["behaviour"] = _try(missing, "Stock Behaviour profile", lambda: behaviour_profile(c.code))
    b["ml"] = _try(missing, "Stock Prediction models", lambda: ml_forecast(c))
    b["patterns"] = _try(missing, "Candle Predictor", lambda: candle_predict(c))
    b["record"] = _try(missing, "Claude Orders track record", lambda: track_record(c.code))
    b["kind"] = "stock"
    return b
