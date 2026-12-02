"""The seven analysts. Each reads the stock's data bundle (data.stock) and returns the common analyst schema:

  {agent, name, direction: BULLISH | BEARISH | NEUTRAL, score: -100..100 (+ = up, - = down), confidence: 0..100,
   summary, evidence: [facts with numbers], warnings: [caveats], missing: [data it could not read], ...extras}

A confidence of 0 means the analyst had nothing to go on; it is then left out of the weighted score.
"""
import re
from datetime import datetime, time, timedelta

from prediction.market_time import IST

from . import config
from . import indicators as ind
from .data import when

BUILDUPS = {"long build-up": 30, "short covering": 20, "short build-up": -30, "long unwinding": -20}
INDEX_SILENT = ("volume", "news", "behaviour", "board", "record", "live")


def report(agent, score, confidence, summary, evidence=(), warnings=(), missing=(), **extra):
    score = int(round(max(-100, min(100, score or 0))))
    direction = "BULLISH" if score >= 20 else "BEARISH" if score <= -20 else "NEUTRAL"
    return {"agent": agent, "name": config.NAMES[agent], "direction": direction, "score": score,
            "confidence": int(round(max(0, min(100, confidence or 0)))), "summary": summary, "evidence": list(evidence),
            "warnings": list(warnings), "missing": list(missing), **extra}


def _clamp(x, lim):
    return max(-lim, min(lim, x))


def _word(score):
    return "bullish" if score >= 20 else "bearish" if score <= -20 else "neutral"


def _signal(board, name):
    return next((s for s in (board or {}).get("signals") or [] if s.get("signal") == name), None)


def _vote(points):
    return {"up": 1, "down": -1}.get(points, 0)


def _prev(b):
    q, lv = b.get("quote") or {}, (b.get("board") or {}).get("levels") or {}
    p = q.get("previous_day") or {}
    return (lv.get("pdh") or p.get("high"), lv.get("pdl") or p.get("low"), lv.get("pdc") or p.get("close"))


def _pivots(b):
    pv = (b.get("daily") or {}).get("pivots_for_next_session")
    if pv and pv.get("P"):
        return {k: pv[k] for k in ("P", "R1", "R2", "R3", "S1", "S2", "S3") if pv.get(k) is not None}
    p = (b.get("quote") or {}).get("previous_day") or {}
    if p.get("high") and p.get("low") and p.get("close"):
        return {k: round(v, 2) for k, v in ind.pivots(p["high"], p["low"], p["close"]).items()}
    return {}


def _completed(df, now):
    """Drop the last candle while it is still forming."""
    if df is None or df.empty or now is None:
        return df
    naive = now.astimezone(IST).replace(tzinfo=None)
    return df[df["timestamp"] + timedelta(minutes=5) <= naive] if len(df) > 1 else df


# ---------------------------------------------------------------- Technical Analyst
def technical(b, now=None):
    df = b.get("candles")
    if df is None or len(df) < 60:
        return report("technical", 0, 0, "Not enough candles for the indicators.", missing=["5-minute candles (60+ needed)"])
    tf, warnings = {}, []
    for label, frame in (("5m", df), ("15m", ind.resample_15m(df))):
        close = frame["close"]
        c = float(close.iloc[-1])
        vwap = float(ind.session_vwap(frame).iloc[-1])
        e9, e21, e50 = (ind.last(ind.ema(close, n)) for n in (9, 21, 50))
        r = ind.last(ind.rsi(close))
        line, sig, hist = ind.macd(close)
        ml, ms, mh = ind.last(line), ind.last(sig), ind.last(hist)
        mh_prev = float(hist.iloc[-2]) if len(hist) > 1 else mh
        st_line, st_dir = ind.supertrend(frame)
        sd, sl = int(st_dir.iloc[-1]), ind.last(st_line)
        votes = [
            (1 if c > vwap * 1.0005 else -1 if c < vwap * 0.9995 else 0, f"close {c:.2f} vs VWAP {vwap:.2f}"),
            (1 if e9 > e21 > e50 else -1 if e9 < e21 < e50 else 0, f"EMA 9/21/50 {e9:.2f} / {e21:.2f} / {e50:.2f}"),
            (1 if r >= 55 else -1 if r <= 45 else 0, f"RSI(14) {r:.0f}"),
            (1 if ml > ms else -1 if ml < ms else 0,
             f"MACD {ml:+.2f} vs signal {ms:+.2f} (histogram {'rising' if mh > mh_prev else 'falling'})"),
            (sd, f"Supertrend {'up' if sd == 1 else 'down'} at {sl:.2f}"),
        ]
        if r >= 70:
            warnings.append(f"RSI {r:.0f} on {label}: overbought.")
        elif r <= 30:
            warnings.append(f"RSI {r:.0f} on {label}: oversold.")
        tf[label] = {"score": sum(v for v, _ in votes) / len(votes) * 100, "text": "; ".join(t for _, t in votes),
                     "vwap": vwap, "ema21": e21, "supertrend": sl, "close": c}
    day = ind.today(df)
    orh, orl = ind.opening_range(day)
    piv = _pivots(b)
    c = tf["5m"]["close"]
    sess = []
    if orh and orl:
        sess.append(1 if c > orh else -1 if c < orl else 0)
    if piv.get("P"):
        sess.append(1 if c > piv["P"] else -1)
    sess_score = sum(sess) / len(sess) * 100 if sess else 0
    s5, s15 = tf["5m"]["score"], tf["15m"]["score"]
    agree = (s5 > 0 and s15 > 0) or (s5 < 0 and s15 < 0)
    if agree:
        score = 0.4 * s5 + 0.4 * s15 + 0.2 * sess_score
        conf = 55 + 0.4 * min(abs(s5), abs(s15))
    else:
        score = 0.2 * (s5 + s15) + 0.1 * sess_score
        conf = 30
        warnings.append(f"5m ({s5:+.0f}) and 15m ({s15:+.0f}) disagree - setups are stronger when they agree.")
    evidence = [f"5m: {tf['5m']['text']}.", f"15m: {tf['15m']['text']}."]
    if orh and orl:
        evidence.append(f"Opening range {orl:.2f}-{orh:.2f}; close {c:.2f} is "
                        + ("above it." if c > orh else "below it." if c < orl else "inside it."))
    if piv:
        evidence.append("Pivots: " + ", ".join(f"{k} {v:.2f}" for k, v in piv.items()) + f"; close {c:.2f} is "
                        + ("above" if c > piv.get("P", c) else "below") + " the pivot.")
    summary = (f"Both timeframes {_word(score)}" if agree else "Timeframes disagree") \
        + f": 5m {s5:+.0f}, 15m {s15:+.0f}" + (f", session {sess_score:+.0f}." if sess else ".")
    levels = {"vwap": round(tf["5m"]["vwap"], 2), "ema21_5m": round(tf["5m"]["ema21"], 2),
              "supertrend_5m": round(tf["5m"]["supertrend"], 2), "supertrend_15m": round(tf["15m"]["supertrend"], 2),
              "or_high": orh, "or_low": orl, "pivots": piv}
    return report("technical", score, conf, summary, evidence, warnings, timeframes_agree=agree, levels=levels)


# ---------------------------------------------------------------- Price Action / Pattern Agent
def _breakout(day, level, side, avg_vol):
    """Status of a break of `level` today: none | rejected | at risk | confirmed | failed (side +1 = above, -1 = below)."""
    if not level or day.empty:
        return "none", ""
    closes = day["close"].to_numpy()
    beyond = closes > level if side > 0 else closes < level
    if not beyond.any():
        touched = (day["high"] > level).any() if side > 0 else (day["low"] < level).any()
        return ("rejected", "traded through it but no 5-minute close beyond") if touched else ("none", "")
    if not beyond[-1]:
        return "failed", "closed beyond it earlier, now back inside"
    run = 0
    for x in beyond[::-1]:
        if not x:
            break
        run += 1
    start = len(beyond) - run
    vol = float(day["volume"].iloc[start])
    ratio = vol / avg_vol if avg_vol else None
    detail = f"{run} close{'s' if run > 1 else ''} beyond" + (f", break candle volume {ratio:.1f}x average" if ratio else "")
    if run >= 2 and ratio is not None and ratio >= 1.2:
        return "confirmed", detail
    return "at risk", detail + " - could still be a fake-out"


def price_action(b, now=None):
    df = b.get("candles")
    day = ind.today(df) if df is not None else None
    if day is None or day.empty:
        return report("price_action", 0, 0, "No candles today.", missing=["5-minute candles today"])
    q, board = b.get("quote") or {}, b.get("board") or {}
    pdh, pdl, pdc = _prev(b)
    orh, orl = ind.opening_range(day)
    recent = df.tail(60)
    highs, lows = ind.swings(recent)
    struct = ind.structure(highs, lows)
    v = _completed(df, now)["volume"].tail(21).head(20).mean()
    avg_vol = float(v) if v == v else 0.0                            # NaN (no candles) -> 0
    c = float(day["close"].iloc[-1])
    score, evidence, warnings, conf_items = 0.0, [], [], 0
    sv = {"UP": 25, "DOWN": -25}.get(struct, 0)
    score += sv
    if len(highs) >= 2 and len(lows) >= 2:
        evidence.append(f"Structure {struct}: swing highs {highs[-2][1]:.2f} then {highs[-1][1]:.2f}, swing lows "
                        f"{lows[-2][1]:.2f} then {lows[-1][1]:.2f}.")
    if sv:
        conf_items += 1
    breaks = []
    for name, level, side, w in (("previous-day high", pdh, 1, 30), ("opening-range high", orh, 1, 20),
                                 ("previous-day low", pdl, -1, 30), ("opening-range low", orl, -1, 20)):
        status, detail = _breakout(day, level, side, avg_vol)
        if status == "none":
            continue
        kind = "breakout above" if side > 0 else "breakdown below"
        pts = {"confirmed": w, "at risk": w / 3, "failed": -w * 0.8, "rejected": -w / 3}[status] * side
        score += pts
        breaks.append({"level": name, "price": round(level, 2), "status": status, "kind": kind})
        evidence.append(f"{kind.capitalize()} the {name} {level:.2f}: {status} ({detail}).")
        if status in ("confirmed", "failed"):
            conf_items += 1
        if status == "at risk":
            warnings.append(f"The {kind} of the {name} {level:.2f} is not confirmed yet - fake-out risk.")
    gap = q.get("gap_pct")
    if gap is not None and abs(gap) >= 0.5 and pdc:
        lo, hi = float(day["low"].min()), float(day["high"].max())
        if gap > 0:
            held = lo > pdc
            score += 10 if held else -10
            evidence.append(f"Gap up {gap:+.2f}%: {'held - the low ' + format(lo, '.2f') + ' stayed above' if held else 'filled - traded back to'} the previous close {pdc:.2f}.")
        else:
            held = hi < pdc
            score += -10 if held else 10
            evidence.append(f"Gap down {gap:+.2f}%: {'held - the high ' + format(hi, '.2f') + ' stayed below' if held else 'filled - traded back to'} the previous close {pdc:.2f}.")
    # candle patterns and the analog forecast are the Candle Predictor Agent's (components.py)
    conf = min(85, 35 + 12 * conf_items)
    lead = next((x for x in breaks if x["status"] in ("confirmed", "failed")), breaks[0] if breaks else None)
    summary = f"Structure {struct}" + (f"; {lead['kind']} the {lead['level']} {lead['status']}" if lead else "") + "."
    levels = {"pdh": pdh, "pdl": pdl, "pdc": pdc, "or_high": orh, "or_low": orl,
              "day_high": float(day["high"].max()), "day_low": float(day["low"].min()),
              "swing_high": highs[-1][1] if highs else None, "swing_low": lows[-1][1] if lows else None}
    return report("price_action", score, conf, summary, evidence, warnings, structure=struct, breakouts=breaks, levels=levels)


# ---------------------------------------------------------------- Volume & Order Flow Agent
def volume(b, now):
    df = b.get("candles")
    q, d, daily = b.get("quote") or {}, b.get("depth") or {}, b.get("daily") or {}
    done = _completed(df, now) if df is not None else None
    day = ind.today(done) if done is not None and not done.empty else None
    if day is None or day.empty or len(done) < 22:
        return report("volume", 0, 0, "Not enough candles to judge participation.", missing=["5-minute volume"])
    missing, evidence, warnings = [], [], []
    score, conf = 0.0, 40
    last = done.iloc[-1]
    avg20 = float(done["volume"].iloc[-21:-1].mean() or 0)
    ratio = float(last["volume"]) / avg20 if avg20 else None
    if ratio is not None:
        evidence.append(f"Last 5-minute candle ({last['timestamp']:%H:%M}) volume {int(last['volume']):,} = {ratio:.1f}x the "
                        f"20-candle average {int(avg20):,}.")
        if ratio >= 1.5:
            score += 15 * (1 if last["close"] > last["open"] else -1 if last["close"] < last["open"] else 0)
    up = float(day.loc[day["close"] > day["open"], "volume"].sum())
    dn = float(day.loc[day["close"] < day["open"], "volume"].sum())
    if up + dn:
        share = up / (up + dn)
        score += _clamp((share - 0.5) * 120, 30)
        evidence.append(f"Today's volume on up candles {up / (up + dn) * 100:.0f}% vs down candles {dn / (up + dn) * 100:.0f}%.")
    ltp, vwap = q.get("ltp"), q.get("vwap")
    if ltp and vwap:
        dev = (ltp - vwap) / vwap * 100
        score += _clamp(dev * 40, 25)
        evidence.append(f"Price {ltp:.2f} is {dev:+.2f}% from VWAP {vwap:.2f}.")
        if abs(dev) >= 1.5:
            warnings.append(f"{dev:+.2f}% from VWAP - stretched; moves this far tend to snap back.")
    tb, ts = d.get("tot_buy_qty"), d.get("tot_sell_qty")
    if tb and ts:
        imb = tb / (tb + ts)
        score += _clamp((imb - 0.5) * 100, 20)
        evidence.append(f"Pending orders: buy {int(tb):,} vs sell {int(ts):,} shares ({imb * 100:.0f}% buy side).")
        conf += 10
    else:
        missing.append("bid / ask quantities (Angel One)")
    pace = None
    avg_day, so_far = daily.get("avg_volume_20d"), q.get("volume_so_far")
    if avg_day and so_far and now:
        t = now.astimezone(IST)
        elapsed = (t - datetime.combine(t.date(), time(9, 15), tzinfo=IST)).total_seconds() / (375 * 60)
        frac = max(0.05, min(1.0, elapsed))
        pace = so_far / (avg_day * frac)
        evidence.append(f"Volume so far {int(so_far):,} = {pace:.2f}x the normal pace (20-day average {int(avg_day):,} a day).")
        conf += 10 if pace >= 1 else 0
        chg = q.get("change_pct")
        if chg is not None and abs(chg) >= 1 and pace < 0.7:
            warnings.append(f"Weak move: {chg:+.2f}% today on {pace:.2f}x normal volume - low participation.")
            score *= 0.6
    dv = b.get("delivery")
    if dv and dv.get("pct") is not None:
        evidence.append(f"Delivery {dv['pct']:.1f}% of traded quantity ({dv.get('as_of') or 'last session'}).")
    else:
        missing.append("delivery % (NSE)")
    summary = f"Participation {_word(score)}" + (f", volume pace {pace:.2f}x" if pace is not None else "") + "."
    return report("volume", score, min(conf, 80), summary, evidence, warnings, missing, volume_pace=pace, last_volume_ratio=ratio)


# ---------------------------------------------------------------- Options Data Agent
def options(b, now=None):
    o = b.get("options")
    if not o:
        return report("options", 0, 0, "No option chain could be read.", missing=["option chain (NSE)"])
    if not o.get("fno"):
        return report("options", 0, 0, "Not an F&O stock - no option chain.", missing=["not an F&O stock"])
    if o.get("error"):
        return report("options", 0, 0, f"Option chain: {o['error']}.", missing=["option chain"])
    spot = o.get("spot") or (b.get("quote") or {}).get("ltp")
    score, evidence, warnings, conf = 0.0, [], [], 50
    pcr = o.get("pcr")
    if pcr is not None:
        score += 20 if pcr > 1.3 else 8 if pcr >= 1.0 else -8 if pcr >= 0.7 else -20
        evidence.append(f"PCR (open interest) {pcr:.2f}: puts {int(o.get('pe_oi') or 0):,} vs calls {int(o.get('ce_oi') or 0):,} "
                        "- " + ("put writers dominate (support)." if pcr >= 1 else "call writers dominate (resistance)."))
    ce, pe = o.get("near_ce_chg_oi") or 0, o.get("near_pe_chg_oi") or 0
    if abs(ce) + abs(pe):
        rel = (pe - ce) / (abs(pe) + abs(ce))
        score += 25 * rel
        evidence.append(f"Change in OI near the money today: calls {ce:+,}, puts {pe:+,} - "
                        + ("put writing (bullish)." if rel > 0.2 else "call writing (bearish)." if rel < -0.2 else "balanced."))
    res, sup = o.get("resistance"), o.get("support")
    if res and spot:
        dist = (res["strike"] - spot) / spot * 100
        evidence.append(f"Highest call OI above the price: {res['strike']:g} ({int(res['oi']):,}), {dist:.2f}% away - resistance.")
        if dist <= 0.5:
            score -= 10
            warnings.append(f"Call wall {res['strike']:g} is only {dist:.2f}% above - little room up.")
    if sup and spot:
        dist = (spot - sup["strike"]) / spot * 100
        evidence.append(f"Highest put OI below the price: {sup['strike']:g} ({int(sup['oi']):,}), {dist:.2f}% away - support.")
        if dist <= 0.5:
            score += 10
            warnings.append(f"Put wall {sup['strike']:g} is only {dist:.2f}% below - little room down.")
    if o.get("max_pain") and spot:
        evidence.append(f"Max pain {o['max_pain']:g} vs price {spot:.2f} (expiry {o.get('expiry')}, "
                        f"{o.get('days_to_expiry')} days).")
    if o.get("atm_iv") is not None:
        evidence.append(f"ATM IV {o['atm_iv']:.1f}%" + (f" ({o['iv_change']:+.1f} points since the first read today)."
                                                         if o.get("iv_change") is not None else " (first read today)."))
    oi = _signal(b.get("board"), "Open interest")
    build = None
    if oi:
        m = re.search(r"(long build-up|short build-up|short covering|long unwinding)", oi.get("detail") or "", re.I)
        if m:
            build = m.group(1).lower()
            score += BUILDUPS[build]
            conf += 10
            evidence.append(f"Futures open interest: {oi['detail']}.")
    if o.get("expiry_today"):
        warnings.append(f"Expiry day: prices tend to pin near max pain {o.get('max_pain')} and premiums decay fast.")
    if o.get("stale"):
        warnings.append("The option chain is an older copy (NSE refused a fresh one).")
        conf -= 20
    summary = f"Options {_word(score)}" + (f": PCR {pcr:.2f}" if pcr is not None else "") \
        + (f", {build}" if build else "") + (f", support {sup['strike']:g} / resistance {res['strike']:g}" if sup and res else "") + "."
    levels = {"support": sup["strike"] if sup else None, "resistance": res["strike"] if res else None, "max_pain": o.get("max_pain")}
    return report("options", score, conf, summary, evidence, warnings, buildup=build, levels=levels)


# ---------------------------------------------------------------- Market Context Agent
def _sign(x, dead=0.0):
    return 0 if x is None or abs(x) <= dead else (1 if x > 0 else -1)


def market_context(b, mk):
    board, q = b.get("board") or {}, b.get("quote") or {}
    nifty = mk.get("nifty") or {}
    bd = mk.get("backdrop") or {}
    br = bd.get("breadth") or {}
    today = mk.get("indices_today") or {}
    evidence, warnings, missing = [], [], []
    mscore = 0.0
    if nifty.get("day_pct") is not None:
        mscore += _clamp(nifty["day_pct"] * 30, 25) + _clamp((nifty.get("last30_pct") or 0) * 50, 10)
        evidence.append(f"NIFTY {nifty['day_pct']:+.2f}% from its open, {nifty.get('last30_pct') or 0:+.2f}% in the last 30 minutes.")
    else:
        missing.append("NIFTY today")
    bank = today.get("NIFTY BANK") or {}
    if bank.get("change_pct") is not None:
        evidence.append(f"BANK NIFTY {bank['change_pct']:+.2f}% vs the previous close.")
    sector = _signal(board, "Sector index")
    sv = _vote((sector or {}).get("points")) * 20
    mscore += sv
    if sector:
        evidence.append(f"Sector: {sector['detail']}.")
    else:
        missing.append("sector index")
    if br.get("total"):
        mscore += (br.get("up", 0) - br.get("down", 0)) / br["total"] * 15
        evidence.append(f"Breadth: {br.get('up', 0)} of {br['total']} NSE indices up, {br.get('down', 0)} down.")
    if br.get("vix_pct") is not None:
        evidence.append(f"India VIX {br['vix_pct']:+.2f}%.")
        if br["vix_pct"] >= 2:
            mscore -= 5
            warnings.append("Volatility is rising - risk-off.")
        elif br["vix_pct"] <= -2:
            mscore += 5
    score = mscore                     # global markets and Stock Behaviour have agents of their own (components.py)
    market_dir = _sign(mscore, 5)
    chg = q.get("change_pct")
    above_vwap = (q.get("ltp") or 0) > (q.get("vwap") or 0) if q.get("vwap") else None
    stock_dir = _sign(chg, 0.1)
    if stock_dir and above_vwap is not None and (above_vwap is True) != (stock_dir > 0):
        stock_dir = 0                                       # down on the day but back above VWAP (or the reverse)
    alignment = "MIXED" if not market_dir or not stock_dir else ("WITH" if market_dir == stock_dir else "AGAINST")
    if chg is not None:
        evidence.append(f"The stock: {chg:+.2f}% vs its previous close, {'above' if above_vwap else 'below'} VWAP - "
                        f"{alignment.lower()} the market.")
    conf = 60 if not missing else 40
    summary = f"Market and sector {_word(mscore)} ({mscore:+.0f}); the stock moves {alignment.lower()} them."
    return report("market", score, conf, summary, evidence, warnings, missing, market_alignment=alignment,
                  market_score=round(mscore))


# ---------------------------------------------------------------- News & Sentiment Agent
RESULTS = re.compile(r"financial result|outcome of board meeting|board meeting|quarterly result|earnings", re.I)


def news(b, mk, now):
    n = b.get("news") or {}
    fresh = n.get("fresh") or []
    code = b.get("code")
    events = [e for e in mk.get("events") or [] if code in (e.get("symbols") or [])]
    market_events = [e for e in mk.get("events") or [] if not e.get("symbols") and e.get("impact") == "HIGH"]
    deals = b.get("deals") or []
    evidence, warnings = [], []
    score = 0.0
    for it in fresh[:12]:
        score += _clamp(it.get("score") or 0, 3) * 12
        t = when(it.get("time"))
        evidence.append((f"{t:%d %b %H:%M} " if t else "")
                        + f"[{it.get('label') or 'neutral'}] {it.get('kind')}: {(it.get('title') or '')[:140]}")
    score = _clamp(score, 60)
    risk, why = "LOW", []
    today = now.astimezone(IST).date()
    for e in events:
        if e.get("impact") == "HIGH":
            risk = "HIGH"
        elif risk == "LOW" and e.get("impact") == "MEDIUM":
            risk = "MEDIUM"
        why.append(f"Calendar: {e['title']}" + (f" at {e['time']}" if e.get("time") else " (today)") + f" - {e['impact']} impact.")
    for it in fresh:
        t = when(it.get("time"))
        if it.get("kind") == "filing" and RESULTS.search(it.get("title") or "") and t and t.date() == today:
            risk = "HIGH"
            why.append(f"Results / board-meeting filing today: {it['title'][:100]}.")
        elif it.get("kind") == "filing" and it.get("important") and abs(it.get("score") or 0) >= 2:
            risk = "HIGH" if (it.get("score") or 0) < 0 else max(risk, "MEDIUM", key=["LOW", "MEDIUM", "HIGH"].index)
            why.append(f"Important filing: {it['title'][:100]}.")
        elif abs(it.get("score") or 0) >= 2 and risk == "LOW":
            risk = "MEDIUM"
            why.append(f"Strong news: {it['title'][:100]}.")
    for dl in deals[:3]:
        if risk == "LOW":
            risk = "MEDIUM"
        why.append(f"{dl['kind'].capitalize()} deal today: {dl.get('client')} {dl.get('side')} {int(dl.get('qty') or 0):,} @ {dl.get('price')}.")
    for e in market_events:
        warnings.append(f"Market-wide high-impact event today: {e['title']}" + (f" at {e['time']}." if e.get("time") else "."))
    evidence.extend(why)
    if not fresh:
        evidence.append(f"No news or filings since the last close ({n.get('since', '')[:16].replace('T', ' ')}).")
    conf = 20 if not fresh else min(80, 30 + 8 * len(fresh))
    pos = sum(1 for x in fresh if x.get("label") == "positive")
    neg = sum(1 for x in fresh if x.get("label") == "negative")
    summary = f"{len(fresh)} fresh item(s): {pos} positive, {neg} negative; event risk {risk}."
    missing = [f"news source: {e}" for e in n.get("errors") or []]
    return report("news", score, conf, summary, evidence, warnings, missing, event_risk=risk,
                  classified=[{"title": x.get("title", "")[:140], "label": x.get("label"), "kind": x.get("kind"),
                               "time": x.get("time")} for x in fresh[:12]])


# ---------------------------------------------------------------- FII/DII & Macro Agent
def macro(mk, now):
    f, p = mk.get("fiidii") or {}, mk.get("participant_oi") or {}
    evidence, warnings, missing = [], [], []
    score, conf = 0.0, 20
    fii, dii = f.get("fii") or {}, f.get("dii") or {}
    if fii.get("net") is not None:
        score += _clamp(fii["net"] / 100, 30)
        conf += 25
        evidence.append(f"FII/FPI cash {fii.get('date')}: net {fii['net']:+,.0f} cr (bought {fii.get('buy') or 0:,.0f}, sold "
                        f"{fii.get('sell') or 0:,.0f}).")
    else:
        missing.append("FII/DII cash flows (NSE)")
    if dii.get("net") is not None:
        score += _clamp(dii["net"] / 200, 10)
        evidence.append(f"DII cash {dii.get('date')}: net {dii['net']:+,.0f} cr.")
    if p.get("long_pct") is not None:
        score += _clamp(p["long_pct"] - 50, 20)
        conf += 15
        evidence.append(f"FII index futures {p.get('date')}: {int(p['index_futures_long']):,} long vs "
                        f"{int(p['index_futures_short']):,} short contracts ({p['long_pct']:.1f}% long).")
    else:
        missing.append("FII derivatives positions (NSE)")
    windows = []
    day = now.astimezone(IST).date()
    for e in mk.get("events") or []:
        if e.get("symbols"):
            continue
        pad = {"HIGH": 15, "MEDIUM": 10}.get(e.get("impact"))
        if not pad:
            continue
        if e.get("time"):
            at = datetime.combine(day, time(*map(int, e["time"].split(":"))), tzinfo=IST)
            windows.append({"from": (at - timedelta(minutes=pad)).strftime("%H:%M"), "to": (at + timedelta(minutes=pad)).strftime("%H:%M"),
                            "event": e["title"], "impact": e["impact"]})
            evidence.append(f"Calendar: {e['title']} at {e['time']} ({e['impact']}).")
        else:
            warnings.append(f"{e['title']} today ({e['impact']} impact, no time given) - the whole day carries event risk.")
    if any(w["impact"] == "HIGH" for w in windows):
        conf = max(10, conf - 10)
    if not (mk.get("events") or []):
        evidence.append("No economic events on today's calendar.")
    summary = f"Macro bias {_word(score)} ({score:+.0f})" + (f"; {len(windows)} risky window(s) today." if windows else ".")
    return report("macro", score, min(conf, 70), summary, evidence, warnings, missing, risk_windows=windows)


def run_all(b, mk, now, shared):
    """Every analyst's report on one stock or index. shared: the market-wide reports ({"macro": ..., "global": ...})."""
    from . import components as cp

    out = {}
    if b.get("kind") == "index":                                  # an index has no volume, own news, board or Live tags
        for key in INDEX_SILENT:
            out[key] = report(key, 0, 0, "Doesn't apply to an index.", missing=["not for an index"])
    for key, fn in (("technical", lambda: technical(b, now)), ("price_action", lambda: price_action(b, now)),
                    ("volume", lambda: volume(b, now)), ("options", lambda: options(b, now)),
                    ("market", lambda: market_context(b, mk)), ("news", lambda: news(b, mk, now)),
                    ("history", lambda: cp.history(b, now)), ("day_range", lambda: cp.day_range(b, now)),
                    ("behaviour", lambda: cp.behaviour(b, mk, now)), ("ml", lambda: cp.ml(b, now)),
                    ("candles", lambda: cp.candles(b, now)), ("board", lambda: cp.board(b, now)),
                    ("record", lambda: cp.record(b, now)), ("live", lambda: cp.live(b, now))):
        if key in out:
            continue
        try:
            out[key] = fn()
        except Exception as exc:                                  # noqa: BLE001 - one analyst failing never stops the rest
            out[key] = report(key, 0, 0, f"Analysis failed: {type(exc).__name__}: {str(exc)[:120]}", missing=["analysis error"])
    out.update(shared)
    return out


def weighted(reports, regime, weights):
    """The weighted analyst score: sum(weight x score x confidence) / sum(weight), analysts with confidence > 0."""
    num = den = 0.0
    used = {}
    table = weights.get(regime) or {}
    for a in config.ANALYSTS:
        r = reports.get(a)
        if not r or not r.get("confidence"):
            continue
        w = float(table.get(a, config.DEFAULT_WEIGHT.get(a, 1.0)))
        num += w * r["score"] * r["confidence"] / 100
        den += w
        used[a] = w
    score = num / den if den else 0.0
    return {"score": round(score, 1), "direction": "BULLISH" if score >= 15 else "BEARISH" if score <= -15 else "NEUTRAL",
            "weights": used, "bullish": [a for a in used if reports[a]["direction"] == "BULLISH"],
            "bearish": [a for a in used if reports[a]["direction"] == "BEARISH"]}
