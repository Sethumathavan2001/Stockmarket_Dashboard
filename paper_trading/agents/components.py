"""The app's other components as agents. Each reads one page or engine of this app and reports in the common analyst
schema (analysts.report):

  history     Historical Pattern Agent  on past sessions when the stock (or index) had moved this much from its open
                                        by this time of day, what it did from then to 15:15 (its own stored candles)
  day_range   Day Range Agent           today's range against the normal day range (last 250 sessions): how much is
                                        used, where the price sits in it, how far it can still go each way
  behaviour   Stock Behaviour Agent     the Stock Behaviour page (3 years): this weekday, this session, NIFTY-down /
                                        up days - and the 2.0 board's tested Stock Behaviour conditions for today
  ml          ML Forecast Agent         the Stock Prediction page's walk-forward tested models (edge horizons only)
  candles     Candle Predictor Agent    patterns tested on the stock's own history, and the analog forecast
  board       Signal Board Agent        the Claude Orders 2.0 signal board's decision and credible signals
  record      Track Record Agent        Claude Orders' past picks of the stock, bought and shorted
  live        Live Page Agent           why the stock is on the Live page
  global      Global Markets Agent      GIFT Nifty, US, Japan and Hong Kong (the same for every stock and index)
"""
import re
from datetime import time

import numpy as np

from . import config
from . import indicators as ind
from .analysts import _clamp, _signal, _vote, _word, report

MIN_SIMILAR = 15                         # similar past sessions the Historical Pattern Agent needs
FLAT = 0.15                              # % from the open below which a day counts as flat so far
SESSION_OF = (("morning", time(11, 30)), ("afternoon", time(13, 30)), ("evening", time(23, 59)))


def _sgn(x):
    return 1 if x > 0 else -1 if x < 0 else 0


# ---------------------------------------------------------------- Historical Pattern Agent
def same_time_study(hist, today):
    """How past sessions went on from this clock time, among those that had moved like today by now.

    hist: stored 5-minute candles (naive IST), today: today's candles. Returns None without data, else
    {sessions, n, clock, move_now, cont, base, avg_after, n_weekday, cont_weekday}: cont = share of the similar
    sessions that kept going today's way from now to the 15:15 candle; base = the same share over all sessions."""
    if hist is None or today is None or hist.empty or today.empty:
        return None
    day0 = today["timestamp"].dt.date.iloc[0]
    clock = today["timestamp"].iloc[-1].time()
    move_now = (float(today["close"].iloc[-1]) / float(today["open"].iloc[0]) - 1) * 100
    h = hist[hist["timestamp"].dt.date < day0]
    if h.empty:
        return None
    m1, m2, wd = [], [], []
    for d, g in h.groupby(h["timestamp"].dt.date):
        if len(g) < 60:
            continue
        t = g["timestamp"].dt.time
        at = g[t == clock]
        end = g[t <= time(15, 15)]
        if at.empty or end.empty or end["timestamp"].iloc[-1] <= at["timestamp"].iloc[-1]:
            continue
        op, a, e = float(g["open"].iloc[0]), float(at["close"].iloc[-1]), float(end["close"].iloc[-1])
        if op <= 0 or a <= 0:
            continue
        m1.append((a / op - 1) * 100)
        m2.append((e / a - 1) * 100)
        wd.append(d.weekday())
    if not m1:
        return None
    m1, m2, wd = np.array(m1), np.array(m2), np.array(wd)
    if abs(move_now) < FLAT:
        sign, similar = 1, np.abs(m1) < FLAT                                      # a flat day: how often it rose after
    else:
        sign = _sgn(move_now)
        a = np.abs(m1)
        similar = (np.sign(m1) == sign) & (a >= 0.5 * abs(move_now)) & (a <= 2 * abs(move_now))
    after = m2[similar]
    same_day = similar & (wd == day0.weekday())
    return {"sessions": int(len(m1)), "n": int(similar.sum()), "clock": clock.strftime("%H:%M"), "move_now": round(move_now, 2),
            "flat": abs(move_now) < FLAT,
            "cont": float((np.sign(after) == sign).mean()) if len(after) else None,
            "base": float((np.sign(m2) == sign).mean()),
            "avg_after": float((after * sign).mean()) if len(after) else None,
            "n_weekday": int(same_day.sum()),
            "cont_weekday": float((np.sign(m2[same_day]) == sign).mean()) if same_day.any() else None}


def history(b, now=None):
    df = b.get("candles")
    st = same_time_study(b.get("history5"), ind.today(df) if df is not None and not df.empty else None)
    if not st:
        return report("history", 0, 0, "No stored history to compare with.", missing=["stored 5-minute history"])
    if st["n"] < MIN_SIMILAR:
        return report("history", 0, 0, f"Only {st['n']} past sessions moved like today by {st['clock']} - too few to read.",
                      [f"{st['sessions']} sessions of history; {st['n']} similar (need {MIN_SIMILAR})."])
    sign = 1 if st["flat"] else _sgn(st["move_now"])
    edge = st["cont"] - st["base"]
    # what is special about days like today (edge over all sessions) counts more than the stock's plain drift
    score = _clamp((st["cont"] - 0.5) * 100 + edge * 150, 70)
    if (st["avg_after"] or 0) * score < 0:                    # the hit rate and the average disagree: half weight
        score *= 0.5
    score *= sign
    what = ("rose" if st["flat"] else "kept going its way")
    evidence = [
        f"Today it is {st['move_now']:+.2f}% from its open at {st['clock']}. On {st['n']} of {st['sessions']} past sessions it "
        + ("was also flat by then" if st["flat"] else "had moved the same way by a similar amount (0.5x-2x) by then")
        + f"; from then to 15:15 it {what} {st['cont']:.0%} of the time (all sessions: {st['base']:.0%}), "
        f"average {st['avg_after']:+.2f}% {'up' if st['flat'] else 'in that direction'}."]
    if st["n_weekday"] >= 8:
        evidence.append(f"Same weekday only: {st['n_weekday']} sessions, {st['cont_weekday']:.0%} {what}.")
    conf = min(80, 25 + st["n"] * 0.8) * min(1.0, 0.4 + abs(edge) * 4)
    summary = (f"{st['n']} similar past sessions: {st['cont']:.0%} {'rose' if st['flat'] else 'continued'} "
               f"vs {st['base']:.0%} on all sessions - {_word(score)}.")
    return report("history", score, conf, summary, evidence, study=st)


# ---------------------------------------------------------------- Day Range Agent
def day_range(b, now=None):
    rows, q = b.get("daily_rows"), b.get("quote") or {}
    hi, lo, ltp = q.get("day_high"), q.get("day_low"), q.get("ltp")
    pdc = (q.get("previous_day") or {}).get("close")
    if rows is None or len(rows) < 30 or not (hi and lo and ltp and pdc):
        return report("day_range", 0, 0, "No daily history or quote to measure the range.", missing=["daily history (ranges)"])
    if now is not None:
        rows = rows[rows["date"].astype(str) < now.date().isoformat()]
    prev = rows["close"].shift(1)
    rng = ((rows["high"] - rows["low"]) / prev * 100).dropna().tail(250)
    rng = rng[np.isfinite(rng) & (rng > 0)]
    if len(rng) < 30:
        return report("day_range", 0, 0, "Too few daily ranges.", missing=["daily history (ranges)"])
    med, p75, p90 = (float(x) for x in np.percentile(rng, [50, 75, 90]))
    used = (hi - lo) / pdc * 100
    frac = used / med if med else 0
    pos = (ltp - lo) / (hi - lo) if hi > lo else 0.5
    # where the day can still reach: a median day; once that is used, a 90th-percentile day; past that, nothing more
    base, basis = (med, "a median day") if used < med else (p90, "a 90th-percentile day") if used < p90 else (None, None)
    proj_high = lo + base / 100 * pdc if base else hi
    proj_low = hi - base / 100 * pdc if base else lo
    x90_high, x90_low = lo + p90 / 100 * pdc, hi - p90 / 100 * pdc
    room_up = max(0.0, proj_high - ltp) / ltp * 100
    room_down = max(0.0, ltp - proj_low) / ltp * 100
    move = (ltp / q["day_open"] - 1) * 100 if q.get("day_open") else 0
    score, warnings = 0.0, []
    if frac >= 1.0 and pos <= 0.25:
        score = min(35, 20 * frac)
        warnings.append(f"Range spent at the low: {used:.2f}% is {frac:.1f}x the median day range - little room left down.")
    elif frac >= 1.0 and pos >= 0.75:
        score = -min(35, 20 * frac)
        warnings.append(f"Range spent at the high: {used:.2f}% is {frac:.1f}x the median day range - little room left up.")
    elif frac <= 0.6:
        score = 15 * _sgn(move)
    if used >= p90:
        warnings.append(f"Today's range {used:.2f}% is beyond the 90th percentile ({p90:.2f}%) - an unusual day.")
    evidence = [
        f"Normal day range (last {len(rng)} sessions): median {med:.2f}%, 75th percentile {p75:.2f}%, 90th {p90:.2f}% "
        "of the previous close.",
        f"Today so far: {lo:.2f}-{hi:.2f} = {used:.2f}% ({frac:.0%} of the median); the price {ltp:.2f} sits at "
        f"{pos:.0%} of today's range.",
        (f"Room left on {basis}: down to {proj_low:.2f} ({room_down:.2f}%), up to {proj_high:.2f} ({room_up:.2f}%); a "
         f"90th-percentile day spans {x90_low:.2f}-{x90_high:.2f}." if base else
         f"Today is already wider than a 90th-percentile day ({p90:.2f}%) - no normal room left either way.")]
    sess = _session_line(b.get("behaviour"), now)
    if sess and sess.get("range") is not None:
        evidence.append(f"Its {sess['label'].lower()} session moves {sess['range']:.2f}% on average (Stock Behaviour, "
                        f"{sess['days']} days).")
    summary = f"{frac:.0%} of a normal day's range used, price at {pos:.0%} of it; room {room_down:.2f}% down / {room_up:.2f}% up."
    return report("day_range", score, 55, summary, evidence, warnings, median_pct=round(med, 2), p75_pct=round(p75, 2),
                  p90_pct=round(p90, 2), used_pct=round(used, 2), used_frac=round(frac, 2), position=round(pos, 2),
                  room_up_pct=round(room_up, 2), room_down_pct=round(room_down, 2), proj_high=round(proj_high, 2),
                  proj_low=round(proj_low, 2), x90_high=round(x90_high, 2), x90_low=round(x90_low, 2))


# ---------------------------------------------------------------- Stock Behaviour Agent
def _session_line(prof, now):
    if not prof or now is None:
        return None
    t = now.time()
    name = next(n for n, end in SESSION_OF if t < end)
    return next((s for s in prof.get("sessions") or [] if s.get("name") == name), None)


def behaviour(b, mk, now):
    prof, board = b.get("behaviour"), b.get("board") or {}
    sig = _signal(board, "Stock Behaviour")
    score, conf, evidence, missing = 0.0, 15, [], []
    if sig and sig.get("counts") and sig.get("points") in ("up", "down"):
        score += 40 * _vote(sig["points"])
        conf += 35
        evidence.append(f"Tested conditions for today (2.0 board): {sig['detail']}.")
    elif sig:
        evidence.append(f"Today's tested conditions: {sig['detail']}.")
    if prof:
        conf += 15
        wd = now.weekday() if now else None
        days = prof.get("weekdays") or []
        if wd is not None and wd < len(days) and days[wd].get("days", 0) >= 40 and days[wd].get("up") is not None:
            w = days[wd]
            score += _clamp(w["up"] - 50, 15)
            evidence.append(f"{w['label']} (3 years): up {w['up']:.0f}% of {w['days']} days, average {w['avg']:+.2f}% open to "
                            f"close, range {w['range']:.2f}%.")
        nd = _sgn((mk.get("nifty") or {}).get("day_pct") or 0)
        nifty = next((x for x in prof.get("indices") or [] if x.get("index") == "NIFTY"), None)
        if nifty and nd:
            line = nifty["down" if nd < 0 else "up"]
            if line.get("days", 0) >= 30 and line.get("up") is not None:
                score += _clamp((line["up"] - 50) * 0.8, 20)
                evidence.append(f"NIFTY {'down' if nd < 0 else 'up'} days: up {line['up']:.0f}% of {line['days']} days, "
                                f"average {line['avg']:+.2f}%.")
        sess = _session_line(prof, now)
        if sess and sess.get("days", 0) >= 40 and sess.get("up") is not None:
            score += _clamp((sess["up"] - 50) * 0.5, 10)
            evidence.append(f"{sess['label']} session ({sess['time']}): up {sess['up']:.0f}% of {sess['days']} days, "
                            f"average {sess['avg']:+.2f}%.")
    else:
        missing.append("Stock Behaviour profile")
    if not sig and not prof:
        return report("behaviour", 0, 0, "No Stock Behaviour data for it.", missing=missing or ["Stock Behaviour"])
    return report("behaviour", score, min(conf, 80), f"Stock Behaviour {_word(score)} ({score:+.0f}).", evidence,
                  missing=missing)


# ---------------------------------------------------------------- ML Forecast Agent
def ml(b, now=None):
    m = b.get("ml") or {}
    avail = [tf for tf in ("intraday", "daily") if (m.get(tf) or {}).get("available")]
    if not avail:
        why = "; ".join(f"{tf}: {(m.get(tf) or {}).get('reason', 'no model')}" for tf in ("intraday", "daily"))
        return report("ml", 0, 0, "No trained Stock Prediction models.", missing=[f"Stock Prediction models ({why})"])
    evidence, num, den = [], 0.0, 0.0
    for tf in avail:
        for f in m[tf]["forecasts"]:
            tag = "edge" if f["edge"] else "no edge"
            evidence.append(f"{tf} {f['in']}: {f['direction']} {f['ret_pct']:+.3f}%, P(up) {f['p_up'] * 100:.0f}% "
                            f"({f['model']}, tested {f['dir_acc'] * 100:.1f}% vs {f['baseline_acc'] * 100:.1f}% - {tag}).")
            if f["edge"]:
                w = 1.0 if tf == "intraday" else 0.5
                num += w * (f["p_up"] - 0.5) * 200
                den += w
    if not den:
        return report("ml", 0, 0, "No horizon passed the edge test - ignored.", evidence)
    score = _clamp(num / den, 60)
    return report("ml", score, min(75, 35 + 10 * den), f"Tested models {_word(score)} ({score:+.0f}).", evidence)


# ---------------------------------------------------------------- Candle Predictor Agent
def candles(b, now=None):
    p = b.get("patterns")
    if not p:
        return report("candles", 0, 0, "Candle Predictor unavailable.", missing=["Candle Predictor"])
    score, evidence, items, weak = 0.0, [], 0, 0.0
    for a in p.get("active") or []:
        sign = 1 if a["direction"] == "Bullish" else -1 if a["direction"] == "Bearish" else 0
        if a["reliable"]:
            score += config.RELIABLE_PATTERN_POINTS * sign
            items += 1
            evidence.append(f"Reliable pattern now: {a['pattern']} ({a['direction']}) - won {a['win_pct']:.1f}% of {a['samples']} "
                            "times on this stock.")
        else:
            weak += 3 * sign
    if weak:
        score += _clamp(weak, 9)
        evidence.append("Unproven patterns now: " + ", ".join(f"{a['pattern']} ({a['direction']})" for a in p["active"]
                                                             if not a["reliable"]) + ".")
    for h in p.get("analog") or []:
        if h["accuracy"] is not None and h["baseline"] is not None and h["accuracy"] > h["baseline"] + 0.01 and h["p_up"] is not None:
            score += _clamp((h["p_up"] - 0.5) * 100, 15)
            items += 1
            evidence.append(f"Analog forecast {h['in']} ({p.get('neighbors')} similar moments): P(up) {h['p_up'] * 100:.0f}%, "
                            f"{h['ret_pct']:+.3f}% - tested {h['accuracy'] * 100:.1f}% vs {h['baseline'] * 100:.1f}%.")
    lib = [x for x in p.get("reliable_library") or [] if x["pattern"] not in {a["pattern"] for a in p.get("active") or []}]
    if lib:
        evidence.append("Reliable on this stock but not active now: " + ", ".join(
            f"{x['pattern']} ({x['direction']}, {x['win_pct']:.0f}% of {x['samples']})" for x in lib[:4]) + ".")
    if not items and not weak:
        return report("candles", 0, 0, "No tested pattern or forecast speaks now.", evidence)
    return report("candles", score, min(80, 30 + 15 * items), f"Candle Predictor {_word(score)} ({score:+.0f}).", evidence)


# ---------------------------------------------------------------- Signal Board Agent
def board(b, now=None):
    bd = b.get("board") or {}
    if not bd or bd.get("error") or bd.get("board_decision") is None:
        return report("board", 0, 0, "No Claude Orders 2.0 board for it.", missing=["signal board"])
    sigs = bd.get("signals") or []
    ups = [s["signal"] for s in sigs if s.get("counts") and s.get("points") == "up"]
    downs = [s["signal"] for s in sigs if s.get("counts") and s.get("points") == "down"]
    dec, sc = bd.get("board_decision"), bd.get("board_score") or 0
    score = sc * 50 + {"BUY": 20, "SELL": -20}.get(dec, 0)
    conv = f" {bd['board_conviction']}" if bd.get("board_conviction") else ""
    evidence = [f"Claude Orders 2.0 board: {dec}{conv}, score {sc:+.2f}.",
                f"Credible signals up ({len(ups)}): {', '.join(ups) or 'none'}; down ({len(downs)}): {', '.join(downs) or 'none'}."]
    return report("board", score, 55 if dec in ("BUY", "SELL") else 35, f"2.0 board {dec}, score {sc:+.2f}.", evidence)


# ---------------------------------------------------------------- Track Record Agent
def record(b, now=None):
    r = b.get("record") or {}
    both = r.get("both_ways") or {}
    buy, sell = both.get("BUY") or {}, both.get("SELL") or {}
    n = max(buy.get("n") or 0, sell.get("n") or 0)
    if n < 2:
        return report("record", 0, 0, "Too few past Claude Orders picks of it.", missing=["track record (fewer than 2 picks)"])
    diff = (buy.get("avg") or 0) - (sell.get("avg") or 0)
    rec = r.get("record") or {}
    evidence = [f"Past picks replayed bought: {buy.get('n', 0)} trades, average {buy.get('avg') or 0:+.2f}%, "
                f"{buy.get('win') or 0:.0f}% won; shorted: {sell.get('n', 0)} trades, average {sell.get('avg') or 0:+.2f}%, "
                f"{sell.get('win') or 0:.0f}% won."]
    if rec:
        evidence.append(f"Its Claude Orders record: {rec.get('profit', 0)} profit, {rec.get('loss', 0)} loss, {rec.get('flat', 0)} flat.")
    return report("record", _clamp(diff * 30, 30), min(40, 15 + 5 * n),
                  f"Bought {buy.get('avg') or 0:+.2f}% vs shorted {sell.get('avg') or 0:+.2f}% a trade.", evidence,
                  ["In the app's one-year replay a stock's own record did not predict its next result - it counts little."])


# ---------------------------------------------------------------- Live Page Agent
def live(b, now=None):
    why = b.get("why") or []
    if not why:
        return report("live", 0, 0, "Not on the Live page's lists.", missing=["Live page tags"])
    text = " | ".join(why)
    chg = (b.get("quote") or {}).get("change_pct") or 0
    score, conf, evidence, warnings = 0.0, 30, [f"On the Live page: {text}."], []
    if "PDH scan" in text:
        score += 25
    if "PDL scan" in text:
        score -= 25
    m = re.search(r"top (gainer|loser) ([+-]?\d+(?:\.\d+)?)%", text)
    if m:
        pct = float(m.group(2))
        score += 10 * _sgn(pct)
        if abs(pct) >= 4:
            warnings.append(f"Already {pct:+.2f}% - chasing a stock this far from its previous close lost in the app's replay.")
    if "open interest" in text:
        score += 15 * _sgn(chg)
        evidence.append(f"Open-interest spurt with the price {chg:+.2f}% - fresh positions "
                        f"{'long' if chg > 0 else 'short'}.")
    if "most active" in text:
        conf += 15
    return report("live", score, min(conf, 60), f"Live page {_word(score)} ({score:+.0f}).", evidence, warnings)


# ---------------------------------------------------------------- Global Markets Agent (market-wide)
def global_markets(mk, now=None):
    g = (mk.get("backdrop") or {}).get("global_markets") or {}
    if not g.get("total"):
        return report("global", 0, 0, "No global market reading.", missing=["global markets"])
    detail = g.get("detail") or ""
    m = re.search(r"GIFT Nifty ([+-]?\d+(?:\.\d+)?)%", detail)
    gift = float(m.group(1)) if m else 0.0
    score = (g.get("up", 0) - g.get("down", 0)) / g["total"] * 40 + _clamp(gift * 15, 20)
    return report("global", score, 45, f"Global markets {_word(score)}: {g.get('up', 0)} of {g['total']} up, GIFT Nifty {gift:+.2f}%.",
                  [f"{detail}."])
