"""How far a stock usually goes above and below its DAY OPEN (not the previous close), and the stop / target that
follows from it for an intraday trade today.

The same measure as reports/stock_moves_from_open_*.xlsx, worked out from DailyData for any stock:
    up from open   = (high - open) / open
    down from open = (open - low) / open
over the last ~year of trading days.  `plan()` puts today's live open / high / low / price against that history:
how much of the usual move is already used, a target inside the stock's usual reach and a stop outside its usual
noise, and how often past days went that far.  Daily candles do not say which came first in a day (the high or the
low), so the hit rates are "the high / low reached it on this share of days", not the chance of target before stop.
"""
import statistics as st
import threading
from datetime import timedelta

from market.models import DailyData

DAYS = 365                     # calendar days of history
MIN_DAYS = 60                  # fewer valid days than this -> no profile
RECENT = 91                    # "last 3 months"
STOP_MIN, STOP_MAX = 0.8, 1.5  # stop distance (% of price) is the stock's typical adverse move, kept in this band
COSTS = 0.08                   # round-trip costs, %
MIN_RR = 1.2                   # room to target / stop distance below this -> THIN

_cache, _lock = {}, threading.Lock()


def _pctl(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    f = int(k)
    return xs[f] if f + 1 >= len(xs) else xs[f] + (xs[f + 1] - xs[f]) * (k - f)


def _days(company):
    """[(date, up %, down %, close vs open %)] for the last DAYS, bad rows (splits, broken prints) left out."""
    last = DailyData.objects.filter(company=company).order_by("-date").values_list("date", flat=True).first()
    if last is None:
        return None, []
    rows = (DailyData.objects.filter(company=company, date__gt=last - timedelta(days=DAYS), date__lte=last)
            .order_by("date").values_list("date", "open", "high", "low", "close"))
    out = []
    for d, o, h, l, c in rows:
        if None in (o, h, l, c):
            continue
        o, h, l, c = map(float, (o, h, l, c))
        if o <= 0 or not (l <= o <= h and l <= c <= h):
            continue
        up, dn = (h / o - 1) * 100, (1 - l / o) * 100
        if up > 20 or dn > 20:
            continue
        out.append((d, up, dn, (c / o - 1) * 100))
    return last, out


def _share(xs, at_least):
    return round(sum(x >= at_least for x in xs) / len(xs), 3) if xs else None


def profile(company):
    """The stock's usual move from the open, or None with too little history.  Cached per stock and data date."""
    with _lock:
        hit = _cache.get(company.pk)
    last = DailyData.objects.filter(company=company).order_by("-date").values_list("date", flat=True).first()
    if hit and hit["data_to"] == (last.isoformat() if last else None):
        return hit
    last, d = _days(company)
    if len(d) < MIN_DAYS:
        return None
    ups, dns = [x[1] for x in d], [x[2] for x in d]
    rng = [u + x for u, x in zip(ups, dns)]
    rec = [x for x in d if x[0] > last - timedelta(days=RECENT)]
    r2 = lambda v: round(v, 2) if v is not None else None
    p = {
        "code": company.code, "days": len(d), "data_from": d[0][0].isoformat(), "data_to": last.isoformat(),
        "up": {"typical": r2(st.median(ups)), "average": r2(st.mean(ups)), "one_day_in_4": r2(_pctl(ups, .75)),
               "one_day_in_10": r2(_pctl(ups, .9))},
        "down": {"typical": r2(st.median(dns)), "average": r2(st.mean(dns)), "one_day_in_4": r2(_pctl(dns, .75)),
                 "one_day_in_10": r2(_pctl(dns, .9))},
        "range": {"typical": r2(st.median(rng)), "one_day_in_4": r2(_pctl(rng, .75)), "one_day_in_10": r2(_pctl(rng, .9))},
        "share_of_days": {f"up_{k}pct": _share(ups, k) for k in (0.5, 1, 1.5, 2)}
                         | {f"down_{k}pct": _share(dns, k) for k in (0.5, 1, 1.5, 2)}
                         | {"both_1pct": round(sum(u >= 1 and x >= 1 for u, x in zip(ups, dns)) / len(d), 3),
                            "closed_above_open": round(sum(x[3] > 0 for x in d) / len(d), 3)},
        "last_3_months": {"days": len(rec), "up_typical": r2(st.median([x[1] for x in rec])) if rec else None,
                          "down_typical": r2(st.median([x[2] for x in rec])) if rec else None},
        "_ups": ups, "_dns": dns, "_rng": rng,
    }
    with _lock:
        _cache[company.pk] = p
    return p


def _reach(xs, level, used):
    """Of the past days whose move from the open got at least as far as today's already has, the share that went on
    to `level` (both in % from the open)."""
    base = [x for x in xs if x >= used]
    return (round(sum(x >= level for x in base) / len(base), 3), len(base)) if base else (None, 0)


def plan(company, side, day_open, day_high, day_low, price):
    """Target and stop for a BUY or SELL at `price` today, from the stock's usual move from the open."""
    p = profile(company)
    if p is None:
        return {"error": f"{company.code}: under {MIN_DAYS} days of daily history - no open-move profile."}
    if not (day_open and day_high and day_low and price) or day_open <= 0:
        return {"error": f"{company.code}: today's open / high / low / price are not available."}
    buy = side == "BUY"
    used_up, used_dn = (day_high / day_open - 1) * 100, (1 - day_low / day_open) * 100
    fav, adv = (p["up"], p["down"]) if buy else (p["down"], p["up"])
    fav_xs, adv_xs = (p["_ups"], p["_dns"]) if buy else (p["_dns"], p["_ups"])
    used_fav, used_adv = (used_up, used_dn) if buy else (used_dn, used_up)
    notes = []
    if used_fav >= fav["one_day_in_10"]:
        level, basis = None, None
        notes.append(f"Today it is already {used_fav:.2f}% {'above' if buy else 'below'} the open, past its 1-day-in-10 "
                     f"move ({fav['one_day_in_10']}%) - the usual move is used up; chasing it is against the history.")
    elif used_fav >= fav["one_day_in_4"]:
        level, basis = fav["one_day_in_10"], "its 1-day-in-10 move (today already passed the 1-day-in-4 move)"
    else:
        level, basis = fav["one_day_in_4"], "its 1-day-in-4 move from the open"
    # the stop goes outside the stock's usual noise: beyond its typical adverse move from the open and beyond
    # today's extreme on that side, kept STOP_MIN-STOP_MAX % from the price
    far = max(adv["typical"], used_adv) + 0.1
    s_level = day_open * (1 - far / 100) if buy else day_open * (1 + far / 100)
    s_dist = (1 - s_level / price) * 100 if buy else (s_level / price - 1) * 100
    stop_pct = min(max(s_dist, STOP_MIN), STOP_MAX)
    stop = price * (1 - stop_pct / 100) if buy else price * (1 + stop_pct / 100)
    out = {"code": company.code, "side": side, "price": round(price, 2), "day_open": round(day_open, 2),
           "today_so_far": {"up_from_open_pct": round(used_up, 2), "down_from_open_pct": round(used_dn, 2),
                            "price_vs_open_pct": round((price / day_open - 1) * 100, 2)},
           "stop_loss": round(stop, 2), "stop_pct": round(stop_pct, 2),
           "stop_basis": f"just beyond the stock's typical {'down' if buy else 'up'} move from the open "
                         f"({adv['typical']}%) and today's {'low' if buy else 'high'}, kept "
                         f"{STOP_MIN}-{STOP_MAX}% from the price"
                         + (" (the band moved it)" if stop_pct != s_dist else "")}
    s_open = (1 - stop / day_open) * 100 if buy else (stop / day_open - 1) * 100     # stop level, % from the open
    inside = s_open <= used_adv                            # the band pulled the stop inside today's range
    out["stop_reached_share"], out["stop_reached_of_days"] = (None, 0) if inside else _reach(adv_xs, s_open, used_adv)
    if inside:
        notes.append(f"The stop ({stop:.2f}) is inside the range already traded today - the stock was "
                     f"{'below' if buy else 'above'} it earlier; a stop beyond today's {'low' if buy else 'high'} "
                     f"would be over {STOP_MAX}% away. Too late or too wild for an intraday {side}.")
    if level is None:
        out.update(target=None, verdict="NO ROOM", notes=notes)
        return out
    target = day_open * (1 + level / 100) if buy else day_open * (1 - level / 100)
    used_rng = used_up + used_dn
    r_level = p["range"]["one_day_in_4"] if used_rng < p["range"]["one_day_in_4"] else p["range"]["one_day_in_10"]
    cap = day_low + day_open * r_level / 100 if buy else day_high - day_open * r_level / 100
    if (buy and cap < target) or (not buy and cap > target):
        target, basis = cap, (f"its {'1-day-in-4' if r_level == p['range']['one_day_in_4'] else '1-day-in-10'} full-day "
                              f"range ({r_level}%) measured from today's {'low' if buy else 'high'}")
    room = (target / price - 1) * 100 if buy else (1 - target / price) * 100
    out.update(target=round(target, 2), target_pct=round(room, 2), target_basis=basis,
               reward_to_risk=round(room / stop_pct, 2) if room > 0 else None)
    t_open = (target / day_open - 1) * 100 if buy else (1 - target / day_open) * 100    # % from the open
    a, n_a = _reach(fav_xs, t_open, used_fav)
    need_rng = (target - day_low) / day_open * 100 if buy else (day_high - target) / day_open * 100
    b, n_b = _reach(p["_rng"], need_rng, used_rng)          # the day's full range has to stretch that far too
    shares = [(x, n) for x, n in ((a, n_a), (b, n_b)) if x is not None]
    out["target_reached_share"], out["target_reached_of_days"] = min(shares) if shares else (None, 0)
    if room <= COSTS + 0.3:
        verdict = "NO ROOM"
        notes.append(f"Only {room:.2f}% left to {basis} - the move has mostly happened.")
    elif room / stop_pct < MIN_RR:
        verdict = "THIN"
        notes.append(f"Room to target ({room:.2f}%) is under {MIN_RR}x the stop ({stop_pct:.2f}%).")
    elif inside:
        verdict = "THIN"
    else:
        verdict = "OK"
    if p["last_3_months"]["up_typical"] and p["last_3_months"]["down_typical"]:
        r_fav = p["last_3_months"]["up_typical" if buy else "down_typical"]
        if r_fav < fav["typical"] * 0.8:
            notes.append(f"It has moved less lately: typical {'up' if buy else 'down'} move {r_fav}% in the last 3 "
                         f"months vs {fav['typical']}% over the year - a nearer target is safer.")
    out.update(verdict=verdict, notes=notes)
    return out


def public(p):
    """A profile without the raw day lists."""
    return {k: v for k, v in p.items() if not k.startswith("_")} if p else None
