"""
Learning from the Claude Orders history, for Claude Orders 2.0.

claude_record replays every finished recommendation (of every page) on its day's 5-minute candles twice: as recommended,
and reversed - the other side with stop loss and target swapped, as Ratio would have placed it.  From those:

  stocks     each stock bought and sold short at the moments it was picked: profit / loss counts and the average % -
             which way each stock paid
  own        the same stock counts from one page's lists alone: what the 2.0 page shows
  signals    each signal's record on each side, and each page's BUY / SELL record (each page's own lists)
  expect()   what the history expects of an order, in % a trade: its side's average, moved by how its signals did on
             that side before.  Each average is shrunk towards the side's average by SHRINK trades, so a signal seen on
             a handful of trades moves it little
  test       walk-forward check of expect(): for every day, learn only from the days before it, keep that day's picks
             it rates above zero, and compare them with taking every pick.  New 2.0 lists drop the picks rated below
             zero only while that has paid - over at least MIN_DAYS such days, MIN_KEPT kept picks, ahead by EDGE % a
             trade.  Until then the rating is shown and nothing is dropped.

A stock's own record is shown but not used: in the first tests (Nov 2026, 7 days) a stock's earlier results did not
repeat on its later picks, and adding them made the walk-forward test worse.

Each stock + side + day counts once (its first list).  Charges aren't included.
"""
from collections import defaultdict

from django.core.cache import cache

from . import claude_record as record

SHRINK = 15                    # trades: how far a signal's average is pulled to its side's average
MAX_SIGNALS = 3                # an order's signals move it by at most this many times their average deviation
MIN_TRAIN = 2                  # days learnt from before the first day tested
MIN_DAYS, MIN_KEPT, EDGE = 10, 40, 0.05
STOCK_MIN = 2                  # trades before a stock shows in the best-to-buy / best-to-short lists
TOP = 8
CACHE_SECONDS = 300
SIDES = ("BUY", "SELL")


VERSIONS = {"claude": "Claude Orders", "claude2": "Claude Orders 2.0", "agent": "Debate", "agent2": "Agents", "other": "Chat"}


def features(rec):
    return sorted({x["signal"] for x in rec.get("reasons") or [] if x.get("signal")})


def replayed():
    """[(made, rec, source, result)] - every recommendation that has been replayed, oldest first."""
    scored = record.load()
    return [(made, rec, source, scored[rec["id"]]) for made, rec, source in record.sourced() if scored.get(rec["id"])]


def rows(source=None, data=None):
    """[{day, code, side, version, signals, as, rev}] - the replayed recommendations, each stock + side + day once.
    source: only that page's lists, each from that page's first list; None: every page's together."""
    seen, out = set(), []
    for made, rec, page_, res in replayed() if data is None else data:
        key = (rec["code"], rec["side"], made.date())
        if (source and page_ != source) or key in seen:
            continue
        seen.add(key)
        out.append({"day": made.date(), "code": rec["code"], "side": rec["side"], "version": VERSIONS[page_],
                    "signals": features(rec), "as": res, "rev": res.get("reverse")})
    return out


# ---------------------------------------------------------------- the model
def fit(train):
    """{(side, signal or None): [sum %, trades]} from trades as recommended."""
    stats = defaultdict(lambda: [0.0, 0])
    for r in train:
        for key in [(r["side"], None)] + [(r["side"], s) for s in r["signals"]]:
            stats[key][0] += r["as"]["pct"]
            stats[key][1] += 1
    return dict(stats)


def expect(stats, side, signals):
    """Expected % a trade for an order on `side` with these signals."""
    total, n = stats.get((side, None), (0.0, 0))
    base = total / (n + SHRINK)                                 # the side's average, itself shrunk to zero
    devs = []
    for s in signals:
        t, k = stats.get((side, s), (0.0, 0))
        devs.append((t + SHRINK * base) / (k + SHRINK) - base)
    return base + (sum(devs) / len(devs) * min(len(devs), MAX_SIGNALS) if devs else 0.0)


def _tally(pcts):
    n = len(pcts)
    return {"n": n, "profit": sum(p > 1e-9 for p in pcts), "loss": sum(p < -1e-9 for p in pcts), "win":round(sum(p > 1e-9 for p in pcts) / n * 100, 1) if n else None,
            "avg": round(sum(pcts) / n, 3) if n else None, "total": round(sum(pcts), 2)}


def walk_forward(data):
    """Learn from earlier days only, judge each later day: every pick vs the picks rated above zero."""
    days = sorted({r["day"] for r in data})
    every, kept, per_day = [], [], []
    for d in days[MIN_TRAIN:]:
        stats = fit([r for r in data if r["day"] < d])
        today = [r for r in data if r["day"] == d]
        keep = [r for r in today if expect(stats, r["side"], r["signals"]) > 0]
        every += [r["as"]["pct"] for r in today]
        kept += [r["as"]["pct"] for r in keep]
        per_day.append({"day": d.isoformat(), "all": _tally([r["as"]["pct"] for r in today]),
                        "kept": _tally([r["as"]["pct"] for r in keep])})
    a, k = _tally(every), _tally(kept)
    on = len(per_day) >= MIN_DAYS and k["n"] >= MIN_KEPT and a["avg"] is not None and k["avg"] - a["avg"] >= EDGE
    return {"days": len(per_day), "all": a, "kept": k, "on": bool(on), "per_day": per_day,
            "need": {"days": MIN_DAYS, "kept": MIN_KEPT, "edge": EDGE}}


# ---------------------------------------------------------------- what the page shows
def stocks(data):
    """{code: {"BUY": tally, "SELL": tally}} - each stock bought and shorted when picked (as made + reversed)."""
    seen, pcts = set(), defaultdict(lambda: {s: [] for s in SIDES})
    for r in data:
        for side, res in ((r["side"], r["as"]), (record.OPPOSITE[r["side"]], r["rev"])):
            key = (r["code"], side, r["day"])
            if res and key not in seen:
                seen.add(key)
                pcts[r["code"]][side].append(res["pct"])
    return {code: {s: _tally(v[s]) for s in SIDES} for code, v in pcts.items()}


def best(stock_table, side):
    rows_ = [(code, t[side]) for code, t in stock_table.items() if t[side]["n"] >= STOCK_MIN]
    rows_.sort(key=lambda x: (-x[1]["avg"], -x[1]["n"]))
    return [{"code": c, **t} for c, t in rows_[:TOP] if t["avg"] > 0]


def signal_table(data):
    out = defaultdict(lambda: {s: [] for s in SIDES})
    for r in data:
        for s in r["signals"]:
            out[s][r["side"]].append(r["as"]["pct"])
    table = [{"signal": s, **{side: _tally(v[side]) for side in SIDES}} for s, v in out.items()]
    return sorted(table, key=lambda x: -(x["BUY"]["n"] + x["SELL"]["n"]))


def version_table(data):
    out = defaultdict(list)
    for r in data:
        out[(r["version"], r["side"])].append(r["as"]["pct"])
        if r["rev"]:
            out[(r["version"], "reversed " + r["side"])].append(r["rev"]["pct"])
    return [{"version": v, "side": s, **_tally(p)} for (v, s), p in sorted(out.items())]


def summary():
    """Everything above, cached (claude_record clears it when it scores more)."""
    hit = cache.get(record.LEARN_KEY)
    if hit is not None:
        return hit
    every = replayed()
    data = rows(data=every)
    own = {source: rows(source, every) for source in VERSIONS}
    days = sorted({r["day"] for r in data})
    out = {"stats": fit(data), "test": walk_forward(data), "stocks": stocks(data), "signals": signal_table(data),
           "own": {source: {"stocks": stocks(d), "trades": len(d)} for source, d in own.items()},
           "versions": version_table([r for d in own.values() for r in d]),
           "trades": len(data), "days": len(days), "from": days[0].isoformat() if days else None,
           "to": days[-1].isoformat() if days else None,
           "one_way": sum(1 for r in data if not r["rev"])}
    cache.set(record.LEARN_KEY, out, CACHE_SECONDS)
    return out


def rate(order, summ):
    """{"expect": % a trade as recommended, "trades": how many past trades of its side it learnt from}."""
    stats = summ["stats"]
    return {"expect": round(expect(stats, order["side"], features(order)), 3),
            "trades": stats.get((order["side"], None), (0, 0))[1]}


def apply(orders):
    """For a new 2.0 list: rate every order, and drop those rated below zero while the walk-forward test says that pays.
    -> (orders, dropped, note for the list's method)."""
    summ = summary()
    for o in orders:
        o["history"] = rate(o, summ)
    t = summ["test"]
    if not t["days"]:
        return orders, 0, " History: nothing replayed yet, so it had no say."
    told = (f"tested on {t['days']} later days: every pick {t['all']['avg']:+.3f}% a trade ({t['all']['n']}), the picks it "
            f"rates above zero {t['kept']['avg'] if t['kept']['n'] else 0:+.3f}% ({t['kept']['n']})")
    if not t["on"]:
        return orders, 0, f" History rates each pick but drops none: {told} - not yet a proven gain."
    kept = [o for o in orders if o["history"]["expect"] > 0]
    kept.sort(key=lambda o: (o["side"] != "SELL", -o["history"]["expect"]))
    return kept, len(orders) - len(kept), f" History dropped {len(orders) - len(kept)} picks it rates below zero ({told})."


def page(orders, source="claude2"):
    """The 2.0 page's history panel; every order gets its rating (learnt from every page's picks) and its stock's record
    both ways, from this page's own lists only."""
    summ = summary()
    own = summ["own"][source]
    for o in orders:
        if "history" not in o:                                  # lists made before the history was learnt
            o["history"] = rate(o, summ)
        o["both_ways"] = own["stocks"].get(o["code"])
    return {**{k: v for k, v in summ.items() if k not in ("stats", "stocks", "own")}, "own_trades": own["trades"],
            "best_buy": best(own["stocks"], "BUY"), "best_sell": best(own["stocks"], "SELL")}
