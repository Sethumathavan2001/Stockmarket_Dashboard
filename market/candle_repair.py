"""
Repairs of the stored stock candles (DailyData and FiveMinuteData).

Splits    Yahoo sends prices adjusted for every split so far, but only for the days being downloaded: after a split the
          older rows stay at the old price, and the history breaks (a 2-for-1 split looks like a 50 % crash).
          fix_splits() finds such a break, checks it against Yahoo's own split list and adjusted closes, and brings the
          rows before it to today's scale (prices / factor, volume x factor).  A break Yahoo lists no split for (a
          demerger, a bad tick, a real crash) is left alone and reported.
          The Daily and 5 Minute download jobs (market/views.py) call it when new candles don't follow on from the old.
Gaps      Yahoo keeps 5-minute candles for about 60 days, so sessions missed for longer can't be downloaded again.
          gap_days() finds sessions most stocks have no candles for (the index history is the calendar) and fill_gaps()
          gets them from Angel One, whose candles go back further.  Angel One adjusts some splits and not others, so
          every day is brought to the scale of the stored daily close.  Only missing candles are added.

Every row fix_splits() changes is first saved to logs/candle_repair/.

  python manage.py repair_candles --dry-run        what it would do
  python manage.py repair_candles                  splits, then gaps
"""
import csv
import gzip
import itertools
import logging
import time as _time
from collections import Counter
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from django.conf import settings
from django.db import transaction
from django.db.models import DecimalField, F, FloatField, Func, Min, Max
from django.db.models.functions import Cast

from prediction.market_time import IST

from .models import DailyData, FiveMinuteData, IndexFiveMinute

logger = logging.getLogger(__name__)

BACKUP_DIR = Path(settings.BASE_DIR) / "logs" / "candle_repair"
JUMP_LOW, JUMP_HIGH = 0.87, 1.15        # next open / last close outside this may be a split (the smallest common one is 6:5)
SPLIT_BEFORE, SPLIT_AFTER = 45, 300     # days before / after the break in which Yahoo must list the split (rows downloaded
                                        # after the split are already on its scale, so the break can come well before it)
SPLIT_TOLERANCE = 0.06                  # the break and the listed split may differ by this (dividends, closing price)
REF_DAYS = 3                            # sessions on each side of a break compared with Yahoo
PROBES = (time(10, 0), time(12, 0), time(14, 0))       # a session is missing when few stocks have these candles
GAP_SHARE = 0.5                         # "few" = under this share of what the sessions around it have
FULL_DAY = 60                           # a day with this many stored candles isn't asked for again (a session has 75)
ANGEL_GAP = 0.6                         # seconds between Angel One candle requests (its limit is 3 a second, shared)
ANGEL_DAYS = 95                         # days in one 5-minute request (its limit is 100)
PRICES = ("open", "high", "low", "close", "high_low", "close_open", "high_open", "open_low")
WEEKDAY = {0: 2, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7, 6: 1}   # Monday = 2 ... as the download jobs store it


class RepairError(Exception):
    pass


# ==========================================================================
# splits
# ==========================================================================
def jumped(last_close, next_open):
    """True when the next candle doesn't follow on from the last one: maybe a split."""
    if not last_close or not next_open:
        return False
    return not JUMP_LOW <= float(next_open) / float(last_close) <= JUMP_HIGH


def yahoo_reference(code, start):
    """(split-adjusted close per day, [(ex-date, factor)]) from Yahoo."""
    import yfinance as yf
    df = yf.Ticker(code).history(start=start.isoformat(), interval="1d", auto_adjust=False, actions=True)
    if df is None or df.empty:
        raise RepairError("Yahoo has no daily history")
    df.index = [t.date() for t in df.index]
    close = df["Close"].dropna()
    s = df["Stock Splits"] if "Stock Splits" in df else pd.Series(dtype=float)
    return close[close > 0], [(d, float(f)) for d, f in s[s > 0].items() if f != 1]


def _frame(company, model):
    key = "date" if model is DailyData else "timestamp"
    rows = model.objects.filter(company=company, close__gt=0, open__gt=0).order_by(key).values_list(key, "open", "close")
    f = pd.DataFrame(rows, columns=["at", "open", "close"])
    if f.empty:
        return f
    f["open"], f["close"] = f["open"].astype(float), f["close"].astype(float)
    f["day"] = f["at"] if model is DailyData else pd.to_datetime(f["at"], utc=True).dt.tz_convert(IST).dt.date
    return f


def candidates(f):
    """Row numbers whose open doesn't follow on from the close before it."""
    if len(f) < 2:
        return []
    r = f["open"].to_numpy()[1:] / f["close"].to_numpy()[:-1]
    return [int(i) + 1 for i in np.flatnonzero((r < JUMP_LOW) | (r > JUMP_HIGH))]


def near_splits(splits, day):
    return [(d, f) for d, f in splits if day - timedelta(days=SPLIT_BEFORE) <= d <= day + timedelta(days=SPLIT_AFTER)]


def split_factor(k, splits, day):
    """The listed split (or a combination) the break `k` on `day` stands for, else None.

    Powers up to 2: Yahoo sometimes applies a split twice for a few days, and takes it back later."""
    near = [f for _, f in near_splits(splits, day)]
    best = None
    for powers in itertools.product((-2, -1, 0, 1, 2), repeat=len(near[:3])):
        x = float(np.prod([f ** p for f, p in zip(near, powers)]))
        if abs(x - 1) > 0.05 and abs(k / x - 1) <= SPLIT_TOLERANCE and (best is None or abs(k / x - 1) < abs(k / best - 1)):
            best = x
    return best


def break_factor(day, stored, before, after, close, splits):
    """What the rows before a break must be divided by, or None when it isn't a split.

    stored: last close before / first open after the break; before, after: stored / Yahoo closes on each side of it;
    close: Yahoo's closes.  Yahoo must list a split nearby in every case."""
    near = near_splits(splits, day)
    if not near or not len(before) or not len(after):
        return None
    k = before.median() / after.median()
    factor = split_factor(k, splits, day)
    if factor:
        return factor
    step = (close.shift() / close).dropna()                          # > 1: Yahoo's own closes drop that day
    # a split and a bonus together, with only one of them listed: Yahoo's closes run on, the stored ones are N times them
    around = step[(step.index >= before.index[0]) & (step.index <= after.index[-1])]
    for n in (k, 1 / k):
        if round(n) >= 2 and abs(n / round(n) - 1) <= 0.015 and around.between(0.75, 1.33).all():
            return float(round(n)) if n == k else 1.0 / round(n)
    # listed, but Yahoo never rescaled its own history (some ETFs): the break is in its closes too
    for d, f in near:
        own = step[(step.index >= min(d, day) - timedelta(days=5)) & (step.index <= max(d, day) + timedelta(days=5))]
        if abs(stored / f - 1) <= 0.1 and (abs(own / f - 1) <= 0.1).any():
            return f
    return None


def find_splits(company, model, reference, since=None):
    """(splits, others): stored breaks that are splits [{at, day, factor, before, after}], and the ones that are not."""
    f = _frame(company, model)
    cand = [i for i in candidates(f) if since is None or f["day"].iloc[i] >= since]
    if not cand:
        return [], []
    close, splits = reference(company.code, f["day"].iloc[cand[0]] - timedelta(days=30))
    last = f.groupby("day")["close"].last()
    ratio = (last / close.reindex(last.index)).dropna()                # stored / Yahoo: 1 = on today's scale
    days = [f["day"].iloc[i] for i in cand]
    found, others = [], []
    for n, i in enumerate(cand):
        day = days[n]
        lo, hi = (days[n - 1] if n else date.min), (days[n + 1] if n + 1 < len(days) else date.max)
        before = ratio[(ratio.index < day) & (ratio.index >= lo)].tail(REF_DAYS)
        after = ratio[(ratio.index >= day) & (ratio.index < hi)].head(REF_DAYS)
        row = {"at": f["at"].iloc[i], "day": day, "before": float(f["close"].iloc[i - 1]), "after": float(f["open"].iloc[i])}
        factor = break_factor(day, row["before"] / row["after"], before, after, close, splits)
        (found if factor else others).append({**row, "factor": factor})
    return found, others


class _Round4(Func):
    function = "ROUND"
    template = "%(function)s(%(expressions)s, 4)"


def _scaled(field, factor):
    return Cast(_Round4(Cast(F(field), FloatField()) / float(factor), output_field=FloatField()),
                DecimalField(max_digits=20, decimal_places=4))


def _backup(company, model, rows):
    """The rows as they were, appended to logs/candle_repair/<table>_<day>.csv.gz."""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    name = "daily" if model is DailyData else "5min"
    fields = [x.attname for x in model._meta.concrete_fields]
    with gzip.open(BACKUP_DIR / f"{name}_{datetime.now(IST):%Y%m%d}.csv.gz", "at", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["code"] + fields)
        w.writerows((company.code, *r) for r in rows.values_list(*fields).iterator(chunk_size=5000))


def apply_split(company, model, split):
    """Bring every row before the break to the scale after it. Returns the number of rows changed."""
    key = "date" if model is DailyData else "timestamp"
    k = split["factor"]
    old = model.objects.filter(company=company, **{f"{key}__lt": split["at"]})
    _backup(company, model, old)
    with transaction.atomic():
        n = old.update(volume=Cast(Cast(F("volume"), FloatField()) * float(k) + 0.5, model._meta.get_field("volume")),
                       previous=_scaled("previous", k), **{p: _scaled(p, k) for p in PRICES})
        model.objects.filter(company=company, **{key: split["at"]}).update(
            previous=Decimal(str(round(split["before"] / k, 4))))
    return n


def fix_splits(company, models=(DailyData, FiveMinuteData), reference=None, since=None, dry_run=False):
    """Find and fix the split breaks of one stock: {"fixed": [...], "others": [...]}, each with its table."""
    out = {"fixed": [], "others": []}
    cache = {}

    def ref(code, start):                                  # one Yahoo read serves both tables
        if "r" not in cache or cache["start"] > start:
            cache.update(r=(reference or yahoo_reference)(code, start), start=start)
        return cache["r"]

    for model in models:
        table = "daily" if model is DailyData else "5min"
        found, others = find_splits(company, model, ref, since)
        for s in found:
            rows = None if dry_run else apply_split(company, model, s)
            out["fixed"].append({"code": company.code, "table": table, "rows": rows, **s})
            logger.info("%s %s: split %.4g at %s (%s rows)", company.code, table, s["factor"], s["day"], rows)
        out["others"] += [{"code": company.code, "table": table, **s} for s in others]
    return out


# ==========================================================================
# missing sessions
# ==========================================================================
def gap_days(first=None, last=None):
    """Sessions inside the stored 5-minute history that fewer than half the usual number of stocks have candles for."""
    span = FiveMinuteData.objects.aggregate(a=Min("timestamp"), b=Max("timestamp"))
    if not span["a"]:
        return []
    first = first or span["a"].astimezone(IST).date()
    last = last or span["b"].astimezone(IST).date()
    at = lambda d, t: datetime.combine(d, t, tzinfo=IST)
    days = sorted(set(IndexFiveMinute.objects.filter(date__gte=first, date__lte=last, index__key="NIFTY")
                      .order_by().values_list("date", flat=True)))
    have = set(IndexFiveMinute.objects.filter(index__key="NIFTY", date__gte=first, date__lte=last)
               .order_by().values_list("timestamp", flat=True))
    days = [d for d in days if all(at(d, t) in have for t in PROBES)]        # full sessions only (not Muhurat trading)
    n = np.array([min(FiveMinuteData.objects.filter(timestamp=at(d, t)).count() for t in PROBES) for d in days], float)
    out = []
    for i, d in enumerate(days):
        usual = np.percentile(n[max(0, i - 15):i + 16], 75)
        if n[i] < GAP_SHARE * usual:
            out.append(d)
    return out


def windows(days, size=ANGEL_DAYS, hole=20):
    """The days grouped into request windows of at most `size` days, without asking for long stretches in between."""
    out = []
    for d in sorted(days):
        if out and (d - out[-1][0]).days < size and (d - out[-1][-1]).days <= hole:
            out[-1].append(d)
        else:
            out.append([d])
    return out


def angel_candles(code, first, last):
    """[(start IST, o, h, l, c, volume)] of 5-minute candles from Angel One; waits when it limits requests."""
    from paper_trading import angel
    inst = angel.instrument(code)
    params = {"exchange": "NSE", "symboltoken": inst["token"], "interval": "FIVE_MINUTE",
              "fromdate": f"{first:%Y-%m-%d} 09:15", "todate": f"{last:%Y-%m-%d} 15:30"}
    for wait in (5, 15, 30, 60, None):
        _time.sleep(ANGEL_GAP)
        try:
            res = angel.read_any(lambda sc: sc.getCandleData(dict(params)))[1]
            return [(datetime.fromisoformat(r[0]).astimezone(IST), *(float(x) for x in r[1:6]))
                    for r in (res or {}).get("data") or []]
        except angel.AngelError as exc:
            if wait is None or "limiting" not in str(exc).lower():
                raise
            _time.sleep(wait)


def day_scale(angel_close, daily_close, factors=()):
    """What to divide Angel One's prices by to get the stored scale: 1, or a split of the stock. None = neither fits."""
    if not daily_close:
        return None
    k = angel_close / daily_close
    x = min({1.0, *factors, *(1 / f for f in factors)}, key=lambda x: abs(k / x - 1))
    return x if abs(k / x - 1) <= 0.08 else None


def listed_factors(code, start):
    """The stock's splits since `start`, and what they make together."""
    f = [x for _, x in yahoo_reference(code, start)[1]]
    return {float(np.prod(f[i:])) for i in range(len(f))} | set(f)


def fill_gaps(company, days, fetch=angel_candles, factors=listed_factors, dry_run=False):
    """Add the stock's missing 5-minute candles of `days`: {"rows": n, "days": n, "skipped": [(day, why)]}."""
    span = FiveMinuteData.objects.filter(company=company).aggregate(a=Min("timestamp"), b=Max("timestamp"))
    out = {"rows": 0, "days": 0, "skipped": []}
    if not span["a"]:
        return out
    a, b = span["a"].astimezone(IST).date(), span["b"].astimezone(IST).date()
    days = [d for d in days if a <= d <= b]                     # not before the stock's own history starts
    daily = {d: float(c) for d, c in DailyData.objects.filter(company=company, date__in=days, close__gt=0)
             .values_list("date", "close")}
    splits = None                                               # asked from Yahoo only when a day's prices don't fit
    midnight = lambda d: datetime.combine(d, time(0), tzinfo=IST)
    for group in windows(days):
        stored = {t.astimezone(IST) for t in FiveMinuteData.objects.filter(
            company=company, timestamp__gte=midnight(group[0]), timestamp__lt=midnight(group[-1] + timedelta(days=1))
        ).values_list("timestamp", flat=True)}
        have = Counter(t.date() for t in stored)
        todo = [d for d in group if have[d] < FULL_DAY]
        if not todo:
            continue
        group = [d for d in group if todo[0] <= d <= todo[-1]]
        start, bars = midnight(group[0]), {}
        for r in fetch(company.code, group[0], group[-1]):
            if time(9, 15) <= r[0].time() < time(15, 30) and min(r[1:5]) > 0:
                bars.setdefault(r[0].date(), []).append(r)
        before = (FiveMinuteData.objects.filter(company=company, timestamp__lt=start).order_by("-timestamp")
                  .values_list("close", flat=True).first())
        objs, prev = [], float(before) if before else None
        for d in group:
            rows = sorted(bars.get(d, []))
            if not rows:
                continue                                          # not traded that day
            ref = daily.get(d) or prev                             # a special session can have no daily row
            k = day_scale(rows[-1][4], ref)
            if k is None:
                splits = factors(company.code, days[0] - timedelta(days=SPLIT_BEFORE)) if splits is None else splits
                k = day_scale(rows[-1][4], ref, splits)
                if k is None and d not in daily and not splits:
                    k = 1.0                                        # it never split: just a big move
            if k is None:
                out["skipped"].append((d, f"Angel One's close {rows[-1][4]:g} doesn't fit the stored {ref}"))
                continue
            new = 0
            for t, o, h, lo, c, v in rows:
                o, h, lo, c = (round(x / k, 4) for x in (o, h, lo, c))
                if t not in stored:
                    objs.append(_five_minute(company, t, prev, o, h, lo, c, round(v * k)))
                    new += 1
                prev = c
            out["days"] += bool(new)
        out["rows"] += len(objs)
        if objs and not dry_run:
            with transaction.atomic():
                FiveMinuteData.objects.bulk_create(objs, ignore_conflicts=True, batch_size=500)
                _relink(company, {o.timestamp for o in objs})
    return out


def _five_minute(company, t, prev, o, h, lo, c, v):
    d = lambda x: Decimal(str(round(x, 4)))
    return FiveMinuteData(
        timestamp=t, company=company, previous=d(prev or 0), open=d(o), high=d(h), low=d(lo), close=d(c), high_low=d(h - lo),
        close_open=d(c - o), high_open=d(h - o), open_low=d(o - lo), status=1 if c > o else 0, weekday=WEEKDAY[t.weekday()],
        week_number=t.isocalendar().week, volume=v)


def _relink(company, added):
    """Where added and stored candles meet, "previous" becomes the close of the candle that is now before it."""
    rows = (FiveMinuteData.objects.filter(company=company).order_by("timestamp")
            .values_list("pk", "timestamp", "close", "previous"))
    after = rows.filter(timestamp__gt=max(added)).first()
    chain = list(rows.filter(timestamp__gte=min(added), timestamp__lte=max(added))) + ([after] if after else [])
    for (_, t, close, _), (pk, t2, _, previous) in zip(chain, chain[1:]):
        if (t in added or t2 in added) and previous != close:
            FiveMinuteData.objects.filter(pk=pk).update(previous=close)
