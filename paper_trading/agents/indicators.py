"""Indicators on 5-minute candles (pure functions on a DataFrame: timestamp, open, high, low, close, volume).

timestamp is IST; the frame may hold several sessions - session-based values (VWAP, opening range) restart each day.
"""
from datetime import time

import numpy as np
import pandas as pd

OPEN = time(9, 15)


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n=14):
    """Wilder's RSI; 100 when there were no losses, 50 when nothing moved."""
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    out = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    out = out.where(dn > 0, 100.0)
    return out.where((up > 0) | (dn > 0), 50.0)


def macd(close, fast=12, slow=26, signal=9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def true_range(df):
    prev = df["close"].shift()
    return pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return true_range(df).ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    """(ADX, +DI, -DI), Wilder smoothing."""
    up, dn = df["high"].diff(), -df["low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = true_range(df).ewm(alpha=1 / n, adjust=False).mean().replace(0, np.nan)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / tr
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / tr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0), pdi.fillna(0), mdi.fillna(0)


def supertrend(df, n=10, mult=3.0):
    """(line, direction): direction 1 = up (line under the price), -1 = down (line above)."""
    a = atr(df, n).to_numpy()
    hl2 = ((df["high"] + df["low"]) / 2).to_numpy()
    close = df["close"].to_numpy()
    up, dn = hl2 - mult * a, hl2 + mult * a
    trend = np.ones(len(df), dtype=int)
    line = np.full(len(df), np.nan)
    for i in range(len(df)):
        if i:
            if close[i - 1] > up[i - 1]:
                up[i] = max(up[i], up[i - 1])
            if close[i - 1] < dn[i - 1]:
                dn[i] = min(dn[i], dn[i - 1])
            trend[i] = trend[i - 1]
            if trend[i - 1] == -1 and close[i] > dn[i - 1]:
                trend[i] = 1
            elif trend[i - 1] == 1 and close[i] < up[i - 1]:
                trend[i] = -1
        line[i] = up[i] if trend[i] == 1 else dn[i]
    return pd.Series(line, index=df.index), pd.Series(trend, index=df.index)


def session_vwap(df):
    """VWAP that restarts every session; without volume (indices) the session's time-weighted average price."""
    tp = (df["high"] + df["low"] + df["close"]) / 3
    day = df["timestamp"].dt.date
    vol = df["volume"].fillna(0)
    pv = (tp * vol).groupby(day).cumsum()
    v = vol.groupby(day).cumsum().replace(0, np.nan)
    twap = tp.groupby(day).cumsum() / (tp.groupby(day).cumcount() + 1)
    return (pv / v).fillna(twap)


def resample_15m(df):
    """15-minute candles from 5-minute ones, buckets from 09:15 each session."""
    if df.empty:
        return df.copy()
    t = df["timestamp"]
    minutes = (t.dt.hour * 60 + t.dt.minute) - (OPEN.hour * 60 + OPEN.minute)
    key = [t.dt.date, (minutes // 15).clip(lower=0)]
    g = df.groupby(key, sort=True)
    out = pd.DataFrame({"timestamp": g["timestamp"].first(), "open": g["open"].first(), "high": g["high"].max(),
                        "low": g["low"].min(), "close": g["close"].last(), "volume": g["volume"].sum()})
    return out.reset_index(drop=True)


def today(df, day=None):
    """The rows of one session (default: the last one in the frame)."""
    if df.empty:
        return df
    day = day or df["timestamp"].dt.date.iloc[-1]
    return df[df["timestamp"].dt.date == day]


def opening_range(day_df, minutes=15):
    """(high, low) of the first `minutes` of the session, or (None, None)."""
    if day_df.empty:
        return None, None
    t = day_df["timestamp"]
    first = day_df[(t.dt.hour * 60 + t.dt.minute) < OPEN.hour * 60 + OPEN.minute + minutes]
    if first.empty:
        return None, None
    return float(first["high"].max()), float(first["low"].min())


def pivots(high, low, close):
    """Classic floor pivots from a session's high / low / close."""
    p = (high + low + close) / 3
    return {"P": p, "R1": 2 * p - low, "S1": 2 * p - high, "R2": p + (high - low), "S2": p - (high - low),
            "R3": high + 2 * (p - low), "S3": low - 2 * (high - p)}


def swings(df, k=2):
    """Confirmed swing highs and lows: [(timestamp, price)] each, oldest first.
    A bar is a swing high when its high is the highest of the k bars either side (so the last k bars can't be one)."""
    highs, lows = [], []
    h, lo, ts = df["high"].to_numpy(), df["low"].to_numpy(), df["timestamp"].to_list()
    for i in range(k, len(df) - k):
        win_h, win_l = h[i - k:i + k + 1], lo[i - k:i + k + 1]
        if h[i] == win_h.max() and (win_h == h[i]).sum() == 1:
            highs.append((ts[i], float(h[i])))
        if lo[i] == win_l.min() and (win_l == lo[i]).sum() == 1:
            lows.append((ts[i], float(lo[i])))
    return highs, lows


def structure(highs, lows):
    """UP (higher highs and higher lows), DOWN (lower highs and lower lows) or MIXED, from the last two of each."""
    if len(highs) < 2 or len(lows) < 2:
        return "MIXED"
    hh, hl = highs[-1][1] > highs[-2][1], lows[-1][1] > lows[-2][1]
    lh, ll = highs[-1][1] < highs[-2][1], lows[-1][1] < lows[-2][1]
    if hh and hl:
        return "UP"
    if lh and ll:
        return "DOWN"
    return "MIXED"


def last(s):
    """The last value of a Series as a float, or None."""
    if s is None or len(s) == 0:
        return None
    v = s.iloc[-1]
    return None if pd.isna(v) else float(v)
