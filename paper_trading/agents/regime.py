"""Market Regime Agent: today's regime for one stock and the index, and the strategy type that fits it."""
from . import indicators as ind

STRATEGIES = {
    "TRENDING_UP": ("trend-following", ["mean reversion"]),
    "TRENDING_DOWN": ("trend-following", ["mean reversion"]),
    "RANGE_BOUND": ("mean reversion", ["breakout", "trend-following"]),
    "HIGH_VOLATILITY": ("breakout", ["mean reversion"]),
    "LOW_VOLATILITY_CHOP": ("avoid", ["trend-following", "breakout"]),
}


def _vix(market):
    v = (market.get("indices_today") or {}).get("INDIA VIX") or {}
    return v.get("last"), ((market.get("backdrop") or {}).get("breadth") or {}).get("vix_pct")


def classify(b, market):
    """{regime, strength 0-100, recommended_strategy, avoid_strategies, reasons, ...} from ADX and ATR (15-minute and
    5-minute candles), today's range against the daily ATR, the gap at the open and India VIX."""
    df, q, daily = b.get("candles"), b.get("quote") or {}, b.get("daily") or {}
    if df is None or len(df) < 40:
        return {"regime": "RANGE_BOUND", "strength": 0, "recommended_strategy": "avoid",
                "avoid_strategies": ["trend-following", "breakout", "mean reversion"],
                "reasons": ["Not enough candles to classify the day - no strategy fits without data."]}
    m15 = ind.resample_15m(df)
    adx_s, pdi_s, mdi_s = ind.adx(m15)
    adx, pdi, mdi = ind.last(adx_s), ind.last(pdi_s), ind.last(mdi_s)
    ltp = q.get("ltp") or float(df["close"].iloc[-1])
    vwap = q.get("vwap")
    atr5 = ind.last(ind.atr(df))
    pdc = (q.get("previous_day") or {}).get("close")
    hi, lo = q.get("day_high"), q.get("day_low")
    range_pct = (hi - lo) / pdc * 100 if hi and lo and pdc else None
    gap = q.get("gap_pct")
    datr = daily.get("atr14_pct")
    vix, vix_chg = _vix(market)
    nifty = market.get("nifty") or {}

    reasons = [f"ADX(14) on 15-minute candles {adx:.1f}, +DI {pdi:.1f} vs -DI {mdi:.1f}."]
    if range_pct is not None:
        reasons.append(f"Range so far {range_pct:.2f}% of the previous close" + (f" vs a daily ATR of {datr:.2f}%." if datr else "."))
    if gap is not None:
        reasons.append(f"Gap at the open {gap:+.2f}%.")
    if atr5:
        reasons.append(f"ATR(14) on 5-minute candles {atr5:.2f} ({atr5 / ltp * 100:.2f}% of the price).")
    if vix is not None or vix_chg is not None:
        reasons.append("India VIX" + (f" {vix:.2f}" if vix is not None else "") + (f" ({vix_chg:+.2f}% today)." if vix_chg is not None else "."))
    if vwap:
        reasons.append(f"Price {ltp:.2f} vs VWAP {vwap:.2f}.")
    if nifty.get("day_pct") is not None:
        reasons.append(f"NIFTY {nifty['day_pct']:+.2f}% from its open, {nifty.get('last30_pct') or 0:+.2f}% in the last 30 minutes.")

    wide = datr and range_pct is not None and range_pct >= 1.3 * datr
    if wide or (gap is not None and abs(gap) >= 2.0) or (vix is not None and vix >= 22) or (vix_chg is not None and vix_chg >= 8):
        regime = "HIGH_VOLATILITY"
        ratio = (range_pct / datr) if wide else 1.3
        strength = min(100, round(50 * ratio))
    elif adx >= 25 and pdi > mdi and (not vwap or ltp > vwap):
        regime, strength = "TRENDING_UP", min(100, round(adx * 2))
    elif adx >= 25 and mdi > pdi and (not vwap or ltp < vwap):
        regime, strength = "TRENDING_DOWN", min(100, round(adx * 2))
    elif adx < 20 and datr and range_pct is not None and range_pct < 0.5 * datr:
        regime, strength = "LOW_VOLATILITY_CHOP", max(0, min(100, round(100 - adx * 3)))
    else:
        regime, strength = "RANGE_BOUND", max(0, min(100, round(100 - adx * 2.5)))
    rec, avoid = STRATEGIES[regime]
    if regime == "HIGH_VOLATILITY" and ((vix is not None and vix >= 25) or (wide and range_pct >= 2 * datr)):
        rec, avoid = "avoid", ["mean reversion", "trend-following", "breakout"]
        reasons.append("Volatility is extreme - no strategy type fits.")
    return {"regime": regime, "strength": strength, "recommended_strategy": rec, "avoid_strategies": avoid,
            "reasons": reasons, "adx": round(adx, 1), "plus_di": round(pdi, 1), "minus_di": round(mdi, 1),
            "atr_5m": round(atr5, 2) if atr5 else None, "range_pct": round(range_pct, 2) if range_pct is not None else None,
            "gap_pct": gap, "vix": vix, "vix_pct": vix_chg}
