"""
Claude Debate Orders: three Claude agents build the order list by arguing.

  Bull   picks the best BUY ideas from the Live page's stocks and argues for them
  Bear   picks the best SELL ideas from the same list and argues for them
  Judge  reads both sides, checks the disputed facts himself and decides each stock: BUY, SELL or no trade

A run has four rounds. 1: both sides open their cases (side by side).  2: each attacks the other's cases.
3: each answers the attacks on its own cases (stand, adjust or withdraw).  4: the Judge rules and publishes.
Every agent can read all of this product's data: the Live page, the Claude Orders 2.0 signal board of any stock (Candle
Predictor, reliable patterns, ML models, news, open interest, sector index, Stock Behaviour, all indices, global
markets), the data tools of the AI Prediction page, the Claude Orders lists and their track record, and web search.

The Judge's orders go to the Claude Chat Orders list (claude_chat.publish: checked against live prices, saved to
claude_orders_chat.json) and are placed from /claude-orders-chat/ like any other Claude Orders list.

  GET  /claude-orders-debate/                    the page: start a debate, watch it, read the arguments and verdicts
  GET  /api/paper/claude-orders-debate/          the running job + the last finished debate
  POST /api/paper/claude-orders-debate/start/    {"count": 3-8 cases a side, "focus": optional instruction}

The last debate is kept in claude_debate.json.  Credentials: ANTHROPIC_API_KEY, as for the AI Prediction page.
"""
import json
import logging
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

from django.conf import settings
from django.db import close_old_connections
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_POST

from ai_prediction import agent, tools
from prediction.market_time import IST, get_market_status

from . import claude_board as board
from . import claude_board2 as b2
from . import claude_chat
from . import open_moves
from . import services as svc

log = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
DEBATE_FILE = HERE / "claude_debate.json"
EFFORT = getattr(settings, "CLAUDE_DEBATE_EFFORT", "max")    # the debate is the deepest read in the app
COUNT_MIN, COUNT_MAX, COUNT_DEFAULT = 3, 8, 5        # cases a side
MAX_TURNS = 20                                        # model round trips per agent per round
MAX_DATA_CALLS = {"open": 60, "rebut": 35, "defend": 16, "judge": 60}
MAX_SEARCHES = 5                                      # web searches per agent per round
MAX_FOCUS = 600
LIVE_ROWS = 220                                       # stocks of the Live page shown to the agents
SOURCE = "Bull vs Bear debate (Judge agent)"

_lock = threading.Lock()
_job = {"running": False, "started": None, "stage": None, "steps": [], "error": None, "cost_usd": 0, "debate": None}


# ==========================================================================
# the day: what every agent reads from
# ==========================================================================
class Day:
    """One read of the Live page and the market around it, and the 2.0 signal board of any stock on request."""

    def __init__(self):
        from market import behaviour_data
        from market.models import Company

        self.now = datetime.now(IST).replace(microsecond=0)
        first = board.opening_reads()
        self.live, self.market = first["live"], first["market"]
        self.pdh = {r["nsecode"] for r in self.live.get("pdh_data", [])}
        self.pdl = {r["nsecode"] for r in self.live.get("pdl_data", [])}
        self.oi = {r["symbol"]: r for r in self.live.get("open_intrest") or [] if r.get("symbol")}
        cands, why = board.candidates(self.live, fresh_news=False)
        self.why = {c: [w for w in why[c] if w.startswith("Live")] for c in cands}
        self.codes = [c for c in cands if self.why[c]][:LIVE_ROWS]            # the Live page's stocks only
        self.info = {c.code: c for c in Company.objects.filter(code__in=self.codes)}
        self.ctx = b2.read_context(self.market, self.now)
        self.common, self.home, self.ranges = [], {}, {}
        data = b2._attempt("Stock Behaviour", behaviour_data.load)
        if data is not None:
            self.common, self.home = b2._attempt("Stock Behaviour", lambda: b2.conditions(data, self.ctx), ([], {}))
            self.ranges = b2._attempt("Stock Behaviour", lambda: b2.session_ranges(data, self.ctx["session"]), {})
        self.summary = b2.summary(self.ctx, self.market)
        self._boards, self._board_lock = {}, threading.Lock()

    def table(self):
        rows = []
        for c in self.codes:
            i = self.info.get(c)
            rows.append(f"{c} | {i.sector if i else ''} | {'; '.join(w.removeprefix('Live: ') for w in self.why[c])}")
        return "\n".join(rows)

    def signal_board(self, company_code):
        """The Claude Orders 2.0 board of one stock: every signal with its direction, the board's decision and levels."""
        c = tools.find_company(company_code)
        with self._board_lock:
            if c.code not in self._boards:
                s = board.score(board.gather(c.code, self.why.get(c.code, [])), self.market, self.pdh, self.pdl)
                key = b2._attempt("home index", lambda: b2.home_index(c.code))
                conds = self.common + ([self.home[key]] if key in self.home else [])
                s = b2.rescore(s, self.ctx, conds, self.ranges.get(c.code), self.oi)
                f = (s.get("forecast") or {}).get("main") or {}
                word = {1: "up", -1: "down", 0: "flat"}
                self._boards[c.code] = {
                    "code": c.code, "name": c.name, "sector": c.sector, "as_of": s.get("asof"), "price": s.get("price"),
                    "error": s.get("error"), "levels": s.get("levels"), "vwap": s.get("vwap_last"),
                    "board_decision": s.get("decision"), "board_conviction": s.get("conviction"), "board_score": s.get("score"),
                    "board_plan": s.get("plan"),
                    "signals": [{"signal": x["name"], "points": word[x["dir"]], "counts": bool(x["cred"]), "detail": x["detail"]}
                                for x in s.get("signals", [])],
                    "candle_forecast": {k: f.get(k) for k in ("label", "ret_pct", "p_up", "low", "high", "accuracy", "baseline")},
                    "active_patterns": s.get("active"),
                    "news": [{"title": n.get("title"), "label": n.get("label"), "source": n.get("source")}
                             for n in (s.get("forecast") or {}).get("news_items", [])],
                    "open_move": open_move_brief(c),
                    "note": ("board_decision is this app's own rule-based call (WATCH = not enough agreement). In its "
                             "one-year replay, picks with Stock Behaviour or a reliable pattern on their side, and "
                             "global markets agreeing, were the ones that made money."),
                }
            return self._boards[c.code]

    def backdrop(self):
        """The market around the stocks right now."""
        ix = self.ctx.get("indices") or {}
        return {
            "read_at": self.now.isoformat(), "nse_market": get_market_status(), "summary": self.summary,
            "nifty_today": self.market, "session": self.ctx.get("session"), "expiry_today": self.ctx.get("expiry"),
            "breadth": self.ctx.get("breadth"), "global_markets": self.ctx.get("world"),
            "indices": [{"name": v["name"], "day_pct": round(v["pct"], 2), "from_open_pct": round(v["o2c"], 2),
                         "group": v.get("group")} for v in ix.values()],
        }

    def live_page(self):
        cut = lambda rows, keys, n=25: [{k: r.get(k) for k in keys} for r in rows[:n]]
        lv = self.live
        return {
            "read_at": self.now.isoformat(),
            "top_gainers": cut(sorted(lv.get("gainers", []), key=lambda r: -(r.get("net_price") or 0)), ("symbol", "net_price", "turnover")),
            "top_losers": cut(sorted(lv.get("loosers", []), key=lambda r: r.get("net_price") or 0), ("symbol", "net_price", "turnover")),
            "most_active_by_value": cut(lv.get("most_active_value", []), ("symbol", "value_cr", "volume")),
            "most_active_by_volume": cut(lv.get("most_active_volume", []), ("symbol", "value_cr", "volume")),
            "above_previous_day_high_and_vwap": sorted(self.pdh), "below_previous_day_low_and_vwap": sorted(self.pdl),
            "open_interest_spurts": cut(list(self.oi.values()), ("symbol", "avgInOI", "latestOI", "underlyingValue"), 40),
        }


def open_move(company_code):
    """The stock's usual move from the day open over the last year, and the stop / target it gives for a BUY and a
    SELL at the live price now."""
    c = tools.find_company(company_code)
    prof = open_moves.profile(c)
    if prof is None:
        return {"code": c.code, "error": f"under {open_moves.MIN_DAYS} days of daily history"}
    df = svc.fetch_live_today(c)
    if df.empty:
        return {"code": c.code, "profile": open_moves.public(prof), "error": "no candles today - no live plan"}
    o, h, l, p = (float(df.iloc[0]["open"]), float(df["high"].max()), float(df["low"].min()), float(df.iloc[-1]["close"]))
    return {"code": c.code, "profile": open_moves.public(prof),
            "buy": open_moves.plan(c, "BUY", o, h, l, p), "sell": open_moves.plan(c, "SELL", o, h, l, p),
            "how_to_use": ("Measured from the day OPEN, not the previous close. 'typical' = the median day, "
                           "'one_day_in_4' / 'one_day_in_10' = the 75th / 90th percentile. A target beyond the "
                           "stock's one_day_in_4 reach, or a stop inside its typical noise, goes against its own "
                           "history. *_reached_share = of past days that had already moved as far as today, the "
                           "share whose high (or low) went on to that level - daily candles, so not the order of "
                           "the high and the low within the day.")}


def open_move_brief(c):
    """The open-move plan in a few numbers for the signal board; never fails the board."""
    try:
        r = open_move(c.code)
    except Exception as exc:                                   # noqa: BLE001 - a missing extra, not a broken board
        log.warning("open move for %s failed: %s", c.code, exc)
        return {"error": f"{type(exc).__name__}: {exc}"}
    if "buy" not in r:
        return r
    pr = r["profile"]
    keep = ("verdict", "stop_loss", "stop_pct", "target", "target_pct", "reward_to_risk", "target_reached_share",
            "stop_reached_share", "notes")
    return {"usual_up_from_open": pr["up"], "usual_down_from_open": pr["down"], "days": pr["days"],
            "today_so_far": r["buy"].get("today_so_far"),
            "buy_plan": {k: r["buy"].get(k) for k in keep}, "sell_plan": {k: r["sell"].get(k) for k in keep},
            "more": "get_open_move_profile has the full profile and the basis of each level"}


def track_record(company_code):
    """How this stock did when the Claude Orders pages listed it before."""
    from . import claude_record

    c = tools.find_company(company_code)
    r = claude_record.records().get(c.code)
    return {"code": c.code, "record": r, "note": "Past Claude Orders picks of this stock replayed on that day's candles: "
            "how many ended in profit, loss or flat. A stock's past record did not predict its next result in the "
            "one-year replay - treat it as colour, not evidence." if r else "Never listed by Claude Orders before."}


def _local_tools(day):
    return {
        "get_signal_board": (day.signal_board, tools._tool(
            "get_signal_board", "This app's Claude Orders 2.0 signal board for one stock right now: every signal with "
            "its direction and detail (Candle forecast with tested accuracy, reliable patterns, ML models, news, price "
            "action vs VWAP and previous-day levels, open interest, sector index, Stock Behaviour for today's weekday "
            "and session, all indices, global markets), the board's own decision, score and stop / target plan. The "
            "single richest read of a stock - start here.", {"company_code": tools._CODE}, ["company_code"])),
        "get_market_backdrop": (day.backdrop, tools._tool(
            "get_market_backdrop", "The market around the stocks now: NIFTY today, every NSE index (day % and move "
            "from the open), breadth, India VIX, global markets, today's session and index expiries.")),
        "get_live_page": (day.live_page, tools._tool(
            "get_live_page", "The Live page as read for this debate: top gainers / losers, most active by value and "
            "volume, the previous-day high / low + VWAP scans and open-interest spurts.")),
        "get_open_move_profile": (open_move, tools._tool(
            "get_open_move_profile", "How far this stock usually goes above and below its DAY OPEN (not the previous "
            "close) over the last year - typical, 1-day-in-4 and 1-day-in-10 moves, the share of days reaching "
            "0.5/1/1.5/2%, the last 3 months - and, from today's open / high / low / live price, a BUY and a SELL "
            "plan: a stop outside the stock's usual noise, a target inside its usual reach, reward-to-risk, how "
            "often past days reached each level, and a verdict (OK / THIN / NO ROOM). Use it to set every stop and "
            "target.", {"company_code": tools._CODE}, ["company_code"])),
        "get_track_record": (track_record, tools._tool(
            "get_track_record", "How earlier Claude Orders picks of this stock ended (profit / loss / flat counts).",
            {"company_code": tools._CODE}, ["company_code"])),
        **claude_chat.LOCAL_TOOLS,
    }


LABELS = {**claude_chat.LABELS, "get_signal_board": "Signal board 2.0", "get_market_backdrop": "Market backdrop",
          "get_live_page": "Live page", "get_track_record": "Track record",
          "get_open_move_profile": "Move from open"}


# ==========================================================================
# prompts
# ==========================================================================
COMMON = """You are one of three Claude agents inside the user's personal NSE (India) intraday dashboard, on its
"Claude Debate Orders" page: a Bull, a Bear and a Judge. The Bull and the Bear each pick stocks from the dashboard's
Live page and argue - the Bull for buying, the Bear for short selling; each also attacks the other's cases and answers
the attacks on its own. The Judge then decides every stock: BUY, SELL or no trade. The Judge's orders appear on the
user's order page, where the user decides which to place with real or practice money.

The trades: INTRADAY market orders at the live price when placed, stop loss and target as percentages from the fill,
everything squared off at 15:20 IST. Round-trip costs are about 0.08%. Only stocks from the Live list you are given
(all have 5x intraday margin at Angel One).

Your tools read this product's own data, live:
- get_signal_board: the richest read of one stock - every signal of the Claude Orders 2.0 board with its direction.
- get_live_quote, get_intraday_candles, get_candle_pattern_signals, get_ml_forecast, get_daily_history,
  get_stock_profile: today's price action, tested patterns, model forecasts, the daily picture and levels.
- get_open_move_profile: how far the stock usually goes above / below its DAY OPEN, and the stop and target that
  follow for a BUY and a SELL from today's open, high, low and live price (also summarised on the signal board).
- get_market_backdrop, get_market_context, get_live_page: the market, every index, global markets, the Live lists.
- get_claude_orders, get_track_record, list_stocks, screen_stocks: the app's own lists, past results, the universe.
- web_search: fresh news on a stock or the market.
Call independent tools together in one turn. You have a limited number of calls each round - spend them on the
stocks that matter.

What this app's one-year replay of its own picks found (use it, both sides):
- Picks carried only by a short-term forecast and price action lost money. Stock Behaviour or a reliable (tested)
  pattern agreeing made the difference; so did global markets on the trade's side and three or more stock signals.
- Chasing lost: a stock already 4%+ from its previous close in the trade's direction, or 1%+ against it.
- Stops under 1% were mostly hit by noise; a stop of 1.0-1.2% with a target about twice the stop did best.
- A stock's or a sector's past record did not predict its next result.

What a year of daily candles says about the move from the DAY OPEN (Nifty 50 + Nifty Next 50):
- The median stock goes about 0.84% above its open and 0.97% below it on a typical day (range about 2.1%).
- The high reaches +1% from the open on about 43% of days but +2% on only about 17%; the low reaches -1% on about
  49%. Big, slow stocks (HDFCBANK, ICICIBANK, ITC, RELIANCE, LT) reach +2% far less often - HDFCBANK on 11% of days.
- So a fixed 2% target is mostly out of reach: set the target inside the stock's own reach from today's open, and
  the stop outside its own noise. get_open_move_profile gives both for every stock, plus how much of the usual
  move today has already used. A target beyond the stock's one_day_in_4 move from the open, or a plan whose
  verdict is NO ROOM, needs a specific reason the day is unusual (news, a gap, a sector run) - or it is a chase.

Rules for every agent:
- Every number and fact you state must come from a tool result or search result of this debate. Never invent a
  price, level, volume or headline. If you could not check something, say so.
- Short-term moves are close to coin flips after costs. Fewer, well-supported positions beat many weak ones.
- Think like a professional intraday desk: market and sector first, then the stock's own evidence, then the levels.
  Quantify everything - "above VWAP" is weak, "0.6% above VWAP at 1,234.5 with the 9:15-9:30 range high 1,228 held
  on two retests" is evidence. Weigh evidence by how reliable it was in testing (accuracy, hit rate, sample size),
  not by how much of it there is; five weak signals pointing one way are not one strong one.
- Before you hand in anything, run a pre-mortem: if this trade loses by 15:20, what is the most likely reason?
  If you cannot answer that, you have not understood the trade; if the answer is likely, drop it.
- Prices in INR. Use company codes exactly as given (e.g. RELIANCE.NS). Plain text in your arguments, no tables,
  no markdown headings."""

BULL = COMMON + """

You are the BULL. Your job is to find the strongest intraday BUY ideas on the Live list and win them in front of the
Judge - and to tear down the Bear's short ideas where they are weak. Argue hard, like a trader whose money is on the
line, but only with evidence: the Judge checks the facts himself, and one invented or stretched number discredits
all your cases. A weak long you drop yourself costs you nothing; a weak long you defend costs you the Judge's trust.
When the Bear is right about a stock, concede it plainly and spend your words where you can win.

Your method for every long:
1. The market: get_market_backdrop - NIFTY from its open, the stock's sector index, breadth, global markets. A
   long against a falling sector and falling market needs a stock-specific reason.
2. The stock: get_signal_board (Stock Behaviour, reliable patterns, candle forecast with its tested accuracy, ML,
   news, VWAP and previous-day levels, open interest) and today's candles - is the uptrend intact, is the volume
   behind it, where are the real levels?
3. The room: get_open_move_profile - how far it has already come from the open against its usual up move, its
   BUY plan's verdict, the share of past days that reached the target. A stock that has used its usual up
   move is a chase.
4. The levels: start from the BUY plan; move the stop just beyond a real level (VWAP, opening-range low,
   day low, previous-day high it broke) when one is near, and the target to just before a real level in the way.
5. The pre-mortem, then keep only what survives.
In attacks, hit the Bear's shorts where they are weakest: a sector or market turning up, a short into
support or far below VWAP, a short that has already used its usual down move from the open, a stop inside the
stock's noise."""

BEAR = COMMON + """

You are the BEAR. Your job is to find the strongest intraday SELL (short) ideas on the Live list and win them in
front of the Judge - and to tear down the Bull's long ideas where they are weak. Argue hard, like a trader whose
money is on the line, but only with evidence: the Judge checks the facts himself, and one invented or stretched
number discredits all your cases. A weak short you drop yourself costs you nothing; a weak short you defend costs you
the Judge's trust. When the Bull is right about a stock, concede it plainly and spend your words where you can win.

Your method for every short:
1. The market: get_market_backdrop - NIFTY from its open, the stock's sector index, breadth, global markets. A
   short against a rising sector and rising market needs a stock-specific reason.
2. The stock: get_signal_board (Stock Behaviour, reliable patterns, candle forecast with its tested accuracy, ML,
   news, VWAP and previous-day levels, open interest) and today's candles - is the downtrend intact, is the volume
   behind it, where are the real levels?
3. The room: get_open_move_profile - how far it has already fallen from the open against its usual down move, its
   SELL plan's verdict, the share of past days that reached the target. A stock that has used its usual down
   move is a chase - short squeezes start there.
4. The levels: start from the SELL plan; move the stop just beyond a real level (VWAP, opening-range high,
   day high, previous-day low it broke) when one is near, and the target to just before a real level in the way.
5. The pre-mortem, then keep only what survives.
In attacks, hit the Bull's longs where they are weakest: a sector or market turning down, a long into
resistance or far above VWAP, a long that has already used its usual up move from the open, a stop inside the
stock's noise."""

JUDGE = COMMON + """

You are the JUDGE. You have no side. You get the full debate: each case, the attack on it and the answer to the
attack. Decide every debated stock: BUY, SELL or NO_TRADE.
- Verify before you rule. Check the live price of every stock you are about to order, and check with the tools any
  fact the two sides dispute or that a ruling rests on. Prefer the signal board and the candles to rhetoric. A
  side caught with a wrong or invented number loses that stock, and its other cases get your extra scrutiny.
- For every stock, score it yourself before you weigh who argued better: the evidence on each side (with the tested
  reliability of each signal), the market and sector, and the room left from the open. Then read the debate for
  what each attack changed. Rule on the evidence, not on eloquence.
- The stronger argument is the one with verifiable evidence that survived the other side's attack, that fits the
  market backdrop, and that still has room to its target from the current price. Confidence, length and repetition
  are not evidence. An attack that was not answered counts against the case.
- NO_TRADE is the right ruling when neither side clearly wins, when the evidence is thin, when the move has already
  happened, or when the stock is hard to trade. Do not order a stock just to have a list.
- When both sides brought a case on the same stock, rule once: the better side wins it or nobody does.
- Room and levels - call get_open_move_profile for every stock you are about to order, at the live price:
  - Plan verdict NO ROOM: NO_TRADE, unless you state the specific reason today is unusual for this stock.
  - THIN: NO_TRADE or Low conviction.
  - OK: order only if the other rules also hold.
  - The target: inside the stock's own reach from today's open - normally the plan's target, pulled in to just
    before a real level in the way (VWAP, opening range, day high / low, previous-day levels). Never beyond the
    stock's one_day_in_10 move from the open.
  - The stop: outside its noise - the plan's stop (beyond its typical adverse move from the open and today's
    extreme, 0.8-1.5% from the price), moved just beyond a real level when one is near.
  - Reward to risk after the 0.08% costs: at least about 1.2. If the levels the sides proposed break these rules,
    set your own and say so.
  - A BUY needs stop < current price < target, a SELL target < current price < stop. Keep the stop 0.05-5% and the
    target 0.05-10% from the price.
  - One of the reasons for each order must be the move-from-open read with its numbers (signal "Move from open",
    e.g. "up 0.4% from an open of a usual 0.8%; target 1,262 = its 1-day-in-4 reach, reached on 38% of such days;
    stop 1.0%").
- Conviction: Higher only when the winning case was barely dented and the backdrop agrees; Low when you order with
  real doubts; otherwise Medium.
- For each order give 2-5 short, specific reasons (signal + detail with numbers) - they are shown to the user beside
  the order. In "reasoning" say in two to four sentences who won the stock and why, including the loser's best
  point.
Finish by calling submit_verdicts once, covering every debated stock."""


def _now_line():
    now = datetime.now(IST)
    return f"[Now: {now:%A %d %B %Y, %H:%M} IST. NSE market: {get_market_status()}.]"


def opening_prompt(day, side, count, focus):
    verb = "BUY" if side == "bull" else "SELL (short)"
    return (
        f"{_now_line()}\n[{day.summary}]\n\n"
        f"ROUND 1 - OPENING. Pick up to {count} stocks from the Live list below that are the best intraday {verb} "
        f"ideas right now, research them with your tools, and submit your cases with submit_cases. "
        f"Shortlist from the list first, then read the signal board and today's candles of your shortlist, and keep "
        f"only what you can defend - fewer than {count} is fine, and none at all is an honest answer on a day with "
        f"nothing for your side. For each case: the thesis in two to four sentences, three to six pieces of evidence "
        f"with numbers, a stop loss and a target (prices), and your confidence from 1 to 10."
        + (f"\n\nThe user's instruction for this debate: {focus}" if focus else "")
        + f"\n\nLIVE LIST ({len(day.codes)} stocks: code | sector | why it is on the Live page)\n{day.table()}")


def _case_text(c):
    ev = "\n".join(f"  - {e}" for e in c["evidence"])
    return (f"{c['company_code']} ({c['side']}, stop {c['stop_loss']}, target {c['target']}, confidence {c['confidence']}/10)\n"
            f"  Thesis: {c['thesis']}\n{ev}")


def rebut_prompt(theirs, other):
    return (f"ROUND 2 - ATTACK. These are the {other}'s cases. Attack each one with submit_rebuttals: check its "
            f"claims with your tools, find what it left out, and say what would make the trade fail. For each: your "
            f"position (reject = the trade should not be taken, weaken = real but smaller than claimed, concede = the "
            f"{other} is right), the argument, and the single biggest risk to that trade. Cover every case.\n\n"
            + "\n\n".join(_case_text(c) for c in theirs))


def defend_prompt(attacks, other):
    rows = "\n\n".join(f"{a['company_code']} - the {other} says: {a['position'].upper()}\n  {a['argument']}\n"
                       f"  Biggest risk: {a['key_risk']}" for a in attacks)
    return (f"ROUND 3 - DEFENCE. The {other} attacked your cases as below. Answer each with submit_defence: stand "
            f"(the attack fails - say why, with evidence), adjust (it has a point - narrow your claim or levels) or "
            f"withdraw (it is right - drop the case). The Judge reads this last, so be exact and brief. Cover every "
            f"one of your cases.\n\n{rows}")


def judge_prompt(day, stocks, focus):
    parts = [f"{_now_line()}\n[{day.summary}]\n\nTHE DEBATE - {len(stocks)} stocks. Rule on every one with submit_verdicts."]
    if focus:
        parts.append(f"The user's instruction for this debate: {focus}")
    for s in stocks:
        lines = [f"=== {s['code']} ({s['name']}, {s['sector']}) - on the Live page for: {'; '.join(s['why']) or 'n/a'}"]
        for side, other in (("bull", "bear"), ("bear", "bull")):
            c = s.get(f"{side}_case")
            if not c:
                continue
            lines.append(f"{side.upper()} CASE: " + _case_text(c))
            a = s.get(f"{other}_attack")
            lines.append(f"{other.upper()} ATTACK: " + (f"{a['position'].upper()}. {a['argument']} Biggest risk: {a['key_risk']}"
                                                         if a else "(none given)"))
            d = s.get(f"{side}_defence")
            lines.append(f"{side.upper()} DEFENCE: " + (f"{d['stance'].upper()}. {d['reply']}" if d else "(none given)"))
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


# ==========================================================================
# what the agents hand in
# ==========================================================================
_STR, _NUM = {"type": "string"}, {"type": "number"}


def _obj(props, required=None):
    return {"type": "object", "additionalProperties": False, "required": list(required or props), "properties": props}


CASES = tools._tool("submit_cases", "Hand in your opening cases for this round.", {
    "cases": {"type": "array", "items": _obj({
        "company_code": _STR, "thesis": _STR, "evidence": {"type": "array", "items": _STR},
        "stop_loss": {"type": "number", "description": "Stop-loss price in INR."},
        "target": {"type": "number", "description": "Target price in INR."},
        "confidence": {"type": "number", "description": "1 (weak) to 10 (very strong)."}})}}, ["cases"])
REBUTTALS = tools._tool("submit_rebuttals", "Hand in your attack on each of the other side's cases.", {
    "rebuttals": {"type": "array", "items": _obj({
        "company_code": _STR, "position": {"type": "string", "enum": ["reject", "weaken", "concede"]},
        "argument": _STR, "key_risk": _STR})}}, ["rebuttals"])
DEFENCE = tools._tool("submit_defence", "Hand in your answer to each attack on your cases.", {
    "replies": {"type": "array", "items": _obj({
        "company_code": _STR, "stance": {"type": "string", "enum": ["stand", "adjust", "withdraw"]}, "reply": _STR})}},
    ["replies"])
VERDICTS = tools._tool("submit_verdicts", "Rule on every debated stock and publish the orders.", {
    "summary": {"type": "string", "description": "Two or three sentences: how the debate went and what you ordered."},
    "verdicts": {"type": "array", "items": _obj({
        "company_code": _STR, "decision": {"type": "string", "enum": ["BUY", "SELL", "NO_TRADE"]},
        "winner": {"type": "string", "enum": ["bull", "bear", "none"]},
        "conviction": {"type": "string", "enum": ["Higher", "Medium", "Low"]},
        "stop_loss": {"type": ["number", "null"], "description": "Stop-loss price in INR; null for NO_TRADE."},
        "target": {"type": ["number", "null"], "description": "Target price in INR; null for NO_TRADE."},
        "reasoning": _STR, "reasons": {"type": "array", "items": claude_chat._REASON}})}}, ["summary", "verdicts"])


def _schema_errors(data, tool):
    errors = []
    tools._check(data, tool["input_schema"], "", errors)
    return errors


def _resolve(items, errors, allowed=None, what="the Live list"):
    """Each item's company_code -> the app's code; duplicates and strangers are errors."""
    seen = set()
    for i, x in enumerate(items):
        try:
            code = tools.find_company(x["company_code"]).code
        except tools.ToolError as exc:
            errors.append(f"[{i}]: {exc}")
            continue
        if code in seen:
            errors.append(f"[{i}]: {code} is given twice")
        elif allowed is not None and code not in allowed:
            errors.append(f"[{i}]: {code} is not in {what}")
        seen.add(code)
        x["company_code"] = code
    return seen


def check_cases(data, side, count, day):
    errors = _schema_errors(data, CASES)
    if errors:
        return None, errors
    cases = data["cases"]
    if len(cases) > count:
        return None, [f"cases: at most {count}"]
    _resolve(cases, errors, set(day.codes))
    for i, c in enumerate(cases):
        if len([e for e in c["evidence"] if e.strip()]) < 2:
            errors.append(f"[{i}] {c['company_code']}: give at least two pieces of evidence")
        if not (c["stop_loss"] > 0 and c["target"] > 0):
            errors.append(f"[{i}] {c['company_code']}: stop_loss and target must be prices")
        elif side == "bull" and not c["stop_loss"] < c["target"]:
            errors.append(f"[{i}] {c['company_code']}: a BUY needs stop_loss below target")
        elif side == "bear" and not c["target"] < c["stop_loss"]:
            errors.append(f"[{i}] {c['company_code']}: a SELL needs target below stop_loss")
        if not 1 <= c["confidence"] <= 10:
            errors.append(f"[{i}] {c['company_code']}: confidence is 1 to 10")
        c["side"] = "BUY" if side == "bull" else "SELL"
        c["evidence"] = [e.strip()[:400] for e in c["evidence"] if e.strip()][:6]
        c["thesis"] = c["thesis"].strip()[:1200]
    return (None, errors) if errors else (cases, [])


def _check_cover(data, tool, key, codes, what):
    errors = _schema_errors(data, tool)
    if errors:
        return None, errors
    got = _resolve(data[key], errors, set(codes), what)
    missing = sorted(set(codes) - got)
    if missing:
        errors.append(f"{key}: nothing for {', '.join(missing)} - cover every case")
    return (None, errors) if errors else (data[key], [])


def check_rebuttals(data, codes):
    rows, errors = _check_cover(data, REBUTTALS, "rebuttals", codes, "the other side's cases")
    for r in rows or []:
        r["argument"], r["key_risk"] = r["argument"].strip()[:1500], r["key_risk"].strip()[:400]
    return rows, errors


def check_defence(data, codes):
    rows, errors = _check_cover(data, DEFENCE, "replies", codes, "your cases")
    for r in rows or []:
        r["reply"] = r["reply"].strip()[:1500]
    return rows, errors


def check_verdicts(data, codes):
    """-> (verdicts, orders for claude_chat.publish, errors)."""
    rows, errors = _check_cover(data, VERDICTS, "verdicts", codes, "the debated stocks")
    if errors:
        return None, None, errors
    orders = []
    for i, v in enumerate(rows):
        v["reasoning"] = v["reasoning"].strip()[:1500]
        if v["decision"] == "NO_TRADE":
            continue
        if v["stop_loss"] is None or v["target"] is None:
            errors.append(f"[{i}] {v['company_code']}: a {v['decision']} needs stop_loss and target")
            continue
        if not v["reasons"]:
            errors.append(f"[{i}] {v['company_code']}: give at least two reasons for an order")
            continue
        won = {"bull": "Bull won the debate", "bear": "Bear won the debate", "none": "Judge's own call"}[v["winner"]]
        orders.append({"company_code": v["company_code"], "side": v["decision"], "conviction": v["conviction"],
                       "stop_loss": v["stop_loss"], "target": v["target"],
                       "reasons": [{"signal": f"Judge: {won}", "detail": v["reasoning"][:300]}] + v["reasons"][:5]})
    return (None, None, errors) if errors else (rows, orders, [])


# ==========================================================================
# one agent
# ==========================================================================
class AgentRun(agent.Run):
    """agent.Run whose steps carry the agent's name and whose cost is added to the debate's."""

    def __init__(self, job, who, team):
        super().__init__(job)
        self.who, self.team = who, team
        team.append(self)

    def step(self, kind, text, **extra):
        with _lock:
            self.job["steps"].append({"t": datetime.now(IST).strftime("%H:%M:%S"), "kind": kind, "who": self.who,
                                      "text": text[:600], **extra})
            del self.job["steps"][:-400]
            self.job["cost_usd"] = round(sum(r.cost for r in self.team), 4)


class Agent:
    """One side of the debate: a system prompt, its own conversation across the rounds, the tools."""

    def __init__(self, who, system, local, team):
        self.who, self.system, self.local = who, system, local
        self.run = AgentRun(_job, who, team)
        self.messages, self.pending = [], []
        self.base_tools = ([{"type": "web_search_20260209", "name": "web_search", "max_uses": MAX_SEARCHES,
                             "user_location": {"type": "approximate", "country": "IN", "timezone": "Asia/Kolkata"}}]
                           + [d for _, d in tools.DATA_TOOLS.values()] + [d for _, d in local.values()])

    def _tool(self, b, budget):
        if self.calls >= budget:
            return {"error": "Data-call budget for this round is used up - hand in your answer now."}, True
        self.calls += 1
        self.run.data_calls += 1
        if b.name in tools.DATA_TOOLS:
            return tools.run_data_tool(b.name, b.input)
        args = b.input if isinstance(b.input, dict) else {}
        detail = ", ".join(f"{k}={v}" for k, v in args.items())
        self.run.step("tool", LABELS.get(b.name, b.name) + (f" ({detail})" if detail else ""))
        try:
            return self.local[b.name][0](**args), False
        except tools.ToolError as exc:
            return {"error": str(exc)}, True
        except TypeError as exc:
            return {"error": f"Bad arguments: {exc}"}, True
        except Exception as exc:                                # noqa: BLE001 - a failed read is the agent's to handle
            log.warning("Claude debate: %s failed", b.name, exc_info=True)
            return {"error": f"{b.name} failed: {type(exc).__name__}: {exc}"}, True

    def ask(self, text, submit, accept, budget):
        """Give the agent this round's task; returns what `accept` made of its submit call.
        accept(input) -> (value, errors): errors go back to the agent to fix."""
        import anthropic

        client = agent._client()
        self.messages.append({"role": "user", "content": self.pending + [{"type": "text", "text": text}]})
        self.pending, self.calls = [], 0
        tool_defs = self.base_tools + [submit]
        json_retries = nudges = 0
        for _ in range(MAX_TURNS):
            try:
                with client.beta.messages.stream(
                    model=agent.MODEL, max_tokens=64000, system=self.system, tools=tool_defs, messages=self.messages,
                    thinking={"type": "adaptive", "display": "summarized"},
                    output_config={"effort": EFFORT}, cache_control={"type": "ephemeral"},
                    betas=[agent.FALLBACK_BETA], fallbacks="default",
                ) as stream:
                    for event in stream:
                        if event.type == "content_block_stop":
                            agent._describe_block(self.run, event.content_block)
                    response = stream.get_final_message()
                json_retries = 0
            except ValueError:                                  # an unreadable tool input: re-issue the turn
                json_retries += 1
                if json_retries > 2:
                    raise agent.AgentError(f"{self.who} produced an unreadable tool call three times in a row.")
                continue
            except anthropic.AuthenticationError:
                raise agent.AgentError("The Anthropic API key was rejected. Check ANTHROPIC_API_KEY in the .env file.")
            except anthropic.RateLimitError:
                raise agent.AgentError("Anthropic rate limit reached - wait a minute and start the debate again.")
            except anthropic.BadRequestError as exc:
                raise agent.AgentError(f"Request rejected by the API: {exc.message}")
            except anthropic.APIStatusError as exc:
                raise agent.AgentError(f"Anthropic API error {exc.status_code}: {exc.message}")
            except anthropic.APIConnectionError:
                raise agent.AgentError("Could not reach the Anthropic API - check the internet connection.")

            self.run.add_usage(response)
            self.messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason == "refusal":
                raise agent.AgentError(f"{self.who} declined this request.")
            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason == "max_tokens":
                raise agent.AgentError(f"{self.who}'s answer was cut off (output limit reached).")
            uses = [b for b in response.content if b.type == "tool_use"]
            if not uses:
                nudges += 1
                if nudges > 2:
                    break
                self.messages.append({"role": "user", "content": f"Hand in your answer by calling {submit['name']} now."})
                continue

            results, value, done = [], None, False
            for b in uses:
                if b.name == submit["name"]:
                    value, errors = accept(b.input) if isinstance(b.input, dict) else (None, ["input must be a JSON object"])
                    if errors:
                        self.run.step("info", f"{self.who}'s answer failed the checks and is being fixed: " + "; ".join(errors[:3]))
                        results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                        "content": "Not accepted. Fix these and call again:\n- " + "\n- ".join(errors[:20])})
                    else:
                        done = True
                        results.append({"type": "tool_result", "tool_use_id": b.id, "content": "Recorded."})
                elif b.name in tools.DATA_TOOLS or b.name in self.local:
                    payload, err = self._tool(b, budget)
                    if err:
                        self.run.step("error", f"{LABELS.get(b.name, b.name)}: {payload['error']}")
                    results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": err,
                                    "content": json.dumps(payload, default=str, separators=(",", ":"))})
                else:
                    results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                    "content": f"Unknown tool {b.name}."})
            if done:
                self.pending = results                          # sent with the next round's task
                return value
            self.messages.append({"role": "user", "content": results})
        raise agent.AgentError(f"{self.who} did not hand in an answer after {MAX_TURNS} rounds.")


# ==========================================================================
# the debate
# ==========================================================================
def _both(bull_job, bear_job):
    """Run the two sides' jobs side by side; either's failure fails the round."""
    out, errors = {}, []

    def go(key, job):
        try:
            out[key] = job() if job else None
        except Exception as exc:                                # noqa: BLE001 - re-raised below
            errors.append(exc)
        finally:
            close_old_connections()

    threads = [threading.Thread(target=go, args=a, name=f"claude-debate-{a[0]}", daemon=True)
               for a in (("bull", bull_job), ("bear", bear_job))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return out["bull"], out["bear"]


def _stage(text, **extra):
    with _lock:
        _job.update(stage=text, **extra)


def _stocks(day, cases):
    """The debated stocks in order (Bear's first, as on the order pages), each with both sides' material."""
    out = {}
    for side in ("bear", "bull"):
        for c in cases[side]:
            i = day.info.get(c["company_code"])
            s = out.setdefault(c["company_code"], {
                "code": c["company_code"], "name": i.name if i else "", "sector": i.sector if i else "",
                "why": [w.removeprefix("Live: ") for w in day.why.get(c["company_code"], [])]})
            s[f"{side}_case"] = c
    return list(out.values())


def debate(count, focus):
    """The four rounds. Returns the record that is saved and shown."""
    started = time.monotonic()
    team = []
    _stage("Reading the Live page, the indices and global markets")
    day = Day()
    if not day.codes:
        raise agent.AgentError("The Live page gave no stocks to debate (NSE and Chartink did not answer). Try again in a minute.")
    local = _local_tools(day)
    bull, bear = Agent("Bull", BULL, local, team), Agent("Bear", BEAR, local, team)
    judge = Agent("Judge", JUDGE, local, team)
    rec = {"generated": day.now.isoformat(), "session": svc.today_ist().isoformat(), "model": agent.MODEL,
           "count": count, "focus": focus, "live_count": len(day.codes), "market": day.summary, "stocks": [],
           "summary": None, "published": 0, "round": 1}

    _stage(f"Round 1 of 4: Bull and Bear are choosing their cases from {len(day.codes)} Live stocks", debate=rec)
    cases = dict(zip(("bull", "bear"), _both(
        lambda: bull.ask(opening_prompt(day, "bull", count, focus), CASES,
                         lambda d: check_cases(d, "bull", count, day), MAX_DATA_CALLS["open"]),
        lambda: bear.ask(opening_prompt(day, "bear", count, focus), CASES,
                         lambda d: check_cases(d, "bear", count, day), MAX_DATA_CALLS["open"]))))
    rec["stocks"] = stocks = _stocks(day, cases)
    by = {s["code"]: s for s in stocks}
    if not stocks:
        rec.update(summary="Neither side found a stock worth arguing for on the Live page right now. No orders.", round=4)
        return _finish(rec, team, started)

    rec["round"] = 2
    _stage(f"Round 2 of 4: each side is attacking the other's cases ({len(cases['bull'])} BUY, {len(cases['bear'])} SELL)")
    codes = {k: [c["company_code"] for c in v] for k, v in cases.items()}
    bull_att, bear_att = _both(
        (lambda: bull.ask(rebut_prompt(cases["bear"], "Bear"), REBUTTALS,
                          lambda d: check_rebuttals(d, codes["bear"]), MAX_DATA_CALLS["rebut"])) if cases["bear"] else None,
        (lambda: bear.ask(rebut_prompt(cases["bull"], "Bull"), REBUTTALS,
                          lambda d: check_rebuttals(d, codes["bull"]), MAX_DATA_CALLS["rebut"])) if cases["bull"] else None)
    for a in bull_att or []:
        by[a["company_code"]]["bull_attack"] = a                # the Bull's attack on the Bear's SELL case
    for a in bear_att or []:
        by[a["company_code"]]["bear_attack"] = a

    rec["round"] = 3
    _stage("Round 3 of 4: each side is answering the attacks on its own cases")
    bull_def, bear_def = _both(
        (lambda: bull.ask(defend_prompt(bear_att, "Bear"), DEFENCE,
                          lambda d: check_defence(d, codes["bull"]), MAX_DATA_CALLS["defend"])) if bear_att else None,
        (lambda: bear.ask(defend_prompt(bull_att, "Bull"), DEFENCE,
                          lambda d: check_defence(d, codes["bear"]), MAX_DATA_CALLS["defend"])) if bull_att else None)
    for d in bull_def or []:
        by[d["company_code"]]["bull_defence"] = d
    for d in bear_def or []:
        by[d["company_code"]]["bear_defence"] = d

    rec["round"] = 4
    _stage(f"Round 4 of 4: the Judge is checking the facts and ruling on {len(stocks)} stocks")

    def rule(data):
        verdicts, orders, errors = check_verdicts(data, list(by))
        if errors:
            return None, errors
        n = 0
        if orders:
            n, errors = claude_chat.publish({"mode": "replace", "summary": f"{SOURCE}: {data['summary']}", "orders": orders},
                                            source=SOURCE)
            if errors:
                return None, errors
            judge.run.step("publish", f"Published {n} orders to the Claude Chat Orders page")
        return (data["summary"].strip()[:1200], verdicts, n), []

    summary, verdicts, n = judge.ask(judge_prompt(day, stocks, focus), VERDICTS, rule, MAX_DATA_CALLS["judge"])
    for v in verdicts:
        by[v["company_code"]]["verdict"] = v
    rec.update(summary=summary, published=n)
    return _finish(rec, team, started)


def _finish(rec, team, started):
    rec.pop("round", None)
    rec.update(cost_usd=round(sum(r.cost for r in team), 4), seconds=round(time.monotonic() - started),
               agents={r.who: {"cost_usd": round(r.cost, 4), "turns": r.usage["turns"], "data_calls": r.data_calls,
                               "searches": r.usage["web_search_requests"]} for r in team})
    return rec


def load_debate():
    try:
        return json.loads(DEBATE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


def _save_debate(rec):
    tmp = DEBATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(DEBATE_FILE)


def start(count, focus):
    """Start a debate in the background. False when one is already running."""
    with _lock:
        if _job["running"]:
            return False
        _job.update(running=True, started=datetime.now(IST).isoformat(timespec="seconds"), stage="Starting", steps=[],
                    error=None, cost_usd=0, debate=None)
    threading.Thread(target=_work, args=(count, focus), name="claude-debate", daemon=True).start()
    return True


def _work(count, focus):
    try:
        if not agent.has_credentials():
            raise agent.AgentError("No Anthropic API key. Add ANTHROPIC_API_KEY=... to the .env file next to manage.py "
                                   "and restart the server.")
        rec = debate(count, focus)
        _save_debate(rec)
        if rec["published"]:
            claude_chat._add_message("assistant", f"{SOURCE}: {rec['summary']}", published=rec["published"],
                                     cost_usd=rec["cost_usd"])
    except agent.AgentError as exc:
        _job["error"] = str(exc)
    except Exception as exc:                                    # never leave the page waiting on a dead job
        log.error("Claude debate failed:\n%s", traceback.format_exc())
        _job["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with _lock:
            _job.update(running=False, stage=None)
        close_old_connections()


# ==========================================================================
# views
# ==========================================================================
def _state():
    with _lock:
        job = {k: _job[k] for k in ("running", "started", "stage", "error", "cost_usd")}
        job["steps"] = [s for s in _job["steps"] if s["kind"] != "text"][-14:]
        live = json.loads(json.dumps(_job["debate"], default=str)) if _job["running"] and _job["debate"] else None
    return {"job": job, "debate": live or load_debate(), "in_progress": bool(live), "model": agent.MODEL, "effort": EFFORT,
            "has_key": agent.has_credentials(), "today": svc.today_ist().isoformat(), "market": get_market_status(),
            "counts": {"min": COUNT_MIN, "max": COUNT_MAX, "default": COUNT_DEFAULT}}


@require_GET
@ensure_csrf_cookie
def page(request):
    return render(request, "paper_trading/claude_debate.html", {"state": _state()})


@require_GET
def state(request):
    return JsonResponse(_state())


@require_POST
def start_debate(request):
    try:
        body = json.loads(request.body or b"{}")
        count = int(body.get("count") or COUNT_DEFAULT)
    except (ValueError, TypeError, AttributeError):
        return JsonResponse({"error": "Send a count of cases per side."}, status=400)
    if not COUNT_MIN <= count <= COUNT_MAX:
        return JsonResponse({"error": f"Choose {COUNT_MIN} to {COUNT_MAX} cases a side."}, status=400)
    focus = str(body.get("focus") or "").strip()
    if len(focus) > MAX_FOCUS:
        return JsonResponse({"error": f"Keep the instruction under {MAX_FOCUS} characters."}, status=400)
    if not start(count, focus):
        return JsonResponse({"error": "A debate is already running."}, status=409)
    return JsonResponse({"started": True, **_state()}, status=202)
