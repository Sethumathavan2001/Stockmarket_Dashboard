"""Settings, file locations and the agent registry of Claude Agent Orders.

Every number in brackets in the agents' brief is a setting here; override any of them in settings.py with
AGENT_ORDERS = {"min_confidence": 65, ...}.
"""
from pathlib import Path

from django.conf import settings

SOURCE = "Claude Agent Orders"
HERE = Path(__file__).resolve().parent.parent                       # paper_trading/
ORDERS_FILE = HERE / "claude_orders_agents.json"
DIR = Path(settings.BASE_DIR) / "logs" / "agents"
RUNS_DIR = DIR / "runs"
LATEST_FILE = DIR / "latest.json"
EVENTS_FILE = DIR / "events.json"
WEIGHTS_FILE = DIR / "weights.json"
SUGGESTIONS_FILE = DIR / "weight_suggestions.json"
JOURNAL_DIR = DIR / "journal"
REVIEWS_DIR = DIR / "reviews"
CACHE_DIR = DIR / "cache"
# Claude Agent Option Orders: the same agents on NIFTY options (the Options tab of every Claude Orders page)
OPTIONS_SOURCE = "Claude Agent Option Orders"
OPTIONS_RUNS_DIR = DIR / "options" / "runs"
OPTIONS_LATEST_FILE = DIR / "options" / "latest.json"
OPTIONS_DECIDED_FILE = DIR / "options" / "decided.json"       # the last decided run: what the tab recommends

DEFAULTS = {
    # candidates
    "candidates": 8,                  # stocks analysed per run (the best-ranked of the Live page)
    "min_price": 50.0,                # skip stocks under this price (Rs)
    "chase_pct": 4.0,                 # a stock this far from its previous close is picked only when nothing else is left
    # Timing Agent
    "open_block_minutes": 15,         # no new trades 09:15 - 09:30
    "last_entry": "15:00",            # no new entries after this time
    "event_block_minutes": 15,        # no new trades this close to a HIGH-impact event
    # Sanity Checker
    "stale_seconds": 120,             # data older than this is stale
    "circuit_pct": 1.0,               # within this % of the upper / lower circuit = near circuit
    "min_turnover_cr": 3.0,           # less than this traded today (Rs crore) = low liquidity
    "max_spread_pct": 0.30,           # best bid / ask spread wider than this % = abnormal
    # Judge
    "min_confidence": 60,             # below this the Judge's BUY / SELL becomes NO_TRADE
    "watch_margin": 5,                # a NO_TRADE this close to min_confidence is on the Watch list
    # Risk Manager
    "risk_per_trade_pct": 1.0,        # of capital
    "max_daily_loss_pct": 3.0,        # of capital
    "max_open_trades": 3,
    # Portfolio / Exposure
    "max_sector_positions": 2,
    "max_direction_pct": 70.0,        # of total open exposure, long or short (checked once there are 2+ positions)
    # Entry/Exit Planner
    "min_rr": 2.0,                    # reject plans with risk:reward below 1:min_rr
    "min_stop_pct": 0.8,              # stops tighter than this % were mostly hit by noise in the app's replay
    "max_stop_pct": 2.5,
    # Weight Optimizer
    "review_days": 20,                # trading days of reviews it learns from
    "max_weight_step": 0.1,           # most a weight may change in one day
    "min_signals": 8,                 # signals an agent needs in a regime before its weight is touched
    # Indices (recommended through index options on the Options page)
    "indices": ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"],
    "index_min_stop_pct": 0.35,       # an index moves less than a stock: tighter stop limits
    "index_max_stop_pct": 1.2,
    "extra_from_board2": 3,           # Claude Orders 2.0's own picks added to the Live page's candidates
    # NIFTY options (the Options tab): Paper Trading 2's wallet, the same risk rules
    "option_indices": ["NIFTY"],
    "option_min_premium": 5.0,        # don't write an option worth less than this (Rs a unit)
    "option_sell_min_rr": 0.5,        # writing: the gain at the target over the loss at the stop (it wins more often)
    "option_wall_steps": 3,           # write at the OI wall when it is within this many strikes beyond the money
}


def cfg():
    """The settings in force: DEFAULTS overridden by settings.AGENT_ORDERS."""
    return {**DEFAULTS, **(getattr(settings, "AGENT_ORDERS", None) or {})}


# id, name, category, can_veto, engine
AGENTS = [
    ("timing", "Timing Agent", "Gatekeepers", True, "code"),
    ("sanity", "Sanity Checker", "Gatekeepers", True, "code"),
    ("regime", "Market Regime Agent", "Regime", False, "code"),
    ("technical", "Technical Analyst", "Analysts", False, "code"),
    ("price_action", "Price Action / Pattern Agent", "Analysts", False, "code"),
    ("volume", "Volume & Order Flow Agent", "Analysts", False, "code"),
    ("options", "Options Data Agent", "Analysts", False, "code"),
    ("market", "Market Context Agent", "Analysts", False, "code"),
    ("news", "News & Sentiment Agent", "Analysts", False, "code"),
    ("macro", "FII/DII & Macro Agent", "Analysts", False, "code"),
    ("history", "Historical Pattern Agent", "History & Range", False, "code"),
    ("day_range", "Day Range Agent", "History & Range", False, "code"),
    ("behaviour", "Stock Behaviour Agent", "History & Range", False, "code"),
    ("ml", "ML Forecast Agent", "App Components", False, "code"),
    ("candles", "Candle Predictor Agent", "App Components", False, "code"),
    ("board", "Signal Board Agent", "App Components", False, "code"),
    ("record", "Track Record Agent", "App Components", False, "code"),
    ("live", "Live Page Agent", "App Components", False, "code"),
    ("global", "Global Markets Agent", "App Components", False, "code"),
    ("bull", "Bullish Agent", "Debate", False, "claude"),
    ("bear", "Bearish Agent", "Debate", False, "claude"),
    ("devil", "Devil's Advocate Agent", "Debate", False, "claude"),
    ("judge", "Judge Agent", "Decision", False, "claude"),
    ("planner", "Entry/Exit Planner", "Risk & Execution", False, "code"),
    ("risk", "Risk Manager Agent", "Risk & Execution", True, "code"),
    ("exposure", "Portfolio / Exposure Agent", "Risk & Execution", True, "code"),
    ("journal", "Trade Journal Agent", "Learning", False, "code"),
    ("reviewer", "Performance Reviewer", "Learning", False, "code"),
    ("optimizer", "Weight Optimizer", "Learning", False, "code"),
]
NAMES = {a[0]: a[1] for a in AGENTS}
ANALYSTS = ["technical", "price_action", "volume", "options", "market", "news", "macro",
            "history", "day_range", "behaviour", "ml", "candles", "board", "record", "live", "global"]
MARKET_WIDE = {"macro", "global"}               # the same report for every stock and index
REGIMES = ["TRENDING_UP", "TRENDING_DOWN", "RANGE_BOUND", "HIGH_VOLATILITY", "LOW_VOLATILITY_CHOP"]
# market-wide reports count half; a stock's own Claude Orders record didn't predict its next result in the replay
# ml and candles: on sessions they had not seen (2026), "edge" forecasts and "Reliable" patterns were right about half
# the time and gained less than the cost of a trade
DEFAULT_WEIGHT = {"macro": 0.5, "global": 0.5, "record": 0.25, "live": 0.5, "board": 0.75, "ml": 0.25, "candles": 0.25}
RELIABLE_PATTERN_POINTS = 10                    # what a "Reliable" pattern active now adds to the Candle Predictor's score


def registry():
    return [{"id": i, "name": n, "category": c, "can_veto": v, "engine": e} for i, n, c, v, e in AGENTS]
