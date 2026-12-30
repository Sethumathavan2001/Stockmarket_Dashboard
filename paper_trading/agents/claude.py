"""The four Claude agents: Bullish, Bearish, Devil's Advocate and Judge.

They read only the code agents' reports (brief()) and answer through a submit tool whose input is checked here.
Two ways to run them:
  - from the page (run_api): four Messages API calls - Bull and Bear side by side, then the Devil's Advocate, then the
    Judge. Needs ANTHROPIC_API_KEY.
  - from Claude Code (/agent-orders): Claude writes the four answers into a JSON file and
    `python manage.py agent_orders decide FILE` checks them with the same accept_* functions.
The NIFTY options run (option_orders.py; /option-orders, `agent_orders ... --options`) uses the same four agents with
the OPTIONS note added, and its Judge also gives option_style: whether buying or selling an option fits the view better.
"""
import json
import logging
import threading
from datetime import datetime

from ai_prediction import agent, tools
from prediction.market_time import IST

from . import config

log = logging.getLogger(__name__)
SOURCES = ["timing", "sanity", "regime"] + config.ANALYSTS
DECIDERS = SOURCES + ["bull", "bear", "devil"]

COMMON = """You are one of the Claude agents on the "Claude Agent Orders" page of the user's personal NSE (India) intraday
dashboard. Trades are INTRADAY, squared off at 15:20 IST; round-trip costs are about 0.08%.
Code agents have already worked on every stock and index you get: the Timing Agent and the Sanity Checker let it
through, the Market Regime Agent classified its day, and sixteen analysts each gave a direction, a score from -100
(down) to +100 (up), a confidence from 0 to 100 (0 = it had nothing to go on), evidence and warnings:
  technical (VWAP, EMA 9/21/50, RSI, MACD, Supertrend on 5m and 15m), price_action (structure, breakouts, gaps),
  volume (participation, order flow, delivery), options (PCR, OI walls, build-up), market (NIFTY, sector, breadth,
  VIX), news (headlines, filings, event risk), macro (FII/DII flows, FII index futures, the event calendar),
  history (what this stock or index did on past sessions that had moved like today by this time of day),
  day_range (today's range against its normal day range: how much is used, where the price sits, room each way),
  behaviour (the Stock Behaviour page: weekday, session and NIFTY-down/up-day records, tested conditions),
  ml (the Stock Prediction page's tested models), candles (the Candle Predictor's tested patterns and analog
  forecast), board (the Claude Orders 2.0 signal board), record (past Claude Orders picks of the stock),
  live (why it is on the Live page), global (world markets).
"weighted" is their weighted score. macro and global are market-wide and given once. An Entry/Exit Planner, a Risk
Manager and a Portfolio / Exposure agent run after the Judge and can still veto.
Indices (kind "index", codes like NIFTY.IDX) are traded through index options: BUY = the index goes up (an at-the-money
call), SELL = it goes down (an at-the-money put). Indices have no volume, news, board or Live page reports.
In the app's own one-year replay, picks carried only by short-term forecasts and price action lost money; agreement
from Stock Behaviour or history, and not chasing a stock already 4%+ from its previous close, paid.
ml and candles are weak evidence: checked on sessions they had not seen (2026), "edge" forecasts and "Reliable" patterns
were right about half the time, whatever their tested figures say, and gained less than the costs. Use them as
background only, never as a main reason for a trade or for confidence.
Rules: use only the reports given - every number you state must come from them. Prices in INR. Use the codes exactly
as given. Plain text, no markdown."""

BULL = COMMON + """

You are the BULLISH AGENT. You argue the strongest honest case for going LONG, using only the analyst reports
provided. Cite which agent's evidence supports each point. Admit the biggest weakness in your case.
Output per stock: {thesis, supporting_points: [{point, source_agent}], biggest_weakness, conviction 0-100}.
Give a case for every stock you are given; when the long case is weak, say so and give it a low conviction."""

BEAR = COMMON + """

You are the BEARISH AGENT. You argue the strongest honest case for going SHORT, using only the analyst reports
provided. Cite which agent's evidence supports each point. Admit the biggest weakness in your case.
Output per stock: {thesis, supporting_points: [{point, source_agent}], biggest_weakness, conviction 0-100}.
Give a case for every stock you are given; when the short case is weak, say so and give it a low conviction."""

DEVIL = COMMON + """

You are the DEVIL'S ADVOCATE AGENT. You receive the bull and bear arguments. Identify which side is currently
stronger and attack it: find flawed logic, ignored evidence, or overconfidence.
Output per stock: {stronger_side: BULL | BEAR | NEITHER, challenges: [], does_case_survive: bool}."""


OPTIONS = """

THIS RUN IS FOR NIFTY OPTIONS (the Options tab of the Claude Orders pages): only NIFTY is debated. BUY = NIFTY goes up,
SELL = it goes down, NO_TRADE = no option trade. After the Judge, the Entry/Exit Planner builds both ways to trade the
view from the option chain; the Risk Manager sizes each in lots on the Paper Trading 2 account (the same risk
rules) and the Exposure agent checks its open option positions:
  option buying: buy the at-the-money call (up) or put (down). It needs NIFTY to move soon - time decay works against
    it - and it can lose at most the premium. The planner allows it only with a clear path to a 1:2 target on the NIFTY
    level (on a range-bound day the VWAP, the day's high and low and the swings stand in the way too). It suits
    trending and breakout days and an IV that is not already high.
  option selling: write the out-of-the-money put (up) or call (down) at the open-interest wall, or the first strike
    beyond the money. It needs no clear path: it earns when NIFTY merely stays on its side of the strike until 15:20.
    It blocks margin and loses fast if NIFTY runs through the strike. Its stop is the break of the strike or the plan's
    stop, whichever is nearer, its target the first level in the way; the planner refuses it when the gain there is too
    small for the risk. It suits range-bound days, a high or falling IV and the last days before expiry.
"option_menu" holds those contracts now: the expiry, days to it, lot size and ATM IV, and for each view ("up", "down")
the contract to buy and the one to write (strike, premium, bid / ask, IV, delta, open interest and its change today)."""

BULL_OPTIONS, BEAR_OPTIONS, DEVIL_OPTIONS = BULL + OPTIONS, BEAR + OPTIONS, DEVIL + OPTIONS
OPTION_STYLES = ["BUY", "SELL", "NONE"]


def judge_system(c=None, options=False):
    c = c or config.cfg()
    text = COMMON + f"""

You are the JUDGE AGENT, the final decision maker. Weigh the market regime, weighted analyst scores, bull and bear
arguments and the devil's advocate challenges. Prefer NO TRADE when evidence conflicts or confidence is below
{c['min_confidence']}. Never trade against a HIGH event risk (the news analyst's event_risk).
Output per stock: {{decision: BUY | SELL | NO_TRADE, confidence 0-100, summary (2 lines), deciding_factors: [],
agents_agreeing: [], agents_disagreeing: []}} - agents by id (technical, price_action, volume, options, market,
news, macro, regime, bull, bear, devil). A BUY or SELL below {c['min_confidence']} confidence is turned into NO_TRADE."""
    if options:
        text += OPTIONS + """
For NIFTY also give option_style: BUY when option buying fits the view better, SELL when option selling does - from
the regime, the IV and its change today, the days to expiry, the open-interest walls and the room left in the day;
NONE with NO_TRADE. With option_style SELL the claim is weaker: NIFTY holds above the put strike (BUY) or below the call
strike (SELL) until 15:20, and confidence is how sure you are of that. Both trades are shown to the user, and yours is
marked as the Judge's pick."""
    return text


_STR = {"type": "string"}
_CODE = {"type": "string", "description": "Company code exactly as given, e.g. RELIANCE.NS"}
_POINT = {"type": "object", "additionalProperties": False, "required": ["point", "source_agent"],
          "properties": {"point": _STR, "source_agent": {"type": "string", "enum": SOURCES}}}
_CASE = {"type": "object", "additionalProperties": False,
         "required": ["company_code", "thesis", "supporting_points", "biggest_weakness", "conviction"],
         "properties": {"company_code": _CODE, "thesis": _STR, "supporting_points": {"type": "array", "items": _POINT},
                        "biggest_weakness": _STR, "conviction": {"type": "integer", "description": "0-100"}}}
_REVIEW = {"type": "object", "additionalProperties": False,
           "required": ["company_code", "stronger_side", "challenges", "does_case_survive"],
           "properties": {"company_code": _CODE, "stronger_side": {"type": "string", "enum": ["BULL", "BEAR", "NEITHER"]},
                          "challenges": {"type": "array", "items": _STR}, "does_case_survive": {"type": "boolean"}}}
_DECISION = {"type": "object", "additionalProperties": False,
             "required": ["company_code", "decision", "confidence", "summary", "deciding_factors", "agents_agreeing",
                          "agents_disagreeing"],
             "properties": {"company_code": _CODE, "decision": {"type": "string", "enum": ["BUY", "SELL", "NO_TRADE"]},
                            "confidence": {"type": "integer", "description": "0-100"}, "summary": _STR,
                            "deciding_factors": {"type": "array", "items": _STR},
                            "agents_agreeing": {"type": "array", "items": {"type": "string", "enum": DECIDERS}},
                            "agents_disagreeing": {"type": "array", "items": {"type": "string", "enum": DECIDERS}}}}
BULL_TOOL = tools._tool("submit_long_cases", "Hand in the long case for every stock.",
                        {"cases": {"type": "array", "items": _CASE}}, ["cases"])
BEAR_TOOL = tools._tool("submit_short_cases", "Hand in the short case for every stock.",
                        {"cases": {"type": "array", "items": _CASE}}, ["cases"])
DEVIL_TOOL = tools._tool("submit_challenges", "Hand in your challenge for every stock.",
                         {"reviews": {"type": "array", "items": _REVIEW}}, ["reviews"])
JUDGE_TOOL = tools._tool("submit_decisions", "Hand in the decision for every stock.",
                         {"decisions": {"type": "array", "items": _DECISION}}, ["decisions"])
_OPTION_DECISION = {**_DECISION, "required": _DECISION["required"] + ["option_style"],
                    "properties": {**_DECISION["properties"], "option_style": {
                        "type": "string", "enum": OPTION_STYLES,
                        "description": "BUY = option buying fits the view better, SELL = option selling does; NONE with NO_TRADE"}}}
OPTION_JUDGE_TOOL = tools._tool("submit_decisions", "Hand in the decision for NIFTY, with the option style.",
                                {"decisions": {"type": "array", "items": _OPTION_DECISION}}, ["decisions"])


# ---------------------------------------------------------------- checks
def _cover(items, codes, what, errors):
    """{code: item} when items cover exactly `codes` once each; problems go to errors."""
    out = {}
    for i, it in enumerate(items):
        code = str(it.get("company_code") or "").strip().upper()
        if code and not code.endswith(".NS") and f"{code}.NS" in codes:
            code = f"{code}.NS"
        if code not in codes:
            errors.append(f"{what}[{i}]: {it.get('company_code')!r} is not one of the stocks given ({', '.join(codes)})")
        elif code in out:
            errors.append(f"{what}[{i}]: {code} is given twice")
        else:
            out[code] = {**it, "company_code": code}
    for c in codes:
        if c not in out:
            errors.append(f"{what}: no entry for {c}")
    return out


def _range(v, label, errors, lo=0, hi=100):
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        errors.append(f"{label}: must be a whole number {lo}-{hi}")


def accept_cases(data, codes, side):
    tool = BULL_TOOL if side == "bull" else BEAR_TOOL
    errors = []
    tools._check(data, tool["input_schema"], "", errors)
    if errors:
        return None, errors
    out = _cover(data["cases"], codes, "cases", errors)
    for code, c in out.items():
        _range(c["conviction"], f"{code} conviction", errors)
        if not c["thesis"].strip():
            errors.append(f"{code}: the thesis is empty")
        if not c["supporting_points"]:
            errors.append(f"{code}: give at least one supporting point")
        if not c["biggest_weakness"].strip():
            errors.append(f"{code}: name the biggest weakness")
    return (out, []) if not errors else (None, errors)


def accept_reviews(data, codes):
    errors = []
    tools._check(data, DEVIL_TOOL["input_schema"], "", errors)
    if errors:
        return None, errors
    out = _cover(data["reviews"], codes, "reviews", errors)
    for code, r in out.items():
        if not r["challenges"]:
            errors.append(f"{code}: give at least one challenge")
    return (out, []) if not errors else (None, errors)


def accept_decisions(data, codes, options=False):
    errors = []
    tools._check(data, (OPTION_JUDGE_TOOL if options else JUDGE_TOOL)["input_schema"], "", errors)
    if errors:
        return None, errors
    out = _cover(data["decisions"], codes, "decisions", errors)
    for code, d in out.items():
        _range(d["confidence"], f"{code} confidence", errors)
        if not d["summary"].strip():
            errors.append(f"{code}: the summary is empty")
        elif len(d["summary"]) > 400:
            errors.append(f"{code}: keep the summary to two lines (under 400 characters)")
        if d["decision"] != "NO_TRADE" and not d["deciding_factors"]:
            errors.append(f"{code}: a BUY or SELL needs its deciding factors")
        if options and d["decision"] != "NO_TRADE" and d["option_style"] == "NONE":
            errors.append(f"{code}: a BUY or SELL needs option_style BUY (option buying) or SELL (option selling)")
        elif options and d["decision"] == "NO_TRADE":
            d["option_style"] = "NONE"
    return (out, []) if not errors else (None, errors)


# ---------------------------------------------------------------- what the Claude agents read
def brief(run):
    """The debated stocks' reports, compact (no raw candles)."""
    keep = ("direction", "score", "confidence", "summary", "evidence", "warnings", "missing", "market_alignment",
            "event_risk", "structure", "breakouts", "buildup", "levels", "timeframes_agree", "volume_pace",
            "median_pct", "p90_pct", "used_pct", "used_frac", "position", "room_up_pct", "room_down_pct", "proj_high",
            "proj_low", "x90_high", "x90_low")
    stocks = []
    for s in run["stocks"]:
        if not s.get("debated"):
            continue
        extra = {"option_menu": s["option_menu"]} if s.get("option_menu") else {}     # the NIFTY options run
        stocks.append({**extra,
            "company_code": s["code"], "kind": s.get("kind", "stock"), "name": s.get("name"), "sector": s.get("sector"),
            "price": s.get("price"),
            "change_pct": s.get("change_pct"), "vwap": s.get("vwap"), "live_page": s.get("why"),
            "gates": {"timing": s["gates"]["timing"]["reason"], "sanity_notes": s["gates"]["sanity"].get("notes")},
            "regime": {k: (s.get("regime") or {}).get(k) for k in ("regime", "strength", "recommended_strategy",
                                                                   "avoid_strategies", "reasons")},
            "weighted": s.get("weighted"),
            "analysts": {a: {k: v for k, v in r.items() if k in keep} for a, r in (s.get("analysts") or {}).items()
                         if a not in config.MARKET_WIDE and r.get("confidence")},
            "silent_analysts": [a for a, r in (s.get("analysts") or {}).items()
                                if a not in config.MARKET_WIDE and not r.get("confidence")],
        })
    mk = run.get("market") or {}
    wide = ("direction", "score", "confidence", "summary", "evidence", "warnings", "risk_windows")
    return {"run": run["id"], "time": run["started"], "market": mk.get("summary"),
            "macro": {k: v for k, v in (run.get("macro") or {}).items() if k in wide},
            "global": {k: v for k, v in (run.get("global") or {}).items() if k in wide},
            "stocks": stocks}


def _cases_text(cases):
    return json.dumps(cases, ensure_ascii=False, default=str)


def bull_prompt(b):
    return ("Today's reports (JSON):\n" + json.dumps(b, ensure_ascii=False, default=str)
            + "\n\nArgue the LONG case for every stock and call submit_long_cases once.")


def bear_prompt(b):
    return ("Today's reports (JSON):\n" + json.dumps(b, ensure_ascii=False, default=str)
            + "\n\nArgue the SHORT case for every stock and call submit_short_cases once.")


def devil_prompt(b, bull, bear):
    return ("Today's reports (JSON):\n" + json.dumps(b, ensure_ascii=False, default=str)
            + "\n\nThe Bullish Agent's cases:\n" + _cases_text(list(bull.values()))
            + "\n\nThe Bearish Agent's cases:\n" + _cases_text(list(bear.values()))
            + "\n\nFor every stock, find the stronger side and attack it; call submit_challenges once.")


def judge_prompt(b, bull, bear, devil):
    return ("Today's reports (JSON):\n" + json.dumps(b, ensure_ascii=False, default=str)
            + "\n\nThe Bullish Agent's cases:\n" + _cases_text(list(bull.values()))
            + "\n\nThe Bearish Agent's cases:\n" + _cases_text(list(bear.values()))
            + "\n\nThe Devil's Advocate's challenges:\n" + _cases_text(list(devil.values()))
            + "\n\nDecide every stock and call submit_decisions once.")


# ---------------------------------------------------------------- the API path
class _Run(agent.Run):
    """agent.Run whose steps go to the page's job (not the AI Prediction job store)."""

    def __init__(self, job, who, lock):
        super().__init__(job)
        self.who, self.lock = who, lock

    def step(self, kind, text, **extra):
        if kind == "text":
            return
        with self.lock:
            self.job["steps"].append({"t": datetime.now(IST).strftime("%H:%M:%S"), "kind": kind, "who": self.who,
                                      "text": text[:400], **extra})
            del self.job["steps"][:-200]


def ask(job, lock, who, system, text, tool, accept, max_turns=4):
    """One agent, one task: call the API until the submit tool's input passes `accept`. Returns (value, cost)."""
    import anthropic

    client = agent._client()
    run = _Run(job, who, lock)
    messages = [{"role": "user", "content": text}]
    for _ in range(max_turns):
        try:
            with client.beta.messages.stream(
                model=agent.MODEL, max_tokens=32000, system=system, tools=[tool], messages=messages,
                thinking={"type": "adaptive", "display": "summarized"},
                output_config={"effort": agent.EFFORT}, cache_control={"type": "ephemeral"},
                betas=[agent.FALLBACK_BETA], fallbacks="default",
            ) as stream:
                for event in stream:
                    if event.type == "content_block_stop":
                        agent._describe_block(run, event.content_block)
                response = stream.get_final_message()
        except anthropic.AuthenticationError:
            raise agent.AgentError("The Anthropic API key was rejected. Check ANTHROPIC_API_KEY in the .env file.")
        except anthropic.RateLimitError:
            raise agent.AgentError("Anthropic rate limit reached - wait a minute and try again.")
        except anthropic.APIStatusError as exc:
            raise agent.AgentError(f"Anthropic API error {exc.status_code}: {exc.message}")
        except anthropic.APIConnectionError:
            raise agent.AgentError("Could not reach the Anthropic API - check the internet connection.")
        run.add_usage(response)
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "refusal":
            raise agent.AgentError(f"{who} declined this request.")
        if response.stop_reason == "max_tokens":
            raise agent.AgentError(f"{who}'s answer was cut off (output limit reached).")
        uses = [b for b in response.content if b.type == "tool_use"]
        if not uses:
            messages.append({"role": "user", "content": f"Hand in your answer by calling {tool['name']} now."})
            continue
        results, value = [], None
        for b in uses:
            if b.name != tool["name"]:
                results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True, "content": f"Unknown tool {b.name}."})
                continue
            value, errors = accept(b.input) if isinstance(b.input, dict) else (None, ["input must be a JSON object"])
            if errors:
                run.step("info", f"{who}'s answer failed the checks: " + "; ".join(errors[:3]))
                results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                "content": "Not accepted. Fix these and call again:\n- " + "\n- ".join(errors[:20])})
            else:
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": "Recorded."})
        if value is not None and not any(r.get("is_error") for r in results):
            return value, run.cost
        messages.append({"role": "user", "content": results})
    raise agent.AgentError(f"{who} did not hand in an acceptable answer after {max_turns} tries.")


def run_api(run, job, lock, stage, options=False):
    """Bull and Bear side by side, then the Devil's Advocate, then the Judge. Returns ({bull, bear, devil, judge}, cost).
    options=True: the NIFTY options run - the OPTIONS note in every prompt and the Judge's option_style."""
    b = brief(run)
    codes = [s["company_code"] for s in b["stocks"]]
    out, costs, errors = {}, [], []
    bull, bear, devil = (BULL_OPTIONS, BEAR_OPTIONS, DEVIL_OPTIONS) if options else (BULL, BEAR, DEVIL)

    def side(key, system, prompt, tool):
        try:
            value, cost = ask(job, lock, config.NAMES[key], system, prompt, tool, lambda d: accept_cases(d, codes, key))
            out[key] = value
            costs.append(cost)
        except Exception as exc:                                # noqa: BLE001 - re-raised below
            errors.append(exc)

    stage("The Bullish and Bearish agents are building their cases")
    threads = [threading.Thread(target=side, args=("bull", bull, bull_prompt(b), BULL_TOOL), daemon=True),
               threading.Thread(target=side, args=("bear", bear, bear_prompt(b), BEAR_TOOL), daemon=True)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    stage("The Devil's Advocate is attacking the stronger side")
    out["devil"], cost = ask(job, lock, config.NAMES["devil"], devil, devil_prompt(b, out["bull"], out["bear"]), DEVIL_TOOL,
                             lambda d: accept_reviews(d, codes))
    costs.append(cost)
    stage("The Judge is deciding")
    out["judge"], cost = ask(job, lock, config.NAMES["judge"], judge_system(options=options),
                             judge_prompt(b, out["bull"], out["bear"], out["devil"]),
                             OPTION_JUDGE_TOOL if options else JUDGE_TOOL, lambda d: accept_decisions(d, codes, options))
    costs.append(cost)
    return out, round(sum(costs), 4)


def accept_all(data, codes, options=False):
    """The chat path: {"bull": {"cases": [...]}, "bear": {...}, "devil": {"reviews": [...]}, "judge": {"decisions": [...]}}."""
    out, errors = {}, []
    if not isinstance(data, dict):
        return None, ["the file must hold a JSON object with bull, bear, devil and judge"]
    for key, fn in (("bull", lambda d: accept_cases(d, codes, "bull")), ("bear", lambda d: accept_cases(d, codes, "bear")),
                    ("devil", lambda d: accept_reviews(d, codes)), ("judge", lambda d: accept_decisions(d, codes, options))):
        if key not in data:
            errors.append(f"{key}: missing")
            continue
        value, errs = fn(data[key])
        errors += [f"{key}: {e}" for e in errs]
        out[key] = value
    return (out, []) if not errors else (None, errors)
