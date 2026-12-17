"""
Claude Agent Orders: twenty agents decide intraday orders for the Live page's stocks, and the orders appear on a page
that works like the other Claude Orders pages (/claude-orders-agents/).

Hybrid: sixteen agents are Python code (always on, free, tested); four are Claude.

  Gatekeepers        Timing Agent (veto), Sanity Checker (veto)                         gates.py
  Regime             Market Regime Agent                                                regime.py
  Analysts           Technical, Price Action / Pattern, Volume & Order Flow, Options    analysts.py
                     Data, Market Context, News & Sentiment, FII/DII & Macro
  Debate             Bullish, Bearish, Devil's Advocate                     (Claude)    claude.py
  Decision           Judge                                                  (Claude)    claude.py
  Risk & Execution   Entry/Exit Planner, Risk Manager (veto), Portfolio / Exposure     risk.py
                     (veto)
  Learning           Trade Journal, Performance Reviewer, Weight Optimizer             learning.py

A run (pipeline.py):
  1. analyse()   - code: candidates from the Live page's lists in turn (PDH, PDL, OI, most active by value and by volume,
                   top gainers, top losers), the data (data.py), the gates, the regime, the seven analysts
                   and their weighted score.  Stocks a gatekeeper vetoes are not debated.
  2. the Claude agents argue and decide - from the page (needs ANTHROPIC_API_KEY) or from Claude Code
     (/agent-orders, which runs `python manage.py agent_orders ...`).
  3. finish()    - code: the Judge's BUY / SELL go through the planner, the risk manager and the exposure check;
                   approved orders are published to claude_orders_agents.json (and the Claude Orders history), and
                   every debated stock gets a journal entry.  The ideas that came close are the page's Watch list
                   (watch.py): the side, the level in the way and which agent stopped each.  Each one is kept in the
                   database and replayed after the close - the Missed Orders page (missed.py).
  After the close the reviewer scores the day's journal and the optimizer suggests new analyst weights - shown on the
  page for approval, never applied by themselves.  A day the server was off for is reviewed the next time it runs.

NIFTY options (option_orders.py): the same process on NIFTY only, ending in two option trades for the Judge's view -
option buying and option selling - on the Options tab of every Claude Orders page. Its runs are kept apart from the
stock runs; from Claude Code it is /option-orders (`python manage.py agent_orders ... --options`).
"""
