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
  1. analyse()   - code: candidates from the Live page, the data (data.py), the gates, the regime, the seven analysts
                   and their weighted score.  Stocks a gatekeeper vetoes are not debated.
  2. the Claude agents argue and decide - from the page (needs ANTHROPIC_API_KEY) or from Claude Code
     (/agent-orders, which runs `python manage.py agent_orders ...`).
  3. finish()    - code: the Judge's BUY / SELL go through the planner, the risk manager and the exposure check;
                   approved orders are published to claude_orders_agents.json (and the Claude Orders history), and
                   every debated stock gets a journal entry.
  After the close the reviewer scores the day's journal and the optimizer suggests new analyst weights - shown on the
  page for approval, never applied by themselves.
"""
