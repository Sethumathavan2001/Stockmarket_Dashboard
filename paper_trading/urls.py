from django.urls import path

from . import claude_chat, claude_debate, claude_options, claude_orders, claude_orders2, views
from .agents import views as agent_views

app_name = "paper_trading"

urlpatterns = [
    path("paper-trading/", views.paper_trading_page, name="page"),
    # Direct links: the same page, opened straight onto a stock (GET only)
    path("paper-trading/<str:company_code>/live/", views.paper_trading_page, {"mode": "live"}, name="page_live"),
    path("paper-trading/<str:company_code>/old/<str:date>/", views.paper_trading_page, {"mode": "old"}, name="page_old"),
    path("paper-trading/<str:company_code>/old/", views.paper_trading_page, {"mode": "old"}, name="page_old_query"),
    path("api/paper/account/", views.account_state, name="account"),
    # Paper Trading 2: the same page with its own account (book 2)
    path("paper-trading-2/", views.paper_trading_page, {"book": 2}, name="page2"),
    path("paper-trading-2/<str:company_code>/live/", views.paper_trading_page, {"mode": "live", "book": 2}, name="page2_live"),
    path("paper-trading-2/<str:company_code>/old/<str:date>/", views.paper_trading_page, {"mode": "old", "book": 2}, name="page2_old"),
    path("paper-trading-2/<str:company_code>/old/", views.paper_trading_page, {"mode": "old", "book": 2}, name="page2_old_query"),
    path("api/paper/wallet/add/", views.wallet_add, name="wallet_add"),
    path("api/paper/wallet/withdraw/", views.wallet_withdraw, name="wallet_withdraw"),
    path("api/paper/limit/<int:limit_id>/cancel/", views.limit_cancel, name="limit_cancel"),
    path("api/paper/limit/<int:limit_id>/fill/", views.limit_fill, name="limit_fill"),
    path("api/paper/limit/expire/", views.limit_expire, name="limit_expire"),
    path("api/paper/date-range/<str:company_code>/", views.date_range, name="date_range"),
    path("api/paper/candles/<str:company_code>/", views.candles, name="candles"),
    path("api/paper/signals/<str:company_code>/", views.strategy_signals, name="signals"),
    path("api/paper/order/", views.place_order, name="order"),
    path("api/paper/bracket/", views.bracket_update, name="bracket"),
    path("api/paper/quotes/", views.quotes, name="quotes"),
    path("api/paper/squareoff/", views.squareoff, name="squareoff"),
    path("claude-orders/", claude_orders.page, name="claude_orders"),
    path("api/paper/claude-orders/", claude_orders.state, name="claude_orders_state"),
    path("api/paper/claude-orders/place/", claude_orders.place, name="claude_orders_place"),
    path("api/paper/claude-orders/refresh/", claude_orders.refresh, name="claude_orders_refresh"),
    path("api/paper/claude-orders/wallets/", claude_orders.wallets, name="claude_orders_wallets"),
    path("api/paper/claude-orders/exit/", claude_orders.exit_trades, name="claude_orders_exit"),
    path("api/paper/claude-orders/connect/", claude_orders.connect_ip, name="claude_orders_connect"),
    path("api/paper/claude-orders/totp/", claude_orders.totp, name="claude_orders_totp"),
    path("claude-orders/history/", claude_orders.history, name="claude_orders_history"),
    path("api/paper/claude-orders/history/score/", claude_orders.history_score, name="claude_orders_history_score"),
    path("claude-orders-2/", claude_orders2.page, name="claude_orders2"),
    path("api/paper/claude-orders-2/", claude_orders2.state, name="claude_orders2_state"),
    path("api/paper/claude-orders-2/place/", claude_orders2.place, name="claude_orders2_place"),
    path("api/paper/claude-orders-2/refresh/", claude_orders2.refresh, name="claude_orders2_refresh"),
    path("claude-orders-chat/", claude_chat.page, name="claude_orders_chat"),
    path("api/paper/claude-orders-chat/", claude_chat.state, name="claude_orders_chat_state"),
    path("api/paper/claude-orders-chat/place/", claude_chat.place, name="claude_orders_chat_place"),
    path("api/paper/claude-orders-chat/send/", claude_chat.send, name="claude_orders_chat_send"),
    path("api/paper/claude-orders-chat/clear/", claude_chat.clear_chat, name="claude_orders_chat_clear"),
    path("claude-orders-debate/", claude_debate.page, name="claude_orders_debate"),
    path("api/paper/claude-orders-debate/", claude_debate.state, name="claude_orders_debate_state"),
    path("api/paper/claude-orders-debate/start/", claude_debate.start_debate, name="claude_orders_debate_start"),
    # Claude Agent Orders: twenty agents (paper_trading/agents/), orders on a Claude Orders page of their own
    path("claude-orders-agents/", agent_views.page, name="claude_orders_agents"),
    path("api/paper/claude-orders-agents/", agent_views.state, name="claude_orders_agents_state"),
    path("claude-orders-agents/missed/", agent_views.missed_orders, name="claude_orders_missed"),
    path("api/paper/claude-orders-agents/missed/score/", agent_views.missed_score, name="claude_orders_missed_score"),
    path("api/paper/claude-orders-agents/place/", agent_views.place, name="claude_orders_agents_place"),
    path("api/paper/claude-orders-agents/run/", agent_views.run, name="claude_orders_agents_run"),
    path("api/paper/claude-orders-agents/events/", agent_views.events, name="claude_orders_agents_events"),
    path("api/paper/claude-orders-agents/weights/", agent_views.weights, name="claude_orders_agents_weights"),
    path("api/paper/claude-orders-agents/review/", agent_views.review, name="claude_orders_agents_review"),
    # Claude Agent Option Orders: the same agents on NIFTY options - the Options tab of every Claude Orders page
    path("api/paper/claude-orders-options/", agent_views.options_state, name="claude_orders_options_state"),
    path("api/paper/claude-orders-options/run/", agent_views.options_run, name="claude_orders_options_run"),
    path("api/paper/claude-orders-options/place/", agent_views.options_place, name="claude_orders_options_place"),
    # ... and the page's own stocks as option trades (claude_options.py) - the top of the same tab
    path("api/paper/claude-orders-options/stocks/", claude_options.state_view, name="claude_orders_options_stocks"),
    path("api/paper/claude-orders-options/stocks/place/", claude_options.place_view, name="claude_orders_options_stocks_place"),
]

# Project-level urls.py:
#
#   urlpatterns = [
#       ...
#       path("", include("paper_trading.urls")),
#   ]
#
# Page: /paper-trading/   Direct: /paper-trading/<code>/live/   /paper-trading/<code>/old/<YYYY-MM-DD>/
