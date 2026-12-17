"""Automatic refresh of Claude Orders 1 (Signal board) and Claude Orders 2.0 (Signal board 2.0) every half hour,
09:30 to 14:00 IST on market days.

Each refresh is the same one the page's Refresh button starts: the new list is written to the page's JSON file and
saved to the Claude Orders history (ClaudeOrderList), so every half-hourly list stays viewable there.

- The two boards run one after the other (Claude Orders 1, then 2.0) so they don't compete for the same data feeds.
- A slot is caught up for SLOT_GRACE minutes after its time (the server was restarted, or a refresh was still
  running), then skipped.
- A slot is skipped for a board that already has a list made at or after the slot time (a manual refresh, or another
  server process got there first) - so a restart never makes a second list for the same half hour.
- After 15:30 on a market day, the day's orders are scored once (claude_record.update: the stocks, and the option
  orders while their contracts are still in Angel One's instrument list), so the history's calendar has the day.
- After 15:35, the near misses of Claude Agent Orders are replayed for the Missed Orders page (agents/missed.py).
- Started from apps.py in runserver's serving process only; off with CLAUDE_AUTO_REFRESH_ENABLED = False.
"""
import logging
import threading
import time as _time
from datetime import datetime, time, timedelta

from django.conf import settings
from django.db import close_old_connections

from prediction.market_time import IST, get_market_status

log = logging.getLogger(__name__)

SLOTS = tuple(time(h, m) for h in range(9, 15) for m in (0, 30) if time(9, 30) <= time(h, m) <= time(14, 0))
SLOT_GRACE = timedelta(minutes=20)       # how late a slot may still start
CHECK_SECONDS = 20
WAIT_LIMIT = timedelta(minutes=25)       # longest wait for one board before starting the next


def due_slot(now, done):
    """The slot to run now (a datetime), or None: the latest slot of today that has passed, is within SLOT_GRACE and
    has not been run in this process yet."""
    if get_market_status(now) in ("WEEKEND", "HOLIDAY"):
        return None
    for t in reversed(SLOTS):
        at = datetime.combine(now.date(), t, tzinfo=IST)
        if at <= now:
            if now - at <= SLOT_GRACE and at not in done:
                return at
            return None
    return None


def _boards():
    from . import claude_board, claude_board2, claude_orders, claude_orders2

    return (("Signal board", claude_board, claude_orders.ORDERS_FILE),
            ("Signal board 2.0", claude_board2, claude_orders2.ORDERS_FILE))


def already_made(source, at):
    """True when this board already has a list in the history made at or after `at`."""
    from .models import ClaudeOrderList

    return ClaudeOrderList.objects.filter(generated__gte=at, payload__source=source).exists()


def _wait(board):
    """Wait for a running refresh of this board to finish (up to WAIT_LIMIT)."""
    end = datetime.now(IST) + WAIT_LIMIT
    while board.progress().get("running") and datetime.now(IST) < end:
        _time.sleep(5)


def run_slot(at):
    """Refresh both boards for the slot `at`, one after the other."""
    for source, board, orders_file in _boards():
        try:
            _wait(board)                                   # a manual refresh may be running
            if already_made(source, at):
                log.info("auto refresh %s %s: a list was already made, skipped", source, at.strftime("%H:%M"))
                continue
            if board.start_refresh(orders_file):
                log.info("auto refresh %s %s: started", source, at.strftime("%H:%M"))
                _wait(board)
                p = board.progress()
                log.info("auto refresh %s %s: %s, %s orders", source, at.strftime("%H:%M"),
                         p.get("error") or p.get("step"), p.get("orders"))
        except Exception:                                  # never let one board stop the other or the loop
            log.exception("auto refresh %s %s failed", source, at.strftime("%H:%M"))
        finally:
            close_old_connections()


def _review(now):
    """Claude Agent Orders' end-of-day review and weight suggestions: today's after the close, and any missed day's."""
    try:
        from .agents import pipeline
        day = pipeline.maybe_review(now)
        if day:
            log.info("Claude Agent Orders: end-of-day review of %s done", day)
    except Exception:
        log.exception("Claude Agent Orders: end-of-day review failed")


def _missed(now):
    """The near misses of Claude Agent Orders: saved and replayed after the close (the Missed Orders page)."""
    try:
        from .agents import missed
        done = missed.maybe_score(now)
        if done and done["scored"]:
            log.info("Claude Agent Orders: %s missed order(s) replayed", done["scored"])
    except Exception:
        log.exception("Claude Agent Orders: missed orders not replayed")


_scored = {"day": None}


def _score_after_close(now):
    """Score the day's Claude Orders once after 15:30 (in the background); again on the next round if a scoring was
    already running."""
    from . import claude_record

    if now.weekday() >= 5 or now.time() < claude_record.DAY_OVER or _scored["day"] == now.date():
        return
    try:
        if claude_record.start_update():
            _scored["day"] = now.date()
            log.info("Claude Orders: scoring %s after the close", now.date())
    except Exception:
        log.exception("Claude Orders: scoring after the close failed")


def _loop():
    log.info("Claude Orders auto refresh started: %s", ", ".join(t.strftime("%H:%M") for t in SLOTS))
    done = set()
    while True:
        try:
            now = datetime.now(IST)
            at = due_slot(now, done)
            if at is not None:
                done.add(at)
                run_slot(at)
            done = {d for d in done if d.date() == now.date()}
            _review(now)
            _missed(now)
            _score_after_close(now)
        except Exception:
            log.exception("Claude Orders auto refresh round failed")
        finally:
            close_old_connections()
        _time.sleep(CHECK_SECONDS)


_started = False


def start():
    global _started
    if _started or not getattr(settings, "CLAUDE_AUTO_REFRESH_ENABLED", True):
        return
    _started = True
    threading.Thread(target=_loop, name="claude-auto-refresh", daemon=True).start()
