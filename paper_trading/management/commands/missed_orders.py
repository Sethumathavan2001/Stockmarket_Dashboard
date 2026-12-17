"""
Fill the Missed Orders page (/claude-orders-agents/missed/) from the saved runs of Claude Agent Orders, and replay the
finished days on their 5-minute candles (paper_trading/agents/missed.py).

  python manage.py missed_orders                      every day with run files
  python manage.py missed_orders --date 2026-12-14    one day

Each run is saved as it is decided and each day is replayed after the close, so this is only for days before the page
existed, or days the server was off.  Reads candles from Angel One; places no orders.  Running it again changes nothing.
"""
from datetime import date

from django.core.management.base import BaseCommand, CommandError

from paper_trading.agents import missed
from paper_trading.models import MissedOrder


class Command(BaseCommand):
    help = "Save the near misses of Claude Agent Orders from the run files and replay the finished days."

    def add_arguments(self, parser):
        parser.add_argument("--date", help="only this day (YYYY-MM-DD)")

    def handle(self, *args, **o):
        try:
            day = date.fromisoformat(o["date"]) if o["date"] else None
        except ValueError:
            raise CommandError("--date must be YYYY-MM-DD.")
        runs = missed.sync(day)
        done = missed.score()
        self.stdout.write(f"Runs read: {runs} | missed orders kept: {MissedOrder.objects.count()} | replayed now: "
                          f"{done['scored']} | no candles yet: {done['left']}")
