import time
from datetime import date

from django.core.management.base import BaseCommand, CommandError

from market import candle_repair as cr
from market.models import Company


class Command(BaseCommand):
    help = ("Repair the stored stock candles: bring the history before a split to today's price scale, and fill sessions "
            "missing from the 5-minute candles (from Angel One - run it after market hours: about an hour for all stocks).")

    def add_arguments(self, parser):
        parser.add_argument("--codes", help="only these companies, e.g. TECHM.NS,ABB.NS")
        parser.add_argument("--only", choices=("splits", "gaps"), help="one of the two repairs")
        parser.add_argument("--since", type=date.fromisoformat, default=date(2025, 1, 1),
                            help="look for split breaks from this day (default 2025-01-01)")
        parser.add_argument("--days", help="fill these sessions instead of the ones found, e.g. 2026-05-04,2026-05-05")
        parser.add_argument("--dry-run", action="store_true", help="show what would change, write nothing")

    def say(self, text):
        self.stdout.write(text)
        self.stdout.flush()

    def handle(self, *args, **opts):
        companies = Company.objects.filter(exchange="NSE").order_by("code")
        if opts["codes"]:
            codes = [c.strip() for c in opts["codes"].split(",") if c.strip()]
            companies = companies.filter(code__in=codes)
            missing = set(codes) - set(companies.values_list("code", flat=True))
            if missing:
                raise CommandError(f"No company {', '.join(sorted(missing))}")
        companies = list(companies)
        dry = opts["dry_run"]
        if opts["only"] != "gaps":
            self.splits(companies, opts["since"], dry)
        if opts["only"] != "splits":
            days = [date.fromisoformat(d) for d in opts["days"].split(",")] if opts["days"] else cr.gap_days()
            self.gaps(companies, days, dry)

    def splits(self, companies, since, dry):
        fixed, others, errors = [], [], []
        for c in companies:
            try:
                r = cr.fix_splits(c, since=since, dry_run=dry)
            except Exception as exc:                                  # one bad ticker must not stop the run
                errors.append(f"{c.code}: {exc}")
                continue
            for s in r["fixed"]:
                fixed.append(s)
                self.say(f"split {s['code']} {s['table']}: {s['before']:g} -> {s['after']:g} on {s['day']}, rows before it "
                         f"/ {s['factor']:.4g}" + ("" if dry else f" ({s['rows']} rows)"))
            others += r["others"]
        self.say(f"{'would fix' if dry else 'fixed'} {len(fixed)} split breaks in {len({s['code'] for s in fixed})} stocks")
        for s in others:
            self.say(f"left alone {s['code']} {s['table']}: {s['before']:g} -> {s['after']:g} on {s['day']} (no split listed)")
        for e in errors:
            self.say(f"error {e}")

    def gaps(self, companies, days, dry):
        self.say(f"missing sessions: {', '.join(map(str, days)) or 'none'}")
        if not days:
            return
        rows = stocks = 0
        skipped, errors, start = [], [], time.time()
        for n, c in enumerate(companies, start=1):
            try:
                r = cr.fill_gaps(c, days, dry_run=dry)
            except Exception as exc:
                errors.append(f"{c.code}: {exc}")
                continue
            rows, stocks = rows + r["rows"], stocks + bool(r["rows"])
            skipped += [f"{c.code} {d}: {why}" for d, why in r["skipped"]]
            if n % 100 == 0:
                self.say(f"{n}/{len(companies)} stocks, {rows} candles, {len(errors)} errors, {time.time() - start:.0f} s")
        self.say(f"{'would add' if dry else 'added'} {rows} candles to {stocks} stocks")
        for s in skipped:
            self.say(f"skipped {s}")
        for e in errors:
            self.say(f"error {e}")
