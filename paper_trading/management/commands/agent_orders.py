"""Claude Agent Orders from the command line - what /agent-orders in Claude Code runs.

    python manage.py agent_orders analyse [--count 8] [--codes HDFCLIFE,TCS]   the 16 code agents -> a run
    python manage.py agent_orders show [--run ID] [--json] [--template] [--out FILE]
                                                   the run as text; --json: what the Claude agents read;
                                                   --template: a skeleton of the answers file
    python manage.py agent_orders decide FILE [--run ID] [--dry-run]
                                                   the Claude agents' answers (bull, bear, devil, judge) ->
                                                   planner, risk, exposure -> orders published + journal
    python manage.py agent_orders review [--date YYYY-MM-DD]
                                                   the end-of-day review and weight suggestions
Add --options to analyse, show and decide for the NIFTY options run (the Options tab of the Claude Orders pages) -
what /option-orders in Claude Code runs: the Judge also gives option_style, and decide builds the option trades.
"""
import json
import sys
from datetime import date

from django.core.management.base import BaseCommand, CommandError

from paper_trading.agents import claude as cl
from paper_trading.agents import config, learning, option_orders, pipeline, watch


def _pct(v):
    return "-" if v is None else f"{v:+.2f}%"


class Command(BaseCommand):
    help = "Claude Agent Orders: analyse, show, decide or review."

    def add_arguments(self, parser):
        parser.add_argument("action", choices=["analyse", "show", "decide", "review"])
        parser.add_argument("file", nargs="?", help="decide: the JSON file with the Claude agents' answers")
        parser.add_argument("--count", type=int, help="analyse: how many stocks (default %d)" % config.DEFAULTS["candidates"])
        parser.add_argument("--codes", default="", help="analyse: these stocks instead of the Live page's best")
        parser.add_argument("--run", help="show / decide: a run id (default: the latest)")
        parser.add_argument("--json", action="store_true", help="show: print what the Claude agents read, as JSON")
        parser.add_argument("--template", action="store_true", help="show: print a skeleton answers file")
        parser.add_argument("--out", help="show: write to this file instead of printing")
        parser.add_argument("--dry-run", action="store_true", help="decide: check and plan, publish nothing, save nothing")
        parser.add_argument("--date", help="review: the day (default today)")
        parser.add_argument("--options", action="store_true",
                            help="analyse / show / decide: the NIFTY options run (the Options tab) instead of the stocks")

    def handle(self, *args, **o):
        try:
            sys.stdout.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
        getattr(self, "_" + o["action"])(o)

    # ------------------------------------------------------------ analyse
    def _analyse(self, o):
        codes = [c for c in o["codes"].replace(" ", ",").split(",") if c.strip()] or None
        stage = lambda t: self.stdout.write(f"  ... {t}")
        try:
            run = (option_orders.analyse(stage=stage) if o["options"] else
                   pipeline.analyse(count=o["count"], codes=codes, stage=stage))
        except ValueError as exc:
            raise CommandError(str(exc))
        self._print_run(run)

    # ------------------------------------------------------------ show
    def _show(self, o):
        run = pipeline.load_run(o["run"], mode=option_orders.MODE if o["options"] else None)
        if run is None:
            raise CommandError(f"No run yet - run `manage.py agent_orders analyse{' --options' if o['options'] else ''}` first.")
        if o["template"]:
            text = json.dumps(self._template(run, options=o["options"]), indent=1, ensure_ascii=False)
        elif o["json"]:
            text = json.dumps(cl.brief(run), indent=1, ensure_ascii=False, default=str)
        else:
            self._print_run(run)
            if o["options"] and run["status"] == "decided":
                self._print_options(run, dry_run=False)
            return
        if o["out"]:
            with open(o["out"], "w", encoding="utf-8") as f:
                f.write(text)
            self.stdout.write(f"Written to {o['out']} ({len(text):,} characters).")
        else:
            self.stdout.write(text)

    @staticmethod
    def _template(run, options=False):
        codes = pipeline.debated_codes(run)
        case = lambda c: {"company_code": c, "thesis": "", "supporting_points": [{"point": "", "source_agent": "technical"}],
                          "biggest_weakness": "", "conviction": 0}
        style = {"option_style": "NONE"} if options else {}
        rules = {"source_agent": cl.SOURCES, "agents_agreeing / agents_disagreeing": cl.DECIDERS,
                 "conviction / confidence": "whole numbers 0-100", "stronger_side": ["BULL", "BEAR", "NEITHER"],
                 "decision": ["BUY", "SELL", "NO_TRADE"], "min_confidence": config.cfg()["min_confidence"],
                 "note": "Delete this _rules key before deciding."}
        if options:
            rules["option_style"] = {"BUY": "option buying fits the view better", "SELL": "option selling fits better",
                                     "NONE": "with NO_TRADE"}
        return {"bull": {"cases": [case(c) for c in codes]}, "bear": {"cases": [case(c) for c in codes]},
                "devil": {"reviews": [{"company_code": c, "stronger_side": "NEITHER", "challenges": [""],
                                       "does_case_survive": False} for c in codes]},
                "judge": {"decisions": [{"company_code": c, "decision": "NO_TRADE", "confidence": 0, "summary": "",
                                         "deciding_factors": [], "agents_agreeing": [], "agents_disagreeing": [], **style}
                                        for c in codes]},
                "_rules": rules}

    # ------------------------------------------------------------ decide
    def _decide(self, o):
        if not o["file"]:
            raise CommandError("Give the answers file: manage.py agent_orders decide FILE")
        try:
            with open(o["file"], encoding="utf-8") as f:
                answers = json.load(f)
        except (OSError, ValueError) as exc:
            raise CommandError(f"Can't read {o['file']}: {exc}")
        if isinstance(answers, dict):
            answers.pop("_rules", None)
        decide = option_orders.decide_from if o["options"] else pipeline.decide_from
        run, errors = decide(answers, run_id=o["run"], dry_run=o["dry_run"])
        if errors:
            self.stdout.write("The answers did not pass the checks:")
            for e in errors[:40]:
                self.stdout.write(f"  - {e}")
            raise CommandError(f"{len(errors)} problem(s) - fix the file and run decide again.")
        if o["options"]:
            self._print_options(run, o["dry_run"])
            return
        self.stdout.write(("DRY RUN - nothing published, nothing saved.\n" if o["dry_run"] else "")
                          + f"Run {run['id']}: {run['orders']} order(s) published"
                          + (f", {run['would_order']} would be ordered" if o["dry_run"] else "")
                          + f"; {len(run.get('index_recs') or [])} index idea(s)"
                          + (f"; publish errors: {run['publish_errors']}" if run.get("publish_errors") else ""))
        acct = run.get("account") or {}
        self.stdout.write(f"Paper Trading 2: capital Rs {acct.get('capital', 0):,.0f}, day P&L Rs {acct.get('day_pnl', 0):,.0f}, "
                          f"{len(acct.get('positions') or [])} open intraday position(s).")
        for s in run["stocks"]:
            f = s.get("final") or {}
            line = f"{s['code']:16} {f.get('decision', '?'):8}"
            if f.get("vetoed_by"):
                line += f" vetoed by {config.NAMES.get(f['vetoed_by'], f['vetoed_by'])}: {f.get('reason')}"
            elif s.get("order"):
                od = s["order"]
                line += (f" {od['conviction']} at {od['price_at']} stop {od['stop']} ({od['stop_pct']}%) target {od['target']} "
                         f"({od['target_pct']}%) qty {od['risk_qty']}")
            elif s.get("index_rec"):
                r, k = s["index_rec"], s["index_rec"]["contract"]
                line += (f" {r['conviction']} index {r['view']}: level {r['level']} stop {r['stop']} ({r['stop_pct']}%) target "
                         f"{r['target_1']} | {k['symbol']} {k['expiry']} {k['strike']:g} {k['option_type']} @ {k['premium']} x "
                         f"{r['lots']} lot(s) of {k['lot_size']} (outlay Rs {r['premium_outlay']:,.0f}, risk Rs {r['risk_amount']:,.0f})")
            elif f.get("reason"):
                line += f" {f['reason'][:160]}"
            self.stdout.write(line)
        if not o["dry_run"]:
            rows = watch.today()["watch"]
            self.stdout.write(f"Watch list of today (near misses, not orders): {len(rows) or 'none'}")
            for r in rows:
                need = f" | in the way: {r['level']}" if r["level"] else ""
                conf = f" {r['confidence']}%" if r["confidence"] is not None else ""
                self.stdout.write(f"  {r['time'][11:16]} {r['code']:16} {r['side']:4}{conf}{need} | stopped by "
                                  f"{config.NAMES.get(r['stopped_by'], r['stopped_by'])}: {r['reason'][:160]}")

    def _print_options(self, run, dry_run):
        w = self.stdout.write
        recs = run.get("option_recs") or []
        acct = run.get("account") or {}
        w(("DRY RUN - nothing saved.\n" if dry_run else "") + f"Options run {run['id']}: {len(recs)} recommendation(s)")
        if acct:
            w(f"Paper Trading 2: capital Rs {acct.get('capital', 0):,.0f}, free Rs {acct.get('available', 0):,.0f}, "
              f"day P&L Rs {acct.get('day_pnl', 0):,.0f}, {len(acct.get('positions') or [])} open option position(s).")
        for s in run["stocks"]:
            f, r = s.get("final") or {}, s.get("option_rec")
            line = f"{s['code']:16} {f.get('decision', '?'):8}"
            if f.get("vetoed_by"):
                line += f" stopped by {config.NAMES.get(f['vetoed_by'], f['vetoed_by'])}: {f.get('reason')}"
            elif not r:
                line += f" {(f.get('reason') or '')[:160]}"
            w(line)
            if not r:
                continue
            w(f"  view {r['view']} at {r['confidence']}% ({r['conviction']}): NIFTY {r['level']} stop {r['stop']} target "
              f"{r['target_1']} / {r['target_2']} | expiry {r['expiry']} ({r['days_to_expiry']} days), ATM IV {r['atm_iv']}%"
              f" | Judge's pick: {option_orders.STYLE_LABEL.get(r['option_style'], r['option_style']).lower()}")
            for t in r["trades"]:
                k = t.get("contract") or {}
                name = f"{k.get('symbol')} {k.get('expiry')} {k.get('strike', 0):g} {k.get('option_type')}" if k else "no contract"
                head = f"  {t['label']:15} {t['action']} {name}"
                if t.get("entry") is not None:
                    head += (f" @ {t['entry']} stop {t['stop']} (NIFTY {t['stop_level']}) target {t['target']} (NIFTY "
                             f"{t['target_level']}) R:R 1:{t['rr']}"
                             + (f", {t['flat']} at 15:20 if NIFTY stands still" if t.get("flat") is not None else ""))
                if t["approved"]:
                    money = (f"premium Rs {t['premium_value']:,.0f}" if t["action"] == "BUY" else
                             f"margin Rs {t['margin']:,.0f}, credit Rs {t['premium_value']:,.0f}")
                    head += f" x {t['lots']} lot(s) = {t['quantity']} | {money} | risk Rs {t['risk_amount']:,.0f}"
                else:
                    head += f" | stopped by {config.NAMES.get(t['vetoed_by'], t['vetoed_by'])}: {t['veto_reason']}"
                w(head)

    # ------------------------------------------------------------ review
    def _review(self, o):
        day = date.fromisoformat(o["date"]) if o["date"] else None
        rev, sug = learning.review_and_suggest(day)
        if rev is None:
            self.stdout.write("Nothing to review: no journal entries for that day, or its candles could not be read.")
            return
        self.stdout.write(json.dumps(rev["daily_stats"], indent=1))
        for line in rev["lessons"]:
            self.stdout.write(f"- {line}")
        pending = [s for s in (sug or {}).get("suggested_weights") or [] if s["status"] == "pending"]
        self.stdout.write(f"{len(pending)} weight suggestion(s) waiting for approval on the page.")

    # ------------------------------------------------------------ printing
    def _print_run(self, run):
        m = run.get("market") or {}
        w = self.stdout.write
        w(f"\nRun {run['id']} ({run['status']}) - {m.get('summary')}")
        t = m.get("timing") or {}
        w(f"Timing (market): {'allowed' if t.get('allowed') else 'BLOCKED'} - {t.get('reason')}")
        for label, rep in (("Macro", run.get("macro") or {}), ("Global", run.get("global") or {})):
            w(f"{label}: {rep.get('direction')} {rep.get('score')} (conf {rep.get('confidence')}) - {rep.get('summary')}")
            for e in rep.get("evidence") or []:
                w(f"    {e}")
        if m.get("missing"):
            w(f"Not read: {'; '.join(m['missing'])}")
        for x in run.get("live_lists") or []:
            w(f"Live page, {x['name']}: {x['stocks']} stock(s), {x['near']} still under "
              f"{(run.get('config') or {}).get('chase_pct', 4):g}% - checked: "
              f"{', '.join(c.removesuffix('.NS') for c in x['checked']) or 'none'}")
        for s in run.get("skipped") or []:
            w(f"Skipped {s['code']}: {s['reason']}")
        for s in run["stocks"]:
            g, reg, wt = s["gates"], s.get("regime") or {}, s.get("weighted") or {}
            w(f"\n{s['code']} {s.get('name')} | {s.get('sector')} | Rs {s.get('price')} ({_pct(s.get('change_pct'))}) "
              f"VWAP {s.get('vwap')} | Live: {'; '.join(s.get('why') or [])}")
            w(f"  gates: timing {'ok' if g['timing']['allowed'] else 'BLOCKED: ' + g['timing']['reason']} | sanity "
              f"{'ok' if g['sanity']['allowed'] else 'BLOCKED: ' + ' '.join(g['sanity']['issues'])}")
            w(f"  regime {reg.get('regime')} ({reg.get('strength')}) -> {reg.get('recommended_strategy')}, avoid "
              f"{', '.join(reg.get('avoid_strategies') or [])} | ADX {reg.get('adx')} | range {reg.get('range_pct')}%")
            w(f"  weighted {wt.get('score')} {wt.get('direction')} | debated: {'yes' if s.get('debated') else 'no'}"
              + (f" | final {s['final']['decision']}" if s.get("final") else ""))
            silent = []
            for a in config.ANALYSTS:
                r = (s.get("analysts") or {}).get(a) or {}
                if a in config.MARKET_WIDE:
                    continue
                if not r.get("confidence"):
                    silent.append(a)
                    continue
                extra = " ".join(f"{k}={r[k]}" for k in ("market_alignment", "event_risk", "structure", "buildup") if r.get(k))
                w(f"  {a:12} {r.get('direction', '?'):8} {r.get('score', 0):+4d} c{r.get('confidence', 0):<3d} {r.get('summary', '')} {extra}")
            if silent:
                w(f"  silent (nothing to go on): {', '.join(silent)}")
            if s.get("missing"):
                w(f"  not read: {'; '.join(s['missing'])}")
            m = s.get("option_menu")
            if m:
                w(f"  options: expiry {m['expiry']} ({m['days_to_expiry']} days), lot {m['lot_size']}, spot {m['spot']}, "
                  f"ATM {m['atm']:g}, ATM IV {m['atm_iv']}%{' (an older chain)' if m.get('stale') else ''}")
                for view in ("up", "down"):
                    for key in ("buy", "sell"):
                        k = m[view][key]
                        if k:
                            w(f"    {view:4} {'buy  ' if key == 'buy' else 'write'} {k['strike']:g} {k['option_type']} @ {k['premium']} "
                              f"(bid {k['bid']} / ask {k['ask']}, IV {k['iv']}, delta {k['delta']}, OI {k['oi']}, "
                              f"change {k['chg_oi']}) - {k['why']}")
        w(f"\n{len(pipeline.debated_codes(run))} stock(s) passed the gatekeepers: {', '.join(pipeline.debated_codes(run)) or 'none'}")
