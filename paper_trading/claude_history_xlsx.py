"""
The Excel P&L statement of /claude-orders/history/ (DOWNLOAD EXCEL), laid out like the reports in reports/
(claude_orders_<day>.xlsx): Arial, a navy header row, thin grey borders, BUY green and SELL red, profit cells green and
loss cells pink, the header frozen and filtered, and a total row.

  Orders    one row per counted order that was replayed (P&L, P&L %, Held, Net P&L and Net % are formulas)
  Summary   by source, product, side, exit and day - COUNTIFS / SUMIFS of the Orders sheet - and how it was worked out

build(rows, ...) -> the .xlsx file's bytes.  rows: claude_pnl.trades() (with claude_whatif.details() for the times).
"""
from datetime import datetime, time
from io import BytesIO

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.workbook.properties import CalcProperties

NAVY, GRID, GREEN, RED, GREY = "1F3864", "D9D9D9", "00803C", "C00000", "595959"
MONEY = "#,##0.00;[Red]\\-#,##0.00;\\-"
PCT = "0.00%;[Red]\\-0.00%;\\-"
FONT = "Arial"
HEAD_FONT = Font(name=FONT, size=11, bold=True, color="FFFFFF")
HEAD_FILL = PatternFill("solid", fgColor=NAVY)
HEAD_ALIGN = Alignment(horizontal="center", vertical="center", wrap_text=True)
THIN = Side(style="thin", color=GRID)
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
BODY = Font(name=FONT, size=11)
BOLD = Font(name=FONT, size=11, bold=True)
PROFIT_FILL, LOSS_FILL = PatternFill("solid", fgColor="E2EFDA"), PatternFill("solid", fgColor="FCE4E4")
HOW = {"target": "Target", "stop loss": "Stop loss", "square-off": "Square-off"}

# (header, width, number format)
COLUMNS = [("Date", 11, "dd\\-mmm\\-yy"), ("List made", 9, "h:mm"), ("Symbol", 22, None), ("Name", 30, None),
           ("Product", 10, None), ("Side", 7, None), ("Qty", 8, "#,##0"), ("Entry", 8, "h:mm"), ("Entry price", 12, "#,##0.00"),
           ("Exit", 8, "h:mm"), ("Exit price", 12, "#,##0.00"), ("Put in", 13, "#,##0.00"), ("P&L", 12, MONEY),
           ("P&L %", 9, PCT), ("Charges", 10, "#,##0.00"), ("Net P&L", 12, MONEY), ("Net %", 9, PCT), ("Held", 8, "[h]:mm"),
           ("Exit by", 11, None), ("Stop %", 8, "0.00%"), ("Target %", 9, "0.00%"), ("High Profit %", 10, PCT),
           ("High Loss %", 10, PCT), ("High Profit Time", 10, "h:mm"), ("High Loss Time", 10, "h:mm"), ("Via", 16, None),
           ("Conviction", 11, None), ("Sector", 20, None), ("Open to Entry %", 10, PCT), ("Day High % from Open", 11, PCT),
           ("Day Low % from Open", 11, PCT)]
COL = {h: get_column_letter(i) for i, (h, _, _) in enumerate(COLUMNS, start=1)}


def _clock(text):
    try:
        h, m = (int(x) for x in text.split(":"))
        return time(h, m)
    except (AttributeError, TypeError, ValueError):
        return None


def _frac(pct):
    return None if pct is None else round(pct / 100, 6)


def _head(ws, row, titles, height=30):
    for c, title in enumerate(titles, start=1):
        cell = ws.cell(row=row, column=c, value=title)
        cell.font, cell.fill, cell.alignment, cell.border = HEAD_FONT, HEAD_FILL, HEAD_ALIGN, BOX
    ws.row_dimensions[row].height = height


def _side_font(side, bold=True):
    return Font(name=FONT, size=11, bold=bold, color=GREEN if side == "BUY" else RED if side == "SELL" else None)


def _shade(ws, ref):
    ws.conditional_formatting.add(ref, CellIsRule(operator="greaterThan", formula=["0"], fill=PROFIT_FILL))
    ws.conditional_formatting.add(ref, CellIsRule(operator="lessThan", formula=["0"], fill=LOSS_FILL))


def _orders(ws, done, sources, sectors):
    _head(ws, 1, [h for h, _, _ in COLUMNS])
    for i, (_, width, _) in enumerate(COLUMNS, start=1):
        ws.column_dimensions[get_column_letter(i)].width = width
    fmts = [f for _, _, f in COLUMNS]
    for r, t in enumerate(done, start=2):
        option = t["kind"] == "option"
        c = COL
        values = {
            "Date": datetime.combine(t["day"], time()), "List made": time(t["made"].hour, t["made"].minute),
            "Symbol": t["symbol"], "Name": t["name"], "Product": "OPTION" if option else "INTRADAY", "Side": t["side"],
            "Qty": t["qty"], "Entry": _clock(t.get("in_at")), "Entry price": t["entry"], "Exit": _clock(t.get("out_at")),
            "Exit price": t["exit"],
            "Put in": t["invested"] if option and t.get("margin_lot") else f"={c['Qty']}{r}*{c['Entry price']}{r}",
            "P&L": f'=IF({c["Side"]}{r}="BUY",1,-1)*({c["Exit price"]}{r}-{c["Entry price"]}{r})*{c["Qty"]}{r}',
            "P&L %": f"=IF({c['Put in']}{r}=0,0,{c['P&L']}{r}/{c['Put in']}{r})",
            "Charges": t["charges"], "Net P&L": f"={c['P&L']}{r}-{c['Charges']}{r}",
            "Net %": f"=IF({c['Put in']}{r}=0,0,{c['Net P&L']}{r}/{c['Put in']}{r})",
            "Held": f'=IF(OR({c["Exit"]}{r}="",{c["Entry"]}{r}=""),"",{c["Exit"]}{r}-{c["Entry"]}{r})',
            "Exit by": HOW.get(t["how"], t["how"]), "Stop %": _frac(t.get("stop_pct") and float(t["stop_pct"])),
            "Target %": _frac(t.get("target_pct") and float(t["target_pct"])),
            "High Profit %": _frac(t.get("best")), "High Loss %": _frac(t.get("worst")),
            "High Profit Time": _clock(t.get("best_at")), "High Loss Time": _clock(t.get("worst_at")),
            "Via": sources.get(t["source"], "Other"), "Conviction": t.get("conviction") or "",
            "Sector": sectors.get(t["code"], "") if not option else "Options",
            "Open to Entry %": _frac(t.get("open_entry")), "Day High % from Open": _frac(t.get("day_high")),
            "Day Low % from Open": _frac(t.get("day_low"))}
        for i, (h, _, _) in enumerate(COLUMNS, start=1):
            cell = ws.cell(row=r, column=i, value=values[h])
            cell.font, cell.border = BODY, BOX
            if fmts[i - 1]:
                cell.number_format = fmts[i - 1]
        ws[f"{c['Side']}{r}"].font = _side_font(t["side"])
        for h in ("Side", "Product", "Entry", "Exit", "List made", "Exit by"):
            ws[f"{c[h]}{r}"].alignment = Alignment(horizontal="center")
    last = len(done) + 1
    total = last + 1
    ws.cell(row=total, column=1, value="Total").font = BOLD
    for h in ("Put in", "P&L", "Charges", "Net P&L"):
        cell = ws[f"{COL[h]}{total}"]
        cell.value = f"=SUM({COL[h]}2:{COL[h]}{max(last, 2)})"
        cell.number_format, cell.font = MONEY if h != "Put in" else "#,##0.00", BOLD
    for h, of in (("P&L %", "P&L"), ("Net %", "Net P&L")):
        cell = ws[f"{COL[h]}{total}"]
        cell.value = f"=IF({COL['Put in']}{total}=0,0,{COL[of]}{total}/{COL['Put in']}{total})"
        cell.number_format, cell.font = PCT, BOLD
    for i in range(1, len(COLUMNS) + 1):
        ws.cell(row=total, column=i).border = Border(top=Side(style="medium", color=NAVY), bottom=THIN, left=THIN, right=THIN)
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{max(last, 2)}"
    if done:
        for a, b in (("P&L", "P&L %"), ("Net P&L", "Net %"), ("High Profit %", "High Loss %")):
            _shade(ws, f"{COL[a]}2:{COL[b]}{last}")
    return last


SUM_HEAD = ["Trades", "Profit", "Loss", "Win rate", "Capital (Rs)", "P&L (Rs)", "Charges (Rs)", "Net P&L (Rs)", "Return %",
            "Target hits", "Stop loss hits", "Square-offs"]


def _block(ws, row, title, column, labels, last, date_rows=False):
    """One summary table: a row per label of one Orders column, then All.  Returns the next free row."""
    o = lambda h: f"Orders!${COL[h]}$2:${COL[h]}${max(last, 2)}"     # noqa: E731
    _head(ws, row, [title, *SUM_HEAD], height=28.5)
    first = row + 1
    for i, label in enumerate(labels):
        r = first + i
        key = o(column)
        cell = ws.cell(row=r, column=1, value=datetime.combine(label, time()) if date_rows else label)
        if date_rows:
            cell.number_format = "ddd, dd\\-mmm\\-yy"
        by = f"{key},$A{r}"
        f = [f"=COUNTIFS({by})", f'=COUNTIFS({by},{o("Net P&L")},">0")', f'=COUNTIFS({by},{o("Net P&L")},"<0")',
             f"=IF(B{r}=0,0,C{r}/B{r})", f"=SUMIFS({o('Put in')},{by})", f"=SUMIFS({o('P&L')},{by})",
             f"=SUMIFS({o('Charges')},{by})", f"=SUMIFS({o('Net P&L')},{by})", f"=IF(F{r}=0,0,I{r}/F{r})",
             f'=COUNTIFS({by},{o("Exit by")},"Target")', f'=COUNTIFS({by},{o("Exit by")},"Stop loss")',
             f'=COUNTIFS({by},{o("Exit by")},"Square-off")']
        for c, formula in enumerate(f, start=2):
            ws.cell(row=r, column=c, value=formula)
    end = first + len(labels)
    ws.cell(row=end, column=1, value="All")
    for c in range(2, 14):
        col = get_column_letter(c)
        ws.cell(row=end, column=c, value=f"=SUM({col}{first}:{col}{end - 1})" if labels else 0)
    ws[f"E{end}"] = f"=IF(B{end}=0,0,C{end}/B{end})"
    ws[f"J{end}"] = f"=IF(F{end}=0,0,I{end}/F{end})"
    for r in range(first, end + 1):
        for c in range(1, 14):
            cell = ws.cell(row=r, column=c)
            cell.font, cell.border = (BOLD if r == end else BODY), BOX
            cell.number_format = {5: "0.0%", 6: "#,##0", 7: MONEY, 8: "#,##0.00", 9: MONEY, 10: PCT}.get(c, cell.number_format)
    if labels:
        _shade(ws, f"G{first}:G{end}")
        _shade(ws, f"I{first}:J{end}")
    return end + 3


def build(rows, *, start, end, source_label, category_label, scenario=(), capital=100000, sources=None):
    """The workbook of these trades (claude_pnl.trades rows) as .xlsx bytes."""
    from market.models import Company

    from .templatetags.pnl import inr

    sources = sources or {}
    done = [t for t in rows if t["status"] == "done"]
    left = [t for t in rows if t["status"] != "done"]
    codes = {t["code"] for t in done if t["kind"] == "stock"}
    sectors = dict(Company.objects.filter(code__in=codes).values_list("code", "sector"))

    wb = Workbook()
    ws = wb.active
    ws.title = "Orders"
    last = _orders(ws, done, sources, sectors)

    sm = wb.create_sheet("Summary")
    for col, width in zip("ABCDEFGHIJKLM", (24, 8, 8, 8, 9, 14, 13, 12, 13, 10, 10, 10, 11)):
        sm.column_dimensions[col].width = width
    sm["A1"] = f"Claude Orders - profit and loss, {start:%d %b %Y} to {end:%d %b %Y}"
    sm["A1"].font = Font(name=FONT, size=13, bold=True)
    sm["A2"] = f"Orders from: {source_label} · {category_label} · " + ("What-if: " + "; ".join(scenario) if scenario
                                                                         else "as recommended")
    sm["A2"].font = Font(name=FONT, size=11, color=GREY)
    row = 4
    present = lambda h, order: [x for x in order if x in {str(ws[f"{COL[h]}{r}"].value) for r in range(2, last + 1)}]  # noqa: E731
    row = _block(sm, row, "Via", "Via", present("Via", list(sources.values()) + ["Other"]), last)
    row = _block(sm, row, "Product", "Product", present("Product", ["INTRADAY", "OPTION"]), last)
    row = _block(sm, row, "Side", "Side", present("Side", ["BUY", "SELL"]), last)
    row = _block(sm, row, "Exit by", "Exit by", present("Exit by", list(HOW.values())), last)
    row = _block(sm, row, "Day", "Date", sorted({t["day"] for t in done}), last, date_rows=True)

    sm.cell(row=row, column=1, value="How this was worked out").font = Font(name=FONT, size=12, bold=True)
    notes = [
        f"Every stock recommendation of a saved list is replayed on that day's 5-minute candles from Angel One: in at the open "
        f"of the first candle after its list, out at its stop loss, its target or 15:20 (when one candle reached both, the stop loss counts).",
        f"Qty = {inr(capital, 0)} / entry price, rounded down, with Angel One's intraday charges.  Options: one lot on the "
        f"contract's 1-minute candles, Paper Trading 2's option charges; Put in = the premium paid, or the margin of a written option.",
        "A stock (or its option trade) recommended on the same side in several lists of one source on one day counts once, from its first list.",
        "P&L and P&L % are before charges, Net P&L and Net % after them; Profit / Loss in the Summary count Net P&L.",
        "High Profit % / High Loss % = the most the trade was up / down from its entry before it went out (the exit candle "
        "no further than the stop loss or target); their times are the candle's start.",
        "Open to Entry % = the entry / the day's open - 1; Day High / Low % from Open = the day's high / low / its open - 1.",
    ]
    if scenario:
        notes.insert(0, "What-if (not saved - the page without it is the recommendations as made): " + "; ".join(scenario)
                     + ".  The same orders on the same candles; a later entry moves a stock to the next 5-minute candle.")
    pend = sum(1 for t in left if t["status"] == "pending")
    if left:
        notes.append(f"Not in the P&L: {pend} waiting to be scored (after 15:30), {len(left) - pend} with no candles to replay or "
                     f"no entry before 15:20, or one share costing more than {inr(capital, 0)}.")
    for i, text in enumerate(notes, start=row + 1):
        cell = sm.cell(row=i, column=1, value=text)
        cell.font = Font(name=FONT, size=10, color=GREY)

    wb.calculation = CalcProperties(fullCalcOnLoad=True)
    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()
