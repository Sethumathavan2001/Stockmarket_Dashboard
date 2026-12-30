"""
The chart page's DOWNLOAD EXCEL (/chart/export/): the small table above each day's chart, for every trading day of the
stock (every page, the Weekday filter kept), one row per day, newest first, in the style of the Claude Orders Excel
statement (Arial, a navy header, thin grey borders, up green and down red, the header frozen and filtered).

  Day moves   Date, Weekday, then the day's Open / High / Low / Close in % from the previous day's close, from the day's
              open and (when a time is picked) from the close of the previous day's candle at that time and from the close
              of the same day's candle at that time (its High and Low: the highest high / lowest low after that candle) -
              the % cells are formulas over the prices at the right of the same row
  Notes       how each number is worked out

build(company, days, *, weekday_label, at, day_at) -> the .xlsx file's bytes.  days: views._chart_export_days().
"""
from datetime import datetime
from io import BytesIO

from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.workbook.properties import CalcProperties

NAVY, GRID, GREY = "1F3864", "D9D9D9", "595959"
FONT = "Arial"
HEAD_FONT = Font(name=FONT, size=10, bold=True, color="FFFFFF")
HEAD_FILL = PatternFill("solid", fgColor=NAVY)
# a shade per group, so the O/H/L/C blocks stand apart
GROUP_FILLS = {"prev": "2F5597", "open": "385723", "at": "7F6000", "dayat": "843C0C", "prices": "595959"}
HEAD_ALIGN = Alignment(horizontal="center", vertical="center", wrap_text=True)
THIN = Side(style="thin", color=GRID)
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
BODY = Font(name=FONT, size=10)
PCT = "+0.00%;-0.00%;0.00%"                                  # like the page: +0.38%, -0.46%, 0.00%
PRICE = "#,##0.00"
# a conditional format's solid fill takes its colour from bgColor, so both colours are set
UP_FONT, UP_FILL = Font(name=FONT, size=10, bold=True, color="00803C"), PatternFill("solid", fgColor="E2EFDA", bgColor="E2EFDA")
DOWN_FONT, DOWN_FILL = Font(name=FONT, size=10, bold=True, color="C00000"), PatternFill("solid", fgColor="FCE4E4", bgColor="FCE4E4")
OHLC = ("Open", "High", "Low", "Close")
FIRST = 6                                                    # the first day's row (title, subtitle, gap, two header rows)
CENTRED = ("date", "weekday", "prev_date", "at_time", "dayat_time")


def _groups(at, day_at):
    """[(group key, title, the price column its % are from)] of the % blocks, in the page table's row order."""
    groups = [("prev", "From the previous day's close", "prev_close"), ("open", "From the day's open", "day_open")]
    if at:
        groups.append(("at", f"From the previous day's {at} candle close", "at_close"))
    if day_at:
        groups.append(("dayat", f"From the same day's {day_at} candle close", "dayat_close"))
    return groups


def _columns(at, day_at):
    """[(key, group key, group title, header, width, number format)] - the % groups, then the prices their formulas use."""
    cols = [("date", "", "", "Date", 12, "yyyy-mm-dd"), ("weekday", "", "", "Weekday", 11, None)]
    for g, title, _ in _groups(at, day_at):
        cols += [(f"pct_{g}_{k.lower()}", g, title, k, 9, PCT) for k in OHLC]
    p = ("prices", "Prices (Rs)")
    cols += [("prev_date", *p, "Prev day", 12, "yyyy-mm-dd"), ("prev_close", *p, "Prev close", 11, PRICE)]
    if at:
        cols += [("at_close", *p, f"Prev {at} close", 15, PRICE), ("at_time", *p, "Prev candle", 9, None)]
    if day_at:
        cols += [("dayat_close", *p, f"Day {day_at} close", 15, PRICE), ("dayat_time", *p, "Day candle", 9, None),
                 ("dayat_high", *p, f"High after {day_at}", 16, PRICE), ("dayat_low", *p, f"Low after {day_at}", 16, PRICE)]
    cols += [(f"day_{k.lower()}", *p, f"Day {k.lower()}", 11, PRICE) for k in OHLC]
    return cols


def build(company, days, *, weekday_label, at, day_at=""):
    """The workbook of these days (newest first) as .xlsx bytes."""
    groups = _groups(at, day_at)
    cols = _columns(at, day_at)
    col = {key: get_column_letter(i) for i, (key, *_) in enumerate(cols, start=1)}
    last_col = get_column_letter(len(cols))

    wb = Workbook()
    ws = wb.active
    ws.title = "Day moves"
    ws["A1"] = f"{company.code} - {company.name}: the day's open, high, low and close in %"
    ws["A1"].font = Font(name=FONT, size=13, bold=True)
    ws["A2"] = (f"Weekday: {weekday_label} · {len(days)} trading day(s), newest first · Prev day candle: "
                f"{at or 'no time picked'} · Same day candle: {day_at or 'no time picked'} · made {datetime.now():%d %b %Y %H:%M}")
    ws["A2"].font = Font(name=FONT, size=10, color=GREY)

    # two header rows: the group (merged over its columns), then the column
    start = 1
    for i, (key, group, title, header, width, _) in enumerate(cols, start=1):
        ws.column_dimensions[get_column_letter(i)].width = width
        for row, text in ((FIRST - 2, title), (FIRST - 1, header)):
            cell = ws.cell(row=row, column=i, value=text if row == FIRST - 1 or i == start else None)
            cell.font, cell.fill, cell.alignment, cell.border = HEAD_FONT, HEAD_FILL, HEAD_ALIGN, BOX
        if i == len(cols) or cols[i][1] != group:                  # the group ends here
            if group:
                fill = PatternFill("solid", fgColor=GROUP_FILLS[group])
                for c in range(start, i + 1):
                    ws.cell(row=FIRST - 2, column=c).fill = fill
                ws.merge_cells(start_row=FIRST - 2, start_column=start, end_row=FIRST - 2, end_column=i)
            start = i + 1
    ws.row_dimensions[FIRST - 2].height = 28
    ws.row_dimensions[FIRST - 1].height = 18

    fmts = {key: f for key, *_, f in cols}
    for r, d in enumerate(days, start=FIRST):
        values = {"date": d["date"], "weekday": d["weekday"], "prev_date": d["prev_date"], "prev_close": d["prev_close"],
                  "at_close": d.get("at_close"), "at_time": d.get("at_time"), "dayat_close": d.get("dayat_close"),
                  "dayat_time": d.get("dayat_time"), "dayat_high": d.get("dayat_high"), "dayat_low": d.get("dayat_low"),
                  "day_open": d["open"], "day_high": d["high"], "day_low": d["low"], "day_close": d["close"]}
        for g, _, b in groups:                                     # % = price / base - 1, blank without either
            for k in OHLC:
                # the same day's candle group: its High / Low are the ones after that candle, not the whole day's
                after = g == "dayat" and k in ("High", "Low")
                price = col[f"{'dayat' if after else 'day'}_{k.lower()}"] + str(r)
                values[f"pct_{g}_{k.lower()}"] = f'=IF(OR({col[b]}{r}=0,{price}=""),"",{price}/{col[b]}{r}-1)'
        for i, (key, *_) in enumerate(cols, start=1):
            cell = ws.cell(row=r, column=i, value=values[key])
            cell.font, cell.border = BODY, BOX
            if fmts[key]:
                cell.number_format = fmts[key]
            if key in CENTRED:
                cell.alignment = Alignment(horizontal="center")
    last = FIRST + len(days) - 1

    pct = f"{col['pct_prev_open']}{FIRST}:{col[f'pct_{groups[-1][0]}_close']}{last}"
    top = f"{col['pct_prev_open']}{FIRST}"
    ws.conditional_formatting.add(pct, FormulaRule(formula=[f"AND(ISNUMBER({top}),{top}>0)"], font=UP_FONT, fill=UP_FILL))
    ws.conditional_formatting.add(pct, FormulaRule(formula=[f"AND(ISNUMBER({top}),{top}<0)"], font=DOWN_FONT, fill=DOWN_FILL))
    ws.freeze_panes = f"C{FIRST}"
    ws.auto_filter.ref = f"A{FIRST - 1}:{last_col}{max(last, FIRST)}"

    notes = wb.create_sheet("Notes")
    notes.column_dimensions["A"].width = 120
    notes["A1"] = "How the Day moves sheet is worked out"
    notes["A1"].font = Font(name=FONT, size=12, bold=True)
    lines = [
        f"One row per trading day of {company.code} with 5-minute candles (Weekday: {weekday_label}), newest first - "
        "every day the chart page has, on all its pages.",
        "Day open / Day close = the open of the day's first 5-minute candle / the close of its last one; Day high / Day low = "
        "the highest high / lowest low of its 5-minute candles (the same numbers as the chart page).",
        "From the previous day's close: each price / Prev close - 1.  Prev close is the previous trading day's close from the "
        "daily candles (NSE's official close), or the close of its last 5-minute candle when the daily candle is missing.",
        "From the day's open: each price / Day open - 1, so its Open is always 0.00%.",
    ]
    if at:
        lines.append(f"From the previous day's {at} candle close: each price / Prev {at} close - 1, the close of the previous "
                     f"trading day's 5-minute candle that starts at {at}.  When that day has no such candle, the last one "
                     "before it is used; Prev candle shows which.  Blank when the previous day has no 5-minute candle by then.")
    else:
        lines.append("Pick a time in \"Prev day candle\" on the chart page before downloading to add the % from the "
                     "previous day's candle close at that time.")
    if day_at:
        lines.append(f"From the same day's {day_at} candle close: each price / Day {day_at} close - 1, the close of the day's "
                     f"own 5-minute candle that starts at {day_at} (or the last one before it; Day candle shows which).  Its "
                     f"High and Low use High after {day_at} / Low after {day_at}: the highest high / lowest low of the day's "
                     "later candles only, starting at that close - so the Low is 0.00% when the price never went under that "
                     "close again, even if the day's low came earlier.  Its Open and Close are the day's open and close.  "
                     f"Blank when the day's candles stop before {day_at} or start after it.")
    else:
        lines.append("Pick a time in \"Same day candle\" on the chart page before downloading to add the % from the same "
                     "day's candle close at that time.")
    lines += ["The % cells are formulas over the prices at the right of the same row: green = up, red = down.",
              "Prev close (the official close) and the previous day's 15:25 candle close are not the same: the official close "
              "is the average price of the last 30 minutes."]
    for i, text in enumerate(lines, start=3):
        cell = notes.cell(row=i, column=1, value=text)
        cell.font, cell.alignment = Font(name=FONT, size=10), Alignment(wrap_text=True, vertical="top")

    wb.calculation = CalcProperties(fullCalcOnLoad=True)
    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()
