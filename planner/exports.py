"""Excel exports in the layouts planners already use.

* Workload curve / shift coverage curve: GroundStar "Curve Data" layout, so
  the files open in the same macros and import back into Simplex.
* Manpower workbook: per-day sheets, Overview and a Results sheet with the
  same live formulas and named ranges as the GroundStar manpower report.
* Shift plan for rostering, and any report grid.
"""
from __future__ import annotations

import datetime as dt
import io
from collections import defaultdict
from typing import Dict, List

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.workbook.defined_name import DefinedName

from .reports import DAY_NAMES, manpower_inputs
from .shiftplan import DAY_ABBR, _shift_cov, paid_minutes
from .workload import N_INT, curve, fmt_hm

APP = "Simplex Planner"
HEAD = Font(bold=True)
FILL = PatternFill("solid", fgColor="DDE6F3")
YELLOW = PatternFill("solid", fgColor="FFFF00")
CYAN = PatternFill("solid", fgColor="CCFFFF")
ORANGE = PatternFill("solid", fgColor="FFCC99")
THIN = Side(style="thin", color="999999")


def _bytes(wb) -> bytes:
    bio = io.BytesIO()
    wb.save(bio)
    return bio.getvalue()


def _week_dt(scn):
    ws = dt.datetime.fromisoformat(scn["week_start"])
    return ws, ws + dt.timedelta(days=7)


# ── GroundStar "Curve Data" layout ──────────────────────────────────────────
def _curve_sheet(ws, scn, fmt, export_type, rt, series, start_of_day="00:00", step=5,
                 plan_name=None):
    """series: list of (name, type, role, values[2016])."""
    w0, w1 = _week_dt(scn)
    sod = dt.time(int(start_of_day[:2]), int(start_of_day[3:5]))
    meta = [["GS Planning", f"{APP}"], ["Format", fmt], ["Version", 2],
            ["Export Type", export_type], ["Export Date", dt.datetime.now().replace(microsecond=0)],
            ["User", ""], ["Scenario", scn.get("name", "")],
            ["Base Data", scn.get("basedata", {}).get("source", "")],
            ["Shift Pattern Scenario", 0], ["Weekday Period", "Monday", "Monday"],
            ["Time Period", w0, w1], ["Start of Day", sod], ["Resource Type", rt],
            ["Resource Pool", None]]
    if plan_name:
        meta += [["Shift Plan", plan_name], ["Shift Plan Description", None]]
    else:
        meta += [["Locations", "all locations"]]
    meta += [[None], ["Workload Display"], ["Preselection", "All"],
             ["Curve Building Criteria", "Task Resource Type"], ["Stacked", 0], [None]]
    for r in meta:
        ws.append(r)
    pad = [None, None, None]
    ws.append(pad + [s[1] for s in series])
    ws.append(pad + [s[2] for s in series])
    ws.append(pad + [1 if s[2] != "SumOfVisible" else 0 for s in series])
    ws.append(pad + ["255,0,255" for _ in series])
    ws.append(pad + [None for _ in series])
    ws.append(pad + [None for _ in series])
    ws.append(["Date", "Time", "Minutes Since Start of Day"] + [s[0] for s in series])
    offset = (sod.hour * 60 + sod.minute) // 5
    k = max(1, step // 5)
    for i in range(0, N_INT, k):
        g = (i + offset) % N_INT
        t = w0 + dt.timedelta(minutes=5 * (i + offset))
        mins = ((t.hour * 60 + t.minute) - (sod.hour * 60 + sod.minute)) % 1440
        day = (t - dt.timedelta(minutes=sod.hour * 60 + sod.minute)).replace(hour=0, minute=0)
        vals = [int(max(s[3][(g + j) % N_INT] for j in range(k))) for s in series]
        ws.append([day, t.time(), mins] + vals)
    ws.column_dimensions["A"].width = 12
    for r in ws.iter_rows(min_row=29, max_col=1):
        for c in r:
            c.number_format = "dd.mm.yyyy"


def workload_curve_xlsx(scn, rt, by="qual", start_of_day="00:00", step=5) -> bytes:
    wl = scn["workloads"][rt]
    if wl.get("tasks"):
        cv = curve(wl["tasks"], by) if by else {rt: curve(wl["tasks"])}
    else:
        cv = {k: np.asarray(v) for k, v in wl["curves"].items()}
    total = sum(cv.values(), np.zeros(N_INT, dtype=int))
    series = [("Workload", "Workload", "TotalSum", total),
              ("Sum of Visible", "Workload", "SumOfVisible", total)]
    series += [(k, "Workload", "Standard", v) for k, v in cv.items()]
    wb = Workbook()
    ws = wb.active
    ws.title = "Curve Data"
    _curve_sheet(ws, scn, "Workload", "Workload", rt, series, start_of_day, step)
    return _bytes(wb)


def shift_curve_xlsx(scn, plan, start_of_day="00:00", step=5) -> bytes:
    dem = {k: np.asarray(v) for k, v in plan.get("demand", {}).items()}
    total = sum(dem.values(), np.zeros(N_INT, dtype=int))
    cov = _shift_cov(plan["shifts"])
    series = [("Workload", "Workload", "TotalSum", total),
              ("Sum of Visible", "Workload", "SumOfVisible", total)]
    series += [(k if k != "ALL" else plan["rt"], "Workload", "Standard", v) for k, v in dem.items()]
    series += [("Total Sum", "ShiftCoverage", "TotalSum", cov),
               ("Sum of Visible", "ShiftCoverage", "SumOfVisible", cov),
               ("Shifts", "ShiftCoverage", "Standard", cov)]
    wb = Workbook()
    ws = wb.active
    ws.title = "Curve Data"
    _curve_sheet(ws, scn, "ShiftCoverage", "Shift Coverage", plan["rt"], series, start_of_day, step,
                 plan_name=plan["name"])
    return _bytes(wb)


# ── manpower workbook ───────────────────────────────────────────────────────
def manpower_xlsx(scn, plan) -> bytes:
    prm = scn.get("manpower", {})
    w0, _ = _week_dt(scn)
    wb = Workbook()
    wb.remove(wb.active)
    by_code_day = defaultdict(lambda: defaultdict(list))
    for s in plan["shifts"]:
        by_code_day[s["code"]][s["day"]].append(s)
    codes = sorted(by_code_day, key=lambda c: (c[:4], c))
    day_totals = []
    for d in range(7):
        ws = wb.create_sheet(DAY_NAMES[d])
        ws.append(["Days", None, None, "Shift length", None, "shift", "Shift length in hours", None,
                   "total hours", None])
        ws.append(["Resource", "code", "day", "from ", "to", "no", "incl. break", "excl. break",
                   "shift ", "day"])
        first = ws.max_row + 1
        for code in codes:
            lst = by_code_day[code].get(d, [])
            if not lst:
                continue
            s0 = lst[0]
            incl = (s0["e"] - s0["s"]) / 60
            excl = paid_minutes(s0) / 60
            r = ws.max_row + 1
            ws.append([plan["rt"], code, (w0 + dt.timedelta(days=d)).strftime("%d.%m.%Y"),
                       dt.time(s0["s"] % 1440 // 60, s0["s"] % 60),
                       dt.time(s0["e"] % 1440 // 60, s0["e"] % 60),
                       len(lst), round(incl, 2), round(excl, 2), f"=F{r}*H{r}", None])
        last = ws.max_row
        r = last + 1
        ws.append([DAY_NAMES[d], None, None, None, None,
                   f"=SUM(F{first}:F{last})" if last >= first else 0, None, None, None,
                   f"=SUM(I{first}:I{last})" if last >= first else 0])
        day_totals.append((DAY_NAMES[d], r))
        for c in ws[1] + ws[2]:
            c.font = HEAD
        for row in ws.iter_rows(min_row=first, max_row=last, min_col=4, max_col=5):
            for c in row:
                c.number_format = "hh:mm"
    # Overview
    ov = wb.create_sheet("Overview")
    ov.append([None, "Shift length", None, "Hours", None, "Number", None, None, None, None, None, None, "Sum"])
    ov.append(["Code", "From ", "To", "excl. break", "incl. break"] +
              [w0 + dt.timedelta(days=d) for d in range(7)])
    for code in codes:
        s0 = next(iter(next(iter(by_code_day[code].values()))))
        r = ov.max_row + 1
        ov.append([code, dt.time(s0["s"] % 1440 // 60, s0["s"] % 60),
                   dt.time(s0["e"] % 1440 // 60, s0["e"] % 60),
                   round(paid_minutes(s0) / 60, 2), round((s0["e"] - s0["s"]) / 60, 2)] +
                  [len(by_code_day[code].get(d, [])) for d in range(7)] + [f"=SUM(F{r}:L{r})"])
    r = ov.max_row
    ov.append([None] * 12 + [f"=SUM(M3:M{r})"])
    for c in ov[2][5:12]:
        c.number_format = "dd.mm.yyyy"
    # Results
    rs = wb.create_sheet("Results")
    inp = manpower_inputs(plan)
    rs["A1"] = "I. Employment"; rs["A1"].font = HEAD
    for d in range(7):
        rs.cell(2 + d, 2, DAY_NAMES[d])
        name, row = day_totals[d]
        rs.cell(2 + d, 3, f"='{name}'!F{row}")
        rs.cell(2 + d, 5, f"='{name}'!J{row}")
    rs["B9"] = "total per week"; rs["C9"] = "=SUM(C2:C8)"; rs["E9"] = "=SUM(E2:E8)"
    rs["C9"].fill = CYAN
    rs["G2"] = "from shiftplanning"
    labels = [(10, "basic hours per week", "basic_hours"), (11, "free days per week", "free_days"),
              (12, "sundays off", "sundays_off"), (13, "weeks per season", "weeks"),
              (14, "surcharge for personnel buffer [%]", "buffer_pct")]
    for r, lbl, k in labels:
        rs.cell(r, 4, lbl).fill = YELLOW
        rs.cell(r, 5, float(prm.get(k, 0) or 0)).fill = YELLOW
    rs["F12"] = "    (within a 4 weeks interval)"; rs["G10"] = "additional parameter"
    rs["A16"] = "II. Days of absence per manpower and season (without days off)"; rs["A16"].font = HEAD
    for r, lbl, k in [(17, "Legal holidays", "holidays"), (18, "Average days of vacation", "vacation"),
                      (19, "Days of illness", "illness"), (20, "Days of training", "training")]:
        rs.cell(r, 4, lbl).fill = YELLOW
        rs.cell(r, 5, float(prm.get(k, 0) or 0)).fill = YELLOW
    rs["E21"] = "=SUM(E17:E20)"; rs["F21"] = "    sum all absence days"
    rs["A23"] = "III. Basic requirement of manpower"; rs["A23"].font = HEAD
    f = {24: ("=(TW)/(BW)", "sum shifthours per week / workinghours per Week per employee"),
         25: ("=(SW) / (7 - (FW))", "shifts per week connected with no of free days per week"),
         26: ("=MAX((AONE),(ATWO))", "maximum of week hours scheme and week days scheme"),
         27: ("=(4*(XSD7))/(4 - (SFREI))", "# Sunday shifts connected with free sundays within 4 weeks"),
         28: ("=MAX((XSD1),(XSD2),(XSD3),(XSD4),(XSD5),(XSD6),(XSD7))", "sum of shifts on the peak day"),
         29: ("=MAX((ATHREE),(AFOUR))", "maximum of sonday scheme and peakday scheme"),
         32: ("=((WS)*(SW))/(((WS)*(SW))-((AS)*(A)))",
              "(shifts per week * weeks) reduced by free days per week OR weekly working hours"),
         33: ("=((WS)*365/52)/(((WS)*365/52)-(AS))", "sum days / (sum days - absence days)"),
         36: ("=(A)*(F)", "calculate"), 37: ("=(ADASH)*(FDASH)", "calculate"),
         39: ("=MAX((P),(PDASH))*(1 + ((PA)/100))", "Maximum and surcharge buffer")}
    for r, (fx, note) in f.items():
        rs.cell(r, 5, fx)
        rs.cell(r, 6, note)
        rs.cell(r, 5).fill = CYAN if r < 27 else ORANGE if r < 30 else PatternFill()
    rs["D26"] = "Highest base of manpower"; rs["D29"] = "Highest base of manpower"
    rs["A31"] = "IV. Factor of absence days"; rs["A31"].font = HEAD
    rs["A35"] = "V. Final personnel requirement"; rs["A35"].font = HEAD
    rs["D39"] = "Personnel requirements per season"; rs["G39"] = "result"
    rs["D39"].font = HEAD; rs["E39"].font = HEAD
    rs.column_dimensions["D"].width = 36
    rs.column_dimensions["F"].width = 70
    names = {"A": "$E$26", "ADASH": "$E$29", "AFOUR": "$E$28", "AONE": "$E$24", "AS": "$E$21",
             "ATHREE": "$E$27", "ATWO": "$E$25", "BW": "$E$10", "F": "$E$32", "FDASH": "$E$33",
             "FW": "$E$11", "HOLIDAYS": "$E$17", "ILLNESS": "$E$19", "P": "$E$36", "PA": "$E$14",
             "PDASH": "$E$37", "PS": "$E$39", "SFREI": "$E$12", "SW": "$C$9", "TRAINING": "$E$20",
             "TW": "$E$9", "VACATION": "$E$18", "WS": "$E$13"}
    for d in range(7):
        names[f"XSD{d + 1}"] = f"$C${2 + d}"
        names[f"TOTAL{d + 1}"] = f"$E${2 + d}"
    for n, ref in names.items():
        wb.defined_names[n] = DefinedName(n, attr_text=f"Results!{ref}")
    wb.move_sheet("Results", offset=-(len(wb.sheetnames) - 1))
    wb.active = 0
    return _bytes(wb)


# ── shift plan for rostering ────────────────────────────────────────────────
def plan_xlsx(scn, plan) -> bytes:
    w0, _ = _week_dt(scn)
    tasks = {t["id"]: t for t in plan.get("tasks", [])}
    wb = Workbook()
    ws = wb.active
    ws.title = "Shifts"
    ws.append(["No", "Date", "Day", "Code", "Start", "End", "Hours", "Paid hours", "Qualification",
               "Break start", "Break end", "Tasks", "Task hours", "Locked"])
    for s in sorted(plan["shifts"], key=lambda s: (s["day"], s["s"])):
        tm = sum(tasks[t]["e"] - tasks[t]["s"] for t in s["tasks"] if t in tasks)
        ws.append([s["no"], (w0 + dt.timedelta(days=s["day"])).date(), DAY_ABBR[s["day"]], s["code"],
                   fmt_hm(s["s"]), fmt_hm(s["e"]), round((s["e"] - s["s"]) / 60, 2),
                   round(paid_minutes(s) / 60, 2), s.get("qual", ""),
                   fmt_hm(s["brk"]["s"]) if s.get("brk") else "",
                   fmt_hm(s["brk"]["e"]) if s.get("brk") else "", len(s["tasks"]),
                   round(tm / 60, 2), "yes" if s.get("locked") else ""])
    _style(ws)
    st = wb.create_sheet("Shift types")
    st.append(["Code", "Start", "End", "Hours"] + DAY_ABBR + ["Week"])
    cnt = defaultdict(lambda: [0] * 7)
    for s in plan["shifts"]:
        cnt[s["code"]][s["day"]] += 1
    for code in sorted(cnt):
        s0 = next(s for s in plan["shifts"] if s["code"] == code)
        st.append([code, fmt_hm(s0["s"]), fmt_hm(s0["e"]), round((s0["e"] - s0["s"]) / 60, 2)] +
                  cnt[code] + [sum(cnt[code])])
    _style(st)
    ta = wb.create_sheet("Task assignment")
    ta.append(["Shift no", "Day", "Shift", "Task", "Flight", "Rule", "Qualification", "Start", "End"])
    for s in sorted(plan["shifts"], key=lambda s: (s["day"], s["s"])):
        for tid in s["tasks"]:
            t = tasks.get(tid)
            if t:
                ta.append([s["no"], DAY_ABBR[s["day"]], s["code"], tid, t.get("label"), t.get("desc"),
                           t.get("qual"), fmt_hm(t["s"]), fmt_hm(t["e"])])
    un = [tasks[t] for t in plan.get("unassigned", []) if t in tasks]
    for t in un:
        ta.append(["", DAY_ABBR[(t["s"] // 1440) % 7], "NOT ASSIGNED", t["id"], t.get("label"),
                   t.get("desc"), t.get("qual"), fmt_hm(t["s"]), fmt_hm(t["e"])])
    _style(ta)
    return _bytes(wb)


def report_xlsx(reports: List[dict]) -> bytes:
    wb = Workbook()
    wb.remove(wb.active)
    for rep in reports:
        title = "".join(ch for ch in rep["title"] if ch not in "[]:*?/\\")[:31] or "Report"
        base, k = title, 2
        while title in wb.sheetnames:
            title = f"{base[:28]}_{k}"; k += 1
        ws = wb.create_sheet(title)
        ws.append([rep["title"]])
        ws["A1"].font = Font(bold=True, size=12)
        if rep.get("notes"):
            ws.append([rep["notes"]])
        ws.append([])
        ws.append(rep["columns"])
        hdr = ws.max_row
        for r in rep["rows"]:
            ws.append(list(r))
        for c in ws[hdr]:
            c.font = HEAD; c.fill = FILL
        for i, col in enumerate(rep["columns"], 1):
            ws.column_dimensions[get_column_letter(i)].width = max(10, min(40, len(str(col)) + 4))
    return _bytes(wb)


def _style(ws):
    for c in ws[1]:
        c.font = HEAD
        c.fill = FILL
    for i in range(1, ws.max_column + 1):
        ws.column_dimensions[get_column_letter(i)].width = 13
    ws.freeze_panes = "A2"


# ══════════════════════════════════════════════════════════════════════════════
# Work Force Plus interface files (same layout as Plan Control's export
# scripts pc_bin/python/data_transfer/data_export: cmd_exp_shift_plan_wfp.py
# "Staffing Level" and cmd_exp_mros_wfp.py "Modified Roster";
# utf-8-sig, comma separated).
# ══════════════════════════════════════════════════════════════════════════════
def _wfp_header(content_id: str, columns, base_name: str) -> str:
    from xml.sax.saxutils import quoteattr
    return ("<HEADER><Planning Version=\"7.9\" /><WorkforcePlus InterfaceVersion=\"1.00\" />"
            f"<OutputFile BaseName={quoteattr(base_name)} /><Content ID={quoteattr(content_id)} />"
            f"<Content Columns={quoteattr('|'.join(columns))} /></HEADER>")


def wfp_staffing_level_csv(plan: dict, week_start: str, function: str = "") -> bytes:
    """Number of shifts per resource type, shift code, planned function and
    start date — the "Staffing Level" file Work Force Plus imports."""
    import csv
    import datetime as _dt
    import io
    from collections import Counter
    ws = _dt.date.fromisoformat(week_start)
    cnt = Counter()
    for sh in plan["shifts"]:
        d = ws + _dt.timedelta(days=int(sh["s"] // 1440))
        cnt[(plan["rt"], sh.get("code") or "", function or sh.get("qual") or plan["rt"],
             d.strftime("%Y%m%d"))] += 1
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=",", lineterminator="\r\n")
    w.writerow(["Resource Type", "Shift Code", "Planned Function", "Shift Start DT", "Number of Shifts"])
    for (rt, code, fct, d), n in sorted(cnt.items(), key=lambda kv: (kv[0][0], kv[0][3], kv[0][1], kv[0][2])):
        w.writerow([rt, code, fct, d, n])
    return buf.getvalue().encode("utf-8-sig")


def wfp_modified_roster_csv(plan: dict, roster: dict, week_start: str, weeks: int = 0,
                            base_name: str = "modified_roster.csv") -> bytes:
    """Roster lines expanded to staff × dates, "Modified Roster" layout.
    Staff k starts on line k and moves one line down every week."""
    import csv
    import datetime as _dt
    import io
    ws = _dt.date.fromisoformat(week_start)
    lines = roster["lines"]
    n = len(lines)
    weeks = int(weeks or n)
    cols = ["Resource Type", "Staff ID", "Shift Start Date", "Shift Split Index", "Shift Code",
            "Shift Start Date", "Shift Start Time", "Shift End Date", "Shift End Time", "Planned Function"]
    rows = []
    for staff in range(n):
        for wk in range(weeks):
            ln = lines[(staff + wk) % n]
            for d, c in enumerate(ln["days"]):
                if not c:
                    continue
                day = ws + _dt.timedelta(days=wk * 7 + d)
                st = _dt.datetime.combine(day, _dt.time()) + _dt.timedelta(minutes=c["start"])
                en = st + _dt.timedelta(minutes=c["dur"])
                rows.append([plan["rt"], f"L{staff + 1:03d}", st.strftime("%Y%m%d"), 1, c["code"],
                             st.strftime("%Y%m%d"), st.strftime("%H%M"), en.strftime("%Y%m%d"),
                             en.strftime("%H%M"), plan.get("rt")])
    rows.sort(key=lambda r: (r[5], r[6], r[4], r[9], r[1]))
    buf = io.StringIO()
    buf.write(_wfp_header("Modified Roster", cols, base_name) + "\r\n")
    w = csv.writer(buf, delimiter=",", lineterminator="\r\n")
    for r in rows:
        w.writerow(r)
    return buf.getvalue().encode("utf-8-sig")


def roster_xlsx(plan: dict, roster: dict) -> bytes:
    """Roster lines as a workbook (one row per line, one column per day)."""
    import io
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "Roster"
    head = ["Line", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Days on", "Paid hours", "Weekend days"]
    ws.append(head)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1E3A5F")
    for ln in roster["lines"]:
        ws.append([ln["line"]] + [(c["code"] if c else "") for c in ln["days"]]
                  + [ln["days_on"], ln["paid_h"], ln["weekend"]])
    for col in "BCDEFGH":
        ws.column_dimensions[col].width = 12
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(horizontal="center")
    s = wb.create_sheet("Summary")
    for k in ("n_lines", "shifts", "avg_hours", "hours_range", "single_days_off", "weekend_range",
              "min_rest_h", "max_consecutive", "status"):
        v = roster.get(k)
        s.append([k.replace("_", " ").capitalize(), str(v) if isinstance(v, list) else v])
    s.column_dimensions["A"].width = 22
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
