"""Standard reports (flight, task, shift) and the manpower calculation.

Every report is a dict ``{"title", "columns", "rows", "notes"}`` so the UI
can show it as a grid and the exporter can write it to Excel unchanged.
"""
from __future__ import annotations

import datetime as dt
from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np

from .shiftplan import DAY_ABBR, _shift_cov, paid_minutes
from .workload import N_INT, curve, fmt_hm

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _day_headers(scn):
    ws = dt.date.fromisoformat(scn["week_start"])
    return [(ws + dt.timedelta(days=d)).strftime("%a %d.%m") for d in range(7)]


def _week_label(scn):
    ws = dt.date.fromisoformat(scn["week_start"])
    we = ws + dt.timedelta(days=6)
    return f"{ws:%a %d.%m.%Y} – {we:%a %d.%m.%Y}"


def _rep(title, columns, rows, notes=""):
    return {"title": title, "columns": columns, "rows": rows, "notes": notes}


# ── flight reports ──────────────────────────────────────────────────────────
def flight_reports() -> List[tuple]:
    return [("f01", "01 Flight Overview"), ("f02", "02 Flight Pax Overview"),
            ("f03", "03 Flight Day Profile"), ("f04", "04 Detailed Flight Information"),
            ("f05", "05 Flight Overview by Airline"), ("f06", "06 Flight Overview by Routing"),
            ("f07", "07 Flight Overview by A/C Type"), ("f08", "08 Flights Without Task Rules"),
            ("f09", "09 Flight Schedule Errors")]


def flight_report(scn, key: str, flights=None) -> dict:
    if key == "f08":
        from .analysis import flights_without_rules
        return flights_without_rules(scn)
    if key == "f09":
        from .flightops import check_schedule
        iss = check_schedule(scn)
        return _rep("09 Flight Schedule Errors", ["Date", "Time", "Flight", "A/D", "Kind", "Message"],
                    [[i["date"], i["time"], i["flight"], i["ad"], i["kind"], i["message"]] for i in iss],
                    f"{len(iss)} finding(s)")
    fl = [f for f in (flights if flights is not None else scn["flights"]) if f.get("in_week")]
    days = _day_headers(scn)
    if key == "f01":
        rows = []
        for ad in ("A", "D"):
            per = [sum(1 for f in fl if f["ad"] == ad and f["day"] == d) for d in range(7)]
            rows.append(["No. of Flights", ad, sum(per)] + per)
        per = [sum(1 for f in fl if f["day"] == d) for d in range(7)]
        rows.append(["Sum", "", sum(per)] + per)
        return _rep("01 Flight Overview", ["Key figure", "A/D", _week_label(scn)] + days, rows)
    if key == "f02":
        rows = []
        for ad in ("A", "D"):
            pax = [sum(f["pax"] for f in fl if f["ad"] == ad and f["day"] == d) for d in range(7)]
            seats = [sum(f["seats"] for f in fl if f["ad"] == ad and f["day"] == d) for d in range(7)]
            rows.append(["Tot. Pass.", ad, sum(pax)] + pax)
            rows.append(["Seats", ad, sum(seats)] + seats)
        for ft in sorted({f["ftype"] for f in fl}):
            pax = [sum(f["pax"] for f in fl if f["ftype"] == ft and f["day"] == d) for d in range(7)]
            rows.append([f"Tot. Pass. {ft}", "", sum(pax)] + pax)
        return _rep("02 Flight Pax Overview", ["Key figure", "A/D", _week_label(scn)] + days, rows,
                    "Passenger figures come from column 28 of the INFORM file (seats when empty).")
    if key == "f03":
        rows = []
        for h in range(24):
            per = [sum(1 for f in fl if f["day"] == d and f["tmin"] // 60 == h) for d in range(7)]
            rows.append([f"{h:02d}:00-{h:02d}:59", sum(per)] + per)
        return _rep("03 Flight Day Profile (arrivals + departures per hour)",
                    ["Hour", "Week"] + days, rows)
    if key == "f04":
        rows = [[f["date"], f["time"], f["fno"], f["ad"], f["ftype"], f["htype"], f["actype"],
                 f["routing"], f["seats"], f["pax"], (f["partner"] or "").split("_")[0],
                 f["gt"] if f["gt"] is not None else ""]
                for f in sorted(fl, key=lambda x: x["t"])]
        return _rep("04 Detailed Flight Information",
                    ["Date", "Time", "Flight", "A/D", "Flight type", "Handling", "A/C", "Routing",
                     "Seats", "Pax", "Linked", "Ground time"], rows)
    if key in ("f05", "f06", "f07"):
        field, title = {"f05": ("airline", "05 Flight Overview by Airline"),
                        "f06": ("routing", "06 Flight Overview by Routing"),
                        "f07": ("actype", "07 Flight Overview by A/C Type")}[key]
        cnt = defaultdict(lambda: [0] * 7)
        for f in fl:
            cnt[f[field]][f["day"]] += 1
        rows = sorted(([k, sum(v)] + v for k, v in cnt.items()), key=lambda r: -r[1])
        return _rep(title, [field.capitalize(), "Week"] + days, rows)
    raise KeyError(key)


# ── task / workload reports ─────────────────────────────────────────────────
def workload_reports():
    return [("w01", "01 Task Overview by Rule"), ("w02", "02 Workload Day Profile"),
            ("w03", "03 Workload by Qualification"), ("w04", "04 Task Report per Flight"),
            ("w05", "05 Multi-Flight Report")]


def workload_report(scn, rt: str, key: str) -> dict:
    if key in ("w04", "w05"):
        from . import analysis
        return (analysis.task_report_per_flight if key == "w04" else analysis.multi_flight_report)(scn, rt)
    wl = scn["workloads"].get(rt) or {}
    tasks = wl.get("tasks") or []
    days = _day_headers(scn)
    if key == "w01":
        agg = {}
        for t in tasks:
            k = (t["kind"], t["desc"], t["qual"])
            a = agg.setdefault(k, [0, 0.0] + [0] * 7)
            a[0] += 1
            a[1] += (t["e"] - t["s"]) / 60
            a[2 + (t["s"] // 1440) % 7] += 1
        rows = [[k[0], k[1], k[2], v[0], round(v[1], 1)] + v[2:]
                for k, v in sorted(agg.items(), key=lambda kv: -kv[1][1])]
        return _rep(f"01 Task Overview by Rule — {rt}",
                    ["Kind", "Rule", "Qualification", "Tasks", "Hours"] + days, rows)
    curves = _curves(wl)
    total = sum(curves.values(), np.zeros(N_INT, dtype=int))
    if key == "w02":
        rows = []
        for h in range(24):
            rows.append([f"{h:02d}:00"] + [int(total[d * 288 + h * 12: d * 288 + h * 12 + 12].max())
                                           for d in range(7)])
        rows.append(["Peak"] + [int(total[d * 288:(d + 1) * 288].max()) for d in range(7)])
        rows.append(["Hours"] + [round(total[d * 288:(d + 1) * 288].sum() / 12, 1) for d in range(7)])
        return _rep(f"02 Workload Day Profile — {rt} (max people needed per hour)",
                    ["Hour"] + days, rows)
    if key == "w03":
        rows = []
        for q, c in curves.items():
            rows.append([q, "Peak"] + [int(c[d * 288:(d + 1) * 288].max()) for d in range(7)])
            rows.append([q, "Hours"] + [round(c[d * 288:(d + 1) * 288].sum() / 12, 1) for d in range(7)])
        return _rep(f"03 Workload by Qualification — {rt}", ["Qualification", "Figure"] + days, rows)
    raise KeyError(key)


def _curves(wl):
    if wl.get("tasks"):
        return curve(wl["tasks"], "qual")
    return {k: np.asarray(v, dtype=int) for k, v in (wl.get("curves") or {}).items()}


# ── shift reports ───────────────────────────────────────────────────────────
def shift_reports():
    return [("s00", "00 Shift Minutes"), ("s01", "01 Shift Overview by Shift Type"),
            ("s02", "02 Shift Day Profile"), ("s03", "03 Qualifications by Shift"),
            ("s04", "04 Penalties"), ("s05", "05 Shift Utilization"),
            ("s07", "07 Shift Start and End Time Report"), ("s08", "08 Coverage vs Workload"),
            ("s09", "09 Costs and Surcharges"), ("s10", "10 Shift Rule Violations"),
            ("s11", "11 Task Report per Shift"), ("mp", "Manpower Calculation")]


def shift_report(scn, plan, key: str) -> dict:
    if key in ("s09", "s10", "s11"):
        from . import analysis
        return {"s09": analysis.cost_report, "s10": analysis.rule_violations,
                "s11": lambda s, p: analysis.task_report_per_shift(p)}[key](scn, plan)
    days = _day_headers(scn)
    shifts = plan["shifts"]
    tasks = {t["id"]: t for t in plan.get("tasks", [])}
    by_day = [[s for s in shifts if s["day"] == d] for d in range(7)]
    if key == "s00":
        def row(name, f):
            vals = [int(round(sum(f(s) for s in by_day[d]))) for d in range(7)]
            return [name, sum(vals)] + vals
        tmin = lambda s: sum(tasks[t]["e"] - tasks[t]["s"] for t in s["tasks"] if t in tasks)
        bmin = lambda s: (s["brk"]["e"] - s["brk"]["s"]) if s.get("brk") else 0

        def wait_begin(s):
            ts = [tasks[t] for t in s["tasks"] if t in tasks]
            return (min(t["s"] for t in ts) - s["s"]) % 1440 if ts else s["e"] - s["s"]

        def wait_end(s):
            ts = [tasks[t] for t in s["tasks"] if t in tasks]
            return (s["e"] - max(t["e"] for t in ts)) % 1440 if ts else 0
        rows = [row("Shift minutes", lambda s: s["e"] - s["s"]),
                row("Shift break minutes", bmin),
                row("Shift work minutes (tasks)", tmin),
                row("Shift wait minutes", lambda s: s["e"] - s["s"] - bmin(s) - tmin(s)),
                row("Wait minutes at the beginning", wait_begin),
                row("Wait minutes at the end", wait_end)]
        util = []
        for d in range(7):
            work = sum(tmin(s) for s in by_day[d])
            avail = sum(s["e"] - s["s"] - bmin(s) for s in by_day[d]) or 1
            util.append(round(100 * work / avail, 2))
        tw = sum(tmin(s) for s in shifts)
        ta = sum(s["e"] - s["s"] - bmin(s) for s in shifts) or 1
        rows.append(["Shift utilization %", round(100 * tw / ta, 2)] + util)
        return _rep(f"00 Shift Minutes — {plan['name']}", ["Key figure", "Week"] + days, rows)
    if key == "s01":
        cnt = defaultdict(lambda: [0] * 7)
        for s in shifts:
            cnt[s["code"]][s["day"]] += 1
        rows = []
        for code in sorted(cnt, key=lambda c: (c[:4], c)):
            v = cnt[code]
            dur = next(s["e"] - s["s"] for s in shifts if s["code"] == code)
            rows.append([code, code[:2] + ":" + code[2:4], code[5:7] + ":" + code[7:9],
                         round(dur / 60, 2), sum(v)] + v)
        tot = [sum(cnt[c][d] for c in cnt) for d in range(7)]
        rows.append(["Sum", "", "", "", sum(tot)] + tot)
        return _rep(f"01 Shift Overview by Shift Type — {plan['name']}",
                    ["Code", "From", "To", "Hours", "Week"] + days, rows)
    if key == "s02":
        cov = _shift_cov(shifts, minus_breaks=False)
        rows = [[f"{h:02d}:00"] + [int(cov[d * 288 + h * 12: d * 288 + h * 12 + 12].max())
                                   for d in range(7)] for h in range(24)]
        return _rep(f"02 Shift Day Profile — {plan['name']} (shifts on duty per hour)",
                    ["Hour"] + days, rows)
    if key == "s03":
        cnt = defaultdict(lambda: [0] * 7)
        for s in shifts:
            cnt[s.get("qual") or plan["rt"]][s["day"]] += 1
        rows = [[q, sum(v)] + v for q, v in sorted(cnt.items())]
        return _rep(f"03 Qualifications by Shift — {plan['name']}", ["Qualification", "Week"] + days, rows)
    if key == "s04":
        pen = scn["shift_model"].get("penalties", {})
        ph = pen.get("per_hour") or [0] * 24
        fixed = float(pen.get("fixed", 0) or 0)
        fx = [fixed * len(by_day[d]) for d in range(7)]
        hr = []
        for d in range(7):
            tot = 0.0
            for s in by_day[d]:
                for m in range(s["s"], s["e"], 5):
                    tot += ph[(m // 60) % 24] / 12
            hr.append(round(tot, 1))
        rows = [["Fixed penalties", sum(fx)] + fx, ["Penalties per hour", round(sum(hr), 1)] + hr,
                ["Sum", round(sum(fx) + sum(hr), 1)] + [round(a + b, 1) for a, b in zip(fx, hr)]]
        return _rep(f"04 Penalties — {plan['name']}", ["Penalty", "Week"] + days, rows)
    if key == "s05":
        rows = []
        for s in sorted(shifts, key=lambda s: (s["day"], s["s"])):
            tm = sum(tasks[t]["e"] - tasks[t]["s"] for t in s["tasks"] if t in tasks)
            pm = paid_minutes(s)
            rows.append([s["no"], DAY_ABBR[s["day"]], s["code"], s.get("qual", ""), len(s["tasks"]),
                         round(tm / 60, 2), round(pm / 60, 2), round(100 * tm / max(pm, 1), 1),
                         f"{fmt_hm(s['brk']['s'])}-{fmt_hm(s['brk']['e'])}" if s.get("brk") else ""])
        return _rep(f"05 Shift Utilization — {plan['name']}",
                    ["No", "Day", "Code", "Qualification", "Tasks", "Task h", "Paid h", "Util %", "Break"],
                    rows)
    if key == "s07":
        st = defaultdict(lambda: [0] * 7)
        en = defaultdict(lambda: [0] * 7)
        for s in shifts:
            st[fmt_hm(s["s"])][s["day"]] += 1
            ed = (s["e"] - 1) // 1440 % 7
            en[fmt_hm(s["e"]) if s["e"] % 1440 else "24:00"][ed] += 1
        rows = [["Start", t, sum(v)] + v for t, v in sorted(st.items())]
        rows += [["End", t, sum(v)] + v for t, v in sorted(en.items())]
        rows.append(["Distinct start times", "", ""] + [sum(1 for v in st.values() if v[d]) for d in range(7)])
        rows.append(["Distinct end times", "", ""] + [sum(1 for v in en.values() if v[d]) for d in range(7)])
        return _rep(f"07 Shift Start and End Time Report — {plan['name']}",
                    ["Event", "Time", "Week"] + days, rows,
                    "Each distinct start/end time is one staff transport (shuttle) run.")
    if key == "s08":
        dem = sum((np.asarray(v) for v in plan.get("demand", {}).values()), np.zeros(N_INT))
        cov = _shift_cov(shifts)
        rows = []
        for d in range(7):
            sl = slice(d * 288, (d + 1) * 288)
            under = np.maximum(dem[sl] - cov[sl], 0).sum() / 12
            over = np.maximum(cov[sl] - dem[sl], 0).sum() / 12
            rows.append([days[d], round(dem[sl].sum() / 12, 1), round(cov[sl].sum() / 12, 1),
                         round(under, 1), round(over, 1), int(dem[sl].max()), int(cov[sl].max())])
        return _rep(f"08 Coverage vs Workload — {plan['name']}",
                    ["Day", "Workload h", "Coverage h", "Under h", "Over h", "Peak workload", "Peak coverage"],
                    rows)
    if key == "mp":
        return manpower_report(scn, plan)
    raise KeyError(key)


# ── manpower calculation (same formulas as the GroundStar Excel report) ─────
def manpower_inputs(plan) -> Dict[str, list]:
    shifts_per_day = [0] * 7
    hours_per_day = [0.0] * 7
    for s in plan["shifts"]:
        shifts_per_day[s["day"]] += 1
        hours_per_day[s["day"]] += paid_minutes(s) / 60
    return {"shifts": shifts_per_day, "hours": [round(h, 2) for h in hours_per_day]}


def manpower_calc(shifts_per_day, hours_per_day, prm) -> Dict[str, float]:
    BW = float(prm.get("basic_hours", 40)); FW = float(prm.get("free_days", 2))
    SFREI = float(prm.get("sundays_off", 1)); WS = float(prm.get("weeks", 26))
    PA = float(prm.get("buffer_pct", 0))
    AS = sum(float(prm.get(k, 0) or 0) for k in ("holidays", "vacation", "illness", "training"))
    SW, TW = sum(shifts_per_day), sum(hours_per_day)
    AONE = TW / BW if BW else 0
    ATWO = SW / (7 - FW) if FW < 7 else 0
    A = max(AONE, ATWO)
    ATHREE = (4 * shifts_per_day[6]) / (4 - SFREI) if SFREI < 4 else 0
    AFOUR = max(shifts_per_day)
    ADASH = max(ATHREE, AFOUR)
    F = (WS * SW) / ((WS * SW) - (AS * A)) if (WS * SW) - (AS * A) else 0
    FD = (WS * 365 / 52) / ((WS * 365 / 52) - AS) if (WS * 365 / 52) - AS else 0
    P, PD = A * F, ADASH * FD
    PS = max(P, PD) * (1 + PA / 100)
    return {"SW": SW, "TW": TW, "AONE": AONE, "ATWO": ATWO, "A": A, "ATHREE": ATHREE,
            "AFOUR": AFOUR, "ADASH": ADASH, "AS": AS, "F": F, "FDASH": FD, "P": P,
            "PDASH": PD, "PS": PS}


def manpower_report(scn, plan) -> dict:
    prm = scn.get("manpower", {})
    inp = manpower_inputs(plan)
    r = manpower_calc(inp["shifts"], inp["hours"], prm)
    rows = [["I. Employment", "", "", ""]]
    for d in range(7):
        rows.append(["", DAY_NAMES[d], inp["shifts"][d], round(inp["hours"][d], 1)])
    rows.append(["", "total per week", r["SW"], round(r["TW"], 1)])
    for k, lbl in (("basic_hours", "basic hours per week"), ("free_days", "free days per week"),
                   ("sundays_off", "sundays off (within 4 weeks)"), ("weeks", "weeks per season"),
                   ("buffer_pct", "surcharge for personnel buffer [%]")):
        rows.append(["", lbl, prm.get(k, ""), ""])
    rows.append(["II. Days of absence per manpower and season", "", "", ""])
    for k, lbl in (("holidays", "Legal holidays"), ("vacation", "Average days of vacation"),
                   ("illness", "Days of illness"), ("training", "Days of training")):
        rows.append(["", lbl, prm.get(k, 0), ""])
    rows.append(["", "sum all absence days", r["AS"], ""])
    rows += [["III. Basic requirement of manpower", "", "", ""],
             ["", "shift hours per week / working hours per week", round(r["AONE"], 2), ""],
             ["", "shifts per week / working days per week", round(r["ATWO"], 2), ""],
             ["", "Highest base of manpower (weekly scheme)", round(r["A"], 2), ""],
             ["", "Sunday shifts with free Sundays in 4 weeks", round(r["ATHREE"], 2), ""],
             ["", "shifts on the peak day", r["AFOUR"], ""],
             ["", "Highest base of manpower (Sunday / peak day)", round(r["ADASH"], 2), ""],
             ["IV. Factor of absence days", "", "", ""],
             ["", "weekly scheme factor", round(r["F"], 4), ""],
             ["", "calendar factor", round(r["FDASH"], 4), ""],
             ["V. Final personnel requirement", "", "", ""],
             ["", "weekly scheme × factor", round(r["P"], 2), ""],
             ["", "Sunday / peak day × factor", round(r["PDASH"], 2), ""],
             ["", "Personnel requirement per season", round(r["PS"], 2), "result"]]
    return _rep(f"Manpower Calculation — {plan['name']}", ["Section", "Item", "Value", "Hours"], rows,
                "Same formulas as the GroundStar manpower workbook (Results sheet).")
