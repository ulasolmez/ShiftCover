"""Comparisons and the extra Plan Control reports.

* Task comparison (*Compare Tasks*, NP/SP: workload ↔ workload / plan)
* Shift comparison (*Compare Shifts*: plan ↔ reference plan)
* Flights without task rules
* Shift rule violations (shift-class min/max per day)
* Penalty / cost report with surcharges (*Surcharges*, ``SPCosts``)
* Task reports per flight and per shift, multi-flight report
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np

from .shiftplan import DAY_ABBR, class_members, paid_minutes
from .workload import fmt_hm, hm


def _rep(title, columns, rows, notes=""):
    return {"title": title, "columns": columns, "rows": rows, "notes": notes}


def _day(t):
    return int(t["s"] // 1440) % 7


# ── task comparison ────────────────────────────────────────────────────────
def compare_tasks(cur: List[dict], ref: List[dict], by: str = "desc",
                  cur_name="Current", ref_name="Reference") -> dict:
    """Tasks per ``by`` (rule description, qualification, phase…) and day:
    count and hours of the current against the reference tasks, plus the
    tasks that could be matched one to one (same rule, unit, start)."""
    def agg(ts):
        c = defaultdict(lambda: [0] * 7)
        m = defaultdict(lambda: [0.0] * 7)
        for t in ts:
            k = str(t.get(by) or "—")
            c[k][_day(t)] += 1
            m[k][_day(t)] += (t["e"] - t["s"]) / 60
        return c, m
    cc, cm = agg(cur)
    rc, rm = agg(ref)
    rows = []
    for k in sorted(set(cc) | set(rc)):
        a, b = cc.get(k, [0] * 7), rc.get(k, [0] * 7)
        ha, hb = sum(cm.get(k, [0] * 7)), sum(rm.get(k, [0] * 7))
        rows.append([k, sum(a), sum(b), sum(a) - sum(b), round(ha, 1), round(hb, 1), round(ha - hb, 1)]
                    + [a[d] - b[d] for d in range(7)])
    key = lambda t: (t.get("rule"), t.get("unit"), t.get("n"), t["s"])
    rk = Counter(key(t) for t in ref)
    same = 0
    for t in cur:
        k = key(t)
        if rk[k] > 0:
            rk[k] -= 1
            same += 1
    tot = ["Sum", len(cur), len(ref), len(cur) - len(ref),
           round(sum((t["e"] - t["s"]) for t in cur) / 60, 1),
           round(sum((t["e"] - t["s"]) for t in ref) / 60, 1), 0] + [0] * 7
    tot[6] = round(tot[4] - tot[5], 1)
    for d in range(7):
        tot[7 + d] = sum(1 for t in cur if _day(t) == d) - sum(1 for t in ref if _day(t) == d)
    rows.append(tot)
    return _rep(f"Task comparison: {cur_name} vs {ref_name}",
                [by.capitalize(), f"Tasks {cur_name}", f"Tasks {ref_name}", "Δ tasks",
                 f"Hours {cur_name}", f"Hours {ref_name}", "Δ hours"] + [f"Δ {d}" for d in DAY_ABBR],
                rows, f"{same} task(s) identical (same rule, flight and start); "
                      f"{len(cur) - same} only in {cur_name}, {len(ref) - same} only in {ref_name}.")


# ── shift comparison ───────────────────────────────────────────────────────
def compare_shifts(cur: dict, ref: dict) -> dict:
    def cnt(p):
        c = defaultdict(lambda: [0] * 7)
        for s in p["shifts"]:
            c[s["code"]][s["day"]] += 1
        return c
    a, b = cnt(cur), cnt(ref)
    rows = []
    for code in sorted(set(a) | set(b)):
        x, y = a.get(code, [0] * 7), b.get(code, [0] * 7)
        rows.append([code, sum(x), sum(y), sum(x) - sum(y)] + [f"{x[d]}/{y[d]}" if x[d] != y[d] else str(x[d])
                                                             for d in range(7)])
    ph = lambda p: round(sum(paid_minutes(s) for s in p["shifts"]) / 60, 1)
    rows.append(["Sum", len(cur["shifts"]), len(ref["shifts"]), len(cur["shifts"]) - len(ref["shifts"])]
                + [f"{sum(1 for s in cur['shifts'] if s['day'] == d)}/{sum(1 for s in ref['shifts'] if s['day'] == d)}"
                   for d in range(7)])
    rows.append(["Paid hours", ph(cur), ph(ref), round(ph(cur) - ph(ref), 1)] + [""] * 7)
    same = 0
    rc = Counter((s["day"], s["code"]) for s in ref["shifts"])
    for s in cur["shifts"]:
        k = (s["day"], s["code"])
        if rc[k] > 0:
            rc[k] -= 1
            same += 1
    return _rep(f"Shift comparison: {cur['name']} vs {ref['name']}",
                ["Shift type", cur["name"], ref["name"], "Δ"] + [f"{d} (cur/ref)" for d in DAY_ABBR], rows,
                f"{same} shift(s) identical (day and shift type); "
                f"{len(cur['shifts']) - same} new, {len(ref['shifts']) - same} removed.")


# ── flights without task rules ─────────────────────────────────────────────
def flights_without_rules(scn, rt: Optional[str] = None) -> dict:
    from .basedata import group_index
    from .flightops import planning_flights
    from .workload import _flight_units, _rule_matches, _unit_in_week, _yes
    groups = group_index(scn["basedata"])
    rules = [r for r in scn["rules"].get("single", []) if _yes(r.get("active", True))]
    rts = sorted({r.get("rt") for r in rules if r.get("rt")}) if not rt else [rt]
    units = [u for u in _flight_units(planning_flights(scn)) if u["kind"] != "Groundtime" and _unit_in_week(u)]
    rows = []
    for u in units:
        f = u["leg"]
        miss = [x for x in rts if not any(r.get("rt") == x and
                                          any(_rule_matches(r, uu, groups) for uu in (u,))
                                          for r in rules if r.get("phase") != "Groundtime")]
        if miss:
            rows.append([f["date"], f["time"], f["fno"], f["ad"], f.get("ftype", ""), f.get("actype", ""),
                         f.get("routing", ""), f.get("pax", 0), ", ".join(miss)])
    return _rep("Flights Without Task Rules", ["Date", "Time", "Flight", "A/D", "Type", "A/C", "Routing", "Pax",
                                                "No rule for"], rows,
                f"{len(rows)} flight leg(s) get no arrival/departure task for at least one resource type.")


# ── shift rule violations ──────────────────────────────────────────────────
def rule_violations(scn, plan) -> dict:
    model = scn["shift_model"]
    codes = sorted({s["code"] for s in plan["shifts"]})
    members = class_members(model, codes)
    rows = []
    for r in model.get("shift_rules", []):
        if not r.get("active", True) or r.get("rt", "*") not in ("*", "", plan["rt"]):
            continue
        cls = r.get("shift_class")
        mem = set(members.get(cls, []))
        for d in range(7):
            n = sum(1 for s in plan["shifts"] if s["day"] == d and s["code"] in mem)
            mx = int((r.get("max") or [0] * 7)[d] or 0)
            mn = int((r.get("min") or [0] * 7)[d] or 0)
            if mx and n > mx:
                rows.append([DAY_ABBR[d], cls, "max", mx, n, n - mx])
            if mn and n < mn:
                rows.append([DAY_ABBR[d], cls, "min", mn, n, mn - n])
    for s in plan["shifts"]:
        dur = s["e"] - s["s"]
        if dur > 16 * 60:
            rows.append([DAY_ABBR[s["day"]], s["code"], "length", "≤ 16 h", round(dur / 60, 1), ""])
    return _rep("Shift Rule Violations", ["Day", "Shift class", "Rule", "Limit", "Actual", "Violation"], rows,
                "No violations." if not rows else f"{len(rows)} violation(s).")


# ── costs & surcharges ─────────────────────────────────────────────────────
def _surcharge_minutes(s, r) -> int:
    a, b = hm(r.get("from") or "00:00"), hm(r.get("to") or "00:00")
    wd = str(r.get("weekdays", "*") or "*")
    tot = 0
    t0 = s["s"] - s["s"] % 1440
    for day_off in range(-1, 2 + (s["e"] - s["s"]) // 1440):
        base = t0 + day_off * 1440
        d = (base // 1440) % 7
        if wd not in ("*", "") and str(d + 1) not in wd:
            continue
        ws, we = base + a, base + (b if b > a else b + 1440)
        lo, hi = max(ws, s["s"]), min(we, s["e"])
        if hi > lo:
            tot += hi - lo
    if s.get("brk") and not s["brk"].get("paid"):
        br = s["brk"]
        for day_off in range(-1, 3):
            base = t0 + day_off * 1440
            ws, we = base + a, base + (b if b > a else b + 1440)
            lo, hi = max(ws, br["s"]), min(we, br["e"])
            if hi > lo:
                tot -= hi - lo
    return max(0, tot)


def cost_report(scn, plan) -> dict:
    """Paid hours and surcharges per day (*Surcharges* / ``SPCosts``)."""
    model = scn["shift_model"]
    rate = float(model.get("cost_rate", 1) or 1)
    sur = [r for r in model.get("surcharges", []) if r.get("active", True)
           and r.get("rt", "*") in ("*", "", plan["rt"])]
    rows = []
    tot_paid = [0.0] * 7
    per = {r.get("name") or f"S{i}": [0.0] * 7 for i, r in enumerate(sur)}
    for s in plan["shifts"]:
        tot_paid[s["day"]] += paid_minutes(s) / 60
        for i, r in enumerate(sur):
            per[r.get("name") or f"S{i}"][s["day"]] += _surcharge_minutes(s, r) / 60 * float(r.get("pct", 0) or 0) / 100
    rows.append(["Paid hours", round(sum(tot_paid), 1)] + [round(x, 1) for x in tot_paid])
    for k, v in per.items():
        rows.append([f"Surcharge {k} (h-equivalent)", round(sum(v), 1)] + [round(x, 1) for x in v])
    cost = [(tot_paid[d] + sum(v[d] for v in per.values())) * rate for d in range(7)]
    rows.append(["Cost" + (f" (× {rate:g} per hour)" if rate != 1 else " (hour-equivalents)"),
                 round(sum(cost), 1)] + [round(x, 1) for x in cost])
    by_code = defaultdict(lambda: [0, 0.0, 0.0])
    for s in plan["shifts"]:
        b = by_code[s["code"]]
        b[0] += 1
        b[1] += paid_minutes(s) / 60
        b[2] += sum(_surcharge_minutes(s, r) / 60 * float(r.get("pct", 0) or 0) / 100 for r in sur)
    rows.append(["", "", "", "", "", "", "", "", ""])
    rows.append(["Shift type", "Shifts", "Paid h", "Surcharge h", "Cost", "", "", "", ""])
    for code in sorted(by_code):
        n, ph, sh = by_code[code]
        rows.append([code, n, round(ph, 1), round(sh, 1), round((ph + sh) * rate, 1), "", "", "", ""])
    return _rep("Costs and Surcharges", ["Key figure", "Week"] + list(DAY_ABBR), rows,
                f"{len(sur)} surcharge rule(s) for {plan['rt']}. Surcharge = hours in the window × percentage.")


def check_surcharges(rows) -> List[str]:
    out = []
    for r in rows:
        if r.get("from") and r.get("to") and hm(r["from"]) == hm(r["to"]):
            out.append(f"Invalid Surcharge found: Start Time equals End Time ({r.get('name')}).")
    return out


# ── task reports ───────────────────────────────────────────────────────────
def task_report_per_shift(plan) -> dict:
    tix = {t["id"]: t for t in plan["tasks"]}
    rows = []
    for s in sorted(plan["shifts"], key=lambda x: (x["day"], x["s"])):
        ts = sorted((tix[t] for t in s["tasks"] if t in tix), key=lambda t: t["s"])
        work = sum(t["e"] - t["s"] for t in ts)
        pm = paid_minutes(s) or 1
        rows.append([s.get("no"), DAY_ABBR[s["day"]], s["code"], s.get("qual", ""), s.get("kind", "normal"),
                     len(ts), round(work / 60, 2), round(100 * work / pm, 1),
                     " · ".join(f"{fmt_hm(t['s'])} {t.get('label', '')}" for t in ts)[:400]])
    return _rep("Task Report per Shift", ["No", "Day", "Shift", "Qualif", "Kind", "Tasks", "Task h", "Util %", "Tasks"],
                rows)


def task_report_per_flight(scn, rt: str) -> dict:
    wl = scn["workloads"].get(rt) or {}
    tasks = wl.get("tasks") or []
    by = defaultdict(list)
    for t in tasks:
        if t.get("kind") in ("single", "multi"):
            by[(t.get("label") or "", t.get("unit") or "")].append(t)
    rows = []
    for (lbl, unit), ts in sorted(by.items(), key=lambda kv: min(t["s"] for t in kv[1])):
        rows.append([lbl, DAY_ABBR[_day(ts[0])], fmt_hm(min(t["s"] for t in ts)),
                     len(ts), round(sum(t["e"] - t["s"] for t in ts) / 60, 2),
                     ", ".join(sorted({str(t.get("qual")) for t in ts})),
                     " · ".join(f"{t.get('desc', '')} {fmt_hm(t['s'])}-{fmt_hm(t['e'])}" for t in ts)[:400]])
    return _rep(f"Task Report per Flight — {rt}", ["Flight", "Day", "First task", "Tasks", "Hours", "Qualifications",
                                                   "Tasks"], rows, f"{len(rows)} flight(s) / rotation(s) with tasks.")


def multi_flight_report(scn, rt: str) -> dict:
    wl = scn["workloads"].get(rt) or {}
    tasks = [t for t in (wl.get("tasks") or []) if t.get("kind") in ("multi", "mf")]
    by = defaultdict(lambda: [[0, 0.0] for _ in range(7)])
    for t in tasks:
        b = by[t.get("desc") or "—"][_day(t)]
        b[0] += 1
        b[1] += (t["e"] - t["s"]) / 60
    rows = []
    for k, v in sorted(by.items()):
        rows.append([k, "tasks", sum(x[0] for x in v)] + [x[0] for x in v])
        rows.append([k, "hours", round(sum(x[1] for x in v), 1)] + [round(x[1], 1) for x in v])
    return _rep(f"Multi-Flight Report — {rt}", ["Rule", "Figure", "Week"] + list(DAY_ABBR), rows,
                f"{len(tasks)} multi-flight task(s).")
