"""Cyclic roster generation from a weekly shift plan.

Plan Control equivalent: ``optCyclicRosters`` (+ ``optCyclicRosterFairness``):
roster *lines* (one week each) that staff rotate through — line 1 this week,
line 2 next week, … — built by branch-and-price with *days on*, *target
weekly hours*, *min./max. number of lines*, daily and weekly violations, and
a tabu-search / hill-climber fairness pass.

Here one CP-SAT model does both:

* every shift of the plan is worked exactly once per week (per day and shift
  code the number of lines working it equals the plan's count);
* each line works between ``min_days`` and ``max_days`` days and its paid
  hours stay near the target (penalised deviation);
* rest between two consecutive shifts ≥ ``min_rest_h`` — also from the
  Sunday of one line to the Monday of the next, because the roster is cyclic;
* at most ``max_consecutive`` working days in a row (across line borders);
* quality / fairness: penalties for isolated single days off, for changing
  start time a lot between consecutive working days, for backward rotation
  (a later shift followed by an earlier one) and for uneven weekend work.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Callable, Dict, List

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _shift_key(sh) -> tuple:
    from .shiftplan import paid_minutes
    s = sh["s"] % 1440
    return (sh.get("code") or "", s, sh["e"] - sh["s"], paid_minutes(sh))


def build_roster(plan: dict, o: dict, log: Callable[[str], None] = print) -> dict:
    from ortools.sat.python import cp_model
    days_on = int(o.get("days_on", 5) or 5)
    min_days = int(o.get("min_days", max(1, days_on - 1)))
    max_days = int(o.get("max_days", days_on))
    target_h = float(o.get("target_hours", 45) or 45)
    min_rest = int(round(float(o.get("min_rest_h", 11) or 11) * 60))
    max_consec = int(o.get("max_consecutive", 6) or 6)
    tl = float(o.get("time_limit", 60) or 60)

    # demand per (day, shift key)
    need: Dict[int, Counter] = defaultdict(Counter)
    for sh in plan["shifts"]:
        need[int(sh["day"]) % 7][_shift_key(sh)] += 1
    total = sum(sum(c.values()) for c in need.values())
    if not total:
        raise ValueError("The plan has no shifts.")
    peak_day = max(sum(c.values()) for c in need.values())
    n_lines = int(o.get("lines") or 0) or max(peak_day, math.ceil(total / max_days))
    keys = {d: sorted(need[d]) for d in range(7)}

    m = cp_model.CpModel()
    y = {}                                       # (line, day, key) -> bool
    work = {}
    for l in range(n_lines):
        for d in range(7):
            vs = []
            for k in keys[d]:
                v = m.new_bool_var("")
                y[(l, d, k)] = v
                vs.append(v)
            w = m.new_bool_var("")
            if vs:
                m.add(sum(vs) == w)
            else:
                m.add(w == 0)
            work[(l, d)] = w
    for d in range(7):
        for k in keys[d]:
            m.add(sum(y[(l, d, k)] for l in range(n_lines)) == need[d][k])
    pen = []
    hours_dev = []
    all_paid = sum(k[3] * need[d][k] for d in range(7) for k in keys[d])
    target_min = int(min(target_h * 60, all_paid / n_lines))
    for l in range(n_lines):
        nd = sum(work[(l, d)] for d in range(7))
        m.add(nd <= max_days)
        if total >= n_lines * min_days:
            m.add(nd >= min_days)
        paid = sum(y[(l, d, k)] * k[3] for d in range(7) for k in keys[d])
        dev = m.new_int_var(0, 7 * 1440, "")
        m.add(dev >= paid - target_min)
        m.add(dev >= target_min - paid)
        hours_dev.append(dev)

    # global sequence: line l day d → index l*7+d; cyclic over all lines
    N = n_lines * 7

    def at(i):
        i %= N
        return i // 7, i % 7

    n_rest = 0
    for i in range(N):
        l1, d1 = at(i)
        l2, d2 = at(i + 1)
        for k1 in keys[d1]:
            end1 = k1[1] + k1[2]                 # minutes from start of day d1
            bad = [y[(l2, d2, k2)] for k2 in keys[d2] if 1440 + k2[1] - end1 < min_rest]
            if bad:
                m.add(y[(l1, d1, k1)] + sum(bad) <= 1)
                n_rest += 1
    if max_consec < 7 * n_lines:
        for i in range(N):
            m.add(sum(work[at(i + j)] for j in range(max_consec + 1)) <= max_consec)
    # isolated single day off: off today, working yesterday and tomorrow
    singles = []
    for i in range(N):
        s = m.new_bool_var("")
        m.add(s >= work[at(i - 1)] + work[at(i + 1)] - work[at(i)] - 1)
        singles.append(s)
    # start-time changes between consecutive working days + backward rotation
    start = {}
    for l in range(n_lines):
        for d in range(7):
            start[(l, d)] = sum(y[(l, d, k)] * k[1] for k in keys[d]) if keys[d] else 0
    jumps = []
    for i in range(N):
        a1, a2 = at(i), at(i + 1)
        both = m.new_bool_var("")
        m.add_bool_and([work[a1], work[a2]]).only_enforce_if(both)
        m.add_bool_or([work[a1].Not(), work[a2].Not(), both])
        jump = m.new_int_var(0, 1440, "")
        m.add(jump >= start[a2] - start[a1]).only_enforce_if(both)
        m.add(jump >= start[a1] - start[a2]).only_enforce_if(both)
        back = m.new_int_var(0, 1440, "")
        m.add(back >= start[a1] - start[a2] - 60).only_enforce_if(both)
        jumps.append(jump + 2 * back)
    # weekend fairness: spread of weekend days worked across lines
    wk = [work[(l, 5)] + work[(l, 6)] for l in range(n_lines)]
    wmax = m.new_int_var(0, 2, "")
    wmin = m.new_int_var(0, 2, "")
    for e in wk:
        m.add(wmax >= e)
        m.add(wmin <= e)
    m.minimize(sum(hours_dev) + sum(singles) * 300 + sum(jumps) + (wmax - wmin) * 300)
    sv = cp_model.CpSolver()
    sv.parameters.max_time_in_seconds = tl
    sv.parameters.num_workers = 8
    st = sv.solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"No roster found ({sv.status_name(st)}): allow more lines, more "
                           "consecutive days or a shorter minimum rest.")
    lines = []
    for l in range(n_lines):
        row = []
        for d in range(7):
            k = next((k for k in keys[d] if sv.value(y[(l, d, k)])), None)
            row.append(None if k is None else {"code": k[0], "start": k[1], "dur": k[2], "paid": k[3]})
        paid = sum(c["paid"] for c in row if c)
        lines.append({"line": l + 1, "days": row, "paid_h": round(paid / 60, 2),
                      "days_on": sum(1 for c in row if c),
                      "weekend": sum(1 for c in row[5:] if c)})
    res = {"lines": lines, "n_lines": n_lines, "status": sv.status_name(st),
           "shifts": total, "target_hours": target_h, "min_rest_h": min_rest / 60,
           "max_consecutive": max_consec,
           "single_days_off": int(sum(sv.value(s) for s in singles)),
           "avg_hours": round(sum(x["paid_h"] for x in lines) / n_lines, 2),
           "hours_range": [min(x["paid_h"] for x in lines), max(x["paid_h"] for x in lines)],
           "weekend_range": [int(sv.value(wmin)), int(sv.value(wmax))],
           "cycle_weeks": n_lines, "rest_rules": n_rest}
    log(f"Cyclic roster: {n_lines} lines for {total} shifts ({res['status']}), "
        f"{res['avg_hours']} h/week on average, {res['single_days_off']} isolated days off")
    return res
