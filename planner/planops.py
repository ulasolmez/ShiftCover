"""Shift-plan editing — the Plan Control *Edit Shifts*, *Edit Tasks* and
*Planning* menus beyond the optimiser.

Everything here works on a plan dict (see :mod:`planner.shiftplan`).
Shift fields added by these functions:

``kind``      normal | reserve | extra | static | foreign
``locked``    frozen (kept unchanged by replanning and reassignment)
``crew`` / ``crew_lead``   crew handling (*Combine to Crew*, *Set Crew Lead*)
``pre_ot`` / ``post_ot``   overtime minutes before / after the shift
``staff``     staff info imported from a roster

Task fields: ``frozen`` (keeps its shift), ``manual`` (created by hand).
"""
from __future__ import annotations

import copy
import math
import time
from collections import Counter, defaultdict
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np

from .shiftplan import (INTERVAL, N_INT, _fit_in, sx, _number, _shift_cov, assign_tasks,
                        assign_tasks_exact, break_rule_for, class_members, code_for, shift_type_days,
                        demand_curves, kpis, paid_minutes, shift_types)
from .workload import fmt_hm, hm

WEEK = 7 * 1440


def _sid():
    return f"S{int(time.time() * 1e6) % 10**9}"


def _ids(plan, ids):
    if ids is None:
        return {s["id"] for s in plan["shifts"]}
    return set(ids)


def new_shift(plan, day, start_min, dur, qual=None, kind="normal", locked=False, **kw):
    s = {"id": _sid() + str(len(plan["shifts"])), "day": int(day), "s": int(day) * 1440 + int(start_min),
         "e": int(day) * 1440 + int(start_min) + int(dur), "code": code_for(int(start_min) % 1440, int(dur)),
         "qual": qual or plan["rt"], "occ": qual or next(iter(plan.get("demand") or {"ALL": 0})),
         "locked": locked, "tasks": [], "brk": None, "break_rule": "*", "kind": kind}
    s.update(kw)
    plan["shifts"].append(s)
    return s


# ── shift selection operations ─────────────────────────────────────────────
def set_kind(plan, ids, kind):
    ids = _ids(plan, ids)
    for s in plan["shifts"]:
        if s["id"] in ids:
            s["kind"] = kind
    return len(ids)


def freeze_shifts(plan, ids, frozen=True):
    ids = _ids(plan, ids)
    for s in plan["shifts"]:
        if s["id"] in ids:
            s["locked"] = bool(frozen)
    return len(ids)


def drop_tasks_from_shifts(plan, ids=None):
    """Unassign all (not frozen) tasks of the shifts — *DropTasksFromShifts*."""
    ids = _ids(plan, ids)
    tasks = {t["id"]: t for t in plan["tasks"]}
    n = 0
    for s in plan["shifts"]:
        if s["id"] in ids and not s.get("locked"):
            keep = [t for t in s["tasks"] if tasks.get(t, {}).get("frozen")]
            out = [t for t in s["tasks"] if t not in keep]
            plan["unassigned"].extend(out)
            s["tasks"] = keep
            n += len(out)
    return n


def copy_shifts(plan, ids, day_offsets: List[int]):
    ids = _ids(plan, ids)
    src = [s for s in plan["shifts"] if s["id"] in ids]
    n = 0
    for off in day_offsets:
        off = int(off)
        for s in src:
            d = (s["day"] + off) % 7
            delta = (d - s["day"]) * 1440
            g = copy.deepcopy(s)
            g.update(id=_sid() + str(n), day=d, s=s["s"] + delta, e=s["e"] + delta, tasks=[],
                     locked=False, crew=None, crew_lead=False)
            for k in ("brk", "planned_brk"):
                if g.get(k):
                    g[k] = {**g[k], "s": g[k]["s"] + delta, "e": g[k]["e"] + delta}
            plan["shifts"].append(g)
            n += 1
    return n


def change_multiple(plan, ids, d: dict, model) -> int:
    """*Edit Selection* / *Change Multiple Shifts*: start, end, code,
    qualification, break rule and overtime for all selected shifts."""
    ids = _ids(plan, ids)
    tasks = {t["id"]: t for t in plan["tasks"]}
    st_by_code = {t["code"]: t for t in model.get("shift_types", [])}
    n = 0
    for s in plan["shifts"]:
        if s["id"] not in ids:
            continue
        st, en = s["s"] % 1440, None
        if d.get("code") and d["code"] in st_by_code:
            t = st_by_code[d["code"]]
            st = hm(t["start"])
            dur = (hm(t["end"]) - st) % 1440 or 1440
            s["break_rule"] = t.get("break_rule", "*")
        else:
            if d.get("start"):
                st = hm(d["start"])
            dur = s["e"] - s["s"]
            if d.get("end"):
                dur = (hm(d["end"]) - st) % 1440 or 1440
            elif d.get("start"):
                dur = (s["e"] % 1440 - st) % 1440 or 1440
        if d.get("shift_min"):
            st = (st + int(d["shift_min"])) % 1440
        s["s"] = s["day"] * 1440 + st
        s["e"] = s["s"] + dur
        s["code"] = code_for(st, dur)
        for k in ("qual", "break_rule"):
            if d.get(k):
                s[k] = d[k]
        if d.get("qual"):
            s["occ"] = d["qual"]
        for k in ("pre_ot", "post_ot"):
            if d.get(k) not in (None, ""):
                s[k] = int(d[k])
        if s.get("brk") and not (s["s"] <= s["brk"]["s"] and s["brk"]["e"] <= s["e"]):
            s["brk"] = None
        keep = []
        for tid in s["tasks"]:
            t = tasks.get(tid)
            if t and _fit_in(s, t)[0] is not None:
                keep.append(tid)
            else:
                plan["unassigned"].append(tid)
        s["tasks"] = keep
        n += 1
    return n


def set_break(plan, sid, start: Optional[str], end: Optional[str], paid=False, rule="MANUAL"):
    """*Add Break* / *Changing a Break* / *Deleting a Break*."""
    s = next(x for x in plan["shifts"] if x["id"] == sid)
    if not start:
        s["brk"] = None
        return s
    a = hm(start)
    b = hm(end)
    base = s["s"] - s["s"] % 1440
    bs = base + a
    if bs < s["s"]:
        bs += 1440
    be = bs + ((b - a) % 1440 or 1440)
    if not (s["s"] <= bs and be <= s["e"]):
        raise ValueError("The break must lie inside the shift.")
    s["brk"] = {"s": bs, "e": be, "paid": bool(paid), "rule": rule}
    tasks = {t["id"]: t for t in plan["tasks"]}
    keep = []
    for tid in s["tasks"]:
        a2, b2 = _fit_in(s, tasks[tid]) if tid in tasks else (None, None)
        if a2 is not None and (b2 <= bs or a2 >= be):
            keep.append(tid)
        else:
            plan["unassigned"].append(tid)
    s["tasks"] = keep
    return s


def combine_crew(plan, ids, lead: Optional[str] = None):
    ids = [s["id"] for s in plan["shifts"] if s["id"] in set(ids)]
    if len(ids) < 2:
        raise ValueError("Select at least two shifts to combine to a crew.")
    used = {s.get("crew") for s in plan["shifts"] if s.get("crew")}
    n = 1
    while f"C{n}" in used:
        n += 1
    for s in plan["shifts"]:
        if s["id"] in ids:
            s["crew"] = f"C{n}"
            s["crew_lead"] = s["id"] == (lead or ids[0])
    return f"C{n}"


def set_crew_lead(plan, sid):
    s = next(x for x in plan["shifts"] if x["id"] == sid)
    if not s.get("crew"):
        raise ValueError("This shift is not part of a crew.")
    for x in plan["shifts"]:
        if x.get("crew") == s["crew"]:
            x["crew_lead"] = x["id"] == sid


def remove_crew(plan, ids=None):
    ids = _ids(plan, ids)
    for s in plan["shifts"]:
        if s["id"] in ids:
            s.pop("crew", None)
            s.pop("crew_lead", None)


def clear_staff(plan, ids=None):
    ids = _ids(plan, ids)
    for s in plan["shifts"]:
        if s["id"] in ids:
            s.pop("staff", None)


# ── task operations ─────────────────────────────────────────────────────────
def _task_index(plan):
    return {t["id"]: t for t in plan["tasks"]}


def _owner(plan):
    return {tid: s for s in plan["shifts"] for tid in s["tasks"]}


def create_task(plan, d: dict) -> dict:
    day = int(d.get("day", 0))
    a = hm(d["start"])
    b = hm(d["end"])
    s = day * 1440 + a
    e = s + ((b - a) % 1440 or 1440)
    t = {"id": f"M{int(time.time() * 1e6) % 10**9}", "s": s, "e": e,
         "qual": d.get("qual") or plan["rt"], "desc": d.get("desc") or "Manual task",
         "label": d.get("label") or "MAN", "color": d.get("color") or "#0ea5e9",
         "kind": "manual", "manual": True, "phase": "", "loc": d.get("loc") or ""}
    plan["tasks"].append(t)
    plan["unassigned"].append(t["id"])
    return t


def delete_tasks(plan, ids=None):
    ids = set(t["id"] for t in plan["tasks"]) if ids is None else set(ids)
    plan["tasks"] = [t for t in plan["tasks"] if t["id"] not in ids]
    for s in plan["shifts"]:
        s["tasks"] = [t for t in s["tasks"] if t not in ids]
    plan["unassigned"] = [t for t in plan["unassigned"] if t not in ids]
    return len(ids)


def drop_tasks(plan, ids=None):
    """Unassign tasks from their shifts (frozen tasks stay) — *Drop*."""
    tix = _task_index(plan)
    ids = set(tix) if ids is None else set(ids)
    n = 0
    for s in plan["shifts"]:
        if s.get("locked"):
            continue
        out = [t for t in s["tasks"] if t in ids and not tix.get(t, {}).get("frozen")]
        if out:
            s["tasks"] = [t for t in s["tasks"] if t not in out]
            plan["unassigned"].extend(out)
            n += len(out)
    return n


def freeze_tasks(plan, ids=None, frozen=True):
    tix = _task_index(plan)
    owner = _owner(plan)
    ids = set(tix) if ids is None else set(ids)
    n = 0
    for tid in ids:
        if tid in tix and (not frozen or tid in owner):
            tix[tid]["frozen"] = bool(frozen)
            n += 1
    return n


def copy_tasks(plan, ids, day_offsets: List[int]):
    tix = _task_index(plan)
    n = 0
    for off in day_offsets:
        for tid in ids:
            t = tix.get(tid)
            if not t:
                continue
            g = dict(t, id=f"M{int(time.time() * 1e6) % 10**9}{n}", s=t["s"] + int(off) * 1440,
                     e=t["e"] + int(off) * 1440, manual=True, frozen=False)
            if g["s"] >= WEEK:
                g["s"] -= WEEK
                g["e"] -= WEEK
            plan["tasks"].append(g)
            plan["unassigned"].append(g["id"])
            n += 1
    return n


def split_task(plan, tid, at: str):
    """*Split* a task at a clock time into two tasks (same shift if they fit)."""
    tix = _task_index(plan)
    t = tix[tid]
    m = hm(at)
    cut = t["s"] - t["s"] % 1440 + m
    if cut <= t["s"]:
        cut += 1440
    if not (t["s"] < cut < t["e"]):
        raise ValueError(f"{at} is not inside the task ({fmt_hm(t['s'])}–{fmt_hm(t['e'])}).")
    b = dict(t, id=t["id"] + "b", s=cut, parent=t.get("parent") or t["id"], piece=2)
    t["e"] = cut
    t["piece"] = t.get("piece") or 1
    plan["tasks"].append(b)
    owner = _owner(plan).get(tid)
    if owner is not None:
        owner["tasks"].append(b["id"])
    else:
        plan["unassigned"].append(b["id"])
    return b


def join_tasks(plan, ids: List[str]):
    """*Join*: merge adjacent / overlapping tasks of the same qualification."""
    tix = _task_index(plan)
    ts = sorted((tix[i] for i in ids if i in tix), key=lambda t: t["s"])
    if len(ts) < 2:
        raise ValueError("Select at least two tasks to join.")
    if len({t["qual"] for t in ts}) > 1:
        raise ValueError("Only tasks of the same qualification can be joined.")
    for a, b in zip(ts, ts[1:]):
        if b["s"] > a["e"]:
            raise ValueError("Tasks must touch or overlap to be joined.")
    head = ts[0]
    head["e"] = max(t["e"] for t in ts)
    head["label"] = head.get("label") or ""
    delete_tasks(plan, [t["id"] for t in ts[1:]])
    owner = _owner(plan).get(head["id"])
    if owner is not None and _fit_in(owner, head)[0] is None:
        owner["tasks"].remove(head["id"])
        plan["unassigned"].append(head["id"])
    return head


# ── reassignment honouring frozen shifts / tasks ───────────────────────────
def reassign(plan, model, exact=True, time_limit=20, breaks=True, only_unassigned=False):
    """Re-run the task assignment; frozen shifts keep everything, frozen tasks
    keep their shift.  Free time in those shifts is filled afterwards."""
    tix = _task_index(plan)
    hold = [s for s in plan["shifts"]
            if s.get("locked") or any(tix.get(t, {}).get("frozen") for t in s["tasks"])]
    hold_ids = {s["id"] for s in hold}
    held_tasks = {t for s in hold for t in s["tasks"]}
    all_shifts, all_tasks = plan["shifts"], plan["tasks"]
    plan["shifts"] = [s for s in all_shifts if s["id"] not in hold_ids]
    plan["tasks"] = [t for t in all_tasks if t["id"] not in held_tasks]
    plan["unassigned"] = [t for t in plan["unassigned"] if t not in held_tasks]
    try:
        if only_unassigned:
            assign_tasks(plan, model, only_unassigned=True)
        elif exact:
            assign_tasks_exact(plan, model, time_limit, breaks)
        else:
            assign_tasks(plan, model, apply_breaks=breaks)
    finally:
        plan["shifts"] = all_shifts
        plan["tasks"] = all_tasks
    # fill free time of shifts holding frozen tasks (not of frozen shifts)
    if plan["unassigned"]:
        soft = [s for s in hold if not s.get("locked")]
        if soft:
            keep = plan["shifts"]
            plan["shifts"] = soft
            try:
                assign_tasks(plan, model, only_unassigned=True)
            finally:
                plan["shifts"] = keep


# ── consistency check ──────────────────────────────────────────────────────
def check(plan, model, scn=None, ids=None) -> List[dict]:
    """*Check Inconsistencies*: tasks outside working time, overlapping
    tasks, tasks in the break, wrong qualification, missing breaks,
    crews of mixed days."""
    tix = _task_index(plan)
    sel = _ids(plan, ids)
    out = []
    seen = Counter(t for s in plan["shifts"] for t in s["tasks"])
    for s in plan["shifts"]:
        if s["id"] not in sel:
            continue
        lbl = f"{s.get('no', '')} {fmt_hm(s['s'])}-{fmt_hm(s['e'])} d{s['day'] + 1}"
        spans = []
        for tid in s["tasks"]:
            t = tix.get(tid)
            if t is None:
                out.append({"shift": s["id"], "label": lbl, "task": tid, "kind": "missing",
                            "message": "Assigned task no longer exists", "critical": True})
                continue
            a, b = _fit_in(s, t)
            if a is None:
                out.append({"shift": s["id"], "label": lbl, "task": tid, "kind": "outside",
                            "message": f"Task {t.get('label')} {fmt_hm(t['s'])}-{fmt_hm(t['e'])} outside the shift",
                            "critical": True})
                continue
            spans.append((a, b, tid))
            br = s.get("brk")
            if br and br["s"] < b and br["e"] > a:
                out.append({"shift": s["id"], "label": lbl, "task": tid, "kind": "break",
                            "message": f"Task {t.get('label')} overlaps the break", "critical": True})
            if plan.get("split_by_qual") and t["qual"] not in (s.get("occ"), s.get("qual")):
                out.append({"shift": s["id"], "label": lbl, "task": tid, "kind": "qualification",
                            "message": f"Task needs {t['qual']}, shift is {s.get('qual')}", "critical": False})
            if seen[tid] > 1:
                out.append({"shift": s["id"], "label": lbl, "task": tid, "kind": "double",
                            "message": f"Task {t.get('label')} is in {seen[tid]} shifts", "critical": True})
        spans.sort()
        for (a1, b1, t1), (a2, b2, t2) in zip(spans, spans[1:]):
            if a2 < b1:
                out.append({"shift": s["id"], "label": lbl, "task": t2, "kind": "overlap",
                            "message": f"{tix[t1].get('label')} and {tix[t2].get('label')} overlap", "critical": True})
        rule = break_rule_for(model, s["code"], s["e"] - s["s"], s.get("break_rule", "*"))
        if rule and not s.get("brk") and plan.get("mode") == "task" and plan["tasks"]:
            out.append({"shift": s["id"], "label": lbl, "task": None, "kind": "no break",
                        "message": f"Break rule {rule['code']} but no break placed", "critical": False})
    crews = defaultdict(list)
    for s in plan["shifts"]:
        if s.get("crew"):
            crews[s["crew"]].append(s)
    for c, ss in crews.items():
        if len({x["day"] for x in ss}) > 1:
            out.append({"shift": ss[0]["id"], "label": c, "task": None, "kind": "crew",
                        "message": f"Crew {c} has shifts on different days", "critical": False})
        if sum(1 for x in ss if x.get("crew_lead")) != 1:
            out.append({"shift": ss[0]["id"], "label": c, "task": None, "kind": "crew",
                        "message": f"Crew {c} needs exactly one lead shift", "critical": False})
    return out


def resolve(plan, issues: List[dict]) -> int:
    """Drop the tasks behind critical inconsistencies (as Plan Control does:
    *Number of tasks dropped to resolve inconsistencies*)."""
    tix = _task_index(plan)
    n = 0
    for it in issues:
        if not it.get("critical"):
            continue
        tid = it.get("task")
        for s in plan["shifts"]:
            if s["id"] == it["shift"] and tid in s["tasks"]:
                s["tasks"].remove(tid)
                if tid in tix:
                    plan["unassigned"].append(tid)
                n += 1
    return n


# ── reserve / extra shifts ─────────────────────────────────────────────────
def _solve_curve(scn, rt, curve: np.ndarray, time_limit=20, codes=None, circular=True):
    """Cover ``curve`` with the fewest legal shifts of the shift model."""
    model = scn["shift_model"]
    stypes = shift_types(model, rt, codes)
    p = sx.SolverParams()
    p.circular_week = circular
    p.solver_time_limit_sec = int(time_limit)
    p.transition_penalty = 0
    if stypes:
        p.candidate_shift_types = [(t["s"], t["dur"]) for t in stypes]
        p.candidate_shift_days = shift_type_days(stypes)
        p.min_shift_hours = min(t["dur"] for t in stypes) / 60
        p.max_shift_hours = max(t["dur"] for t in stypes) / 60
    res = sx.solve_multi([np.asarray(curve, dtype=int)], ["R"], p)
    out = []
    occ = res.occupations[0]
    for sh, cnt in zip(occ.phase1.shifts, occ.phase1.counts):
        for _ in range(int(cnt)):
            out.append((sh.day, sh.start_interval * INTERVAL, sh.duration_intervals * INTERVAL))
    return out


def create_reserve_shifts(plan, scn, pct: float, day_from=0, day_to=6, qual=None,
                          time_limit=20) -> int:
    """*Create Reserve Shifts*: ``pct`` % of the shifts on duty at every
    minute (rounded half up) is covered with a minimum of legal shifts,
    marked ``R``."""
    base = [s for s in plan["shifts"] if s.get("kind", "normal") not in ("reserve",)]
    cov = _shift_cov(base, minus_breaks=False).astype(float)
    need = np.floor(cov * float(pct) / 100.0 + 0.5).astype(int)
    lo, hi = int(day_from) * 288, (int(day_to) + 1) * 288
    mask = np.zeros(N_INT, dtype=bool)
    mask[lo:hi] = True
    need[~mask] = 0
    if not need.any():
        return 0
    found = _solve_curve(scn, plan["rt"], need, time_limit)
    for d, st, dur in found:
        new_shift(plan, d, st, dur, qual=qual or plan["rt"], kind="reserve")
    return len(found)


def calculate_extra_shifts(plan, reset=True) -> int:
    """*Calculate Extra Shifts*: shifts the workload does not need — removing
    them keeps coverage ≥ demand everywhere.  Most over-covered first."""
    dem = sum((np.asarray(v, dtype=int) for v in plan.get("demand", {}).values()),
              np.zeros(N_INT, dtype=int))
    if reset:
        for s in plan["shifts"]:
            if s.get("kind") == "extra":
                s["kind"] = "normal"
    cand = [s for s in plan["shifts"] if s.get("kind", "normal") == "normal" and not s["tasks"]
            and not s.get("locked")]
    act = [s for s in plan["shifts"] if s.get("kind", "normal") not in ("extra",)]
    cov = _shift_cov(act)
    slack = cov - dem

    def own(s):
        return _shift_cov([s])
    scored = []
    for s in cand:
        c = own(s)
        m = c > 0
        scored.append((-(slack[m].min() if m.any() else 0), s, c))
    scored.sort(key=lambda x: x[0])
    n = 0
    for _, s, c in scored:
        m = c > 0
        if m.any() and (slack[m] - c[m]).min() >= 0:
            s["kind"] = "extra"
            slack = slack - c
            n += 1
    return n


# ── static shifts ──────────────────────────────────────────────────────────
def static_shift_rows(scn, rt):
    rows = scn["shift_model"].get("static_shifts") or []
    return [r for r in rows if r.get("active", True) and r.get("rt", "*") in ("*", "", rt)]


def build_static_shifts(scn, rt, plan_like=None) -> List[dict]:
    """Shifts of the *Static Shift Definition* for one resource type."""
    import datetime as dt
    model = scn["shift_model"]
    st_by_code = {t["code"]: t for t in model.get("shift_types", [])}
    ws = dt.date.fromisoformat(scn["week_start"])
    out = []
    for r in static_shift_rows(scn, rt):
        if r.get("code") and r["code"] in st_by_code:
            t = st_by_code[r["code"]]
            st, en = hm(t["start"]), hm(t["end"])
            brule = t.get("break_rule", "*")
        else:
            st, en = hm(r.get("start") or "08:00"), hm(r.get("end") or "16:00")
            brule = r.get("break_rule", "*") or "*"
        dur = (en - st) % 1440 or 1440
        wd = str(r.get("weekdays", "*") or "*")
        for d in range(7):
            date = (ws + dt.timedelta(days=d)).isoformat()
            if wd not in ("*", "") and str(d + 1) not in wd:
                continue
            if r.get("date_from") and date < str(r["date_from"]):
                continue
            if r.get("date_to") and date > str(r["date_to"]):
                continue
            for _ in range(int(r.get("count", 1) or 1)):
                out.append({"id": _sid() + str(len(out)), "day": d, "s": d * 1440 + st,
                            "e": d * 1440 + st + dur, "code": code_for(st, dur),
                            "qual": r.get("qual") or rt, "occ": r.get("qual") or "ALL",
                            "locked": True, "tasks": [], "brk": None, "break_rule": brule,
                            "kind": "static", "static_rule": r.get("desc", ""),
                            "task_rule": r.get("task_rule", "")})
    return out


def apply_static_shifts(plan, scn) -> Dict[str, int]:
    """*Apply Static Shifts*: replace the plan's static shifts with the
    definition; static shifts referencing a static task rule take the
    unassigned tasks of that rule."""
    old = [s for s in plan["shifts"] if s.get("kind") == "static"]
    for s in old:
        plan["unassigned"].extend(s["tasks"])
    plan["shifts"] = [s for s in plan["shifts"] if s.get("kind") != "static"]
    new = build_static_shifts(scn, plan["rt"])
    plan["shifts"].extend(new)
    tix = _task_index(plan)
    took = 0
    un = set(plan["unassigned"])
    for s in new:
        if not s.get("task_rule"):
            continue
        busy = []
        for tid in sorted(un, key=lambda x: tix[x]["s"] if x in tix else 0):
            t = tix.get(tid)
            if not t or t.get("desc") != s["task_rule"]:
                continue
            a, b = _fit_in(s, t)
            if a is None or any(a < y and b > x for x, y in busy):
                continue
            s["tasks"].append(tid)
            busy.append((a, b))
            un.discard(tid)
            took += 1
    plan["unassigned"] = [t for t in plan["unassigned"] if t in un]
    return {"removed": len(old), "created": len(new), "tasks": took}


# ── previous shift plan / foreign shifts ───────────────────────────────────
def previous_shifts(prev_plan: dict, circular=False) -> List[dict]:
    """Shifts of the previous week's plan that run past its last midnight —
    they cover the first hours of this week (*Previous Shift Plan*), shown
    as frozen *foreign* shifts."""
    out = []
    for s in prev_plan.get("shifts", []):
        if s["e"] > WEEK:
            g = {k: v for k, v in s.items() if k not in ("tasks", "brk", "planned_brk")}
            g.update(id="F" + str(s.get("id")), s=s["s"] - WEEK, e=s["e"] - WEEK, day=0,
                     tasks=[], brk=None, locked=True, kind="foreign")
            b = s.get("brk")
            if b and b["e"] > WEEK:
                g["brk"] = {**b, "s": b["s"] - WEEK, "e": b["e"] - WEEK}
            out.append(g)
    return out


def load_previous(plan, prev_plan) -> int:
    if prev_plan.get("rt") != plan.get("rt"):
        raise ValueError("Cannot load previous shift plan for a different resource type!")
    plan["shifts"] = [s for s in plan["shifts"] if s.get("kind") != "foreign"]
    fs = previous_shifts(prev_plan)
    plan["shifts"].extend(fs)
    plan["previous_plan"] = prev_plan.get("name")
    return len(fs)


def unload_previous(plan) -> int:
    n = sum(1 for s in plan["shifts"] if s.get("kind") == "foreign")
    plan["shifts"] = [s for s in plan["shifts"] if s.get("kind") != "foreign"]
    plan.pop("previous_plan", None)
    return n


# ── conversions ────────────────────────────────────────────────────────────
def to_curve_based(plan):
    for s in plan["shifts"]:
        s["tasks"] = []
    plan["mode"] = "curve"
    plan["unassigned"] = []
    plan["tasks"] = []


def to_task_based(plan, scn, time_limit=20):
    from .shiftplan import _task_snapshot
    wl = scn["workloads"].get(plan["rt"]) or {}
    if not wl.get("tasks"):
        raise ValueError(f"No task-based workload for {plan['rt']}: calculate the workload from task rules first.")
    plan["tasks"] = _task_snapshot(wl["tasks"])
    plan["unassigned"] = [t["id"] for t in plan["tasks"]]
    plan["mode"] = "task"
    for s in plan["shifts"]:
        s["tasks"] = []
    reassign(plan, scn["shift_model"], exact=True, time_limit=time_limit)


def import_workload(plan, scn):
    """*Current Workload* / batch *ImportWorkloadOfCurrentResourceType*:
    replace the plan's demand (and tasks) with the scenario's current
    workload, keeping the shifts."""
    from .shiftplan import _task_snapshot
    wl = scn["workloads"].get(plan["rt"])
    if not wl:
        raise ValueError(f"No workload for {plan['rt']}.")
    plan["demand"] = {k: np.asarray(v, dtype=int).tolist()
                      for k, v in demand_curves(wl, plan.get("split_by_qual")).items()}
    if plan.get("mode") == "task" and wl.get("tasks"):
        old = {t["id"] for t in plan["tasks"]}
        plan["tasks"] = _task_snapshot(wl["tasks"])
        new = {t["id"] for t in plan["tasks"]}
        for s in plan["shifts"]:
            s["tasks"] = [t for t in s["tasks"] if t in new]
        on = {t for s in plan["shifts"] for t in s["tasks"]}
        plan["unassigned"] = [t for t in new if t not in on]
        return {"kept": len(old & new), "new": len(new - old), "gone": len(old - new)}
    return {"kept": 0, "new": 0, "gone": 0}


def build_shift_class(scn, plan, name: str, codes: Optional[List[str]] = None) -> dict:
    """*Build Shift Class from Shift Plan*."""
    codes = sorted(set(codes or [s["code"] for s in plan["shifts"]]))
    classes = scn["shift_model"].setdefault("shift_classes", [])
    classes[:] = [c for c in classes if c["code"] != name]
    c = {"code": name, "auto": "", "members": codes}
    classes.append(c)
    return c


# ── roster import ──────────────────────────────────────────────────────────
def import_roster(plan, rows: List[dict], replace=False) -> int:
    """*Import → Add to Shift Plan / New Shift Plan* from a roster table with
    columns day (0-6 or date or weekday name), start, end and optional
    code, qualification, staff, break start / end."""
    import datetime as dt
    names = {n.lower(): i for i, n in enumerate(["mo", "tu", "we", "th", "fr", "sa", "su"])}
    if replace:
        plan["unassigned"].extend(t for s in plan["shifts"] for t in s["tasks"])
        plan["shifts"] = []
    n = 0
    for r in rows:
        low = {str(k).strip().lower(): v for k, v in r.items()}
        dv = str(low.get("day", low.get("weekday", low.get("date", ""))) or "").strip()
        if not dv:
            continue
        if dv.isdigit() and len(dv) <= 1:
            day = int(dv)
        elif dv[:2].lower() in names:
            day = names[dv[:2].lower()]
        else:
            try:
                day = dt.date.fromisoformat(dv[:10]).weekday()
            except ValueError:
                continue
        st = low.get("start") or low.get("from")
        en = low.get("end") or low.get("to")
        if not st or not en:
            code = str(low.get("code", ""))
            if "-" in code and len(code) == 9:
                st, en = code[:2] + ":" + code[2:4], code[5:7] + ":" + code[7:9]
            else:
                continue
        a = hm(str(st))
        dur = (hm(str(en)) - a) % 1440 or 1440
        s = new_shift(plan, day, a, dur, qual=low.get("qualification") or low.get("qual") or None,
                      kind="normal", staff=low.get("staff") or low.get("name") or None)
        if low.get("break start") and low.get("break end"):
            try:
                set_break(plan, s["id"], str(low["break start"]), str(low["break end"]))
            except ValueError:
                pass
        n += 1
    return n


def finish(plan, scn):
    st = {t["id"]: t["s"] for t in plan["tasks"]}
    plan["unassigned"] = sorted({t for t in plan["unassigned"] if t in st}, key=lambda t: st[t])
    _number(plan["shifts"])
    plan["kpi"] = kpis(plan, scn)
    return plan
