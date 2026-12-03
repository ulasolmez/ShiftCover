"""Shift planning: Simplex (CP-SAT) sizing + task assignment + KPIs.

Plan Control's wizard has *curve based* and *task based* plans.  Here both
start the same way — Simplex finds the cheapest set of shifts (from your shift
types, or an auto-generated grid) that covers the workload curve under your
station rules — and a task-based plan then assigns every task to one shift
row (one person), places breaks, and reports what could not be assigned.
"""
from __future__ import annotations

import bisect
import datetime as dt
import math
import os
import sys
import time
from collections import defaultdict
from typing import Callable, Dict, List, Optional

import numpy as np

from .workload import INTERVAL, N_INT, WEEK_MIN, curve, fmt_hm, hm

try:
    import solver as sx
except ImportError:                                   # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import solver as sx

QUALITY_SECONDS = {"fast": 30, "regular": 90, "high": 240, "optimal": 600}
DAY_ABBR = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]


# ── shift model helpers ─────────────────────────────────────────────────────
def shift_types(model: dict, rt: Optional[str] = None, codes=None) -> List[dict]:
    out = []
    for st in model.get("shift_types", []):
        if not st.get("active", True):
            continue
        if rt and st.get("rt", "*") not in ("*", "", rt):
            continue
        if codes and st["code"] not in codes:
            continue
        s, e = hm(st["start"]), hm(st["end"])
        dur = (e - s) % 1440 or 1440
        out.append({**st, "s": s, "dur": dur})
    return out


def shift_type_days(stypes: List[dict]):
    """Weekdays per shift shape from the shift types' ``days`` field ('' = every day;
    digits 1-7, 1 = Monday).  None when no type is limited to some weekdays."""
    out = {}
    limited = False
    for t in stypes:
        key = (t["s"] // 5 % 288, max(1, t["dur"] // 5))
        ds = str(t.get("days") or "").strip()
        days = {int(c) - 1 for c in ds if c in "1234567"} if ds else set(range(7))
        limited = limited or (ds != "" and len(days) < 7)
        out[key] = out.get(key, set()) | days
    return out if limited else None


def code_for(s_min: int, dur: int) -> str:
    e = (s_min + dur) % 1440
    return f"{s_min // 60 % 24:02d}{s_min % 60:02d}-{e // 60:02d}{e % 60:02d}"


def class_members(model: dict, codes: List[str]) -> Dict[str, List[str]]:
    out = {}
    for c in model.get("shift_classes", []):
        mem = set(c.get("members") or [])
        auto = (c.get("auto") or "").strip()
        if auto and "-" in auto:
            a, b = (hm(x) for x in auto.split("-"))
            for code in codes:
                st = hm(code[:4])
                inside = a <= st <= b if a <= b else (st >= a or st <= b)
                if inside:
                    mem.add(code)
        out[c["code"]] = sorted(mem)
    return out


def break_rule_for(model: dict, code: str, dur: int, st_rule: str = "*"):
    rules = model.get("break_rules", [])
    if not st_rule or st_rule == "*":
        return None
    if st_rule.upper() == "AUTO":
        fit = [r for r in rules if dur >= int(r.get("min_len", 0) or 0)]
        return max(fit, key=lambda r: int(r.get("min_len", 0) or 0)) if fit else None
    for r in rules:
        if r["code"] == st_rule:
            return r if dur >= int(r.get("min_len", 0) or 0) else None
    return None


def paid_minutes(sh: dict) -> int:
    d = sh["e"] - sh["s"]
    b = sh.get("brk")
    if b and not b.get("paid"):
        d -= b["e"] - b["s"]
    return d


# ── demand ──────────────────────────────────────────────────────────────────
def demand_curves(wl: dict, split_by_qual: bool) -> Dict[str, np.ndarray]:
    if wl.get("tasks"):
        if split_by_qual:
            return {k: v for k, v in curve(wl["tasks"], "qual").items()}
        return {"ALL": curve(wl["tasks"])}
    cv = wl.get("curves") or {}
    if split_by_qual or len(cv) == 1:
        return {k: np.asarray(v, dtype=int) for k, v in cv.items()}
    return {"ALL": sum(np.asarray(v, dtype=int) for v in cv.values())}


# ── main entry ──────────────────────────────────────────────────────────────
def create_plan(scn: dict, o: dict, log: Callable[[str], None] = print) -> dict:
    rt = o["rt"]
    wl = scn["workloads"].get(rt)
    if not wl:
        raise ValueError(f"No workload for resource type {rt}. Run the workload calculation first.")
    model = scn["shift_model"]
    split = bool(o.get("split_by_qual")) and bool(wl.get("tasks"))
    demands = demand_curves(wl, split)
    crules = [r for r in (scn.get("rules", {}).get("curve") or []) if r.get("active")]
    if crules and o.get("curve_rules", True):
        from .curverules import apply_curve_rules
        before = sum(float(v.sum()) for v in demands.values())
        demands = {k: apply_curve_rules(v, crules, rt, None if k == "ALL" else k).astype(int)
                   for k, v in demands.items()}
        after = sum(float(v.sum()) for v in demands.values())
        log(f"Curve rules: {len(crules)} active, demand {before / 12:.0f} h → {after / 12:.0f} h")
    names = list(demands)
    t0 = time.time()

    # --- locked shifts kept from an existing plan (replan) -------------
    kept = []
    if o.get("replan_from"):
        base = next((p for p in scn["plans"] if p["id"] == o["replan_from"]), None)
        if base:
            kept = [dict(s, tasks=[]) for s in base["shifts"] if s.get("locked")]
            for s in kept:
                occ = s.get("qual") if split else "ALL"
                if occ in demands:
                    demands[occ] = np.maximum(demands[occ] - _shift_cov([s]), 0)
            log(f"Replan: keeping {len(kept)} locked shift(s) from {base['name']}")
    # --- static shifts and foreign shifts of the previous plan ---------
    from . import planops
    extra_kept = []
    if o.get("static_shifts", True) and scn.get("week_start") and planops.static_shift_rows(scn, rt):
        kept = [k for k in kept if k.get("kind") != "static"]
        extra_kept += planops.build_static_shifts(scn, rt)
    if o.get("previous_plan"):
        prev = next((x for x in scn["plans"] if x["id"] == o["previous_plan"]), None)
        if prev:
            kept = [k for k in kept if k.get("kind") != "foreign"]
            extra_kept += planops.previous_shifts(prev)
    for sh in extra_kept:
        occ = sh.get("qual") if split else "ALL"
        if occ in demands:
            demands[occ] = np.maximum(demands[occ] - _shift_cov([dict(sh, s=max(0, sh["s"]))]), 0)
    if extra_kept:
        n_st = sum(1 for k in extra_kept if k.get("kind") == "static")
        log(f"Fixed shifts: {n_st} static, {len(extra_kept) - n_st} from the previous plan")
        kept = kept + extra_kept

    # --- solver parameters ---------------------------------------------
    p = sx.SolverParams()
    p.circular_week = bool(o.get("circular", True))
    p.solver_time_limit_sec = int(o.get("time_limit") or QUALITY_SECONDS.get(o.get("quality", "regular"), 60))
    p.transition_penalty = int(o.get("transition_penalty", 50) or 0)
    p.max_unique_shifts = int(o.get("max_unique", 0) or 0)
    b = o.get("buffers") or {}
    p.prep_lead_min = int(b.get("prep", 0) or 0)
    p.exit_lag_min = int(b.get("exit", 0) or 0)
    p.handover_overlap_min = int(b.get("handover", 0) or 0)
    for key, attr in (("entries", "max_entries_per_day"), ("exits", "max_exits_per_day"),
                      ("max_hc", "max_headcount_per_day")):
        v = o.get(key)
        if v and any(int(x or 0) > 0 for x in v):
            setattr(p, attr, [int(x or 0) for x in v])

    if o.get("shift_source", "types") == "auto":
        a = o.get("auto") or {}
        p.min_shift_hours = float(a.get("min_h", 6))
        p.max_shift_hours = float(a.get("max_h", 12))
        p.shift_start_granularity_min = int(a.get("start_step", 30))
        p.shift_duration_step_min = int(a.get("dur_step", 30))
        stypes = None
    else:
        stypes = shift_types(model, rt, o.get("codes") or None)
        if not stypes:
            raise ValueError("No active shift types selected for this resource type.")
        p.candidate_shift_types = [(t["s"], t["dur"]) for t in stypes]
        p.candidate_shift_days = shift_type_days(stypes)
        p.min_shift_hours = min(t["dur"] for t in stypes) / 60
        p.max_shift_hours = max(t["dur"] for t in stypes) / 60

    if o.get("use_penalties"):
        pen = model.get("penalties", {})
        ph = pen.get("per_hour") or [0] * 24
        # penalty per hour → per 5-min interval, in worker-interval units
        p.interval_cost = [float(ph[(i * 5) // 60]) / 12.0 for i in range(288)]
        p.fixed_shift_cost = float(pen.get("fixed", 0) or 0)

    # shift-class rules → class_limits
    codes_all = [t["code"] for t in stypes] if stypes else sx.list_possible_shift_codes(p)
    members = class_members(model, codes_all)
    limits = []
    for r in model.get("shift_rules", []):
        if not r.get("active", True) or r.get("rt", "*") not in ("*", "", rt):
            continue
        codes = members.get(r.get("shift_class"), [])
        if codes:
            limits.append({"codes": codes, "max": [int(x or 0) for x in r.get("max", [0] * 7)],
                           "min": [int(x or 0) for x in r.get("min", [0] * 7)]})
    if limits:
        p.class_limits = limits
    from .restrictions import build_specs
    specs = build_specs(model, rt, code_for) if o.get("restrictions", True) else []
    if specs:
        p.restrictions = specs
        log(f"Shift restrictions / head-count rules: {len(specs)}")

    log(f"Simplex: {rt}, {len(names)} curve(s): {', '.join(names)}; "
        f"{'shift types: ' + str(len(stypes)) if stypes else 'auto-generated shifts'}; "
        f"time limit {p.solver_time_limit_sec}s")
    if o.get("task_windows", True) and wl.get("tasks"):
        p.task_windows = [task_windows([t for t in wl["tasks"]
                                        if not split or t["qual"] == n]) for n in names]
        p.task_spans = [[(t["s"] // INTERVAL, -(-t["e"] // INTERVAL)) for t in wl["tasks"]
                         if not split or t["qual"] == n] for n in names]
        if kept:
            p.task_windows = None          # locked shifts already hold part of the work
            p.task_spans = None
        if stypes and o.get("apply_breaks", True):
            sbk = {}
            for t in stypes:
                r = break_rule_for(model, t["code"], t["dur"], t.get("break_rule", "*"))
                if r:
                    sbk[(t["s"] // 5, t["dur"] // 5)] = (int(r.get("after_start", 0) or 0) // 5,
                                                       int(r.get("before_end", 0) or 0) // 5,
                                                       -(-int(r.get("duration", 30)) // 5))
            p.shift_breaks = sbk or None
            p.model_breaks = bool(sbk) and o.get("model_breaks", True)
            p.break_step_min = int(o.get("break_step", 15))
    ref = next((x for x in scn.get("plans", []) if x["id"] == o.get("reference_plan")), None)
    if ref:
        rc = defaultdict(int)
        for sh in ref["shifts"]:
            if sh.get("kind", "normal") in ("normal", "extra", "reserve"):
                rc[(sh["day"], (sh["s"] % 1440) // INTERVAL, (sh["e"] - sh["s"]) // INTERVAL)] += 1
        p.previous_counts = dict(rc)
        p.previous_bonus = float(o.get("stability_hours", 2) or 0) * 12
        if not p.hint and len(names) == 1:
            p.hint = [dict(rc)]
        log(f"Reference plan {ref['name']}: {sum(rc.values())} shifts, stability bonus "
            f"{o.get('stability_hours', 2)} h per repeated shift")
    st_by_code = {t["code"]: t for t in (stypes or [])}
    base_demand = {k: np.asarray(v, dtype=int).copy() for k, v in demands.items()}

    def _hint_from(res):
        return [{(sh.day, sh.start_interval, sh.duration_intervals): int(c)
                 for sh, c in zip(occ.phase1.shifts, occ.phase1.counts) if c}
                for occ in res.occupations]

    def solve_and_build(dem):
        res = sx.solve_multi([np.asarray(dem[n], dtype=int) for n in names], names, p, callback=log)
        if res.combined_phase1.status in ("OPTIMAL", "FEASIBLE") and o.get("warm_start"):
            p.hint = _hint_from(res)
        status = res.combined_phase1.status
        if status not in ("OPTIMAL", "FEASIBLE"):
            raise RuntimeError(f"Solver status {status}: the rules cannot all be met. "
                               "Relax entry/exit or headcount limits, or add shift types.")
        out = [dict(k, tasks=[], brk=None) for k in kept]
        for occ in res.occupations:
            planned = occ.phase1.breaks or {}
            for sh, cnt in zip(occ.phase1.shifts, occ.phase1.counts):
                brks = []
                for g, bl, n in planned.get(sh.idx, []):
                    brks += [(g * INTERVAL, bl * INTERVAL)] * n
                for j in range(int(cnt)):
                    st = st_by_code.get(sh.shift_code, {})
                    rule = break_rule_for(model, sh.shift_code, sh.duration_intervals * INTERVAL,
                                          st.get("break_rule", "*"))
                    pb = None
                    if j < len(brks) and rule:
                        pb = {"s": brks[j][0], "e": brks[j][0] + brks[j][1],
                              "paid": bool(rule.get("paid")), "rule": rule["code"]}
                    out.append({"day": sh.day, "s": sh.global_start * INTERVAL,
                                "e": sh.global_end * INTERVAL, "code": sh.shift_code,
                                "qual": occ.name if split else (o.get("qual") or rt),
                                "occ": occ.name, "locked": False, "tasks": [], "brk": pb,
                                "planned_brk": pb,
                                "break_rule": st.get("break_rule", o.get("break_rule", "*")),
                                "fulltime": st.get("fulltime", True)})
        _number(out)
        return out, status

    if o.get("warm_start") and (p.task_windows is not None or p.model_breaks):
        # quick plain-curve solve first: a warm start for the full model
        import copy as _copy
        q = _copy.copy(p)
        q.task_windows = q.task_spans = None
        q.model_breaks = False
        q.solver_time_limit_sec = max(5, p.solver_time_limit_sec // 4)
        r0 = sx.solve_multi([np.asarray(demands[n], dtype=int) for n in names], names, q)
        if r0.combined_phase1.status in ("OPTIMAL", "FEASIBLE"):
            p.hint = _hint_from(r0)
            log(f"Warm start: plain curve plan {r0.combined_phase1.total_worker_intervals / 12:.0f} worker-hours")
    shifts, status = solve_and_build(demands)
    # Hall cuts: add the time ranges the plan cannot staff task by task and
    # re-solve, until every range has enough people on duty across it.
    if p.task_windows is not None and o.get("mode", "task") == "task":
        tasks_by_occ = {n: [t for t in wl["tasks"] if not split or t["qual"] == n] for n in names}
        for r in range(int(o.get("cut_rounds", 2) or 0)):
            added = 0
            for oi, n in enumerate(names):
                occ_shifts = [sh for sh in shifts if sh.get("occ") == n or not split]
                cuts = hall_deficits(tasks_by_occ[n], occ_shifts,
                                     limit=int(o.get("cuts_per_round", 3000)))
                have = set((a, b) for a, b, _ in p.task_windows[oi])
                new = [c for c in cuts if (c[0], c[1]) not in have]
                p.task_windows[oi] = list(p.task_windows[oi]) + new
                added += len(new)
            if not added:
                log(f"Hall check: every time range can be staffed task by task")
                break
            log(f"Hall cuts round {r + 1}: +{added} time ranges that were short of people")
            shifts, status = solve_and_build(demands)
    plan = {
        "id": o.get("id") or f"P{int(time.time() * 1000) % 10**9}",
        "name": o.get("name") or f"{rt} plan",
        "rt": rt, "mode": o.get("mode", "task"), "split_by_qual": split,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "options": o, "status": status, "solve_sec": 0,
        "shifts": shifts, "tasks": _task_snapshot(wl.get("tasks") or []),
        "demand": {k: np.asarray(v, dtype=int).tolist() for k, v in demand_curves(wl, split).items()},
        "unassigned": [],
        "buffers": {"prep": p.prep_lead_min, "exit": p.exit_lag_min, "handover": p.handover_overlap_min},
    }
    if plan["mode"] == "task" and plan["tasks"]:
        brk = o.get("apply_breaks", True)
        tl = int(o.get("assign_time_limit", 30))
        akw = assignment_options(scn, rt, o)
        plan["assign_rules"] = {"max_qprofile": akw["max_q"], "travel": akw["travel"] is not None}
        assign_tasks_exact(plan, model, tl, brk, log, **akw)
        tasks = {t["id"]: t for t in plan["tasks"]}
        # Refine: feed tasks that did not fit back into the demand and
        # re-solve the whole plan, so Simplex can reshape shifts around them.
        best = (len(plan["unassigned"]), _paid(plan["shifts"]), plan["shifts"], plan["unassigned"])
        extra = {k: np.zeros(N_INT, dtype=int) for k in names}
        for r in range(int(o.get("refine_rounds", 0) or 0)):
            if not best[0]:
                break
            left = [tasks[t] for t in best[3]]
            for occ_name, cv in (curve(left, "qual").items() if split else [("ALL", curve(left))]):
                if occ_name in extra:
                    extra[occ_name] += cv
            dem2 = {k: np.maximum(base_demand[k] + extra[k], 0) for k in names}
            log(f"Refine round {r + 1}: +{sum(v.sum() for v in extra.values()) / 12:.0f} h demand "
                f"for {best[0]} task(s) that did not fit")
            plan["shifts"], plan["status"] = solve_and_build(dem2)
            assign_tasks_exact(plan, model, tl, brk, log, **akw)
            cand = (len(plan["unassigned"]), _paid(plan["shifts"]), plan["shifts"], plan["unassigned"])
            if cand[:2] < best[:2]:
                best = cand
        plan["shifts"], plan["unassigned"] = best[2], best[3]
        if o.get("split_tasks", True) and plan["unassigned"]:
            split_unassigned(plan, int(o.get("split_min", 45)), log=log)
        for _ in range(int(o.get("close_gaps", 0) or 0)):
            if not plan["unassigned"] or not close_gaps(plan, scn, o, log):
                break
            _number(plan["shifts"])
            assign_tasks_exact(plan, model, tl, brk, log, **akw)
        if o.get("post_opt"):
            from .postopt import post_optimise
            post_optimise(plan, scn, o, log, akw)
    else:
        place_breaks_idle(plan, model)
    plan["solve_sec"] = round(time.time() - t0, 1)
    plan["kpi"] = kpis(plan, scn)
    log(f"Plan ready in {plan['solve_sec']}s: {len(plan['shifts'])} shifts, "
        f"{plan['kpi']['paid_hours']} paid h, under {plan['kpi']['under_pct']}%, "
        f"over {plan['kpi']['over_pct']}%, unassigned {plan['kpi']['unassigned']}")
    return plan


def assignment_options(scn: dict, rt: str, o: dict) -> dict:
    """Qualification-profile and travel-time rules for task assignment."""
    travel = None
    if o.get("travel"):
        from .travel import TravelTimes
        tt = TravelTimes((scn.get("basedata") or {}).get("network"), rt,
                         fixed_min=float(o.get("travel_fixed", 0) or 0))
        travel = tt if tt.ok else None
    return {"max_q": int(o.get("max_qprofile", 0) or 0), "travel": travel}


def hall_deficits(tasks, shifts, limit: int = 3000) -> List[tuple]:
    """Time ranges [a, b) (5-min intervals) where fewer people are on duty
    for the whole range (break outside it) than there are tasks containing
    it.  Returns (a, b, tasks) for the most violated ranges."""
    if not tasks or not shifts:
        return []
    ts = np.array([t["s"] // INTERVAL for t in tasks])
    te = np.array([-(-t["e"] // INTERVAL) for t in tasks])
    S, E, BS, BE = [], [], [], []
    for sh in shifts:
        a, b = sh["s"] // INTERVAL, sh["e"] // INTERVAL
        br = sh.get("brk") or sh.get("planned_brk")
        bs, be = (br["s"] // INTERVAL, -(-br["e"] // INTERVAL)) if br else (10**9, 10**9)
        for k in (-N_INT, 0, N_INT):
            S.append(a + k); E.append(b + k)
            BS.append(bs + k if br else 10**9); BE.append(be + k if br else 10**9)
    S, E, BS, BE = (np.array(v) for v in (S, E, BS, BE))
    out = []
    for a in np.unique(ts):
        m = (ts <= a) & (te > a)
        if not m.any():
            continue
        tend = np.sort(te[m])
        sm = (S <= a) & (E > a)
        reach = E[sm].copy()
        bs, be = BS[sm], BE[sm]
        after = bs > a                      # break later: usable until it starts
        reach[after] = np.minimum(reach[after], bs[after])
        during = (bs <= a) & (be > a)       # on break at a: cannot start the range
        reach[during] = a
        reach = np.sort(reach)
        betas = np.unique(tend)
        need = len(tend) - np.searchsorted(tend, betas, side="left")
        have = len(reach) - np.searchsorted(reach, betas, side="left")
        d = need - have
        for b, n, dd in zip(betas[d > 0], need[d > 0], d[d > 0]):
            out.append((int(a), int(b), int(n), int(dd)))
    out.sort(key=lambda x: -x[3])
    return [(a, b, n) for a, b, n, _ in out[:limit]]


def task_windows(tasks) -> List[tuple]:
    """Distinct task windows (5-min intervals) with the number of tasks that
    contain each window — those tasks need that many different people whose
    shifts span the window."""
    if not tasks:
        return []
    S = np.array([t["s"] // INTERVAL for t in tasks])
    E = np.array([-(-t["e"] // INTERVAL) for t in tasks])
    wins = sorted(set(zip(S.tolist(), E.tolist())))
    out = []
    for a, b in wins:
        c = int(np.count_nonzero((S <= a) & (E >= b)))
        out.append((a, b, c))
    # drop windows implied by a tighter one with the same or higher count
    out.sort(key=lambda w: (w[0], -w[1]))
    return out


def _paid(shifts):
    return sum(paid_minutes(s) for s in shifts)


def empty_plan(scn: dict, rt: str, name: str) -> dict:
    wl = scn["workloads"].get(rt) or {}
    plan = {"id": f"P{int(time.time() * 1000) % 10**9}", "name": name, "rt": rt,
            "mode": "task" if wl.get("tasks") else "curve", "split_by_qual": False,
            "created": dt.datetime.now().isoformat(timespec="seconds"), "options": {},
            "status": "MANUAL", "solve_sec": 0, "shifts": [],
            "tasks": _task_snapshot(wl.get("tasks") or []),
            "demand": {k: np.asarray(v, dtype=int).tolist()
                       for k, v in demand_curves(wl, False).items()} if wl else {},
            "unassigned": [], "buffers": {"prep": 0, "exit": 0, "handover": 0}}
    plan["unassigned"] = [t["id"] for t in plan["tasks"]]
    plan["kpi"] = kpis(plan, scn)
    return plan


def _task_snapshot(tasks):
    keep = ("id", "s", "e", "qual", "desc", "label", "color", "kind", "rule", "phase", "actype", "loc")
    return [{k: t.get(k) for k in keep} for t in tasks]


def _number(shifts):
    shifts.sort(key=lambda x: (x["day"], x["s"], x["e"], str(x.get("qual"))))
    for i, s in enumerate(shifts, 1):
        s["no"] = i
        s["id"] = s.get("id") or f"S{i}"
    ids = set()
    for i, s in enumerate(shifts, 1):          # make ids unique after edits
        if s["id"] in ids:
            s["id"] = f"S{i}_{int(time.time() * 1000) % 100000}"
        ids.add(s["id"])


# ── coverage & KPIs ─────────────────────────────────────────────────────────
def _shift_cov(shifts, minus_breaks=True, circular=True) -> np.ndarray:
    diff = np.zeros(N_INT + 1, dtype=int)

    def add(a, b, v):
        ia, ib = a // INTERVAL, -(-b // INTERVAL)
        n = ib - ia
        if n <= 0:
            return
        if n >= N_INT:
            diff[0] += v; diff[N_INT] -= v; return
        ia %= N_INT; ib = ia + n
        if ib <= N_INT:
            diff[ia] += v; diff[ib] -= v
        else:
            diff[ia] += v; diff[N_INT] -= v; diff[0] += v; diff[ib - N_INT] -= v

    for s in shifts:
        add(int(s["s"]), int(s["e"]), 1)
        if minus_breaks and s.get("brk"):
            b = s["brk"]
            # break counted only for whole intervals inside it
            ia, ib = -(-int(b["s"]) // INTERVAL), int(b["e"]) // INTERVAL
            if ib > ia:
                add(ia * INTERVAL, ib * INTERVAL, -1)
    return np.cumsum(diff)[:N_INT]


def kpis(plan: dict, scn: dict) -> dict:
    shifts = plan["shifts"]
    dem = sum((np.asarray(v, dtype=int) for v in plan.get("demand", {}).values()),
              np.zeros(N_INT, dtype=int))
    cov = _shift_cov(shifts)
    over = np.maximum(cov - dem, 0).sum()
    under = np.maximum(dem - cov, 0).sum()
    paid = sum(paid_minutes(s) for s in shifts) / 60
    basic = float(scn.get("manpower", {}).get("basic_hours", 45) or 45)
    tasks = {t["id"]: t for t in plan.get("tasks", [])}
    assigned_min = sum(tasks[t]["e"] - tasks[t]["s"] for s in shifts for t in s["tasks"] if t in tasks)
    work_min = sum(paid_minutes(s) for s in shifts) or 1
    per_day = []
    for d in range(7):
        ds = [s for s in shifts if s["day"] == d]
        per_day.append({"day": DAY_ABBR[d], "shifts": len(ds),
                        "hours": round(sum(paid_minutes(s) for s in ds) / 60, 1),
                        "peak_demand": int(dem[d * 288:(d + 1) * 288].max()) if dem.any() else 0,
                        "peak_cov": int(cov[d * 288:(d + 1) * 288].max()) if cov.any() else 0})
    entries = defaultdict(set)
    exits = defaultdict(set)
    for s in shifts:
        entries[s["day"]].add(s["s"] % 1440)
        exits[(s["e"] - 1) // 1440 % 7].add(s["e"] % 1440 or 1440)
    return {
        "shifts": len(shifts),
        "types": len({s["code"] for s in shifts}),
        "paid_hours": round(paid, 1),
        "fte": round(paid / basic, 1),
        "basic_hours": basic,
        "demand_hours": round(dem.sum() / 12, 1),
        "cover_hours": round(cov.sum() / 12, 1),
        "over_pct": round(100 * over / max(cov.sum(), 1), 1),
        "under_pct": round(100 * under / max(dem.sum(), 1), 1),
        "under_hours": round(under / 12, 1),
        "unassigned": len(plan.get("unassigned", [])),
        "tasks": len(plan.get("tasks", [])),
        "utilization": round(100 * assigned_min / work_min, 1) if plan.get("tasks") else None,
        "entries_per_day": [len(entries[d]) for d in range(7)],
        "exits_per_day": [len(exits[d]) for d in range(7)],
        "per_day": per_day,
    }


def coverage_curves(plan: dict) -> dict:
    dem = {k: np.asarray(v, dtype=int) for k, v in plan.get("demand", {}).items()}
    total = sum(dem.values(), np.zeros(N_INT, dtype=int))
    out = {"demand": total.tolist(), "coverage": _shift_cov(plan["shifts"]).tolist(),
           "by_qual": {k: v.tolist() for k, v in dem.items()} if len(dem) > 1 else {}}
    if plan.get("split_by_qual"):
        out["cov_by_qual"] = {q: _shift_cov([s for s in plan["shifts"] if s.get("occ") == q]).tolist()
                              for q in dem}
    return out


# ── task assignment ─────────────────────────────────────────────────────────
class _Row:
    __slots__ = ("sh", "starts", "ends", "ids")

    def __init__(self, sh):
        self.sh = sh
        self.starts, self.ends, self.ids = [], [], []

    def free(self, a, b):
        i = bisect.bisect_left(self.starts, b)
        return i == 0 or self.ends[i - 1] <= a

    def gap_before(self, a):
        i = bisect.bisect_left(self.starts, a)
        return a - (self.ends[i - 1] if i else self.sh["s"])

    def add(self, a, b, tid):
        i = bisect.bisect_left(self.starts, a)
        self.starts.insert(i, a); self.ends.insert(i, b); self.ids.insert(i, tid)

    def remove(self, tid):
        i = self.ids.index(tid)
        del self.starts[i]; del self.ends[i]; del self.ids[i]


def _placements(t, circular=True):
    out = [(t["s"], t["e"])]
    if circular:
        out.append((t["s"] + WEEK_MIN, t["e"] + WEEK_MIN))
        out.append((t["s"] - WEEK_MIN, t["e"] - WEEK_MIN))
    return out


def assign_tasks(plan: dict, model: dict, apply_breaks: bool = True, only_unassigned=False,
                 log: Callable[[str], None] = lambda m: None):
    """Greedy task assignment (one shift row = one person).

    Tasks in start order; each goes to the shift that ends soonest among
    those that can take it (keeps long shifts for later work).  Breaks
    planned by Simplex are fixed; other breaks stay flexible — a task is
    only accepted if a break slot remains possible in the break window.
    """
    tasks = {t["id"]: t for t in plan["tasks"]}
    split = plan.get("split_by_qual")
    rows = [_Row(s) for s in plan["shifts"]]
    flex = {}
    for r in rows:
        sh = r.sh
        if not only_unassigned:
            sh["tasks"] = []
            sh["brk"] = None
        if apply_breaks:
            pb = sh.get("brk") if only_unassigned else sh.get("planned_brk")
            if pb:
                sh["brk"] = dict(pb)
                r.add(pb["s"], pb["e"], "__brk")
            else:
                bw = _break_window(model, sh, True)
                if bw:
                    flex[id(r)] = bw
        if only_unassigned:
            for tid in sh["tasks"]:
                t = tasks.get(tid)
                if t:
                    fa, fb = _fit_in(sh, t)
                    if fa is not None:
                        r.add(fa, fb, tid)
    todo = ([tasks[t] for t in plan.get("unassigned", []) if t in tasks]
            if only_unassigned else list(tasks.values()))

    rows_sorted = sorted(rows, key=lambda r: r.sh["s"])
    starts = [r.sh["s"] for r in rows_sorted]

    def candidates(a, b, qual):
        hi = bisect.bisect_right(starts, a)
        for r in rows_sorted[:hi]:
            if r.sh["e"] >= b and (not split or r.sh.get("occ") == qual or r.sh.get("qual") == qual):
                yield r

    def brk_ok(r, a, b):
        bw = flex.get(id(r))
        if not bw:
            return True
        return _gap_for_break(r, bw, extra=(a, b)) is not None

    def try_assign(t):
        best = None
        for a, b in _placements(t):
            for r in candidates(a, b, t["qual"]):
                if r.free(a, b) and brk_ok(r, a, b):
                    key = (r.sh["e"], r.gap_before(a))
                    if best is None or key < best[0]:
                        best = (key, r, a, b)
        if best:
            _, r, a, b = best
            r.add(a, b, t["id"])
            return True
        return False

    unassigned = [t for t in sorted(todo, key=lambda t: (t["s"], -(t["e"] - t["s"])))
                  if not try_assign(t)]
    unassigned = _repair(unassigned, rows, tasks, candidates, brk_ok)
    for r in rows:
        bw = flex.get(id(r))
        if bw:
            g = _gap_for_break(r, bw)
            if g is not None:
                lo, hi, d, rule = bw
                r.add(g, g + d, "__brk")
                r.sh["brk"] = {"s": g, "e": g + d, "paid": bool(rule.get("paid")), "rule": rule["code"]}
        r.sh["tasks"] = [tid for tid in r.ids if tid != "__brk"]
    plan["unassigned"] = [t["id"] for t in sorted(unassigned, key=lambda t: t["s"])]
    log(f"Greedy assignment: {len(tasks) - len(unassigned)}/{len(tasks)} tasks assigned")


def _gap_for_break(r, bw, extra=None):
    """Start of a free break slot inside the window (nearest mid-shift)."""
    lo, hi, d, _ = bw
    S, E = list(r.starts), list(r.ends)
    if extra:
        i = bisect.bisect_left(S, extra[0])
        S.insert(i, extra[0]); E.insert(i, extra[1])
    mid = (r.sh["s"] + r.sh["e"]) / 2 - d / 2
    best = None
    prev = r.sh["s"]
    for a, b in list(zip(S, E)) + [(r.sh["e"], r.sh["e"])]:
        g0 = max(prev, lo)
        g1 = min(a, hi + d)
        if g1 - g0 >= d:
            g = int(min(max(mid, g0), g1 - d))
            g -= g % 5 if (g - g0) >= g % 5 else 0
            if best is None or abs(g - mid) < abs(best - mid):
                best = g
        prev = max(prev, b)
    return best


def split_unassigned(plan: dict, min_piece: int = 45, kinds=("single", "static", "multi"),
                     log: Callable[[str], None] = lambda m: None) -> int:
    """Hand over unassigned tasks between people: cut a task into consecutive
    pieces (each >= ``min_piece`` minutes) done by different shifts."""
    tasks = {t["id"]: t for t in plan["tasks"]}
    split = plan.get("split_by_qual")
    rows = [_Row(sh) for sh in plan["shifts"]]
    for r in rows:
        for tid in r.sh["tasks"]:
            t = tasks.get(tid)
            if t:
                a, b = _fit_in(r.sh, t)
                if a is not None:
                    r.add(a, b, tid)
        if r.sh.get("brk"):
            r.add(r.sh["brk"]["s"], r.sh["brk"]["e"], "__brk")

    def free_until(r, a):
        """Row free at a: return the time it becomes busy (or shift end)."""
        if a < r.sh["s"] or a >= r.sh["e"]:
            return None
        i = bisect.bisect_right(r.starts, a)
        if i and r.ends[i - 1] > a:
            return None
        nxt = r.starts[i] if i < len(r.starts) else r.sh["e"]
        return min(nxt, r.sh["e"])

    done = 0
    still = []
    new_tasks = []
    for tid in plan["unassigned"]:
        t = tasks[tid]
        if t.get("kind") not in kinds or t["e"] - t["s"] < 2 * min_piece:
            still.append(tid)
            continue
        placed = None
        for off in (0, WEEK_MIN, -WEEK_MIN):
            a0, b0 = t["s"] + off, t["e"] + off
            cur, pieces, used = a0, [], set()
            while cur < b0:
                best = None
                for r in rows:
                    if id(r) in used or (split and r.sh.get("occ") != t["qual"]):
                        continue
                    fu = free_until(r, cur)
                    if fu is None:
                        continue
                    end = min(fu, b0)
                    if end - cur < min_piece and end < b0:
                        continue
                    if b0 - end and b0 - end < min_piece:
                        end = b0 - min_piece        # leave a workable last piece
                        if end - cur < min_piece:
                            continue
                    if best is None or end > best[0]:
                        best = (end, r)
                if not best:
                    break
                end, r = best
                if end <= cur:
                    break
                pieces.append((cur, end, r))
                used.add(id(r))
                cur = end
            if cur >= b0 and len(pieces) > 1:
                placed = (pieces, off)
                break
        if not placed:
            still.append(tid)
            continue
        pieces, off = placed
        for k, (a, b, r) in enumerate(pieces, 1):
            pid = f"{tid}#{k}"
            piece = dict(t, id=pid, s=a - off, e=b - off, parent=tid, piece=k)
            new_tasks.append(piece)
            r.add(a, b, pid)
            r.sh["tasks"].append(pid)
        done += 1
    if new_tasks:
        plan["tasks"] = [x for x in plan["tasks"] if x["id"] not in
                         {nt["parent"] for nt in new_tasks}] + new_tasks
    plan["unassigned"] = still
    if done:
        log(f"Task splitting: {done} task(s) handed over between people (pieces >= {min_piece} min)")
    return done


def _break_window(model, sh, apply_breaks=True):
    rule = break_rule_for(model, sh["code"], sh["e"] - sh["s"],
                          sh.get("break_rule", "*")) if apply_breaks else None
    if not rule:
        return None
    d = int(rule.get("duration", 30))
    lo = sh["s"] + int(rule.get("after_start", 0) or 0)
    hi = sh["e"] - int(rule.get("before_end", 0) or 0) - d
    if hi < lo:
        return None
    return lo, hi, d, rule


def assign_tasks_exact(plan: dict, model: dict, time_limit: int = 30, apply_breaks: bool = True,
                       log: Callable[[str], None] = lambda m: None, step: int = 15,
                       max_q: int = 0, travel=None) -> None:
    """Optimal task assignment, one day at a time (CP-SAT, clique model).

    Greedy first (fast; gives a hint).  Then for each day the shifts starting
    that day are re-optimised with every task that is unassigned or sits in
    them.  Per person, at every task start at most one task or the break is
    active (interval-graph clique constraints — a tight model), the break
    starts on a ``step``-minute grid inside its window, and the objective
    maximises assigned task minutes.  Never worse than greedy.

    ``max_q`` > 0: qualification profiles (Plan Control *Max. qualification
    profile*, ``QPGraph``/``QualificationRestriction``): each shift chooses at
    most ``max_q`` qualifications and only takes tasks needing one of them.
    ``travel(loc_a, loc_b)`` → minutes: two tasks of one shift need at least
    the travel time between them (``TravelTimeConstraint``).  Shortest-path
    travel times satisfy the triangle inequality, so checking pairs is exact.
    With either option the optimised day replaces the greedy one even if it
    assigns fewer minutes (the greedy plan ignores these rules).
    """
    from ortools.sat.python import cp_model

    assign_tasks(plan, model, apply_breaks=apply_breaks)       # greedy hint
    tasks = {t["id"]: t for t in plan["tasks"]}
    split = plan.get("split_by_qual")
    shifts = plan["shifts"]
    before = len(plan["unassigned"])
    per_day_limit = max(2.0, time_limit / 7)
    unassigned = set(plan["unassigned"])
    stats = []
    for day in range(7):
        idx = [k for k, sh in enumerate(shifts) if sh["day"] == day]
        if not idx:
            continue
        pool = set(unassigned)
        for k in idx:
            pool.update(shifts[k]["tasks"])
        if not pool:
            continue
        hint = {tid: k for k in idx for tid in shifts[k]["tasks"]}
        m = cp_model.CpModel()
        x = {}
        per_task = defaultdict(list)
        items = defaultdict(list)            # k -> [(a, b, var)]
        for tid in pool:
            t = tasks[tid]
            for k in idx:
                sh = shifts[k]
                if split and sh.get("occ") != t["qual"] and sh.get("qual") != t["qual"]:
                    continue
                a, b = _fit_in(sh, t)
                if a is None:
                    continue
                v = m.new_bool_var("")
                x[(tid, k)] = v
                per_task[tid].append(v)
                items[k].append((a, b, v))
                m.add_hint(v, 1 if hint.get(tid) == k else 0)
        for vs in per_task.values():
            if len(vs) > 1:
                m.add_at_most_one(vs)
        if max_q and max_q > 0:
            by_k = defaultdict(lambda: defaultdict(list))
            for (tid, k), v in x.items():
                by_k[k][tasks[tid].get("qual") or ""].append(v)
            for k, qd in by_k.items():
                if len(qd) <= max_q:
                    continue
                hs = []
                for q, vs in qd.items():
                    h = m.new_bool_var("")
                    for v in vs:
                        m.add_implication(v, h)
                    hs.append(h)
                m.add(sum(hs) <= int(max_q))
        if travel is not None:
            n_tr = 0
            for k in idx:
                cand = sorted(((tasks[tid]["s"], tasks[tid]["e"], tasks[tid].get("loc") or "", v)
                               for (tid, kk), v in x.items() if kk == k), key=lambda z: z[0])
                if not any(c[2] for c in cand):
                    continue
                starts = [c[0] for c in cand]
                import bisect as _b
                for i, (si, ei, li, vi) in enumerate(cand):
                    if not li:
                        continue
                    j = _b.bisect_left(starts, ei)
                    while j < len(cand) and cand[j][0] < ei + 90:
                        sj, ej, lj, vj = cand[j]
                        if lj and lj != li and sj - ei < travel(li, lj):
                            m.add_bool_or([vi.Not(), vj.Not()])
                            n_tr += 1
                        j += 1
        brk = {}
        for k in idx:
            sh = shifts[k]
            bw = _break_window(model, sh, apply_breaks)
            if bw:
                lo, hi, d, rule = bw
                grid = list(range(lo, hi + 1, step)) or [lo]
                cur = sh["brk"]["s"] if sh.get("brk") else None
                if cur is not None and lo <= cur <= hi and cur not in grid:
                    grid.append(cur)
                ys = []
                for g in grid:
                    y = m.new_bool_var("")
                    ys.append((g, y))
                    items[k].append((g, g + d, y))
                    m.add_hint(y, 1 if g == cur else 0)
                m.add_exactly_one([y for _, y in ys])
                brk[k] = (ys, d, rule)
            its = items[k]
            if len(its) < 2:
                continue
            pts = sorted({a for a, _, _ in its})
            last = None
            for pt in pts:
                active = [v for a, b, v in its if a <= pt < b]
                key = tuple(sorted(id(v) for v in active))
                if len(active) > 1 and key != last:
                    m.add_at_most_one(active)
                last = key
        if not x or len(x) > int(os.environ.get("SIMPLEX_ASSIGN_MAX_VARS", 20000)):
            continue                    # too large to improve in time: keep greedy
        m.maximize(sum(v * (tasks[tid]["e"] - tasks[tid]["s"]) for (tid, k), v in x.items()))
        sol = cp_model.CpSolver()
        sol.parameters.max_time_in_seconds = per_day_limit
        sol.parameters.num_workers = max(4, min(16, os.cpu_count() or 4))
        st = sol.solve(m)
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            continue
        stats.append(sol.status_name(st)[0])
        new_assigned = {tid for (tid, k), v in x.items() if sol.value(v)}
        old_min = sum(tasks[t]["e"] - tasks[t]["s"] for k in idx for t in shifts[k]["tasks"])
        new_min = sum(tasks[t]["e"] - tasks[t]["s"] for t in new_assigned)
        if new_min < old_min and not (max_q or travel is not None):
            continue
        for k in idx:
            unassigned.update(shifts[k]["tasks"])
            shifts[k]["tasks"] = []
        for (tid, k), v in x.items():
            if sol.value(v):
                shifts[k]["tasks"].append(tid)
                unassigned.discard(tid)
        for k in idx:
            shifts[k]["tasks"].sort(key=lambda tid: tasks[tid]["s"])
            if k in brk:
                ys, d, rule = brk[k]
                g = next(g for g, y in ys if sol.value(y))
                shifts[k]["brk"] = {"s": g, "e": g + d, "paid": bool(rule.get("paid")),
                                    "rule": rule["code"]}
    plan["unassigned"] = sorted(unassigned, key=lambda tid: tasks[tid]["s"])
    log(f"Task assignment: {len(tasks) - len(unassigned)}/{len(tasks)} assigned "
        f"(greedy left {before}, optimised left {len(unassigned)}; days {''.join(stats)})")


def close_gaps(plan: dict, scn: dict, o: dict, log: Callable[[str], None]) -> int:
    """Add the fewest extra shifts that cover the still-unassigned tasks."""
    tasks = {t["id"]: t for t in plan["tasks"]}
    left = [tasks[t] for t in plan["unassigned"] if t in tasks]
    if not left:
        return 0
    model = scn["shift_model"]
    split = plan.get("split_by_qual")
    groups = defaultdict(list)
    for t in left:
        groups[t["qual"] if split else "ALL"].append(t)
    names = list(groups)
    p = sx.SolverParams()
    p.circular_week = bool(o.get("circular", True))
    p.solver_time_limit_sec = 20
    p.transition_penalty = 0
    stypes = None if o.get("shift_source") == "auto" else shift_types(model, plan["rt"], o.get("codes") or None)
    if stypes:
        p.candidate_shift_types = [(t["s"], t["dur"]) for t in stypes]
        p.candidate_shift_days = shift_type_days(stypes)
        p.min_shift_hours = min(t["dur"] for t in stypes) / 60
        p.max_shift_hours = max(t["dur"] for t in stypes) / 60
    else:
        a = o.get("auto") or {}
        p.min_shift_hours, p.max_shift_hours = float(a.get("min_h", 6)), float(a.get("max_h", 12))
    res = sx.solve_multi([curve(groups[n]) for n in names], names, p)
    if res.combined_phase1.status not in ("OPTIMAL", "FEASIBLE"):
        return 0
    st_by_code = {t["code"]: t for t in (stypes or [])}
    added = 0
    for occ in res.occupations:
        for s, cnt in zip(occ.phase1.shifts, occ.phase1.counts):
            for _ in range(int(cnt)):
                st = st_by_code.get(s.shift_code, {})
                plan["shifts"].append({"day": s.day, "s": s.global_start * INTERVAL,
                                       "e": s.global_end * INTERVAL, "code": s.shift_code,
                                       "qual": occ.name if split else (o.get("qual") or plan["rt"]),
                                       "occ": occ.name, "locked": False, "tasks": [], "brk": None,
                                       "break_rule": st.get("break_rule", "*"), "fulltime": True,
                                       "id": f"G{len(plan['shifts']) + 1}_{added}"})
                added += 1
    log(f"Closing gaps: +{added} shift(s) for {len(left)} task(s) that did not fit")
    return added


def _fit_in(sh, t):
    for a, b in _placements(t):
        if sh["s"] <= a and b <= sh["e"]:
            return a, b
    return None, None


def _repair(unassigned, rows, tasks, candidates, brk_ok=lambda r, a, b: True, max_iter=6000):
    still = []
    it = 0
    for t in unassigned:
        done = False
        for a, b in _placements(t):
            if done:
                break
            for r in candidates(a, b, t["qual"]):
                it += 1
                if it > max_iter:
                    break
                # blocking items in r
                block = [(r.starts[i], r.ends[i], r.ids[i]) for i in range(len(r.ids))
                         if r.starts[i] < b and r.ends[i] > a]
                if len(block) != 1 or block[0][2] == "__brk":
                    continue
                va, vb, vid = block[0]
                for r2 in candidates(va, vb, tasks[vid]["qual"]):
                    if r2 is r or not r2.free(va, vb) or not brk_ok(r2, va, vb):
                        continue
                    r.remove(vid)
                    if not brk_ok(r, a, b):
                        r.add(va, vb, vid)
                        continue
                    r2.add(va, vb, vid); r.add(a, b, t["id"])
                    done = True
                    break
                if done:
                    break
        if not done:
            still.append(t)
    return still


def place_breaks_idle(plan, model):
    """Curve-based plan: put breaks at the window position nearest mid-shift."""
    for sh in plan["shifts"]:
        rule = break_rule_for(model, sh["code"], sh["e"] - sh["s"], sh.get("break_rule", "*"))
        if not rule:
            sh["brk"] = None
            continue
        d = int(rule.get("duration", 30))
        lo = sh["s"] + int(rule.get("after_start", 0) or 0)
        hi = sh["e"] - int(rule.get("before_end", 0) or 0) - d
        if hi < lo:
            sh["brk"] = None
            continue
        a = int(min(max((sh["s"] + sh["e"]) // 2 - d // 2, lo), hi)) // 5 * 5
        sh["brk"] = {"s": a, "e": a + d, "paid": bool(rule.get("paid")), "rule": rule["code"]}


# ── manual editing ──────────────────────────────────────────────────────────
def edit_plan(plan: dict, scn: dict, action: str, data: dict) -> dict:
    model = scn["shift_model"]
    shifts = plan["shifts"]
    by_id = {s["id"]: s for s in shifts}
    tasks = {t["id"]: t for t in plan.get("tasks", [])}
    if action == "update_shift":
        s = by_id[data["id"]]
        if "start" in data or "end" in data or "day" in data:
            day = int(data.get("day", s["day"]))
            st = hm(data.get("start", fmt_hm(s["s"])))
            en = hm(data.get("end", fmt_hm(s["e"])))
            dur = (en - st) % 1440 or 1440
            s["day"], s["s"], s["e"] = day, day * 1440 + st, day * 1440 + st + dur
            s["code"] = code_for(st, dur)
            keep = []
            for tid in s["tasks"]:
                t = tasks.get(tid)
                if t and _fit_in(s, t)[0] is not None:
                    keep.append(tid)
                else:
                    plan["unassigned"].append(tid)
            s["tasks"] = keep
            if s.get("brk"):
                s["brk"] = None
        for k in ("qual", "locked", "name", "break_rule"):
            if k in data:
                s[k] = data[k]
        if "qual" in data:
            s["occ"] = data["qual"]
    elif action == "add_shifts":
        st = hm(data["start"])
        en = hm(data["end"])
        dur = (en - st) % 1440 or 1440
        days = data.get("days") or [int(data.get("day", 0))]
        for d in days:
            for _ in range(int(data.get("count", 1))):
                shifts.append({"id": f"S{len(shifts) + 1}_{int(time.time() * 1e6) % 10**7}",
                               "day": int(d), "s": int(d) * 1440 + st, "e": int(d) * 1440 + st + dur,
                               "code": code_for(st, dur), "qual": data.get("qual") or plan["rt"],
                               "occ": data.get("qual") or next(iter(plan.get("demand") or {"ALL": 0})),
                               "locked": False, "tasks": [], "brk": None,
                               "break_rule": data.get("break_rule", "*")})
    elif action == "delete_shifts":
        ids = set(data["ids"])
        for s in [s for s in shifts if s["id"] in ids]:
            plan["unassigned"].extend(s["tasks"])
        plan["shifts"] = shifts = [s for s in shifts if s["id"] not in ids]
    elif action == "duplicate_shift":
        s = by_id[data["id"]]
        shifts.append({**s, "id": f"S{len(shifts) + 1}_{int(time.time() * 1e6) % 10**7}",
                       "tasks": [], "brk": None, "locked": False})
    elif action == "move_task":
        tid, to = data["task"], data.get("to")
        for s in shifts:
            if tid in s["tasks"]:
                s["tasks"].remove(tid)
        if tid in plan["unassigned"]:
            plan["unassigned"].remove(tid)
        if to:
            tgt = by_id[to]
            t = tasks[tid]
            a, b = _fit_in(tgt, t)
            if a is None:
                plan["unassigned"].append(tid)
                raise ValueError("Task is outside that shift's working time.")
            if not data.get("force"):
                for oid in tgt["tasks"]:
                    o2 = tasks.get(oid)
                    if o2:
                        oa, ob = _fit_in(tgt, o2)
                        if oa is not None and oa < b and ob > a:
                            plan["unassigned"].append(tid)
                            raise ValueError(f"Overlaps {o2.get('label') or oid} in that shift.")
                br = tgt.get("brk")
                if br and br["s"] < b and br["e"] > a:
                    plan["unassigned"].append(tid)
                    raise ValueError("Overlaps the break in that shift.")
            tgt["tasks"].append(tid)
        else:
            plan["unassigned"].append(tid)
    elif action == "reassign":
        if data.get("exact", True):
            assign_tasks_exact(plan, model, int(data.get("time_limit", 20)), data.get("breaks", True))
        else:
            assign_tasks(plan, model, apply_breaks=data.get("breaks", True))
    elif action == "fill":
        assign_tasks(plan, model, only_unassigned=True)
    elif action == "lock_all":
        for s in shifts:
            s["locked"] = bool(data.get("locked", True))
    elif action == "rename":
        plan["name"] = data["name"]
    else:
        raise ValueError(f"Unknown action {action}")
    plan["unassigned"] = sorted(set(plan["unassigned"]), key=lambda t: tasks.get(t, {}).get("s", 0))
    _number(plan["shifts"])
    plan["kpi"] = kpis(plan, scn)
    return plan
