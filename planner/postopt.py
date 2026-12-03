"""Shift post-optimisation (after task assignment).

Plan Control equivalent: *Shift Post-Optimisation* (``ShiftPostOptParameters``,
``optShiftPostOptDll`` / ``CPCAlgShiftPostOpt``): a large-neighbourhood
search that releases shifts and tasks and re-inserts them, may create
*additional shifts* (max. per plan / per day), and weighs shift cost,
*cost per unassigned task minute*, utilisation and even distribution.

Here the same two moves are used, each checked exactly:

* **Shift release** – take the least-utilised shift out; keep the change if
  all its tasks fit into the remaining shifts (greedy insertion respecting
  breaks, qualification split and existing assignments).
* **Additional shift** – for the unassigned tasks, try every allowed shift
  type on their days and add the one whose assignable task minutes are worth
  more than its paid minutes (``cost_per_unassigned_min`` = 1 means one
  unassigned minute costs as much as one paid minute).

Moves repeat until nothing improves or the time limit is reached; the plan
is then re-assigned optimally (CP-SAT, with qualification-profile and travel
rules when they are on).
"""
from __future__ import annotations

import copy
import time
from typing import Callable

INTERVAL = 5


def _task_min(plan):
    return {t["id"]: t["e"] - t["s"] for t in plan["tasks"]}


def _paid(sh) -> int:
    from .shiftplan import paid_minutes
    return paid_minutes(sh)


def _cost(plan, cu: float) -> float:
    tm = _task_min(plan)
    return sum(_paid(s) for s in plan["shifts"]) + cu * sum(tm.get(t, 0) for t in plan["unassigned"])


def post_optimise(plan: dict, scn: dict, o: dict, log: Callable[[str], None] = print,
                  akw: dict = None) -> dict:
    from .shiftplan import assign_tasks, assign_tasks_exact, shift_types, code_for, _number
    model = scn["shift_model"]
    cu = float(o.get("cost_unassigned_min", 1.0) or 1.0)
    limit = time.time() + float(o.get("post_opt_time", 60) or 60)
    max_add = int(o.get("max_additional_shifts", 20) or 0)
    max_add_day = int(o.get("max_additional_per_day", 5) or 0)
    min_util = float(o.get("release_below_util", 0.6) or 0.6)
    brk = o.get("apply_breaks", True)
    tm = _task_min(plan)
    start_cost = _cost(plan, cu)
    released = added = 0

    # ── 1. shift release ────────────────────────────────────────────────
    def util(sh):
        p = _paid(sh)
        return sum(tm.get(t, 0) for t in sh["tasks"]) / p if p else 1.0

    order = sorted((s for s in plan["shifts"] if not s.get("locked")), key=util)
    for sh in order:
        if time.time() > limit:
            break
        if util(sh) >= min_util:
            break
        trial = copy.deepcopy(plan)
        victim = next(s for s in trial["shifts"] if s["id"] == sh["id"])
        before_un = set(trial["unassigned"])
        trial["unassigned"] = sorted(before_un | set(victim["tasks"]))
        trial["shifts"] = [s for s in trial["shifts"] if s["id"] != sh["id"]]
        assign_tasks(trial, model, apply_breaks=brk, only_unassigned=True)
        if set(trial["unassigned"]) <= before_un:
            plan.clear()
            plan.update(trial)
            released += 1

    # ── 2. additional shifts for unassigned tasks ───────────────────────
    types = shift_types(model, plan["rt"]) or []
    per_day_added = {}
    tasks = {t["id"]: t for t in plan["tasks"]}
    while plan["unassigned"] and added < max_add and time.time() < limit:
        days = sorted({(tasks[t]["s"] // 1440) % 7 for t in plan["unassigned"] if t in tasks})
        best = None
        for d in days:
            if per_day_added.get(d, 0) >= max_add_day:
                continue
            for st in types:
                for base in (d * 1440, d * 1440 - 1440):
                    s0 = base + st["s"]
                    sh = {"id": f"PO{added + 1}_{d}_{st['code']}", "day": (s0 // 1440) % 7,
                          "s": s0, "e": s0 + st["dur"], "code": st["code"],
                          "qual": plan["rt"], "occ": next(iter(plan.get("demand") or {"ALL": 0})),
                          "locked": False, "tasks": [], "brk": None,
                          "break_rule": st.get("break_rule", "*"),
                          "fulltime": st.get("fulltime", True), "added_by": "post-opt"}
                    if not any(sh["s"] <= tasks[t]["s"] and tasks[t]["e"] <= sh["e"]
                               for t in plan["unassigned"] if t in tasks):
                        continue
                    trial = copy.deepcopy(plan)
                    trial["shifts"].append(sh)
                    before = sum(tm.get(t, 0) for t in trial["unassigned"])
                    assign_tasks(trial, model, apply_breaks=brk, only_unassigned=True)
                    gain = cu * (before - sum(tm.get(t, 0) for t in trial["unassigned"])) - _paid(sh)
                    if gain > 0 and (best is None or gain > best[0]):
                        best = (gain, trial, d)
        if best is None:
            break
        _, trial, d = best
        plan.clear()
        plan.update(trial)
        added += 1
        per_day_added[d] = per_day_added.get(d, 0) + 1

    _number(plan["shifts"])
    akw = akw or {}
    assign_tasks_exact(plan, model, int(o.get("assign_time_limit", 30)), brk, log, **akw)
    end_cost = _cost(plan, cu)
    plan["post_opt"] = {"released": released, "added": added,
                        "cost_before": round(start_cost), "cost_after": round(end_cost)}
    log(f"Post-optimisation: {released} shift(s) released, {added} added; "
        f"cost {start_cost / 60:.0f} → {end_cost / 60:.0f} h-equivalent")
    return plan
