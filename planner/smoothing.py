"""Demand smoothing: move movable tasks inside their time windows.

Plan Control equivalent: *Demand Smoothing* (``DemandSmoothingParameters``,
``optDemandSmoothingDll`` / ``CPCAlgDemandSmoothing``).  Tasks have an
earliest start (``TaskEarlyStart``) and latest start (``TaskLateStart``,
*task movability*); the algorithm moves them within that window so the
workload curve gets flatter.  Plan Control does this with a randomised
large-neighbourhood search over a constraint model (valuations, release
tasks, discrepancy, dead ends, time limit).

Here each resource type and day is solved as one CP-SAT model: every movable
task picks a start on a 5-minute grid inside its window; the objective is the
sum of squared loads (which flattens peaks and fills valleys — minimising the
square also minimises the peak in practice), plus a small cost per minute
moved so nothing moves without a reason.  Day models overlap by the largest
window so moves across midnight are seen.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, List

import numpy as np

INTERVAL = 5
WEEK_MIN = 7 * 1440
WEEK_INT = WEEK_MIN // INTERVAL


def _window(t: dict, p: dict):
    """(earliest, latest) start shift in minutes for task ``t`` (0, 0 = fixed)."""
    if t.get("move_early") is not None or t.get("move_late") is not None:
        return int(t.get("move_early") or 0), int(t.get("move_late") or 0)
    kinds = p.get("kinds") or ["multi", "static"]
    if t.get("kind") not in kinds:
        return 0, 0
    return int(p.get("move_early", 0) or 0), int(p.get("move_late", 0) or 0)


def _descent(tasks, idxs, movable, p, max_pass=30):
    """Best-improvement local search on Σ load² (fast, exact deltas)."""
    load = np.zeros(WEEK_INT, dtype=np.int64)
    span = {}
    for i in idxs:
        t = tasks[i]
        a, n = t["s"] // INTERVAL, max(1, -(-(t["e"] - t["s"]) // INTERVAL))
        span[i] = (a, n)
        load[np.arange(a, a + n) % WEEK_INT] += 1
    off = {i: 0 for i in movable}
    move_cost = float(p.get("move_cost", 1) or 0) * 0.1
    for _ in range(max_pass):
        improved = 0
        for i in movable:
            a, n = span[i]
            cur = off[i]
            ks = np.arange(a + cur, a + cur + n) % WEEK_INT
            load[ks] -= 1
            early, late = _window(tasks[i], p)
            best_o, best_v = cur, None
            for o in range(-(early // INTERVAL), late // INTERVAL + 1):
                kk = np.arange(a + o, a + o + n) % WEEK_INT
                v = float((2 * load[kk] + 1).sum()) + move_cost * abs(o)
                if best_v is None or v < best_v - 1e-9:
                    best_o, best_v = o, v
            load[np.arange(a + best_o, a + best_o + n) % WEEK_INT] += 1
            if best_o != cur:
                off[i] = best_o
                improved += 1
        if not improved:
            break
    return off


def smooth_tasks(tasks: List[dict], p: dict, log: Callable[[str], None] = print) -> List[dict]:
    from ortools.sat.python import cp_model
    tl = float(p.get("time_limit", 20) or 20)
    move_cost = int(p.get("move_cost", 1) or 0)
    by_rt = defaultdict(list)
    for i, t in enumerate(tasks):
        by_rt[t["rt"]].append(i)
    out = [dict(t) for t in tasks]
    for rt, idxs in by_rt.items():
        movable = [i for i in idxs if any(_window(tasks[i], p))]
        if not movable:
            continue
        fixed = np.zeros(WEEK_INT, dtype=int)
        for i in idxs:
            if i in set(movable):
                continue
            t = tasks[i]
            for k in range(t["s"] // INTERVAL, -(-t["e"] // INTERVAL)):
                fixed[k % WEEK_INT] += 1
        before = fixed.copy()
        for i in movable:
            t = tasks[i]
            for k in range(t["s"] // INTERVAL, -(-t["e"] // INTERVAL)):
                before[k % WEEK_INT] += 1
        if len(movable) > int(p.get("exact_max_tasks", 400)):
            off = _descent(tasks, idxs, movable, p)
            after = fixed.copy()
            moved = 0
            for i in movable:
                o = off[i]
                if o:
                    moved += 1
                    out[i]["s"] += o * INTERVAL
                    out[i]["e"] += o * INTERVAL
                    out[i]["moved"] = o * INTERVAL
                for k in range(out[i]["s"] // INTERVAL, -(-out[i]["e"] // INTERVAL)):
                    after[k % WEEK_INT] += 1
            log(f"Demand smoothing {rt} (local search): {len(movable)} movable task(s), {moved} moved; "
                f"peak {int(before.max())} → {int(after.max())}, "
                f"Σload² {int((before.astype(float) ** 2).sum())} → {int((after.astype(float) ** 2).sum())}")
            continue
        m = cp_model.CpModel()
        load_terms = defaultdict(list)
        choice = {}
        obj = []
        for i in movable:
            t = tasks[i]
            early, late = _window(t, p)
            opts = list(range(-(early // INTERVAL), late // INTERVAL + 1))
            bs = []
            for o in opts:
                b = m.new_bool_var("")
                bs.append((o, b))
                s = t["s"] // INTERVAL + o
                for k in range(s, s + -(-(t["e"] - t["s"]) // INTERVAL)):
                    load_terms[k % WEEK_INT].append(b)
                if o and move_cost:
                    obj.append(b * abs(o) * move_cost)
            m.add_exactly_one(b for _, b in bs)
            m.add_hint(next(b for o, b in bs if o == 0), 1)
            choice[i] = bs
        peak = int(before.max()) + 1
        sq = []
        for k in range(WEEK_INT):
            if not load_terms[k]:
                continue
            ld = m.new_int_var(0, peak + len(load_terms[k]), "")
            m.add(ld == int(fixed[k]) + sum(load_terms[k]))
            s2 = m.new_int_var(0, (peak + len(load_terms[k])) ** 2, "")
            m.add_multiplication_equality(s2, [ld, ld])
            sq.append(s2)
        m.minimize(sum(sq) * 10 + sum(obj))
        sv = cp_model.CpSolver()
        sv.parameters.max_time_in_seconds = tl
        sv.parameters.num_workers = 8
        st = sv.solve(m)
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            log(f"Demand smoothing {rt}: no solution in {tl:.0f}s, tasks unchanged")
            continue
        moved = 0
        after = fixed.copy()
        for i, bs in choice.items():
            o = next(o for o, b in bs if sv.value(b))
            if o:
                moved += 1
                out[i]["s"] += o * INTERVAL
                out[i]["e"] += o * INTERVAL
                out[i]["moved"] = o * INTERVAL
            for k in range(out[i]["s"] // INTERVAL, -(-out[i]["e"] // INTERVAL)):
                after[k % WEEK_INT] += 1
        log(f"Demand smoothing {rt}: {len(movable)} movable task(s), {moved} moved; "
            f"peak {int(before.max())} → {int(after.max())}, "
            f"Σload² {int((before.astype(float) ** 2).sum())} → {int((after.astype(float) ** 2).sum())}")
    return out
