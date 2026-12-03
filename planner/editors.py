"""Workload editing (*Edit Workload*: edit curve, restore original,
workload at time) and shift-pattern editing (*Edit Shift Pattern*: swap
days between weeks, append / delete week, freeze, pattern violations)."""
from __future__ import annotations

import time
from typing import Dict, List

import numpy as np

from .workload import INTERVAL, N_INT, curve, fmt_hm, hm

WEEK = 7 * 1440


# ── workload ───────────────────────────────────────────────────────────────
def edit_workload(wl: dict, rt: str, day: int, start: str, end: str, delta: int, qual: str = "") -> int:
    """Add (or, for imported curves, remove) ``delta`` people between start
    and end.  Task-based workloads get manual tasks (kind ``manual``) so the
    plan can still assign them; curve workloads are changed directly."""
    a = int(day) * 1440 + hm(start)
    b = int(day) * 1440 + hm(end)
    if b <= a:
        b += 1440
    if wl.get("tasks") is not None and (wl.get("tasks") or not wl.get("curves")):
        if delta < 0:
            ids = [t["id"] for t in wl["tasks"] if t.get("kind") == "manual" and t["s"] == a and t["e"] == b
                   and (not qual or t.get("qual") == qual)][: -delta]
            wl["tasks"] = [t for t in wl["tasks"] if t["id"] not in set(ids)]
            return -len(ids)
        for n in range(int(delta)):
            wl["tasks"].append({"id": f"W{int(time.time() * 1e6) % 10**9}{n}", "kind": "manual", "rt": rt,
                                "rule": "manual", "desc": "Manual workload", "qual": qual or rt, "color": "#0ea5e9",
                                "s": a % WEEK, "e": a % WEEK + (b - a), "n": n + 1, "label": "MAN", "unit": "manual",
                                "phase": "Manual", "loc": ""})
        return int(delta)
    curves = wl.setdefault("curves", {})
    wl.setdefault("orig_curves", {k: list(v) for k, v in curves.items()})
    name = qual if qual in curves else (next(iter(curves)) if curves else "ALL")
    arr = np.asarray(curves.get(name, [0] * N_INT), dtype=float)
    ia, ib = a // INTERVAL, -(-b // INTERVAL)
    idx = np.arange(ia, ib) % N_INT
    arr[idx] = np.maximum(arr[idx] + delta, 0)
    curves[name] = arr.tolist()
    return int(delta)


def restore_workload(wl: dict) -> int:
    n = 0
    if wl.get("tasks"):
        before = len(wl["tasks"])
        wl["tasks"] = [t for t in wl["tasks"] if t.get("kind") != "manual"]
        n = before - len(wl["tasks"])
    if wl.get("orig_curves"):
        wl["curves"] = wl.pop("orig_curves")
        n += 1
    return n


def workload_at(wl: dict, t: int) -> Dict[str, object]:
    """*Workload At Time*: people needed and the tasks running at minute t."""
    t %= WEEK
    if wl.get("tasks"):
        run = [x for x in wl["tasks"] if x["s"] <= t < x["e"] or x["s"] <= t + WEEK < x["e"]]
        by = {}
        for x in run:
            by[x.get("qual")] = by.get(x.get("qual"), 0) + 1
        return {"time": fmt_hm(t), "day": t // 1440, "total": len(run), "by_qual": by,
                "tasks": [{"label": x.get("label"), "desc": x.get("desc"), "s": fmt_hm(x["s"]), "e": fmt_hm(x["e"]),
                           "qual": x.get("qual")} for x in sorted(run, key=lambda x: x["s"])[:200]]}
    i = t // INTERVAL
    by = {k: float(np.asarray(v)[i]) for k, v in (wl.get("curves") or {}).items()}
    return {"time": fmt_hm(t), "day": t // 1440, "total": sum(by.values()), "by_qual": by, "tasks": []}


# ── shift patterns (cyclic roster) ─────────────────────────────────────────
def _restat(r: dict):
    for ln in r["lines"]:
        ln["paid_h"] = round(sum(c["paid"] for c in ln["days"] if c) / 60, 2)
        ln["days_on"] = sum(1 for c in ln["days"] if c)
        ln["weekend"] = sum(1 for c in ln["days"][5:] if c)
    r["n_lines"] = r["cycle_weeks"] = len(r["lines"])
    hs = [x["paid_h"] for x in r["lines"]] or [0]
    r["avg_hours"] = round(sum(hs) / max(1, len(hs)), 2)
    r["hours_range"] = [min(hs), max(hs)]


def roster_edit(r: dict, action: str, d: dict) -> dict:
    lines = r["lines"]
    if action == "swap":
        a, b, day = int(d["a"]) - 1, int(d["b"]) - 1, int(d["day"])
        for x in (a, b):
            if lines[x].get("frozen"):
                raise ValueError(f"Week {x + 1} is frozen.")
        lines[a]["days"][day], lines[b]["days"][day] = lines[b]["days"][day], lines[a]["days"][day]
    elif action == "append_week":
        lines.append({"line": len(lines) + 1, "days": [None] * 7})
    elif action == "insert_week":
        i = int(d.get("at", 1)) - 1
        lines.insert(i, {"line": 0, "days": [None] * 7})
    elif action == "delete_week":
        i = int(d["line"]) - 1
        if any(lines[i]["days"]):
            raise ValueError("Only empty weeks can be deleted: move its shifts to other weeks first.")
        lines.pop(i)
    elif action == "freeze":
        i = int(d["line"]) - 1
        lines[i]["frozen"] = not lines[i].get("frozen")
    else:
        raise ValueError(f"unknown action {action}")
    for k, ln in enumerate(lines, 1):
        ln["line"] = k
    _restat(r)
    r["violations"] = roster_violations(r)
    return r


def roster_violations(r: dict, min_rest_h: float = None, max_consecutive: int = None,
                      target_h: float = None, tol_h: float = 8) -> List[dict]:
    """*All Pattern Violations*: rest, consecutive days, isolated days off,
    weekly hours, read cyclically (week n Sunday → week n+1 Monday)."""
    rest = float(min_rest_h if min_rest_h is not None else r.get("min_rest_h", 11)) * 60
    mc = int(max_consecutive if max_consecutive is not None else r.get("max_consecutive", 6))
    tgt = float(target_h if target_h is not None else r.get("target_hours", 0) or 0)
    seq = [c for ln in r["lines"] for c in ln["days"]]
    n = len(seq)
    out = []
    lab = lambda i: f"week {i // 7 + 1} {['Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su'][i % 7]}"
    for i in range(n):
        a, b = seq[i], seq[(i + 1) % n]
        if a and b:
            gap = 1440 + b["start"] - (a["start"] + a["dur"])
            if gap < rest:
                out.append({"where": lab(i), "rule": "rest", "message": f"{gap / 60:.1f} h rest before {lab((i + 1) % n)} (min {rest / 60:g} h)"})
        if not seq[i] and seq[(i - 1) % n] and seq[(i + 1) % n]:
            out.append({"where": lab(i), "rule": "single day off", "message": "isolated day off"})
    if n and not all(seq):
        first_off = next(i for i in range(n) if not seq[i])
        run = 0
        for k in range(1, n + 1):
            i = (first_off + k) % n
            if seq[i]:
                run += 1
                if run == mc + 1:
                    out.append({"where": lab((i - mc) % n), "rule": "consecutive",
                                "message": f"more than {mc} working days in a row"})
            else:
                run = 0
    elif n:
        out.append({"where": "all weeks", "rule": "consecutive", "message": "no day off at all"})
    if tgt:
        for ln in r["lines"]:
            if abs(ln["paid_h"] - tgt) > tol_h:
                out.append({"where": f"week {ln['line']}", "rule": "hours", "message": f"{ln['paid_h']} h (target {tgt} h)"})
    return out
