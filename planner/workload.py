"""Task-rule engine and workload curves.

Three rule kinds, mirroring Plan Control's Model ribbon:

* **static**  – fixed daily tasks (coordinators, desks): start/end clock time.
* **single**  – per-flight tasks.  Phase Arrival (offsets from STA), Departure
  (offsets from STD) or Groundtime (start from STA, end from STD; linked
  rotations only).  Count may depend on passengers via min/max pax bands.
  Within a *rule group*, only the matching rules with the highest priority
  apply to a flight/rotation (e.g. an airline-specific rule overrides the
  generic one).
* **multi**   – pooled tasks: every matching flight adds ``factor`` people
  over its window; the summed demand is rounded up and cut into tasks
  (check-in counters, ticket desks, multi-flight drivers).

Times are minutes from the planning-week start (Monday 00:00).  With a
circular week, tasks spilling past Sunday 24:00 wrap to Monday (and tasks
before Monday 00:00 wrap to Sunday) — a steady-state weekly pattern, which is
what the Simplex shift optimiser plans for.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from .flights import match

WEEK_MIN = 7 * 1440
INTERVAL = 5
N_INT = WEEK_MIN // INTERVAL          # 2016

DEFAULT_COLORS = ["#d946ef", "#2563eb", "#16a34a", "#ea580c", "#0891b2",
                  "#9333ea", "#ca8a04", "#dc2626", "#4f46e5", "#0d9488"]


def hm(s) -> int:
    """'10:30' → 630.  Accepts '1030', 630, '23:59'."""
    if isinstance(s, (int, float)):
        return int(s)
    s = str(s).strip()
    if not s:
        return 0
    if ":" in s:
        h, m = s.split(":")[:2]
        return int(h) * 60 + int(m)
    s = s.zfill(4)
    return int(s[:2]) * 60 + int(s[2:])


def fmt_hm(m: int) -> str:
    m = int(m) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def _num(v, default=None):
    if v in (None, "", "*"):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _yes(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "y", "x")


# ── single-flight rules ─────────────────────────────────────────────────────
def _flight_units(flights: List[dict]) -> List[dict]:
    """Units a single-flight rule can apply to: arrival legs, departure legs
    and rotations.  Each unit knows its key for rule-group conflicts."""
    by_id = {f["id"]: f for f in flights}
    units = []
    for f in flights:
        key = f["id"]
        if f["partner"]:
            p = by_id.get(f["partner"])
            a, d = (f, p) if f["ad"] == "A" else (p, f)
            key = a["id"] + "|" + d["id"]
        units.append({"kind": "Arrival" if f["ad"] == "A" else "Departure",
                      "leg": f, "key": key, "linked": bool(f["partner"])})
        if f["ad"] == "A" and f["partner"]:
            d = by_id[f["partner"]]
            units.append({"kind": "Groundtime", "arr": f, "dep": d, "leg": d,
                          "key": key, "linked": True})
    return units


def _unit_in_week(u) -> bool:
    if u["kind"] == "Groundtime":
        return u["arr"]["in_week"]
    return u["leg"]["in_week"]


def _rule_matches(rule: dict, u: dict, groups) -> bool:
    phase = rule.get("phase", "Departure")
    if phase != u["kind"]:
        return False
    link = str(rule.get("link", "*")).strip()
    if link.lower() in ("yes", "y", "1") and not u["linked"]:
        return False
    if link.lower() in ("no", "n", "0") and u["linked"]:
        return False
    if u["kind"] == "Groundtime":
        legs = [u["dep"], u["arr"]]
    else:
        legs = [u["leg"]]
    if not any(match(leg, rule, groups) for leg in legs):
        return False
    gt = u["leg"].get("gt")
    lo, hi = _num(rule.get("min_gt")), _num(rule.get("max_gt"))
    if lo is not None or hi is not None:
        if gt is None:
            return False
        if lo is not None and gt < lo:
            return False
        if hi is not None and gt > hi:
            return False
    pax = u["leg"].get("pax", 0)
    lo, hi = _num(rule.get("min_pax")), _num(rule.get("max_pax"))
    if lo is not None and pax < lo:
        return False
    if hi is not None and pax > hi:
        return False
    return True


def _unit_window(rule: dict, u: dict):
    s_off, e_off = int(_num(rule.get("start"), 0)), int(_num(rule.get("end"), 0))
    if u["kind"] == "Groundtime":
        s, e = u["arr"]["t"] + s_off, u["dep"]["t"] + e_off
    else:
        s, e = u["leg"]["t"] + s_off, u["leg"]["t"] + e_off
    s -= int(_num(rule.get("setup"), 0) or 0)
    e += int(_num(rule.get("cleanup"), 0) or 0)
    return s, e


def _unit_label(u):
    if u["kind"] == "Groundtime":
        return f"{u['arr']['fno']}/{u['dep']['fno']}"
    return u["leg"]["fno"]


def single_tasks(rules: List[dict], flights: List[dict], groups, rts=None,
                 surcharge_pct: float = 0.0) -> List[dict]:
    rules = [r for r in rules if _yes(r.get("active", True))
             and (rts is None or r.get("rt") in rts)]
    if not rules:
        return []
    units = [u for u in _flight_units(flights) if _unit_in_week(u)]
    # 1) collect matches
    hits = defaultdict(list)            # (unit key, rt, group) -> [(prio, rule, unit)]
    for u in units:
        for r in rules:
            if _rule_matches(r, u, groups):
                g = str(r.get("group", "") or "").strip()
                gkey = (u["key"], r.get("rt"), g) if g else (u["key"], r.get("rt"), "#" + str(r["id"]))
                hits[gkey].append((_num(r.get("priority"), 0) or 0, r, u))
    # 2) rule-group resolution: highest priority wins
    tasks = []
    for gkey, lst in hits.items():
        top = max(p for p, _, _ in lst)
        for p, r, u in lst:
            if p != top:
                continue
            s, e = _unit_window(r, u)
            if e <= s:
                continue
            if surcharge_pct:
                e = s + int(round((e - s) * (1 + surcharge_pct / 100.0)))
            leg = u["leg"]
            for n in range(int(_num(r.get("count"), 1) or 0)):
                tasks.append({
                    "kind": "single", "rt": r.get("rt"), "rule": r["id"],
                    "desc": r.get("desc", ""), "qual": r.get("qual") or r.get("rt"),
                    "color": r.get("color") or "", "s": s, "e": e, "n": n + 1,
                    "label": _unit_label(u), "unit": u["key"], "phase": u["kind"],
                    "actype": leg.get("actype", ""), "ftype": leg.get("ftype", ""),
                    "loc": r.get("location", "") or "",
                })
    return tasks


# ── static rules ────────────────────────────────────────────────────────────
def static_tasks(rules: List[dict], rts=None, week_start_wd: int = 1) -> List[dict]:
    tasks = []
    for r in rules:
        if not _yes(r.get("active", True)) or (rts is not None and r.get("rt") not in rts):
            continue
        s0, e0 = hm(r.get("start", "00:00")), hm(r.get("end", "00:00"))
        if e0 <= s0:
            e0 += 1440
        wds = str(r.get("weekdays", "*") or "*").strip()
        for day in range(7):
            wd = day + 1
            if wds not in ("", "*") and str(wd) not in wds:
                continue
            for n in range(int(_num(r.get("count"), 1) or 0)):
                tasks.append({"kind": "static", "rt": r.get("rt"), "rule": r["id"],
                              "desc": r.get("desc", ""), "qual": r.get("qual") or r.get("rt"),
                              "color": r.get("color") or "",
                              "s": day * 1440 + s0 - int(_num(r.get("setup"), 0) or 0),
                              "e": day * 1440 + e0 + int(_num(r.get("cleanup"), 0) or 0),
                              "n": n + 1, "label": r.get("desc", ""), "unit": f"static{r['id']}_{day}",
                              "phase": "Static", "loc": r.get("location", "") or ""})
    return tasks


# ── multi-flight rules ──────────────────────────────────────────────────────
def multi_tasks(rules: List[dict], flights: List[dict], groups, rts=None) -> List[dict]:
    tasks = []
    for r in rules:
        if not _yes(r.get("active", True)) or (rts is not None and r.get("rt") not in rts):
            continue
        phase = r.get("phase", "Departure")
        factor = _num(r.get("factor"), 1.0) or 0.0
        basis = r.get("basis", "flights")
        s_off, e_off = int(_num(r.get("start"), -120)), int(_num(r.get("end"), 0))
        lo = -2 * 1440
        acc = np.zeros((WEEK_MIN + 4 * 1440) // INTERVAL)
        n_fl = 0
        for f in flights:
            if not f["in_week"]:
                continue
            if phase == "Arrival" and f["ad"] != "A":
                continue
            if phase == "Departure" and f["ad"] != "D":
                continue
            if not match(f, r, groups):
                continue
            w = factor * (f.get("pax", 0) / 100.0 if basis == "pax" else 1.0)
            a, b = f["t"] + s_off, f["t"] + e_off
            if b <= a:
                continue
            ia, ib = (a - lo) // INTERVAL, -(-(b - lo) // INTERVAL)
            acc[max(0, ia):max(0, ib)] += w
            n_fl += 1
        if not n_fl:
            continue
        need = np.ceil(acc - 1e-9).astype(int)
        gap = int(_num(r.get("fill_gap"), 0) or 0) // INTERVAL
        min_len = int(_num(r.get("min_len"), 0) or 0)
        for level in range(1, int(need.max()) + 1):
            on = need >= level
            # fill small gaps
            if gap:
                i = 0
                while i < len(on):
                    if not on[i]:
                        j = i
                        while j < len(on) and not on[j]:
                            j += 1
                        if 0 < i and j < len(on) and (j - i) <= gap:
                            on[i:j] = True
                        i = j
                    else:
                        i += 1
            i = 0
            while i < len(on):
                if on[i]:
                    j = i
                    while j < len(on) and on[j]:
                        j += 1
                    s, e = lo + i * INTERVAL, lo + j * INTERVAL
                    if e - s >= max(min_len, INTERVAL):
                        tasks.append({"kind": "multi", "rt": r.get("rt"), "rule": r["id"],
                                      "desc": r.get("desc", ""),
                                      "qual": r.get("qual") or r.get("rt"),
                                      "color": r.get("color") or "", "s": int(s), "e": int(e),
                                      "n": level, "label": r.get("desc", ""),
                                      "unit": f"multi{r['id']}", "phase": phase, "loc": ""})
                    i = j
                else:
                    i += 1
    return tasks


# ── orchestration ───────────────────────────────────────────────────────────
def calculate(scn: dict, rts: List[str], options: Optional[dict] = None) -> Dict[str, List[dict]]:
    """Run the workload calculation for the selected resource types.

    Returns {rt: [tasks]} with ids assigned.
    """
    from .basedata import group_index
    o = options or {}
    from .flightops import planning_flights
    groups = group_index(scn["basedata"])
    flights = planning_flights(scn)
    rules = scn["rules"]
    sel = set(rts)
    all_tasks = []
    if o.get("static", True):
        all_tasks += static_tasks(rules.get("static", []), sel)
    if o.get("single", True):
        all_tasks += single_tasks(rules.get("single", []), flights, groups, sel,
                                  float(o.get("surcharge_pct", 0) or 0))
    if o.get("multi", True):
        all_tasks += multi_tasks(rules.get("multi", []), flights, groups, sel)
    if o.get("mf_model", True) and (scn.get("basedata") or {}).get("mf"):
        from .mfdemand import calculate_mf
        mf_tasks, mf_report = calculate_mf(scn, sel, log=o.get("log") or (lambda m: None),
                                           time_limit=float(o.get("mf_time_limit", 10)))
        all_tasks += mf_tasks
        o["mf_report"] = mf_report
    if o.get("presplit"):
        from .presplit import presplit
        all_tasks = presplit(all_tasks, o["presplit"])
    if o.get("smoothing"):
        from .smoothing import smooth_tasks
        all_tasks = smooth_tasks(all_tasks, o["smoothing"], log=o.get("log") or (lambda m: None))
    quals = o.get("quals")
    if quals:
        all_tasks = [t for t in all_tasks if t["qual"] in set(quals)]
    if o.get("min_len"):
        all_tasks = [t for t in all_tasks if t["e"] - t["s"] >= int(o["min_len"])]
    if o.get("days"):
        days = set(int(d) for d in o["days"])
        all_tasks = [t for t in all_tasks if (t["s"] // 1440) % 7 in days]
    circular = o.get("circular", True)
    out = defaultdict(list)
    for t in sorted(all_tasks, key=lambda x: (x["rt"], x["s"], x["e"])):
        if circular:
            shift = (t["s"] // WEEK_MIN) * WEEK_MIN
            t["s"] -= shift
            t["e"] -= shift
        out[t["rt"]].append(t)
    for rt, lst in out.items():
        for i, t in enumerate(lst):
            t["id"] = f"{rt}-{i + 1}"
    return dict(out)


def curve(tasks: List[dict], key: Optional[str] = None, circular: bool = True):
    """5-min occupancy curve(s) over the week.

    key=None → one array; key='qual' (or 'rule', 'kind') → {value: array}.
    A task counts in every interval it overlaps (never understates demand).
    """
    def build(ts):
        diff = np.zeros(N_INT + 1, dtype=int)
        for t in ts:
            a, b = int(t["s"]), int(t["e"])
            ia, ib = a // INTERVAL, -(-b // INTERVAL)
            if ib <= ia:
                continue
            if circular:
                n = ib - ia
                if n >= N_INT:
                    diff[0] += 1
                    diff[N_INT] -= 1
                    continue
                ia %= N_INT
                ib = ia + n
                if ib <= N_INT:
                    diff[ia] += 1
                    diff[ib] -= 1
                else:
                    diff[ia] += 1
                    diff[N_INT] -= 1
                    diff[0] += 1
                    diff[ib - N_INT] -= 1
            else:
                ia, ib = max(0, ia), min(N_INT, ib)
                if ib > ia:
                    diff[ia] += 1
                    diff[ib] -= 1
        return np.cumsum(diff)[:N_INT]

    if key is None:
        return build(tasks)
    grp = defaultdict(list)
    for t in tasks:
        grp[str(t.get(key, ""))].append(t)
    return {k: build(v) for k, v in sorted(grp.items())}


def task_summary(tasks: List[dict]) -> List[dict]:
    """Per rule: task count and hours per weekday."""
    agg = {}
    for t in tasks:
        k = (t["kind"], t["rule"], t["desc"], t["qual"])
        a = agg.setdefault(k, {"kind": t["kind"], "rule": t["rule"], "desc": t["desc"],
                               "qual": t["qual"], "count": 0, "hours": 0.0,
                               "per_day": [0] * 7})
        a["count"] += 1
        a["hours"] += (t["e"] - t["s"]) / 60
        a["per_day"][(t["s"] // 1440) % 7] += 1
    return sorted(agg.values(), key=lambda x: (-x["hours"]))
