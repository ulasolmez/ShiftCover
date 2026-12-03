"""Multi-flight demand: markets, arrival profiles, service times, queue lengths.

Plan Control equivalent
-----------------------
Base data *Multi-Flight Rules* (GS Planning Base Data Description, ch.
Multi-Flight Rules) evaluated in the planning run, with the demand curve
smoothed by ``optMFsmoothingDll``:

* **Markets** match each flight (airline / group, flight type, phase,
  weekday, A/C type, routing, time window …; highest priority wins) to an
  *arrival profile* ``NAME;from;to;pct;from;to;pct…`` (minutes relative to
  the flight event).
* **Service Times (or Factors)** per service class / group (most specific
  rule wins): either *service time* minutes per passenger / bag (the
  reference field) → work minutes distributed by the profile, or a *factor*
  = resources per flight while the profile is open.
* **Deductions** reduce the reference field (fraction 0–1 or absolute).
* **Team sizes** multiply the resulting counters by the team.
* **Queue length** = how many minutes a unit of work may wait (passenger
  waiting time); the work must still be done before the profile closes.
* **Min./Max. demand** (Occupations) bound the number of open counters in a
  weekday/time window.

optMFsmoothing builds a network-flow LP (rows like ``InEqualsOutPlusOverflow``,
``FlowGEStartEndPax``, ``Smoothing``) and rounds it.  Here the same model is
solved directly as an integer program with CP-SAT: integer counters per
5-minute interval, work flows from its arrival interval to any interval up to
the queue length later (never after closure), capacity 5 work-minutes per
counter per interval, objective = counter-minutes + a small penalty per
counter opened/closed (smooth staffing) + a large penalty for work that
cannot be served within the max. occupation.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

INTERVAL = 5
WEEK_INT = 7 * 1440 // INTERVAL
PHASES = {1: "Departure", 2: "Arrival", 3: "Groundtime", 4: "Ground. Dep.", 5: "Ground. Arr."}
WEEKDAY_IDS = {1: 7, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6}     # Access Weekdays AutoId → ISO

# Defaults used when a market names a profile that is not loaded
# (the .prf files live on the Plan Control server, not in the base data).
DEFAULT_PROFILE_PAX = [(-150, -120, 15.0), (-120, -90, 30.0), (-90, -60, 35.0), (-60, -40, 20.0)]
DEFAULT_PROFILE_FACTOR = [(-150, -40, 100.0)]


# ── base data import ────────────────────────────────────────────────────────
def import_mf(db, rows, ids) -> dict:
    """Read the multi-flight tables of a base-data .mdb into plain dicts."""
    def code(kind, v):
        return ids.get(kind, {}).get(v, "") if v not in (None, "", 0) else ""

    ref = {r.get("AutoId"): str(r.get("Internal Name") or "") for r in rows(db, "Reference Fields")}
    wd_name = {r.get("AutoId"): r.get("Day Number") for r in rows(db, "Weekdays")}

    def hhmm(v):
        if v in (None, ""):
            return ""
        try:
            return v.strftime("%H:%M")
        except AttributeError:
            return str(v)

    markets = []
    for r in rows(db, "Markets"):
        if not r.get("ABBREVIATION"):
            continue
        wd = wd_name.get(r.get("Day of Week"))
        markets.append({
            "code": str(r["ABBREVIATION"]).strip(), "name": str(r.get("Name") or "").strip(),
            "profile": str(r.get("PROFILE") or r["ABBREVIATION"]).strip(),
            "rt": code("rt", r.get("Resource_Ref")), "sc": code("sc", r.get("Service Class")),
            "sg": code("sg", r.get("Service_Group_Ref")), "phase": PHASES.get(r.get("Phase"), "Departure"),
            "airline": code("airline", r.get("Airline")) or "*",
            "airline_group": code("airline_group", r.get("Airline Group")) or "*",
            "ftype": code("ftype", r.get("FlightType")) or "*",
            "actype": code("actype", r.get("A/C Type")) or "*",
            "actype_group": code("actype_group", r.get("A/C Type Group")) or "*",
            "routing": code("routing", r.get("Routing")) or "*",
            "routing_group": code("routing_group", r.get("Routing Group")) or "*",
            "trip": str(r.get("FLIGHTNO") or "*") or "*",
            "weekdays": str(wd) if wd else "*",
            "from": hhmm(r.get("From")), "to": hhmm(r.get("To")),
            "priority": int(r.get("Priority") or 0), "active": True,
        })
    service_times = []
    for r in rows(db, "Service Times"):
        wd = wd_name.get(r.get("Day of Week"))
        service_times.append({
            "rt": code("rt", r.get("Resource")), "sc": code("sc", r.get("Service Class")),
            "sg": code("sg", r.get("Service Group")), "phase": PHASES.get(r.get("Phase"), "*"),
            "ftype": code("ftype", r.get("FlightType")) or "*",
            "htype": code("htype", r.get("Handling Type")) or "*",
            "routing": code("routing", r.get("Routing")) or "*",
            "routing_group": code("routing_group", r.get("Routing Group")) or "*",
            "actype": code("actype", r.get("ACType_Ref")) or "*",
            "actype_group": code("actype_group", r.get("ACTypeGroup_Ref")) or "*",
            "weekdays": str(wd) if wd else "*",
            "from": hhmm(r.get("From")), "to": hhmm(r.get("To")),
            "ref_field": ref.get(r.get("Reference Field"), ""),
            "service_time": r.get("Service Time") or "", "factor": r.get("Factor") or "",
            "priority": int(r.get("Priority") or 0),
        })
    queue = [{"rt": code("rt", r.get("Resource")), "sc": code("sc", r.get("Service Class")),
              "sg": code("sg", r.get("Service Group")),
              "queue_length": int(r.get("QUEUE LENGTH") or 0),
              "service_level": r.get("Service Level") or ""} for r in rows(db, "Queue Lengths")]
    occ = []
    for r in rows(db, "Occupations"):
        wd = wd_name.get(r.get("Day"))
        occ.append({"sc": code("sc", r.get("Service_Class_Ref")), "sg": code("sg", r.get("Service_Group_Ref")),
                    "weekdays": str(wd) if wd else "*", "start": hhmm(r.get("Start_Time")) or "00:00",
                    "end": hhmm(r.get("End_Time")) or "24:00",
                    "min": r.get("Min_Count") or "", "max": r.get("Max_Count") or ""})
    teams = [{"sc": code("sc", r.get("Service Class")), "sg": code("sg", r.get("Service Group")),
              "size": int(r.get("TEAM SIZE") or 1)} for r in rows(db, "Team Sizes")]
    deductions = []
    for r in rows(db, "Deductions"):
        deductions.append({"rt": code("rt", r.get("Resource")), "market": str(r.get("Market") or ""),
                           "ref_field": ref.get(r.get("Reference Field"), ""),
                           "deduction": r.get("Deduction") or 0})
    return {"markets": markets, "service_times": service_times, "queue_lengths": queue,
            "occupations": occ, "team_sizes": teams, "deductions": deductions, "profiles": {}}


# ── arrival profiles ────────────────────────────────────────────────────────
def parse_profiles(text: str) -> Dict[str, List[Tuple[int, int, float]]]:
    """Plan Control ``.prf`` text → {name: [(from, to, pct), …]}."""
    out = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(";")]
        name, vals = parts[0], parts[1:]
        segs = []
        for i in range(0, len(vals) - 2, 3):
            try:
                a, b = int(float(vals[i])), int(float(vals[i + 1]))
                p = float(vals[i + 2].rstrip("%").replace(",", "."))
            except ValueError:
                continue
            if b > a:
                segs.append((a, b, p))
        if name and segs:
            out[name] = segs
    return out


def format_profiles(profiles: Dict[str, List]) -> str:
    lines = []
    for name, segs in profiles.items():
        parts = [name]
        for a, b, p in segs:
            parts += [str(int(a)), str(int(b)), f"{p:g}%"]
        lines.append(";".join(parts))
    return "\n".join(lines)


# ── matching ────────────────────────────────────────────────────────────────
def _hm(v, default):
    if v in (None, ""):
        return default
    h, m = str(v).split(":")[:2]
    return int(h) * 60 + int(m)


def _in_clock(f, rule) -> bool:
    a, b = _hm(rule.get("from"), None), _hm(rule.get("to"), None)
    if a is None or b is None or (a == 0 and b in (0, 1439, 1440)):
        return True
    t = f["tmin"]
    return a <= t <= b if a <= b else (t >= a or t <= b)


def _phase_ok(f, phase) -> bool:
    if phase in ("*", "", None):
        return True
    if phase.startswith("Ground"):
        return f["ad"] == ("A" if phase.endswith("Arr.") else "D")
    if phase == "Groundtime":
        return True
    return f["ad"] == ("A" if phase == "Arrival" else "D")


def _specificity(rule) -> int:
    return sum(1 for k, v in rule.items() if k in (
        "airline", "airline_group", "ftype", "htype", "actype", "actype_group", "routing",
        "routing_group", "trip", "weekdays") and str(v).strip() not in ("", "*"))


def market_for(f, markets, groups, rts=None):
    from .flights import match
    best = None
    for m in markets:
        if not m.get("active", True) or (rts and m.get("rt") not in rts):
            continue
        if not _phase_ok(f, m.get("phase")) or not _in_clock(f, m) or not match(f, m, groups):
            continue
        key = (m.get("priority", 0), _specificity(m))
        if best is None or key > best[0]:
            best = (key, m)
    return best[1] if best else None


def service_rule_for(f, market, rules, groups):
    from .flights import match
    best = None
    for r in rules:
        if r.get("rt") and market.get("rt") and r["rt"] != market["rt"]:
            continue
        if r.get("sc") and r["sc"] != market.get("sc"):
            continue
        if r.get("sg") and r["sg"] != market.get("sg"):
            continue
        if not _phase_ok(f, r.get("phase", "*")) or not _in_clock(f, r) or not match(f, r, groups):
            continue
        key = (r.get("priority", 0), _specificity(r))
        if best is None or key > best[0]:
            best = (key, r)
    return best[1] if best else None


def _ref_value(f, field) -> float:
    field = (field or "").lower()
    if field in ("noofflights", "no. of flights", ""):
        return 1.0
    for k in (field, field.replace("_", "")):
        if k in f and isinstance(f[k], (int, float)):
            return float(f[k])
    return float(f.get("pax", 0) or 0)          # passenger/bag fields → pax column


# ── demand construction ─────────────────────────────────────────────────────
def build_demands(flights, mf: dict, groups, rts=None, log=print):
    """→ {(rt, sc, sg): {'work': [(interval, minutes, deadline_interval)],
                        'factor': bool, 'flights': n, 'market': code}}"""
    profiles = dict(mf.get("profiles") or {})
    missing = set()
    out = {}
    all_rts = sorted({m.get("rt") for m in mf.get("markets", []) if m.get("rt")})
    rt_list = [r for r in all_rts if not rts or r in rts]
    for f in flights:
        if not f.get("in_week"):
            continue
        for rt in rt_list:                     # one market per flight and resource type
            _add_flight(f, rt, mf, groups, profiles, missing, out)
    if missing:
        log(f"Multi-flight: profile(s) not loaded, default used: {', '.join(sorted(x for x in missing if x))}")
    return out


def _add_flight(f, rt, mf, groups, profiles, missing, out):
    if True:
        m = market_for(f, mf.get("markets", []), groups, {rt})
        if not m:
            return
        sr = service_rule_for(f, m, mf.get("service_times", []), groups)
        if not sr:
            return
        factor = str(sr.get("factor") or "").strip() not in ("", "0", "0.0")
        prof = profiles.get(m.get("profile"))
        if not prof:
            missing.add(m.get("profile"))
            prof = DEFAULT_PROFILE_FACTOR if factor else DEFAULT_PROFILE_PAX
        key = (m["rt"], m["sc"], m["sg"])
        g = out.setdefault(key, {"work": [], "factor": factor, "flights": 0, "market": m["code"],
                                 "name": m.get("name") or m["code"]})
        g["flights"] += 1
        close = f["t"] + max(b for _, b, _ in prof)
        dl = close // INTERVAL                            # work must be done before closure
        if factor:
            level = float(sr["factor"])
            tot = max(p for _, _, p in prof) or 100.0
            for a, b, p in prof:
                for t in range(f["t"] + a, f["t"] + b, INTERVAL):
                    i = t // INTERVAL
                    g["work"].append((i, level * (p / tot) * INTERVAL, max(i, dl - 1)))
        else:
            qty = _ref_value(f, sr.get("ref_field"))
            for d in mf.get("deductions", []):
                if d.get("market") in ("", m["code"]) and (not d.get("rt") or d["rt"] == m["rt"]):
                    v = float(d.get("deduction") or 0)
                    qty = qty * (1 - v) if v <= 1 else max(0.0, qty - v)
            work = qty * float(sr.get("service_time") or 0)
            tot = sum(p for _, _, p in prof) or 100.0
            for a, b, p in prof:
                share = work * p / tot
                n = max(1, (b - a) // INTERVAL)
                for k in range(n):
                    i = (f["t"] + a) // INTERVAL + k
                    g["work"].append((i, share / n, max(i, dl - 1)))


def _bounds(mf, sc, sg) -> Tuple[np.ndarray, np.ndarray]:
    lo = np.zeros(WEEK_INT, dtype=int)
    hi = np.full(WEEK_INT, 10 ** 4, dtype=int)
    from .curverules import rule_mask
    for o in mf.get("occupations", []):
        if (o.get("sc") and o["sc"] != sc) or (o.get("sg") and o["sg"] != sg):
            continue
        mask = rule_mask({"weekdays": o.get("weekdays", "*"), "start": o.get("start") or "00:00",
                          "end": o.get("end") or "24:00"}, WEEK_INT)
        if str(o.get("min") or "").strip():
            lo[mask] = np.maximum(lo[mask], int(float(o["min"])))
        if str(o.get("max") or "").strip() and float(o["max"]) > 0:
            hi[mask] = np.minimum(hi[mask], int(float(o["max"])))
    return lo, hi


def optimise_counters(work, queue_min: int, lo: np.ndarray, hi: np.ndarray,
                      time_limit: float = 10.0, smooth_weight: float = 0.5) -> Tuple[np.ndarray, float]:
    """Counters per 5-min interval serving all work in time.

    work: [(arrival_interval, minutes, deadline_interval)] (circular week).
    Network-flow LP (as optMFsmoothing) solved with GLOP, then the counter
    curve is rounded up — rounding up never breaks a feasible flow, so the
    result serves the same work.  Returns (counters[WEEK_INT], unserved_min).
    """
    from ortools.linear_solver import pywraplp
    q = max(0, int(round(queue_min / INTERVAL)))
    buckets = defaultdict(float)
    for i, w, dl in work:
        last = min(i + q, dl) if dl >= i else i
        buckets[(i % WEEK_INT, max(0, last - i))] += w
    raw = np.zeros(WEEK_INT)
    for (i, span), w in buckets.items():
        raw[i] += w
    if raw.sum() <= 0:
        return np.maximum(lo, 0), 0.0
    if q == 0 and not (lo > 0).any() and (hi >= 10 ** 4).all():
        return np.ceil(raw / INTERVAL - 1e-9).astype(int), 0.0     # nothing to optimise
    sv = pywraplp.Solver.CreateSolver("GLOP")
    sv.SetTimeLimit(int(time_limit * 1000))
    inf = sv.infinity()
    c = [sv.NumVar(float(lo[t]), float(max(lo[t], hi[t])), "") for t in range(WEEK_INT)]
    cap = defaultdict(list)
    unserved = []
    for (i, span), w in buckets.items():
        if w <= 1e-9:
            continue
        fl = []
        for k in range(span + 1):
            f = sv.NumVar(0, inf, "")
            cap[(i + k) % WEEK_INT].append(f)
            fl.append(f)
        u = sv.NumVar(0, inf, "")
        sv.Add(sum(fl) + u == w)
        unserved.append(u)
    for t in range(WEEK_INT):
        if cap[t]:
            sv.Add(sum(cap[t]) <= INTERVAL * c[t])
    steps = []
    for t in range(WEEK_INT):
        d = sv.NumVar(0, inf, "")
        sv.Add(d >= c[t] - c[t - 1])
        sv.Add(d >= c[t - 1] - c[t])
        steps.append(d)
    obj = sv.Objective()
    for v in c:
        obj.SetCoefficient(v, 1.0)
    for d in steps:
        obj.SetCoefficient(d, smooth_weight)
    for u in unserved:
        obj.SetCoefficient(u, 100.0)
    obj.SetMinimization()
    st = sv.Solve()
    if st not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return np.clip(np.ceil(raw / INTERVAL - 1e-9).astype(int), lo, None), 0.0
    cnt = np.array([math.ceil(v.solution_value() - 1e-6) for v in c], dtype=int)
    return np.maximum(cnt, lo), float(sum(u.solution_value() for u in unserved))


def counters_to_tasks(cnt: np.ndarray, meta: dict, min_len: int = 15, fill_gap: int = 10) -> List[dict]:
    """Slice a counter curve into tasks: one task per open counter run."""
    tasks = []
    gap = fill_gap // INTERVAL
    for level in range(1, int(cnt.max()) + 1 if len(cnt) else 1):
        on = cnt >= level
        if gap:
            i = 0
            while i < len(on):
                if not on[i]:
                    j = i
                    while j < len(on) and not on[j]:
                        j += 1
                    if 0 < i and j < len(on) and j - i <= gap:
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
                if (j - i) * INTERVAL >= min_len:
                    tasks.append({**meta, "s": i * INTERVAL, "e": j * INTERVAL, "n": level})
                i = j
            else:
                i += 1
    return tasks


def calculate_mf(scn: dict, rts, log: Callable[[str], None] = print, time_limit: float = 10.0):
    """Multi-flight tasks for the selected resource types.

    Returns (tasks, report) where report lists, per service class/group, the
    raw work hours, flights, queue length, counter-hours and peak.
    """
    from .basedata import group_index
    mf = (scn.get("basedata") or {}).get("mf") or {}
    if not mf.get("markets"):
        return [], []
    groups = group_index(scn["basedata"])
    from .flightops import planning_flights
    dem = build_demands(planning_flights(scn), mf, groups, set(rts) if rts else None, log)
    tasks, report = [], []
    for (rt, sc, sg), g in sorted(dem.items()):
        ql = next((q["queue_length"] for q in mf.get("queue_lengths", [])
                   if q.get("sc") == sc and q.get("sg") == sg and (not q.get("rt") or q["rt"] == rt)), 0)
        team = next((t["size"] for t in mf.get("team_sizes", [])
                     if t.get("sc") == sc and t.get("sg") == sg), 1) or 1
        lo, hi = _bounds(mf, sc, sg)
        cnt, unserved = optimise_counters(g["work"], ql, lo, hi, time_limit)
        cnt = cnt * int(team)
        raw = sum(w for _, w, _ in g["work"])
        report.append({"rt": rt, "sc": sc, "sg": sg, "market": g["market"], "flights": g["flights"],
                       "mode": "factor" if g["factor"] else "service time", "queue_min": ql,
                       "team": team, "work_h": round(raw / 60, 1),
                       "counter_h": round(float(cnt.sum()) * INTERVAL / 60, 1),
                       "peak": int(cnt.max()), "unserved_h": round(unserved / 60, 1)})
        meta = {"kind": "multi", "rt": rt, "rule": f"MF:{sc}", "desc": g["name"], "qual": sc or rt,
                "color": "", "label": g["name"], "unit": f"mf_{sc}_{sg}", "phase": "Multi-flight",
                "loc": ""}
        tasks += counters_to_tasks(cnt, meta)
        log(f"Multi-flight {sc}/{sg} ({rt}): {g['flights']} flights, queue {ql} min, "
            f"{raw / 60:.0f} work-h → {cnt.sum() * INTERVAL / 60:.0f} counter-h, peak {int(cnt.max())}")
    return tasks, report
