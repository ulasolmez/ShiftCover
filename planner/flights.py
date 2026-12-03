"""Flight schedule: INFORM semicolon import file, rotations, filters.

Column layout of the INFORM flight import (1-based, as in
``Inform_AYT_20260803_20260811.txt``)::

     1 date YYYYMMDD        2 airline       3 flight no     4 suffix
     5 A/D                  6-10 linked flight (airline, no, suffix, date, A/D)
    11 flight type (I/D)   12 handling type (S/C/M)        13 service (P)
    15 A/C type            18 routing (origin / destination)
    19 time HHMM (local)   24 seats        28 total passengers

Times are converted to minutes since the planning-week start (Monday 00:00).
"""
from __future__ import annotations

import datetime as dt
from typing import Dict, List, Optional


def _int(v, default=0):
    try:
        return int(float(str(v).strip()))
    except Exception:
        return default


# 1-based column of every field in the INFORM import (Plan Control
# *Flight Schedule Interface Parameters*); a scenario can override them.
DEFAULT_COLUMNS = {"date": 1, "airline": 2, "number": 3, "suffix": 4, "ad": 5,
                   "link_airline": 6, "link_number": 7, "link_suffix": 8, "link_date": 9, "link_ad": 10,
                   "ftype": 11, "htype": 12, "service": 13, "actype": 15, "routing": 18,
                   "time": 19, "seats": 24, "pax": 28, "separator": ";", "date_format": "%Y%m%d"}


def parse_inform(text: str, columns: Optional[dict] = None) -> List[dict]:
    cm = dict(DEFAULT_COLUMNS)
    cm.update({k: v for k, v in (columns or {}).items() if v not in (None, "")})
    sep = cm.get("separator") or ";"
    dfmt = cm.get("date_format") or "%Y%m%d"
    ix = {k: int(v) - 1 for k, v in cm.items() if k not in ("separator", "date_format")}
    width = max(ix.values()) + 1
    flights = []
    for ln, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or sep not in line:
            continue
        c = line.split(sep)
        c += [""] * (max(46, width) - len(c))
        g = lambda k: c[ix[k]].strip() if ix.get(k, -1) >= 0 else ""
        try:
            date = dt.datetime.strptime(g("date"), dfmt).date()
        except ValueError:
            continue
        hhmm = g("time").replace(":", "").zfill(4)
        if not hhmm.isdigit():
            continue
        airline, number, suffix, ad = g("airline"), g("number"), g("suffix"), g("ad").upper()
        f = {
            "date": date.isoformat(),
            "airline": airline, "number": number, "suffix": suffix, "ad": ad,
            "ftype": g("ftype"), "htype": g("htype"), "service": g("service"),
            "actype": g("actype"), "routing": g("routing"),
            "time": f"{hhmm[:2]}:{hhmm[2:]}", "tmin": int(hhmm[:2]) * 60 + int(hhmm[2:]),
            "seats": _int(g("seats")), "pax": _int(g("pax"), _int(g("seats"))),
            "link": None,
        }
        if g("link_airline") and g("link_number"):
            try:
                ldate = dt.datetime.strptime(g("link_date"), dfmt).date().isoformat()
            except ValueError:
                ldate = f["date"]
            f["link"] = f"{g('link_airline')}{g('link_number')}{g('link_suffix')}_{ldate}_{g('link_ad').upper()}"
        f["id"] = f"{airline}{number}{suffix}_{f['date']}_{ad}"
        f["fno"] = f"{airline}{number}{suffix}"
        flights.append(f)
    return flights


def week_start_for(flights: List[dict]) -> str:
    if not flights:
        today = dt.date.today()
        return (today - dt.timedelta(days=today.weekday())).isoformat()
    first = min(dt.date.fromisoformat(f["date"]) for f in flights)
    return (first - dt.timedelta(days=first.weekday())).isoformat()


def prepare(flights: List[dict], week_start: str) -> List[dict]:
    """Attach absolute minutes, weekday, rotation partner and ground time."""
    ws = dt.date.fromisoformat(week_start)
    by_id = {f["id"]: f for f in flights}
    for f in flights:
        d = dt.date.fromisoformat(f["date"])
        f["day"] = (d - ws).days
        f["wd"] = d.isoweekday()            # 1 = Mon … 7 = Sun
        f["t"] = f["day"] * 1440 + f["tmin"]
        f["in_week"] = 0 <= f["day"] < 7
        f["partner"] = None
        f["gt"] = None
    for f in flights:
        p = by_id.get(f["link"]) if f.get("link") else None
        if p is not None and p["ad"] != f["ad"]:
            f["partner"] = p["id"]
    for f in flights:
        if f["partner"]:
            p = by_id[f["partner"]]
            a, d = (f, p) if f["ad"] == "A" else (p, f)
            f["gt"] = d["t"] - a["t"]
    return flights


def rotations(flights: List[dict]) -> List[dict]:
    """Arrival+departure pairs plus single legs, for the flight Gantt."""
    by_id = {f["id"]: f for f in flights}
    out, seen = [], set()
    for f in sorted(flights, key=lambda x: x["t"]):
        if f["id"] in seen:
            continue
        seen.add(f["id"])
        if f["partner"] and f["partner"] in by_id:
            p = by_id[f["partner"]]
            seen.add(p["id"])
            a, d = (f, p) if f["ad"] == "A" else (p, f)
            out.append({"id": a["id"] + "|" + d["id"], "arr": a["id"], "dep": d["id"],
                        "excluded": bool(a.get("excluded") or d.get("excluded")),
                        "s": a["t"], "e": d["t"], "label": f"{a['fno']}/{d['fno']}",
                        "actype": d["actype"] or a["actype"], "airline": a["airline"],
                        "from": a["routing"], "to": d["routing"], "gt": d["t"] - a["t"],
                        "ftype": d["ftype"] or a["ftype"]})
        else:
            # single leg: block of the default ground time (ground-time rules)
            gt = int(f.get("def_gt") or 40)
            s = f["t"] - (0 if f["ad"] == "A" else gt)
            out.append({"id": f["id"], "arr": f["id"] if f["ad"] == "A" else None,
                        "excluded": bool(f.get("excluded")),
                        "dep": f["id"] if f["ad"] == "D" else None,
                        "s": s, "e": s + gt, "label": f["fno"], "actype": f["actype"],
                        "airline": f["airline"],
                        "from": f["routing"] if f["ad"] == "A" else "",
                        "to": f["routing"] if f["ad"] == "D" else "", "gt": None,
                        "ftype": f["ftype"]})
    return out


def assign_lanes(items: List[dict], gap: int = 10) -> int:
    """Greedy interval packing into lanes (help locations); returns lane count."""
    ends: List[int] = []
    for it in sorted(items, key=lambda x: (x["s"], x["e"])):
        for i, e in enumerate(ends):
            if e + gap <= it["s"]:
                ends[i] = it["e"]
                it["lane"] = i
                break
        else:
            it["lane"] = len(ends)
            ends.append(it["e"])
    return len(ends)


# ── criteria matching (shared with the task-rule engine and flight filters) ─
def _vals(v) -> Optional[set]:
    """'*' / '' → None (no restriction); 'A,B' → {'A','B'}."""
    if v is None:
        return None
    s = str(v).strip()
    if s in ("", "*"):
        return None
    return {x.strip().upper() for x in s.split(",") if x.strip()}


def match(f: dict, crit: dict, groups: Dict[str, Dict[str, set]]) -> bool:
    """Does flight ``f`` satisfy the attribute criteria of a rule / filter?

    Handling type 1/2/3 (ftype, htype, service) and weekdays accept codes or
    GroundStar group names (e.g. NO_MILITARY, P_F_T, WORKDAYS); ``not_*``
    fields exclude; ``fn_group`` selects a flight-number group."""
    def expand(field, kind):
        allowed = _vals(crit.get(field))
        if allowed is None:
            return None
        g = {k.upper(): {m.upper() for m in v} for k, v in groups.get(kind, {}).items()}
        out = set()
        for a in allowed:
            out |= g.get(a, {a})
        return out

    def one(field, value, kind=None):
        allowed = expand(field, kind) if kind else _vals(crit.get(field))
        return allowed is None or str(value).upper() in allowed

    def grp(field, kind, value):
        allowed = _vals(crit.get(field))
        if allowed is None:
            return True
        v = str(value).upper()
        return any(gname.upper() in allowed and v in {m.upper() for m in members}
                   for gname, members in groups.get(kind, {}).items())

    def not_one(field, value, kind=None):
        bad = expand(field, kind) if kind else _vals(crit.get(field))
        return bad is not None and str(value).upper() in bad

    if not one("airline", f["airline"]):
        return False
    if not grp("airline_group", "airline", f["airline"]):
        return False
    if not one("ftype", f["ftype"], "ftype"):
        return False
    if not one("htype", f["htype"], "htype"):
        return False
    if not one("service", f.get("service", ""), "service"):
        return False
    if not one("actype", f["actype"]):
        return False
    if not grp("actype_group", "actype", f["actype"]):
        return False
    if not one("routing", f["routing"]):
        return False
    if not grp("routing_group", "routing", f["routing"]):
        return False
    if not one("trip", f["number"]) and not one("trip", f["fno"]):
        return False
    if not_one("not_airline", f["airline"]) or not_one("not_ftype", f["ftype"], "ftype") \
            or not_one("not_htype", f["htype"], "htype") or not_one("not_service", f.get("service", ""), "service"):
        return False
    if _vals(crit.get("not_actype_group")) is not None and grp("not_actype_group", "actype", f["actype"]):
        return False
    fg = str(crit.get("fn_group", "") or "").strip().upper()
    if fg and fg != "*":
        members = {m.upper() for m in groups.get("fn", {}).get(fg, set())} | \
                  {m.upper() for k, v in groups.get("fn", {}).items() if k.upper() == fg for m in v}
        spec = (groups.get("fn_text") or {}).get(fg)
        hit = f["fno"].upper() in members or f"{f['airline']}{f['number']}".upper() in members
        if not hit and spec:
            airlines, nums = spec
            al = str(f["airline"]).upper()
            try:
                n = int("".join(ch for ch in str(f["number"]) if ch.isdigit()) or -1)
            except ValueError:
                n = -1
            hit = al in airlines or any(al == a and lo <= n <= hi for a, lo, hi in nums)
        if not hit:
            return False
    wd = str(crit.get("weekdays", "*") or "*").strip()
    if wd not in ("", "*"):
        if any(ch.isalpha() for ch in wd):
            g = {k.upper(): v for k, v in groups.get("weekday", {}).items()}
            days = set()
            for tok in wd.replace(";", ",").split(","):
                tok = tok.strip().upper()
                days |= set(g.get(tok, set())) if tok in g else set(ch for ch in tok if ch.isdigit())
            if str(f.get("wd", "")) not in days:
                return False
        elif str(f.get("wd", "")) not in wd:
            return False
    return True


def filter_flights(flights: List[dict], flt: Optional[dict], groups) -> List[dict]:
    if not flt:
        return flights
    out = []
    for f in flights:
        if not match(f, flt, groups):
            continue
        if flt.get("ad") and flt["ad"] not in ("*", f["ad"]):
            continue
        out.append(f)
    return out


def auto_join(flights: List[dict], min_gt: int = 25, max_gt: int = 300,
              criteria=("airline", "actype")) -> int:
    """Join unlinked arrivals and departures into rotations.

    Plan Control *Join Flights* (``PBJoinFlights``: join criteria, min./max.
    ground time).  Instead of joining greedily flight by flight, all
    candidates are matched at once (min-cost flow, OR-Tools): as many
    rotations as possible, then the smallest total ground time; only pairs
    whose ground time is in range and whose criteria fields agree.  Returns the number of rotations
    created.
    """
    import bisect
    from ortools.graph.python import min_cost_flow
    arr = [f for f in flights if f["ad"] == "A" and not f.get("partner")]
    dep = [f for f in flights if f["ad"] == "D" and not f.get("partner")]
    if not arr or not dep:
        return 0
    BONUS = 10 ** 5                     # every match is worth more than any ground time
    mcf = min_cost_flow.SimpleMinCostFlow()
    src, snk = 0, 1
    A0, D0 = 2, 2 + len(arr)
    dep_sorted = sorted(range(len(dep)), key=lambda j: dep[j]["t"])
    dts = [dep[j]["t"] for j in dep_sorted]
    pairs = {}
    for i, a in enumerate(arr):
        mcf.add_arc_with_capacity_and_unit_cost(src, A0 + i, 1, 0)
        mcf.add_arc_with_capacity_and_unit_cost(A0 + i, snk, 1, 0)          # stays unlinked
        lo = bisect.bisect_left(dts, a["t"] + min_gt)
        hi = bisect.bisect_right(dts, a["t"] + max_gt)
        for jj in range(lo, hi):
            j = dep_sorted[jj]
            d = dep[j]
            if all(str(a.get(c, "")).upper() == str(d.get(c, "")).upper() for c in criteria):
                arc = mcf.add_arc_with_capacity_and_unit_cost(A0 + i, D0 + j, 1, int(d["t"] - a["t"]) - BONUS)
                pairs[arc] = (i, j)
    for j in range(len(dep)):
        mcf.add_arc_with_capacity_and_unit_cost(D0 + j, snk, 1, 0)
    mcf.set_node_supply(src, len(arr))
    mcf.set_node_supply(snk, -len(arr))
    if mcf.solve() != mcf.OPTIMAL:
        return 0
    n = 0
    for arc, (i, j) in pairs.items():
        if mcf.flow(arc) <= 0:
            continue
        a, d = arr[i], dep[j]
        a["partner"], d["partner"] = d["id"], a["id"]
        a["link"], d["link"] = d["id"], a["id"]         # survives save / reload
        a["gt"] = d["gt"] = d["t"] - a["t"]
        a["auto_joined"] = d["auto_joined"] = True
        n += 1
    return n
