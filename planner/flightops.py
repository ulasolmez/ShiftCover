"""Flight schedule editing — the Plan Control *Edit Flights* menu.

Plan Control (``PBFlightEditor``, ``CPBApplyDefaultAdjustValuesDlg``,
``PBJoinFlights``, ``PBGuiIncompleteFlightListDlg``, ``PBComparison*``)
lets the planner change the imported schedule before planning:

* create, edit, copy, delete flights; exclude flights from planning
* split / join / swap departures of rotations (flight links)
* default load data (``.def``): fill empty seats / passengers / load factor
  per flight criteria, highest priority rule first
* load data adjustments (``.adj``): scale existing figures (+/- %), delays
* ground time rules (``.grd``): ground time of single legs, and resetting
  linked rotations to the default ground time
* flight filters: only matching flights are used for the workload
* checking the schedule for errors (duplicates, links, unknown base data)
* exporting the schedule, copying the schedule of another scenario
* flight schedule comparison against a reference schedule

Rules are rows with the same criteria fields as the task rules (airline,
airline group, A/C type, routing, handling type, weekdays …) plus ``ad``,
``from``/``to`` (local time window) and ``priority``.  When several rules
match a flight, the highest ``priority`` wins; without priorities the most
specific rule (most criteria filled) wins, then the first row.
"""
from __future__ import annotations

import copy
import datetime as dt
from typing import Dict, Iterable, List, Optional

from .flights import match, prepare

CRITERIA = ("airline", "airline_group", "ftype", "htype", "actype", "actype_group",
            "routing", "routing_group", "trip", "weekdays")


# ── helpers ─────────────────────────────────────────────────────────────────
def _groups(scn):
    from .basedata import group_index
    return group_index(scn["basedata"])


def _hm(s) -> Optional[int]:
    s = str(s or "").strip()
    if not s or s == "*":
        return None
    if ":" in s:
        h, m = s.split(":")[:2]
        return int(h) * 60 + int(m)
    s = s.zfill(4)
    return int(s[:2]) * 60 + int(s[2:4])


def _set_abs(f: dict, t_abs: int, week_start: str):
    """Move a flight to absolute minute ``t_abs`` from the week start."""
    ws = dt.date.fromisoformat(week_start)
    d = ws + dt.timedelta(days=t_abs // 1440)
    m = t_abs % 1440
    f["date"] = d.isoformat()
    f["tmin"] = m
    f["time"] = f"{m // 60:02d}:{m % 60:02d}"


def rule_matches(f: dict, r: dict, groups) -> bool:
    if r.get("active") is False:
        return False
    if not match(f, r, groups):
        return False
    ad = str(r.get("ad", "*") or "*").upper()
    if ad not in ("*", "") and f["ad"] != ad:
        return False
    a, b = _hm(r.get("from")), _hm(r.get("to"))
    if a is not None and b is not None:
        t = f["tmin"]
        inside = a <= t < b if a <= b else (t >= a or t < b)
        if not inside:
            return False
    for k, op in (("date_from", "ge"), ("date_to", "le")):
        v = str(r.get(k) or "").strip()
        if v and v != "*":
            if op == "ge" and f["date"] < v:
                return False
            if op == "le" and f["date"] > v:
                return False
    return True


def _specificity(r: dict) -> int:
    n = sum(1 for k in CRITERIA + ("ad", "from", "date_from")
            if str(r.get(k, "*") or "*").strip() not in ("", "*"))
    return n


def best_rule(f: dict, rules: List[dict], groups) -> Optional[dict]:
    best, key = None, None
    for i, r in enumerate(rules):
        if not rule_matches(f, r, groups):
            continue
        k = (float(r.get("priority") or 0), _specificity(r), -i)
        if key is None or k > key:
            best, key = r, k
    return best


def planning_flights(scn: dict) -> List[dict]:
    """Flights used by the workload calculation: not excluded and passing
    the active flight filter (Plan Control *Activate Flight Filter*)."""
    fl = [f for f in scn["flights"] if not f.get("excluded")]
    name = scn.get("active_filter")
    if name:
        flt = next((x for x in scn.get("flight_filters", []) if x.get("name") == name), None)
        if flt:
            g = _groups(scn)
            rows = [r for r in flt.get("rows", []) if r.get("active", True) is not False]
            if rows:
                inc = [r for r in rows if not r.get("exclude")]
                exc = [r for r in rows if r.get("exclude")]
                fl = [f for f in fl
                      if (not inc or any(rule_matches(f, r, g) for r in inc))
                      and not any(rule_matches(f, r, g) for r in exc)]
    return fl


def _reprepare(scn):
    prepare(scn["flights"], scn["week_start"])
    apply_ground_times(scn, quiet=True)


def _unique_id(scn, base):
    ids = {f["id"] for f in scn["flights"]}
    if base not in ids:
        return base
    n = 2
    while f"{base}#{n}" in ids:
        n += 1
    return f"{base}#{n}"


# ── create / edit / copy / delete ───────────────────────────────────────────
EDITABLE = ("airline", "number", "suffix", "ad", "ftype", "htype", "service", "actype",
            "routing", "seats", "pax", "date", "time", "excluded", "remark")


def new_flight(scn: dict, d: dict) -> dict:
    for k in ("date", "time", "airline", "number", "ad"):
        if not str(d.get(k, "")).strip():
            raise ValueError(f"Mandatory field missing: {k}")
    tmin = _hm(d["time"])
    f = {"date": str(d["date"])[:10], "airline": d["airline"].strip().upper(),
         "number": str(d["number"]).strip(), "suffix": str(d.get("suffix", "")).strip(),
         "ad": d["ad"].strip().upper()[:1], "ftype": d.get("ftype", ""), "htype": d.get("htype", ""),
         "service": d.get("service", ""), "actype": d.get("actype", ""), "routing": d.get("routing", ""),
         "time": f"{tmin // 60:02d}:{tmin % 60:02d}", "tmin": tmin,
         "seats": int(d.get("seats") or 0), "pax": int(d.get("pax") or 0), "link": None,
         "manual": True}
    f["fno"] = f"{f['airline']}{f['number']}{f['suffix']}"
    f["id"] = _unique_id(scn, f"{f['fno']}_{f['date']}_{f['ad']}")
    scn["flights"].append(f)
    if d.get("link_to"):
        join(scn, f["id"], d["link_to"])
    _reprepare(scn)
    return f


def update_flights(scn: dict, ids: Iterable[str], d: dict) -> int:
    ids = set(ids)
    n = 0
    for f in scn["flights"]:
        if f["id"] not in ids:
            continue
        for k in EDITABLE:
            if k not in d or d[k] is None or d[k] == "":
                continue
            v = d[k]
            if k in ("seats", "pax"):
                v = int(v)
            if k == "time":
                m = _hm(v)
                f["tmin"], f["time"] = m, f"{m // 60:02d}:{m % 60:02d}"
                continue
            if k == "excluded":
                v = bool(v) and v not in ("false", "0")
            f[k] = v
        if "shift_min" in d and d["shift_min"]:
            _set_abs(f, f["day"] * 1440 + f["tmin"] + int(d["shift_min"]), scn["week_start"])
        f["fno"] = f"{f['airline']}{f['number']}{f.get('suffix', '')}"
        n += 1
    _reprepare(scn)
    return n


def delete_flights(scn: dict, ids: Optional[Iterable[str]] = None) -> int:
    if ids is None:
        n = len(scn["flights"])
        scn["flights"] = []
        return n
    ids = set(ids)
    for f in scn["flights"]:
        if f.get("link") in ids:
            f["link"] = None
    before = len(scn["flights"])
    scn["flights"] = [f for f in scn["flights"] if f["id"] not in ids]
    _reprepare(scn)
    return before - len(scn["flights"])


def copy_flights(scn: dict, ids: Iterable[str], day_offsets: List[int], keep_links=True) -> int:
    """Copy flights (and their links) by whole days — *Copy Flights*."""
    ids = set(ids)
    src = [f for f in scn["flights"] if f["id"] in ids]
    n = 0
    for off in day_offsets:
        off = int(off)
        if not off:
            continue
        idmap = {}
        new = []
        for f in src:
            g = copy.deepcopy(f)
            d = dt.date.fromisoformat(f["date"]) + dt.timedelta(days=off)
            g["date"] = d.isoformat()
            g["id"] = _unique_id(scn, f"{g['fno']}_{g['date']}_{g['ad']}")
            g["manual"] = True
            idmap[f["id"]] = g["id"]
            new.append(g)
            scn["flights"].append(g)
        for g, f in zip(new, src):
            g["link"] = idmap.get(f.get("link")) if keep_links else None
        n += len(new)
    _reprepare(scn)
    return n


def set_excluded(scn: dict, ids: Iterable[str], excluded=True) -> int:
    ids = set(ids)
    n = 0
    for f in scn["flights"]:
        if f["id"] in ids:
            f["excluded"] = bool(excluded)
            n += 1
    return n


# ── links ───────────────────────────────────────────────────────────────────
def join(scn: dict, a_id: str, d_id: str):
    by = {f["id"]: f for f in scn["flights"]}
    a, d = by[a_id], by[d_id]
    if a["ad"] == d["ad"]:
        raise ValueError("Join needs one arrival and one departure.")
    if a["ad"] == "D":
        a, d = d, a
    for f in (a, d):
        old = by.get(f.get("link") or f.get("partner") or "")
        if old is not None and old["id"] not in (a["id"], d["id"]):
            old["link"] = None
    a["link"], d["link"] = d["id"], a["id"]
    _reprepare(scn)
    if d["t"] <= a["t"]:
        a["link"] = d["link"] = None
        _reprepare(scn)
        raise ValueError("The departure must be after the arrival.")


def split(scn: dict, ids: Optional[Iterable[str]] = None) -> int:
    """Split rotations into single legs — *Split* / batch *SplitFlights*."""
    sel = None if ids is None else set(ids)
    by = {f["id"]: f for f in scn["flights"]}
    n = 0
    for f in scn["flights"]:
        if f.get("partner") and (sel is None or f["id"] in sel or f["partner"] in sel):
            p = by.get(f["partner"])
            f["link"] = None
            if p is not None:
                p["link"] = None
            n += 1
    _reprepare(scn)
    return n // 2 if sel is None else n


def swap_departures(scn: dict, a1: str, a2: str):
    """Exchange the departures of two rotations — *Swap Departures*."""
    by = {f["id"]: f for f in scn["flights"]}
    x, y = by[a1], by[a2]
    if x["ad"] == "D":
        x = by[x["partner"]]
    if y["ad"] == "D":
        y = by[y["partner"]]
    dx, dy = by.get(x.get("partner") or ""), by.get(y.get("partner") or "")
    if dx is None or dy is None:
        raise ValueError("Both flights must be part of a rotation.")
    x["link"], dy["link"] = dy["id"], x["id"]
    y["link"], dx["link"] = dx["id"], y["id"]
    _reprepare(scn)
    for a in (x, y):
        if a.get("partner") is None or by[a["partner"]]["t"] <= a["t"]:
            raise ValueError("Swap would put a departure before its arrival; undo with another swap.")


def persist_links(scn: dict):
    """Write partners found by *Join automatically* into the link field so
    they survive saving and re-loading."""
    for f in scn["flights"]:
        if f.get("partner"):
            f["link"] = f["partner"]


# ── load data ───────────────────────────────────────────────────────────────
def _target(scn, ids):
    if ids is None:
        return scn["flights"]
    ids = set(ids)
    return [f for f in scn["flights"] if f["id"] in ids]


def apply_defaults(scn: dict, rules: List[dict], ids=None, overwrite=False,
                   zero_is_empty=True) -> Dict[str, int]:
    """Default load data: fill empty seats / passengers per best rule.

    Rule fields: ``seats``, ``pax``, ``lf`` (load factor % → pax = seats × lf)
    and ``delay`` (minutes added to the scheduled time)."""
    g = _groups(scn)
    st = {"matched": 0, "seats": 0, "pax": 0, "delayed": 0}
    empty = (lambda v: v in (None, "") or (zero_is_empty and int(v or 0) == 0))
    for f in _target(scn, ids):
        r = best_rule(f, rules, g)
        if not r:
            continue
        st["matched"] += 1
        f.setdefault("orig", {"seats": f["seats"], "pax": f["pax"], "time": f["time"], "date": f["date"]})
        if str(r.get("seats", "")).strip() not in ("", "*") and (overwrite or empty(f["seats"])):
            f["seats"] = int(float(r["seats"]))
            st["seats"] += 1
        pax = None
        if str(r.get("pax", "")).strip() not in ("", "*"):
            pax = int(float(r["pax"]))
        elif str(r.get("lf", "")).strip() not in ("", "*") and f["seats"]:
            pax = int(round(f["seats"] * float(r["lf"]) / 100.0))
        if pax is not None and (overwrite or empty(f["pax"]) or f["pax"] == f["seats"] and r.get("lf")):
            f["pax"] = pax
            st["pax"] += 1
        if str(r.get("delay", "")).strip() not in ("", "*", "0"):
            _set_abs(f, f["day"] * 1440 + f["tmin"] + int(float(r["delay"])), scn["week_start"])
            st["delayed"] += 1
    _reprepare(scn)
    return st


def apply_adjustments(scn: dict, rules: List[dict], ids=None) -> Dict[str, int]:
    """Load data adjustments: change existing figures by +/- % (and delays)."""
    g = _groups(scn)
    st = {"matched": 0, "changed": 0}
    for f in _target(scn, ids):
        r = best_rule(f, rules, g)
        if not r:
            continue
        st["matched"] += 1
        f.setdefault("orig", {"seats": f["seats"], "pax": f["pax"], "time": f["time"], "date": f["date"]})
        ch = False
        for fld, key in (("pax", "pax_pct"), ("seats", "seats_pct")):
            v = str(r.get(key, "")).strip()
            if v not in ("", "*", "0") and f[fld]:
                f[fld] = max(0, int(round(f[fld] * (1 + float(v) / 100.0))))
                ch = True
        if r.get("cap_at_seats") and f["seats"] and f["pax"] > f["seats"]:
            f["pax"] = f["seats"]
        if str(r.get("delay", "")).strip() not in ("", "*", "0"):
            _set_abs(f, f["day"] * 1440 + f["tmin"] + int(float(r["delay"])), scn["week_start"])
            ch = True
        st["changed"] += ch
    _reprepare(scn)
    return st


def restore_load_data(scn: dict, ids=None) -> int:
    n = 0
    for f in _target(scn, ids):
        o = f.pop("orig", None)
        if o:
            f["seats"], f["pax"], f["time"], f["date"] = o["seats"], o["pax"], o["time"], o["date"]
            f["tmin"] = _hm(f["time"])
            n += 1
    _reprepare(scn)
    return n


# ── ground times ────────────────────────────────────────────────────────────
DEFAULT_GT = 45


def apply_ground_times(scn: dict, quiet=False) -> int:
    """Ground time of single legs (no flight link) from the ground-time rules."""
    rules = (scn.get("flight_rules") or {}).get("groundtime") or []
    default = int((scn.get("flight_rules") or {}).get("default_gt", DEFAULT_GT) or DEFAULT_GT)
    g = _groups(scn) if rules else {}
    n = 0
    for f in scn["flights"]:
        if f.get("partner"):
            f.pop("def_gt", None)
            continue
        r = best_rule(f, rules, g) if rules else None
        f["def_gt"] = int(float(r["gt"])) if r and str(r.get("gt", "")).strip() else default
        n += 1
    return n


def set_default_ground_time(scn: dict, ids: Iterable[str], minutes: Optional[int] = None) -> int:
    """*Set to Default Ground Time*: move the departure of each selected
    rotation to arrival + ground time (rule, or ``minutes``)."""
    rules = (scn.get("flight_rules") or {}).get("groundtime") or []
    default = int((scn.get("flight_rules") or {}).get("default_gt", DEFAULT_GT) or DEFAULT_GT)
    g = _groups(scn)
    by = {f["id"]: f for f in scn["flights"]}
    n, seen = 0, set()
    for i in ids:
        f = by.get(i)
        if not f or not f.get("partner"):
            continue
        a, d = (f, by[f["partner"]]) if f["ad"] == "A" else (by[f["partner"]], f)
        if a["id"] in seen:
            continue
        seen.add(a["id"])
        gt = minutes
        if gt is None:
            r = best_rule(a, rules, g)
            gt = int(float(r["gt"])) if r and str(r.get("gt", "")).strip() else default
        _set_abs(d, a["t"] + int(gt), scn["week_start"])
        n += 1
    _reprepare(scn)
    return n


# ── checking ────────────────────────────────────────────────────────────────
def check_schedule(scn: dict) -> List[dict]:
    """*Checking the Flight Schedule for Errors* / *Incomplete Flight Data*."""
    bd = scn["basedata"]
    known = {k: {str(r.get("code", "")).upper() for r in bd.get(t, [])}
             for k, t in (("airline", "airlines"), ("actype", "actypes"), ("routing", "routings"))}
    out = []
    seen = {}
    by = {f["id"]: f for f in scn["flights"]}

    def add(f, kind, msg):
        out.append({"id": f["id"], "flight": f["fno"], "date": f["date"], "time": f["time"],
                    "ad": f["ad"], "kind": kind, "message": msg})
    for f in scn["flights"]:
        key = (f["airline"], f["number"], f.get("suffix", ""), f["date"], f["ad"])
        if key in seen:
            add(f, "duplicate", f"Same flight number on this day as {seen[key]}")
        else:
            seen[key] = f["id"]
        for k in ("actype", "routing", "ftype"):
            if not str(f.get(k, "")).strip():
                add(f, "incomplete", f"Missing {k}")
        if not f.get("seats"):
            add(f, "incomplete", "No seats")
        if not f.get("pax"):
            add(f, "load", "No passengers (apply default load data?)")
        elif f.get("seats") and f["pax"] > f["seats"]:
            add(f, "load", f"Passengers {f['pax']} > seats {f['seats']}")
        for k, vals in known.items():
            v = str(f.get(k, "")).upper()
            if vals and v and v not in vals:
                add(f, "basedata", f"{k} {v} not in base data")
        if f.get("link") and not f.get("partner"):
            p = by.get(f["link"])
            if p is None:
                add(f, "link", f"Linked flight {f['link'].split('_')[0]} not in schedule")
            elif p["ad"] == f["ad"]:
                add(f, "link", "Linked to a flight of the same direction")
        if f.get("partner") and f["ad"] == "A":
            p = by[f["partner"]]
            if p["t"] <= f["t"]:
                add(f, "link", "Departure before arrival")
            elif p["t"] - f["t"] > 24 * 60:
                add(f, "link", f"Ground time {(p['t'] - f['t']) // 60} h")
    return out


# ── import / export ─────────────────────────────────────────────────────────
def export_inform(flights: List[dict]) -> str:
    """Write flights back in the INFORM semicolon layout read by
    :func:`planner.flights.parse_inform` (*Export Flight Schedule*)."""
    by = {f["id"]: f for f in flights}
    lines = []
    for f in sorted(flights, key=lambda x: (x["date"], x["tmin"], x["fno"])):
        c = [""] * 46
        c[0] = f["date"].replace("-", "")
        c[1], c[2], c[3], c[4] = f["airline"], f["number"], f.get("suffix", ""), f["ad"]
        p = by.get(f.get("partner") or f.get("link") or "")
        if p is not None:
            c[5], c[6], c[7], c[8], c[9] = (p["airline"], p["number"], p.get("suffix", ""),
                                            p["date"].replace("-", ""), p["ad"])
        c[10], c[11], c[12] = f.get("ftype", ""), f.get("htype", ""), f.get("service", "")
        c[14], c[17] = f.get("actype", ""), f.get("routing", "")
        c[18] = f"{f['tmin'] // 60:02d}{f['tmin'] % 60:02d}"
        c[23], c[27] = str(f.get("seats", 0)), str(f.get("pax", 0))
        lines.append(";".join(c))
    return "\r\n".join(lines) + "\r\n"


def flights_from_file(raw: bytes, filename: str) -> List[dict]:
    """Flights of a .simplex scenario or an INFORM text file."""
    if filename.lower().endswith(".simplex"):
        import gzip
        import json
        return json.loads(gzip.decompress(raw).decode("utf-8")).get("flights", [])
    from .flights import parse_inform
    for enc in ("utf-8", "cp1254", "latin-1"):
        try:
            return parse_inform(raw.decode(enc))
        except UnicodeDecodeError:
            continue
    return []


def get_schedule_from(scn: dict, flights: List[dict], mode: str = "replace") -> int:
    """*Import Flight Schedule → From Scenario* / batch *GetScheduleFromScenario*."""
    fl = [{k: v for k, v in f.items() if k not in ("day", "wd", "t", "in_week", "partner", "gt")}
          for f in flights]
    if mode == "append":
        have = {f["id"] for f in scn["flights"]}
        fl = [f for f in fl if f["id"] not in have]
        scn["flights"].extend(fl)
    else:
        scn["flights"] = fl
    _reprepare(scn)
    return len(fl)


# ── flight schedule comparison ──────────────────────────────────────────────
CMP_KEYS = {"flight_weekday": lambda f: (f["fno"], f["ad"], f.get("wd")),
            "flight_date": lambda f: (f["fno"], f["ad"], f["date"]),
            "flight_only": lambda f: (f["fno"], f["ad"])}


def compare_schedules(cur: List[dict], ref: List[dict], key: str = "flight_weekday",
                      ref_week_start: Optional[str] = None, in_week_only=True) -> dict:
    """Assign "identical" flights of two schedules and list the differences.

    Flights are matched on the key (flight number, A/D and weekday by
    default); among several candidates the closest scheduled time wins."""
    kf = CMP_KEYS.get(key, CMP_KEYS["flight_weekday"])
    if ref and "wd" not in ref[0]:
        for f in ref:
            f["wd"] = dt.date.fromisoformat(f["date"]).isoweekday()
    cur = [f for f in cur if f.get("in_week", True) or not in_week_only]
    ref = [f for f in ref if f.get("in_week", True) or not in_week_only]
    pool: Dict[tuple, List[dict]] = {}
    for f in ref:
        pool.setdefault(kf(f), []).append(f)
    matched, only_cur = [], []
    for f in sorted(cur, key=lambda x: (x["date"], x["tmin"])):
        cands = pool.get(kf(f)) or []
        if not cands:
            only_cur.append(f)
            continue
        best = min(cands, key=lambda r: abs(r["tmin"] - f["tmin"]))
        cands.remove(best)
        diff = []
        dtm = f["tmin"] - best["tmin"]
        if dtm:
            diff.append(f"time {dtm:+d} min")
        for k in ("actype", "routing", "ftype", "htype"):
            if str(f.get(k, "")) != str(best.get(k, "")):
                diff.append(f"{k} {best.get(k, '')}→{f.get(k, '')}")
        for k in ("seats", "pax"):
            if int(f.get(k) or 0) != int(best.get(k) or 0):
                diff.append(f"{k} {best.get(k, 0)}→{f.get(k, 0)}")
        matched.append({"cur": f["id"], "flight": f["fno"], "ad": f["ad"], "date": f["date"],
                        "time": f["time"], "ref_date": best["date"], "ref_time": best["time"],
                        "changes": ", ".join(diff), "dt": dtm,
                        "dpax": int(f.get("pax") or 0) - int(best.get("pax") or 0)})
    only_ref = [f for lst in pool.values() for f in lst]
    row = lambda f: {"flight": f["fno"], "ad": f["ad"], "date": f["date"], "time": f["time"],
                     "actype": f.get("actype", ""), "routing": f.get("routing", ""),
                     "pax": f.get("pax", 0)}
    return {"matched": matched, "only_current": [row(f) for f in only_cur],
            "only_reference": [row(f) for f in sorted(only_ref, key=lambda x: (x["date"], x["tmin"]))],
            "summary": {"current": len(cur), "reference": len(ref), "matched": len(matched),
                        "changed": sum(1 for m in matched if m["changes"]),
                        "only_current": len(only_cur), "only_reference": len(only_ref),
                        "pax_current": sum(int(f.get("pax") or 0) for f in cur),
                        "pax_reference": sum(int(f.get("pax") or 0) for f in ref)}}


def default_flight_rules() -> dict:
    return {"defaults": [], "adjust": [], "groundtime": [], "default_gt": DEFAULT_GT}
