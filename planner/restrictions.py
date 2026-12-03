"""Shift restrictions and head-count rules → solver constraints.

Plan Control equivalents
------------------------
* *Shift Restrictions* grid (``ShiftRestrictionsPC.fdli`` + ``shiftrestriction``
  collection of the customer FDL): shift code / shift-type class / resource
  type / weekday filter, *Counting unit* (Shift count, Shift minutes incl.
  all breaks, Shift minutes incl. paid breaks, Break count, Shift start times,
  Shift end times, Shift types used), *Counting mode* (Starts / Ends /
  Overlaps) for an interval or a *point in time*, *Min./Max.* absolute,
  *Min./Max. %* relative to all shifts, *Min./Max. average shift length*,
  *Multi days* (count over all selected days together) and *Additional costs*
  (soft rule).  In the optimiser these are ``AbsMin/AbsMax/RelMin/RelMax/
  AvgMin/AvgMaxRestriction`` and ``ShiftNumberRestriction`` (optSPAlgData).
* *Head Count Rules* (``HeadCountRulesPC.fdli``): min./max. % of full-time
  or part-time head count, optional additional costs
  (``HeadCountRelMin/MaxConstraintSystem`` in optDemandBasedCommon).

Here they become linear constraints on the Simplex CP-SAT model (hard, or
soft with a penalty when *Additional costs* > 0), so the optimum respects
them directly instead of repairing a plan afterwards.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .curverules import _days
from .workload import hm

UNITS = {
    "shift count": "count", "count": "count",
    "shift minutes incl. all breaks": "minutes", "minutes": "minutes",
    "shift minutes incl. paid breaks": "paid_minutes", "paid minutes": "paid_minutes",
    "shift hours incl. paid breaks": "paid_minutes",
    "break count": "break_count",
    "shift start times": "start_times", "start times": "start_times",
    "shift end times": "end_times", "end times": "end_times",
    "shift types used": "types", "types": "types",
}
MODES = {"starts": "starts", "ends": "ends", "overlaps": "overlaps"}


def _yes(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "y", "x")


def _blank(v) -> bool:
    return v is None or str(v).strip() in ("", "*")


def _num(v):
    if _blank(v):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _list(v) -> List[str]:
    if _blank(v):
        return []
    return [p.strip() for p in str(v).replace(";", ",").split(",") if p.strip()]


def _time_codes(model: dict, codes: List[str], classes: List[str], code_for, rt=None) -> Optional[set]:
    """Shift codes/classes → the solver's time-based codes 'HHMM-HHMM'."""
    if not codes and not classes:
        return None
    from .shiftplan import shift_types, class_members
    types = shift_types(model, rt)
    by_code = {t["code"]: code_for(t["s"], t["dur"]) for t in types}
    wanted = set(codes)
    if classes:
        mem = class_members(model, [t["code"] for t in types])
        for c in classes:
            wanted |= set(mem.get(c, []))
    out = set()
    for c in wanted:
        if c in by_code:
            out.add(by_code[c])
        elif len(c) == 9 and c[4] == "-":          # already HHMM-HHMM
            out.add(c)
    return out


def build_specs(model: dict, rt: str, code_for) -> List[Dict]:
    """Specs for ``SolverParams.restrictions`` from the shift model tables."""
    specs: List[Dict] = []
    for r in model.get("shift_restrictions", []):
        if not _yes(r.get("active", True)):
            continue
        if not _blank(r.get("rt")) and str(r["rt"]).strip() != rt:
            continue
        spec = {
            "codes": _time_codes(model, _list(r.get("codes")), _list(r.get("classes")), code_for, rt),
            "days": _days(r.get("weekdays", "*")),
            "multi_days": _yes(r.get("multi_days", False)),
            "unit": UNITS.get(str(r.get("unit", "Shift Count")).strip().lower(), "count"),
            "mode": MODES.get(str(r.get("mode", "Starts")).strip().lower(), "starts"),
            "min": _num(r.get("min")), "max": _num(r.get("max")),
            "min_pct": _num(r.get("min_pct")), "max_pct": _num(r.get("max_pct")),
            "min_avg_len": _num(r.get("min_avg_len")), "max_avg_len": _num(r.get("max_avg_len")),
            "cost": _num(r.get("cost")) or 0.0,
        }
        if spec["unit"] == "paid_minutes" and "hours" in str(r.get("unit", "")).lower():
            for k in ("min", "max"):
                if spec[k] is not None:
                    spec[k] *= 60
        for k in ("min_avg_len", "max_avg_len"):
            if spec[k] is not None and spec[k] < 30:        # given in hours
                spec[k] *= 60
        if not _blank(r.get("point")):
            spec["point"] = hm(r["point"])
        elif not _blank(r.get("start")) or not _blank(r.get("end")):
            a = hm(r.get("start") or "00:00")
            b = hm(r.get("end") or "24:00") if str(r.get("end", "")).strip() not in ("24:00",) else 1440
            spec["window"] = (a, b)
        if spec["codes"] is not None and not spec["codes"]:
            continue                                        # filter matches no shift type
        specs.append(spec)
    # head-count rules: share of full-time / part-time shifts over the week
    ft_min_h = float(model.get("fulltime_min_hours", 7.5) or 7.5)
    for r in model.get("headcount_rules", []):
        if not _yes(r.get("active", True)):
            continue
        if not _blank(r.get("rt")) and str(r["rt"]).strip() != rt:
            continue
        part = "part" in str(r.get("contract", "Full time")).lower()
        lim = int(ft_min_h * 60)
        spec = {"codes": None, "days": list(range(7)), "multi_days": True, "unit": "count",
                "dur_range": (0, lim - 1) if part else (lim, 24 * 60),
                "min": None, "max": None,
                "min_pct": _num(r.get("min_pct")), "max_pct": _num(r.get("max_pct")),
                "cost": _num(r.get("cost")) or 0.0}
        specs.append(spec)
    return specs


def default_tables() -> Dict[str, List[dict]]:
    return {
        "shift_restrictions": [
            {"id": 1, "active": False, "desc": "Example: at most 6 shifts start 05:00–06:00",
             "rt": "*", "codes": "*", "classes": "*", "weekdays": "*", "multi_days": False,
             "unit": "Shift Count", "mode": "Starts", "start": "05:00", "end": "06:00",
             "point": "", "min": "", "max": 6, "min_pct": "", "max_pct": "",
             "min_avg_len": "", "max_avg_len": "", "cost": 0},
            {"id": 2, "active": False, "desc": "Example: at most 8 different start times a day",
             "rt": "*", "codes": "*", "classes": "*", "weekdays": "*", "multi_days": False,
             "unit": "Shift Start Times", "mode": "Starts", "start": "", "end": "",
             "point": "", "min": "", "max": 8, "min_pct": "", "max_pct": "",
             "min_avg_len": "", "max_avg_len": "", "cost": 0},
        ],
        "headcount_rules": [
            {"id": 1, "active": False, "desc": "Part-time at most 20 % of shifts", "rt": "*",
             "contract": "Part time head count", "min_pct": "", "max_pct": 20, "cost": 0},
        ],
    }
