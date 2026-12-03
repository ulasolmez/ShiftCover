"""Starting model for a new scenario (AYT, from the Plan Control screens).

Everything here is editable in the app; it only saves typing the first time.
* OPS rule: fitted to the GroundStar OPS workload export (Mon 10.08.2026),
  total hours within 1 % of Plan Control.
* TRF rules: check-in / boarding passenger bands from 'Edit Single-Flight
  Task Rules : INTDOM.PASSENGER SERVICES'.
* RAMP / DRIVER rules: the DIY ramp rule set re-used as an AYT starting point.
* Shift types: the OPS shift types used in the AYT shift plan wizard.
"""

OPS_SHIFT_TYPES = [
    "0030-0900", "0030-1130", "0400-1130", "0400-1430", "0400-1400", "0500-1130",
    "0500-1430", "0500-1400", "0600-1130", "0600-1730", "0600-1430", "0600-1700",
    "0600-1400", "0700-1700", "0830-2030", "0830-1730", "0930-2130", "1030-2230",
    "1030-1730", "1200-2330", "1200-2130", "1200-2030", "1400-0100", "1400-2230",
    "1400-0200", "1400-2330", "1400-2130", "1400-2030", "1630-0100", "1700-0100",
    "1700-0200", "1700-2330",
]


def _st(code, rt="*"):
    s, e = code.split("-")
    return {"code": code, "desc": code, "start": f"{s[:2]}:{s[2:]}", "end": f"{e[:2]}:{e[2:]}",
            "break_rule": "*", "fulltime": True, "rt": rt, "active": True}


def _band(i, desc, rt, ftype, lo, hi, start, end, count, qual, group, color, phase="Departure"):
    return {"id": i, "active": True, "desc": desc, "rt": rt, "phase": phase, "link": "*",
            "airline": "*", "airline_group": "*", "ftype": ftype, "htype": "*",
            "actype": "*", "actype_group": "*", "routing": "*", "routing_group": "*",
            "trip": "*", "weekdays": "*", "min_gt": "", "max_gt": "",
            "min_pax": lo, "max_pax": hi, "start": start, "end": end, "count": count,
            "setup": 0, "cleanup": 0, "qual": qual, "color": color, "group": group,
            "priority": 10, "location": "CELEBI"}


def _r(i, desc, rt, phase, start, end, count, qual, color, group="", priority=10, link="*",
       min_gt="", max_gt="", airline="*", ftype="*"):
    d = _band(i, desc, rt, ftype, "", "", start, end, count, qual, group, color, phase)
    d.update({"link": link, "min_gt": min_gt, "max_gt": max_gt, "airline": airline,
              "priority": priority, "location": ""})
    return d


def default_rules():
    single = []
    i = 1
    # OPS — one coordinator per turnaround / single leg (fitted to Plan Control)
    single += [
        _r(i, "OPS turnaround", "OPS", "Groundtime", -30, 15, 1, "OPS", "#d946ef", "OPS", link="Yes"),
        _r(i + 1, "OPS arrival only", "OPS", "Arrival", -30, 45, 1, "OPS", "#d946ef", "OPS", link="No"),
        _r(i + 2, "OPS departure only", "OPS", "Departure", -60, 15, 1, "OPS", "#d946ef", "OPS", link="No"),
    ]
    i += 3
    # TRF check-in (passenger bands) and boarding
    bands = [(1, 75, 1), (76, 150, 2), (151, 225, 3), (226, 300, 4), (301, 375, 5), (376, "", 6)]
    for lo, hi, c in bands:
        single.append(_band(i, f"Check-in Agent DOM {lo}-{hi or '+'}", "TRF", "D", lo, hi,
                            -120, -30, c, "CIA", "CI_DOM", "#2563eb")); i += 1
    for lo, hi, c in bands:
        single.append(_band(i, f"Check-in Agent INT {lo}-{hi or '+'}", "TRF", "I", lo, hi,
                            -150, -30, c, "CIA", "CI_INT", "#2563eb")); i += 1
    single.append(_band(i, "Boarding Agent DOM", "TRF", "D", "", "", -30, -5, 1, "BRD", "BRD_DOM", "#0891b2")); i += 1
    single.append(_band(i, "Boarding Agent_2 DOM", "TRF", "D", "", "", -20, -5, 1, "BRD", "BRD_DOM2", "#0891b2")); i += 1
    for lo, hi, c in [(1, 50, 1), (51, 268, 2), (269, "", 3)]:
        single.append(_band(i, f"Boarding Agent INT {lo}-{hi or '+'}", "TRF", "I", lo, hi,
                            -30, -5, c, "BRD", "BRD_INT", "#0891b2")); i += 1
    # RAMP (DIY ramp rule set as AYT starting point)
    single += [
        _r(i, "Chute worker DOM", "RAMP", "Departure", -120, -5, 1, "CW", "#a16207", "CW", ftype="D"),
        _r(i + 1, "Chute worker INT", "RAMP", "Departure", -180, -15, 1, "CW", "#a16207", "CW", ftype="I"),
        _r(i + 2, "Loading Unloading GT<=60", "RAMP", "Groundtime", 0, 0, 2, "W", "#16a34a",
           "Groundtime", link="Yes", max_gt=60),
        _r(i + 3, "Unloading GT>60 Arr", "RAMP", "Arrival", 0, 30, 2, "W", "#16a34a",
           "GT>60 A", link="Yes", min_gt=61),
        _r(i + 4, "Loading GT>60 Dep", "RAMP", "Departure", -60, 0, 2, "W", "#16a34a",
           "GT>60 D", link="Yes", min_gt=61),
        _r(i + 5, "Unloading single Arr", "RAMP", "Arrival", 0, 30, 2, "W", "#16a34a", "SL A", link="No"),
        _r(i + 6, "Loading single Dep", "RAMP", "Departure", -60, 0, 2, "W", "#16a34a", "SL D", link="No"),
        _r(i + 7, "Driver A GT<=60", "DRIVER", "Groundtime", 0, 0, 1, "DA", "#111827", "DA GT",
           link="Yes", max_gt=60),
        _r(i + 8, "Driver A Arr", "DRIVER", "Arrival", 0, 30, 1, "DA", "#111827", "DA A", link="Yes", min_gt=61),
        _r(i + 9, "Driver A Dep", "DRIVER", "Departure", -30, 0, 1, "DA", "#111827", "DA D", link="Yes", min_gt=61),
        _r(i + 10, "Driver A single Arr", "DRIVER", "Arrival", 0, 30, 1, "DA", "#111827", "DA SA", link="No"),
        _r(i + 11, "Driver A single Dep", "DRIVER", "Departure", -30, 0, 1, "DA", "#111827", "DA SD", link="No"),
    ]
    static = [
        {"id": 1, "active": True, "desc": "KOORD_1", "rt": "OPS", "start": "10:30", "end": "14:30",
         "count": 1, "qual": "OPS", "weekdays": "*", "setup": 0, "cleanup": 0, "color": "#a21caf",
         "location": ""},
        {"id": 2, "active": True, "desc": "KOORD_2", "rt": "OPS", "start": "14:30", "end": "23:59",
         "count": 1, "qual": "OPS", "weekdays": "*", "setup": 0, "cleanup": 0, "color": "#a21caf",
         "location": ""},
        {"id": 3, "active": True, "desc": "KOORD_3", "rt": "OPS", "start": "23:59", "end": "02:00",
         "count": 1, "qual": "OPS", "weekdays": "*", "setup": 0, "cleanup": 0, "color": "#a21caf",
         "location": ""},
        {"id": 4, "active": True, "desc": "KOORD_4", "rt": "OPS", "start": "02:00", "end": "10:30",
         "count": 1, "qual": "OPS", "weekdays": "*", "setup": 0, "cleanup": 0, "color": "#a21caf",
         "location": ""},
    ]
    # Static coordinators are off by default so the OPS curve matches the
    # Plan Control export (which was calculated without them).
    for s in static:
        s["active"] = False
    multi = [
        {"id": 1, "active": True, "desc": "KTK multi-flight truck drivers", "rt": "RAMP",
         "phase": "Departure", "airline": "KTK", "airline_group": "*", "ftype": "*", "htype": "*",
         "actype": "*", "actype_group": "*", "routing": "*", "routing_group": "*", "trip": "*",
         "weekdays": "*", "basis": "flights", "factor": 0.7, "start": -60, "end": 0,
         "qual": "KTK", "fill_gap": 15, "min_len": 15, "color": "#7c3aed"},
        {"id": 2, "active": False, "desc": "SXS fixed counter INT (pooled)", "rt": "TRF",
         "phase": "Departure", "airline": "SXS", "airline_group": "*", "ftype": "I", "htype": "*",
         "actype": "*", "actype_group": "*", "routing": "*", "routing_group": "*", "trip": "*",
         "weekdays": "*", "basis": "pax", "factor": 1.0, "start": -150, "end": -30,
         "qual": "CIA", "fill_gap": 15, "min_len": 30, "color": "#1d4ed8"},
    ]
    return {"static": static, "single": single, "multi": multi}


def default_shift_model():
    return {
        "shift_types": [_st(c) for c in OPS_SHIFT_TYPES],
        "break_rules": [
            {"code": "BRK30", "desc": "30 min, 2 h after start, 1 h before end",
             "min_len": 360, "duration": 30, "after_start": 120, "before_end": 60, "paid": False},
            {"code": "BRK60", "desc": "60 min, 2 h after start, 1 h before end",
             "min_len": 540, "duration": 60, "after_start": 120, "before_end": 60, "paid": False},
        ],
        "shift_classes": [
            {"code": "Day", "auto": "05:00-11:59", "members": []},
            {"code": "Evening", "auto": "12:00-17:59", "members": []},
            {"code": "Night", "auto": "18:00-04:59", "members": []},
        ],
        "shift_rules": [],
        "penalties": {"fixed": 10,
                      "per_hour": [20, 20, 15, 15, 12, 8, 0, 0, 0, 0, 0, 0,
                                   0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 10, 15],
                      "parttime_fixed_pct": 0, "parttime_hour_pct": 0},
    }


def default_manpower():
    return {"basic_hours": 40, "free_days": 2, "sundays_off": 1, "weeks": 26,
            "buffer_pct": 0, "holidays": 0, "vacation": 18, "illness": 0, "training": 0}
