"""Base data: import from a GroundStar / INFORM base-data .mdb (Access) file.

Uses ``access_parser`` (pure Python), so it runs on Windows without the
Access ODBC driver.  Every table of the file is kept (``raw``) so it can be
browsed and exported; the tables the planner works with are resolved from
AutoId references to readable codes: airlines, A/C types, routings and their
groups, flight-number / weekday / handling-type / flight-type / flight-function
groups, resource types (speed, team size, colour, depots), qualifications and
their substitutes, locations, distances, markets, service times, queue
lengths, occupations, engage-rule groups and minimum ground times.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List


def _rows(db, name: str) -> List[dict]:
    """Table → list of row dicts (empty list if the table is missing)."""
    try:
        t = db.parse_table(name)
    except Exception:
        return []
    if not t:
        return []
    cols = list(t.keys())
    n = max(len(v) for v in t.values()) if t else 0
    out = []
    for i in range(n):
        out.append({c: (t[c][i] if i < len(t[c]) else None) for c in cols})
    return out


def _s(v) -> str:
    return "" if v is None else str(v).strip()


def _jsonable(v):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if v == v else None
    if isinstance(v, (bytes, bytearray)):
        return None
    if hasattr(v, "isoformat"):
        return v.isoformat()
    return str(v)


def _raw_tables(db) -> Dict[str, dict]:
    """Every user table of the .mdb as {name: {"columns": [...], "rows": [[...]]}}."""
    out = {}
    for name in sorted(db.catalog):
        if name.startswith("MSys") or name.startswith("~"):
            continue
        try:
            t = db.parse_table(name)
        except Exception:
            continue
        if not t:
            continue
        cols = [c for c in t.keys()]
        n = max((len(v) for v in t.values() if isinstance(v, list)), default=0)
        if n == 0:
            out[name] = {"columns": cols, "rows": []}
            continue
        rows = [[_jsonable(t[c][i]) if isinstance(t[c], list) and i < len(t[c]) else None for c in cols]
                for i in range(n)]
        out[name] = {"columns": cols, "rows": rows}
    return out


_DAY_ISO = {"MONDAY": 1, "TUESDAY": 2, "WEDNESDAY": 3, "THURSDAY": 4, "FRIDAY": 5, "SATURDAY": 6, "SUNDAY": 7}


def _hex_colors(db) -> Dict[Any, str]:
    out = {}
    for r in _rows(db, "Colors"):
        try:
            out[r.get("AutoId")] = "#%02x%02x%02x" % (int(r.get("Red") or 0), int(r.get("Green") or 0), int(r.get("Blue") or 0))
        except (TypeError, ValueError):
            pass
    return out


def _code_table(db, name: str, code_col="ABBREVIATION", name_col="Name"):
    by_id, items = {}, []
    for r in _rows(db, name):
        code = _s(r.get(code_col))
        if not code:
            continue
        by_id[r.get("AutoId", r.get("autoid"))] = code
        items.append({"code": code, "name": _s(r.get(name_col))})
    items.sort(key=lambda x: x["code"])
    return by_id, items


def _groups(db, group_table, rel_table, member_col, group_col, member_ids,
            code_col="ABBREVIATION"):
    gid, gitems = _code_table(db, group_table, code_col)
    members = defaultdict(list)
    for r in _rows(db, rel_table):
        g = gid.get(r.get(group_col))
        m = member_ids.get(r.get(member_col))
        if g and m:
            members[g].append(m)
    return [{"code": g["code"], "name": g["name"],
             "members": sorted(set(members.get(g["code"], [])))} for g in gitems]


def import_mdb(path: str) -> dict:
    from access_parser import AccessParser
    db = AccessParser(path)

    air_id, airlines = _code_table(db, "Airlines")
    ac_id, actypes = _code_table(db, "A/C Types")
    rt_id, routings = _code_table(db, "Routings")
    q_id, quals = _code_table(db, "Qualifications")
    ht_id, htypes = _code_table(db, "Handling Types")
    ft_id, ftypes = _code_table(db, "FlightTypes")

    resource_types = []
    colors = _hex_colors(db)
    for r in _rows(db, "Resource Types"):
        if _s(r.get("ABBREVIATION")):
            resource_types.append({"code": _s(r["ABBREVIATION"]),
                                   "name": _s(r.get("Name")),
                                   "speed": r.get("SPEED"),
                                   "team_size": r.get("TEAMSIZE"),
                                   "team_type": _s(r.get("Team Type")),
                                   "color": colors.get(r.get("Color_Ref"), "")})

    loc_id, locations = {}, []
    for r in _rows(db, "Stands"):
        code = _s(r.get("NAME"))
        if code:
            loc_id[r.get("AutoId")] = code
            locations.append({"code": code, "name": ""})
    locations.sort(key=lambda x: (len(x["code"]), x["code"]))

    sg_id, service_groups = _code_table(db, "Service Group")
    sc_id, service_classes = _code_table(db, "Service Class")

    version = _rows(db, "Version")
    tn = _rows(db, "Traffic Networks")
    ag_id, _ = _code_table(db, "Airline Groups")
    acg_id, _ = _code_table(db, "A/C Type Groups")
    rg_id, _ = _code_table(db, "Routing Groups")
    ids = {"airline": air_id, "airline_group": ag_id, "actype": ac_id, "actype_group": acg_id,
           "routing": rt_id, "routing_group": rg_id, "ftype": ft_id, "htype": ht_id,
           "rt": {r.get("AutoId"): _s(r.get("ABBREVIATION")) for r in _rows(db, "Resource Types")},
           "sc": sc_id, "sg": sg_id, "loc": loc_id}
    from .mfdemand import import_mf
    from .travel import import_network
    mf = import_mf(db, _rows, ids)
    network = import_network(db, _rows, loc_id)

    # flight numbers, weekdays, handling types, flight types, flight functions
    fn_id = {r.get("autoid", r.get("AutoId")): _s(r.get("FLIGHTNUMBER")) for r in _rows(db, "tb_flightnumbers")}
    fng = _groups(db, "Flightnumber Groups", "Relation_Flightnumber_FlightnumberGroup",
                  "Flightnumber", "FlightnumberGroup", fn_id)
    extra = _groups(db, "Flightnumber Groups", "rel_fn_fng", "Flightnumber", "FlightnumberGroup", fn_id)
    for g, e in zip(fng, extra):
        g["members"] = sorted(set(g["members"]) | set(e["members"]))
    wd_id = {r.get("AutoId"): str(_DAY_ISO.get(_s(r.get("NAME")).upper(), "")) for r in _rows(db, "Weekdays")}
    wd_id = {k: v for k, v in wd_id.items() if v}
    wdg = _groups(db, "Weekday Groups", "Relation_Weekday_WeekdayGroup", "Day of Week", "Day of Week Group", wd_id)
    htg = _groups(db, "Handling Type Groups", "Relation_HandlingType_HandlingTypeGroup",
                  "Handling Type", "Handling Type Group", ht_id)
    ftg = _groups(db, "FlightType Groups", "Relation_FlightType_FlightTypeGroup", "FlightType", "FlightTypeGroup", ft_id)
    ff_id, ffuncs = _code_table(db, "tb_FlightFunctions")
    ffg = _groups(db, "tb_FlightFunctionGroups", "tb_Rel_FlightFunction_FlightFunctionGroups",
                  "FlightFunction", "FlightFunctionGroup", ff_id)
    # qualifications: priority and substitutes
    qprio = {_s(r.get("ABBREVIATION")): r.get("Priority") for r in _rows(db, "Qualifications")}
    for q in quals:
        q["priority"] = qprio.get(q["code"])
    qsub = [{"qual": q_id.get(r.get("Qualification1"), ""), "substitute": q_id.get(r.get("Qualification2"), ""),
             "weight": r.get("Weight")} for r in _rows(db, "Relation_Qualification_Qualification")]
    qsub = [x for x in qsub if x["qual"] and x["substitute"]]
    # depots per resource type
    dtype = {r.get("autoid"): _s(r.get("id")) for r in _rows(db, "tb_depot_types")}
    depots = [{"rt": ids["rt"].get(r.get("Resource"), ""), "location": loc_id.get(r.get("Depot"), str(r.get("Depot") or "")),
               "type": dtype.get(r.get("depottype"), str(r.get("depottype") or ""))}
              for r in _rows(db, "Relation_Resource_Depot")]
    depots = [d for d in depots if d["rt"]]
    # engage-rule groups, flight modes, minimum ground times
    erg = [{"code": _s(r.get("group_name")), "name": _s(r.get("description"))}
           for r in _rows(db, "tb_engage_rule_groups") if _s(r.get("group_name"))]
    fm_id, fmodes = _code_table(db, "Flight Modes")
    mgt = []
    for r in _rows(db, "Minimum Ground Time"):
        mgt.append({"airline": air_id.get(r.get("Airline"), "*") or "*", "trip": _s(r.get("FLIGHTNUMBER")) or "*",
                    "arr_ftype": ft_id.get(r.get("ArrFlightType"), "*") or "*",
                    "dep_ftype": ft_id.get(r.get("DepFlightType"), "*") or "*",
                    "actype": ac_id.get(r.get("ACType"), "*") or "*", "flight_mode": fm_id.get(r.get("FlightMode"), "*") or "*",
                    "priority": r.get("Priority"), "ground_time": r.get("GroundTime")})
    stations = [{"code": _s(r.get("abbreviation")), "name": _s(r.get("description"))}
                for r in _rows(db, "ManagedStations") if _s(r.get("abbreviation"))]
    raw = _raw_tables(db)
    return {
        "source": path,
        "name": _s(version[0].get("NAME")) if version else "",
        "version": _s(version[0].get("Version")) if version else "",
        "traffic_network": _s(tn[0].get("ABBREVIATION")) if tn else "",
        "airlines": airlines,
        "airline_groups": _groups(db, "Airline Groups", "Relation_Airline_AirlineGroup",
                                  "Airline", "Airline Group", air_id),
        "actypes": actypes,
        "actype_groups": _groups(db, "A/C Type Groups", "Relation_ACType_ACTypeGroup",
                                 "ACType", "ACTypeGroup", ac_id),
        "routings": routings,
        "routing_groups": _groups(db, "Routing Groups", "Relation_Routing_RoutingGroup",
                                  "Routing", "RoutingGroup", rt_id),
        "handling_types": htypes,
        "flight_types": ftypes,
        "resource_types": resource_types,
        "qualifications": quals,
        "locations": locations,
        "location_groups": _groups(db, "Location_Groups", "Relation_Location_LocationGroup",
                                   "Location_Ref", "Location_Group_Ref", loc_id),
        "service_groups": service_groups,
        "service_classes": service_classes,
        "terminals": [{"code": _s(r.get("abbreviation")), "name": _s(r.get("name"))}
                      for r in _rows(db, "tb_terminals") if _s(r.get("abbreviation"))],
        "mf": mf,
        "network": network,
        "flightnumber_groups": fng,
        "weekday_groups": wdg,
        "handling_type_groups": htg,
        "flight_type_groups": ftg,
        "flight_functions": ffuncs,
        "flight_function_groups": ffg,
        "qualification_substitutes": qsub,
        "depots": depots,
        "engage_rule_groups": erg,
        "flight_modes": fmodes,
        "min_ground_times": mgt,
        "managed_stations": stations,
        "raw": raw,
    }


def empty_basedata() -> dict:
    return {"source": "", "name": "", "version": "", "traffic_network": "",
            "airlines": [], "airline_groups": [], "actypes": [], "actype_groups": [],
            "routings": [], "routing_groups": [], "handling_types": [], "flight_types": [],
            "resource_types": [], "qualifications": [], "locations": [],
            "location_groups": [], "service_groups": [], "service_classes": [],
            "terminals": [], "mf": None, "network": None,
            "flightnumber_groups": [], "weekday_groups": [], "handling_type_groups": [], "flight_type_groups": [],
            "flight_functions": [], "flight_function_groups": [], "qualification_substitutes": [], "depots": [],
            "engage_rule_groups": [], "flight_modes": [], "min_ground_times": [], "managed_stations": [], "raw": {}}


def group_index(bd: dict) -> Dict[str, Dict[str, set]]:
    """{'airline': {group: {codes}}, 'actype': ..., 'routing': ..., 'location': ...}"""
    out = {}
    for key, tbl in (("airline", "airline_groups"), ("actype", "actype_groups"),
                     ("routing", "routing_groups"), ("location", "location_groups"),
                     ("fn", "flightnumber_groups"), ("weekday", "weekday_groups"),
                     ("htype", "handling_type_groups"), ("ftype", "flight_type_groups"),
                     ("service", "flight_function_groups")):
        out[key] = {g["code"]: set(g.get("members") or []) for g in bd.get(tbl, []) or []}
    # extra flight-number groups typed in the planner (e.g. "THYA = TKJ")
    out["fn_text"] = parse_fn_groups(bd.get("fn_groups_text", DEFAULT_FN_TEXT))
    return out


DEFAULT_FN_TEXT = "THYA = TKJ"          # AJet: old THY group, airline code TKJ today


def parse_fn_groups(text: str) -> Dict[str, tuple]:
    """'NAME = TKJ, PGT1500-1599' → {NAME: ({airlines}, {(airline, lo, hi)})}."""
    import re
    out = {}
    for line in (text or "").splitlines():
        if "=" not in line:
            continue
        name, spec = line.split("=", 1)
        airlines, nums = set(), set()
        for part in re.split(r"[,\s]+", spec.strip().upper()):
            if not part:
                continue
            m = re.fullmatch(r"([A-Z][A-Z0-9]{1,2}?)(\d+)(?:-(\d+))?", part)
            if m:
                nums.add((m.group(1), int(m.group(2)), int(m.group(3) or m.group(2))))
            elif re.fullmatch(r"[A-Z0-9]{2,3}", part):
                airlines.add(part)
        out[name.strip().upper()] = (airlines, nums)
    return out


BASEDATA_TABLES = [
    ("airlines", "Airlines"), ("airline_groups", "Airline Groups"),
    ("actypes", "Aircraft Types"), ("actype_groups", "Aircraft Type Groups"),
    ("routings", "Routings"), ("routing_groups", "Routing Groups"),
    ("handling_types", "Handling Types"), ("flight_types", "Flight Types"),
    ("resource_types", "Resource Types"), ("qualifications", "Qualifications"),
    ("locations", "Locations"), ("location_groups", "Location Groups"),
    ("service_groups", "Service Groups"), ("service_classes", "Service Classes"),
    ("terminals", "Terminals"),
    ("flightnumber_groups", "Flight-Number Groups"), ("weekday_groups", "Weekday Groups"),
    ("handling_type_groups", "Handling Type Groups"), ("flight_type_groups", "Flight Type Groups"),
    ("flight_functions", "Flight Functions"), ("flight_function_groups", "Flight Function Groups"),
    ("qualification_substitutes", "Qualification Substitutes"), ("depots", "Depots"),
    ("engage_rule_groups", "Engage Rule Groups"), ("flight_modes", "Flight Modes"),
    ("min_ground_times", "Minimum Ground Times"), ("managed_stations", "Managed Stations"),
]
