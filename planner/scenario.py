"""Scenario = everything one planning study needs, saved as one file.

A ``.simplex`` file is gzip-compressed JSON: base data, flights, task rules,
shift model, calculated workloads and shift plans.
"""
from __future__ import annotations

import copy
import datetime as dt
import gzip
import json
import os
from typing import Optional

from .basedata import empty_basedata
from .flights import parse_inform, prepare, week_start_for
from .seed import default_manpower, default_rules, default_shift_model

FORMAT_VERSION = 1


def _defaults_v2(scn: dict) -> dict:
    """Tables added in format 2 (Plan Control modules)."""
    from .curverules import default_curve_rules
    from .restrictions import default_tables
    from .presplit import default_params
    scn["rules"].setdefault("curve", default_curve_rules())
    for k, v in default_tables().items():
        scn["shift_model"].setdefault(k, v)
    scn["shift_model"].setdefault("fulltime_min_hours", 7.5)
    scn.setdefault("presplit", default_params())
    from .flightops import default_flight_rules
    scn.setdefault("flight_rules", default_flight_rules())
    scn.setdefault("active_filter", None)
    scn["shift_model"].setdefault("static_shifts", [])
    scn["shift_model"].setdefault("surcharges", [])
    scn["shift_model"].setdefault("cost_rate", 1.0)
    scn.setdefault("batch_scripts", {})
    scn.setdefault("import_columns", None)
    scn["basedata"].setdefault("mf", None)
    scn["basedata"].setdefault("network", None)
    return scn


def new_scenario(name: str = "Untitled") -> dict:
    return _defaults_v2({
        "format": FORMAT_VERSION,
        "name": name,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "station": "",
        "week_start": week_start_for([]),
        "basedata": empty_basedata(),
        "flights": [],
        "flight_source": "",
        "rules": default_rules(),
        "shift_model": default_shift_model(),
        "manpower": default_manpower(),
        "workloads": {},        # rt -> {"tasks": [...], "options": {...}, "created": iso, "source": "rules"|"curve"}
        "plans": [],            # shift plans
        "flight_filters": [],
        "log": [],
    })


def load_flights(scn: dict, text: str, source: str = "", week_start: Optional[str] = None):
    flights = parse_inform(text, scn.get("import_columns"))
    scn["week_start"] = week_start or week_start_for(flights)
    scn["flights"] = prepare(flights, scn["week_start"])
    scn["flight_source"] = source
    return scn


def set_week_start(scn: dict, week_start: str):
    scn["week_start"] = week_start
    prepare(scn["flights"], week_start)


def save(scn: dict, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(scn, fh, separators=(",", ":"), default=_json_default)
    os.replace(tmp, path)


def load(path: str) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        scn = json.load(fh)
    base = new_scenario()
    for k, v in base.items():          # forward-compatible defaults
        scn.setdefault(k, copy.deepcopy(v))
    _defaults_v2(scn)
    if scn.get("flights"):
        prepare(scn["flights"], scn["week_start"])
    return scn


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    raise TypeError(f"not JSON serialisable: {type(o)}")
