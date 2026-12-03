"""Tests for the Streamlit edition: full .mdb import, GroundStar group matching,
weekday-limited shift types, GroundStar imports, per-session engine, app smoke test.

Run:  python planner/tests/test_streamlit_edition.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.environ.setdefault("SIMPLEX_DATA", tempfile.mkdtemp())
SAMPLE = os.path.join(ROOT, "planner", "sample")
MDB = os.path.join(SAMPLE, "celebi_ayt_basedata.mdb")
INFORM = os.path.join(SAMPLE, "Inform_AYT_20260803_20260811.txt")

RESULTS = []


def test(fn):
    try:
        fn()
        RESULTS.append((fn.__name__, True, ""))
        print(f"PASS  {fn.__name__}")
    except Exception as e:
        RESULTS.append((fn.__name__, False, str(e)))
        print(f"FAIL  {fn.__name__}: {e}")
        traceback.print_exc()
    return fn


@test
def mdb_full_import():
    from planner import basedata
    bd = basedata.import_mdb(MDB)
    assert len(bd["raw"]) > 100, "all tables kept"
    assert bd["raw"]["Markets"]["rows"], "raw rows kept"
    htg = {g["code"]: g["members"] for g in bd["handling_type_groups"]}
    assert htg["NO_MILITARY"] == ["C", "S"]
    ffg = {g["code"]: g["members"] for g in bd["flight_function_groups"]}
    assert set(ffg["P_F_T"]) == {"P", "F", "T"}
    wdg = {g["code"]: g["members"] for g in bd["weekday_groups"]}
    assert set(wdg["WEEKEND"]) == {"6", "7"}
    fng = {g["code"]: g["members"] for g in bd["flightnumber_groups"]}
    assert "AYZ9112" in fng["AYZ ADRIYATIK"]
    assert bd["resource_types"][0].get("color", "").startswith("#")
    assert any(d["type"] == "START" for d in bd["depots"])
    assert len(bd["engage_rule_groups"]) == 72


@test
def match_groups_and_negations():
    from planner import basedata, flights
    bd = basedata.import_mdb(MDB)
    g = basedata.group_index(bd)
    f = {"airline": "AYZ", "number": "9112", "fno": "AYZ9112", "ftype": "I", "htype": "M", "service": "P",
         "actype": "320", "routing": "X", "wd": 6}
    assert flights.match(f, {"fn_group": "AYZ ADRIYATIK"}, g)
    assert not flights.match(f, {"fn_group": "B"}, g)
    assert not flights.match(f, {"htype": "NO_MILITARY"}, g)
    assert flights.match(dict(f, htype="S"), {"htype": "NO_MILITARY"}, g)
    assert flights.match(f, {"weekdays": "WEEKEND"}, g)
    assert not flights.match(dict(f, wd=2), {"weekdays": "WEEKEND"}, g)
    assert flights.match(f, {"service": "P_F_T"}, g)
    assert not flights.match(f, {"not_htype": "M"}, g)
    assert not flights.match(f, {"not_airline": "AYZ"}, g)
    g["fn_text"] = basedata.parse_fn_groups("THYA = TKJ")
    assert flights.match(dict(f, airline="TKJ", fno="TKJ2612"), {"fn_group": "THYA"}, g)


@test
def weekday_limited_shift_types():
    import solver as sx
    from planner import shiftplan
    stypes = shiftplan.shift_types({"shift_types": [
        {"code": "0600-1400", "start": "06:00", "end": "14:00", "days": "12345"},
        {"code": "1400-2200", "start": "14:00", "end": "22:00", "days": ""}]})
    days = shiftplan.shift_type_days(stypes)
    assert days[(72, 96)] == {0, 1, 2, 3, 4}
    p = sx.SolverParams()
    p.candidate_shift_types = [(t["s"], t["dur"]) for t in stypes]
    p.candidate_shift_days = days
    cs = sx.generate_candidate_shifts(p)
    early = {c.day for c in cs if c.start_interval == 72}
    late = {c.day for c in cs if c.start_interval == 168}
    assert early == {0, 1, 2, 3, 4} and late == set(range(7)), (early, late)


@test
def sessions_are_isolated_and_roundtrip():
    from planner.st_engine import Engine
    a, b = Engine(), Engine()
    a.upload("/api/basedata/import", [("x.mdb", open(MDB, "rb").read())])
    a.upload("/api/flights/import", [("Inform.txt", open(INFORM, "rb").read())])
    assert a.state()["n_flights"] > 0 and b.state()["n_flights"] == 0
    c = Engine()
    c.load_scenario_bytes("a.simplex", a.scenario_bytes())
    assert c.state()["n_flights"] == a.state()["n_flights"]
    assert len(c.get("/api/basedata_raw")["tables"]) > 100
    data, name, _ = a.download("/api/basedata_export")
    assert name.endswith(".xlsx") and len(data) > 10000


@test
def groundstar_rules_settings_and_plan_files():
    from planner.st_engine import Engine
    from planner import gsimport
    e = Engine()
    text = ("<Class Name=PBEngageRule/><Tab Name=OPS/>\n"
            "ruleActivation;ruleDescription;ResourceType;rulePhase;chainFlag;airline;begin;end;count;mandQual1;handlingType2Group;flightNumberGroup\n"
            "1;OPS dep;OPS;0;;PGT;-60;0;1;OPS;NO_MILITARY;\n"
            "1;AJet dep;OPS;0;;;-45;0;2;OPS;;THYA\n").encode("utf-16")
    e.upload("/api/basedata/import", [("x.mdb", open(MDB, "rb").read())])
    r = e.upload("/api/ext/gs_rules", [("engage.csv", text)])
    assert r["imported"] == 2, r
    rules = e.state()["rules"]["single"]
    dep = next(x for x in rules if x["desc"] == "OPS dep")
    assert dep["htype"] == "NO_MILITARY", dep          # kept as a base-data group name
    aj = next(x for x in rules if x["desc"] == "AJet dep")
    assert aj["fn_group"] == "THYA" and aj["count"] == 2
    st = gsimport.read_shift_types(b"0600-1400 1430-2359 0800-1600")
    assert {t["code"] for t in st} == {"0600-1400", "1430-0000", "0800-1600"}
    s, name, _ = e.download("/api/ext/settings")
    e2 = Engine()
    assert "rules" in e2.upload("/api/ext/settings", [(name, s)])["applied"]
    assert len(e2.state()["rules"]["single"]) == len(rules)


@test
def streamlit_app_loads():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [x.value for x in at.exception]
    assert any("Simplex Planner" in t.value for t in at.title)


if __name__ == "__main__":
    ok = sum(1 for _, p, _ in RESULTS if p)
    print(f"\n{ok}/{len(RESULTS)} passed")
    sys.exit(0 if ok == len(RESULTS) else 1)
