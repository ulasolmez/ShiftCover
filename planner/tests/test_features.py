"""Tests for the Plan Control feature set (flight editing, load data,
filters, comparisons, shift/task editing, reserve/extra/static shifts,
previous plan, undo, reports, historical database, batch mode).

Run:  python planner/tests/test_features.py
"""
import io
import json
import os
import sys
import tempfile
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
TMP = tempfile.mkdtemp()
os.environ["SIMPLEX_DATA"] = TMP

import numpy as np  # noqa: E402

from planner import (analysis, batch, flightops, history, planops, reports, scenario,  # noqa: E402
                     shiftplan, workload)
from planner.basedata import empty_basedata  # noqa: E402


def line(date, al, no, ad, t, actype="320", ftype="I", seats=180, link=None, routing="LHR"):
    c = [""] * 46
    c[0], c[1], c[2], c[4] = date, al, str(no), ad
    if link:
        c[5], c[6], c[8], c[9] = link[0], str(link[1]), link[2], link[3]
    c[10], c[11], c[12], c[14], c[17], c[18] = ftype, "S", "P", actype, routing, t
    c[23] = c[27] = str(seats)
    return ";".join(c)


def synthetic_text():
    rows = []
    for d in range(3, 10):                       # 03.08 (Mon) … 09.08 (Sun)
        date = f"202608{d:02d}"
        rows.append(line(date, "PGT", 100, "A", "0800", link=("PGT", 101, date, "D")))
        rows.append(line(date, "PGT", 101, "D", "0900", link=("PGT", 100, date, "A")))
        rows.append(line(date, "SXS", 200, "D", "1200", seats=80, ftype="D"))
        rows.append(line(date, "THY", 300, "A", "2330"))
    return "\n".join(rows)


def scn_with_flights():
    s = scenario.new_scenario("T")
    s["basedata"] = empty_basedata()
    scenario.load_flights(s, synthetic_text())
    return s

RESULTS = []


def test(fn):
    try:
        fn()
        RESULTS.append((fn.__name__, True, ""))
        print(f"PASS  {fn.__name__}")
    except Exception as e:  # noqa: BLE001
        RESULTS.append((fn.__name__, False, str(e)))
        print(f"FAIL  {fn.__name__}: {e}")
        traceback.print_exc()
    return fn


def base():
    s = scn_with_flights()
    s["rules"]["single"] = [{"id": 1, "active": True, "desc": "Ramp turn", "rt": "RAMP", "phase": "Departure",
                             "link": "*", "airline": "*", "airline_group": "*", "ftype": "*", "htype": "*",
                             "actype": "*", "actype_group": "*", "routing": "*", "routing_group": "*",
                             "trip": "*", "weekdays": "*", "start": -50, "end": -10, "count": 3,
                             "qual": "RAMP", "group": "", "priority": 0}]
    s["rules"]["static"], s["rules"]["multi"] = [], []
    out = workload.calculate(s, ["RAMP"], {})
    s["workloads"]["RAMP"] = {"tasks": out["RAMP"], "source": "rules"}
    return s


def a_plan(s, **kw):
    o = {"rt": "RAMP", "name": "P", "mode": "task", "time_limit": 10, "assign_time_limit": 5, **kw}
    p = shiftplan.create_plan(s, o, log=lambda m: None)
    s["plans"].append(p)
    return p


@test
def flight_crud_links_and_exclusion():
    s = scn_with_flights()
    n0 = len(s["flights"])
    f = flightops.new_flight(s, {"date": "2026-08-04", "time": "10:00", "airline": "KTK", "number": "7",
                                 "ad": "A", "actype": "738", "seats": 189})
    g = flightops.new_flight(s, {"date": "2026-08-04", "time": "11:10", "airline": "KTK", "number": "8",
                                 "ad": "D", "actype": "738", "seats": 189, "link_to": f["id"]})
    by = {x["id"]: x for x in s["flights"]}
    assert by[f["id"]]["partner"] == g["id"] and by[g["id"]]["gt"] == 70
    flightops.split(s, [f["id"]])
    assert not {x["id"]: x for x in s["flights"]}[f["id"]]["partner"]
    flightops.join(s, f["id"], g["id"])
    assert flightops.copy_flights(s, [f["id"], g["id"]], [1]) == 2
    copies = [x for x in s["flights"] if x["date"] == "2026-08-05" and x["airline"] == "KTK"]
    assert len(copies) == 2 and all(c["partner"] for c in copies), "copies keep their link"
    flightops.set_excluded(s, [f["id"]])
    assert len(flightops.planning_flights(s)) == len(s["flights"]) - 1
    assert flightops.delete_flights(s, [c["id"] for c in copies]) == 2
    assert len(s["flights"]) == n0 + 2
    # links survive save / load
    p = os.path.join(TMP, "links.simplex")
    scenario.save(s, p)
    s2 = scenario.load(p)
    assert {x["id"]: x for x in s2["flights"]}[g["id"]]["partner"] == f["id"]


@test
def swap_departures_and_default_ground_time():
    s = scn_with_flights()
    a1 = next(f for f in s["flights"] if f["fno"] == "PGT100" and f["day"] == 0)
    a2 = next(f for f in s["flights"] if f["fno"] == "PGT100" and f["day"] == 1)
    d1, d2 = a1["partner"], a2["partner"]
    try:
        flightops.swap_departures(s, a1["id"], a2["id"])
    except ValueError:
        pass                                 # Tuesday's departure after Monday's arrival is fine
    by = {f["id"]: f for f in s["flights"]}
    assert by[a1["id"]]["partner"] == d2 and by[a2["id"]]["partner"] == d1
    flightops.swap_departures(s, a1["id"], a2["id"])
    s["flight_rules"]["groundtime"] = [{"airline": "PGT", "gt": 45}]
    n = flightops.set_default_ground_time(s, [a1["id"]])
    by = {f["id"]: f for f in s["flights"]}
    assert n == 1 and by[a1["id"]]["gt"] == 45 and by[d1]["time"] == "08:45"
    flightops.apply_ground_times(s)
    thy = next(f for f in s["flights"] if f["airline"] == "THY")
    assert thy["def_gt"] == flightops.DEFAULT_GT


@test
def default_load_data_and_adjustments():
    s = scn_with_flights()
    for f in s["flights"]:
        f["pax"] = 0
    st = flightops.apply_defaults(s, [{"airline": "*", "lf": 50},
                                      {"airline": "PGT", "ad": "D", "lf": 90, "priority": 1}])
    pgt_d = next(f for f in s["flights"] if f["fno"] == "PGT101")
    sxs = next(f for f in s["flights"] if f["airline"] == "SXS")
    assert pgt_d["pax"] == 162 and sxs["pax"] == 40, (pgt_d["pax"], sxs["pax"])
    assert st["matched"] == len(s["flights"])
    flightops.apply_adjustments(s, [{"airline": "SXS", "pax_pct": 25, "delay": 15}])
    sxs = next(f for f in s["flights"] if f["airline"] == "SXS")
    assert sxs["pax"] == 50 and sxs["time"] == "12:15"
    flightops.restore_load_data(s)
    sxs = next(f for f in s["flights"] if f["airline"] == "SXS")
    assert sxs["pax"] == 0 and sxs["time"] == "12:00"


@test
def flight_filter_drives_workload():
    s = base()
    n_all = len(s["workloads"]["RAMP"]["tasks"])
    s["flight_filters"] = [{"name": "PGT only", "rows": [{"airline": "PGT"}]}]
    s["active_filter"] = "PGT only"
    out = workload.calculate(s, ["RAMP"], {})
    assert 0 < len(out["RAMP"]) < n_all
    assert all(t["label"].startswith("PGT") for t in out["RAMP"])


@test
def schedule_check_export_import_compare():
    s = scn_with_flights()
    dup = dict(s["flights"][0])
    s["flights"].append(dup)
    iss = flightops.check_schedule(s)
    assert any(i["kind"] == "duplicate" for i in iss)
    s["flights"].pop()
    txt = flightops.export_inform(s["flights"])
    back = flightops.flights_from_file(txt.encode(), "x.txt")
    assert len(back) == len(s["flights"])
    assert sum(1 for f in back if f["link"]) == sum(1 for f in s["flights"] if f.get("partner"))
    ref = [dict(f) for f in back]
    ref[0]["tmin"] += 10
    ref[0]["time"] = "08:10"
    ref = ref[1:] + ref[:1]
    ref.pop()                               # drop one flight from the reference
    res = flightops.compare_schedules(s["flights"], ref)
    sm = res["summary"]
    assert sm["only_current"] == 1 and sm["matched"] == len(s["flights"]) - 1, sm


@test
def reserve_extra_static_previous():
    s = base()
    p = a_plan(s)
    n0 = len(p["shifts"])
    n = planops.create_reserve_shifts(p, s, 20, time_limit=5)
    assert n > 0 and sum(1 for x in p["shifts"] if x.get("kind") == "reserve") == n
    planops.finish(p, s)
    # an empty extra shift on top of a covered plan is "extra"
    planops.new_shift(p, 2, 6 * 60, 480)
    e = planops.calculate_extra_shifts(p)
    assert e >= 1, e
    s["shift_model"]["static_shifts"] = [{"active": True, "desc": "Office", "rt": "RAMP", "start": "08:00",
                                          "end": "16:00", "weekdays": "12345", "count": 2}]
    r = planops.apply_static_shifts(p, s)
    assert r["created"] == 10 and all(x["locked"] for x in p["shifts"] if x.get("kind") == "static")
    prev = {"rt": "RAMP", "name": "last week", "shifts": [
        {"id": "x", "day": 6, "s": 6 * 1440 + 22 * 60, "e": 7 * 1440 + 6 * 60, "code": "2200-0600", "tasks": []}]}
    assert planops.load_previous(p, prev) == 1
    fs = next(x for x in p["shifts"] if x.get("kind") == "foreign")
    assert fs["s"] == -120 and fs["e"] == 360
    assert planops.unload_previous(p) == 1
    planops.finish(p, s)
    assert len(p["shifts"]) >= n0 + n + 10


@test
def static_shifts_and_reference_plan_in_optimiser():
    s = base()
    s["shift_model"]["static_shifts"] = [{"active": True, "desc": "Office", "rt": "RAMP", "start": "08:00",
                                          "end": "16:00", "weekdays": "*", "count": 1}]
    p = a_plan(s)
    st = [x for x in p["shifts"] if x.get("kind") == "static"]
    assert len(st) == 7 and all(x["locked"] for x in st)
    q = a_plan(s, reference_plan=p["id"], stability_hours=4, name="Q")
    same = sum(1 for x in q["shifts"] if any(y["day"] == x["day"] and y["code"] == x["code"] for y in p["shifts"]))
    assert same >= 0.8 * len(q["shifts"]), (same, len(q["shifts"]))


@test
def freeze_reassign_check_resolve_crew_tasks():
    s = base()
    p = a_plan(s)
    m = s["shift_model"]
    sh = next(x for x in p["shifts"] if x["tasks"])
    keep = list(sh["tasks"])
    planops.freeze_shifts(p, [sh["id"]])
    planops.reassign(p, m, exact=False)
    assert sh["tasks"] == keep, "frozen shift keeps its tasks"
    planops.freeze_shifts(p, [sh["id"]], False)
    tid = keep[0]
    planops.freeze_tasks(p, [tid])
    planops.reassign(p, m, exact=False)
    assert tid in sh["tasks"], "frozen task keeps its shift"
    # inconsistency: put a task into a shift it does not fit
    other = next(x for x in p["shifts"] if x["id"] != sh["id"] and x["day"] != sh["day"])
    other["tasks"].append(keep[-1])
    iss = planops.check(p, m)
    assert any(i["kind"] in ("outside", "double") for i in iss)
    assert planops.resolve(p, iss) >= 1
    # tasks: split / join / create / drop / delete
    t = next(x for x in p["tasks"] if x["id"] == tid)
    t["frozen"] = False
    mid = (t["s"] + t["e"]) // 2 % 1440
    b = planops.split_task(p, tid, f"{mid // 60:02d}:{mid % 60:02d}")
    assert b["s"] == t["e"]
    planops.join_tasks(p, [tid, b["id"]])
    assert not any(x["id"] == b["id"] for x in p["tasks"])
    nt = planops.create_task(p, {"day": 1, "start": "10:00", "end": "11:00", "qual": "RAMP"})
    assert nt["id"] in p["unassigned"]
    assert planops.drop_tasks(p, [tid]) == 1 and tid in p["unassigned"]
    planops.delete_tasks(p, [nt["id"]])
    # crew
    ids = [x["id"] for x in p["shifts"] if x["day"] == 0][:3]
    c = planops.combine_crew(p, ids)
    assert sum(1 for x in p["shifts"] if x.get("crew") == c) == 3
    planops.set_crew_lead(p, ids[1])
    assert [x["id"] for x in p["shifts"] if x.get("crew_lead")] == [ids[1]]
    # change multiple + copy + break
    planops.change_multiple(p, ids[:2], {"start": "05:00", "end": "13:00"}, m)
    assert all(x["code"] == "0500-1300" for x in p["shifts"] if x["id"] in ids[:2])
    planops.copy_shifts(p, ids[:1], [1, 2])
    planops.set_break(p, ids[0], "09:00", "09:30")
    planops.finish(p, s)


@test
def conversions_and_import_roster():
    s = base()
    p = a_plan(s)
    planops.to_curve_based(p)
    assert p["mode"] == "curve" and not p["tasks"]
    planops.to_task_based(p, s, time_limit=5)
    assert p["mode"] == "task" and p["tasks"]
    q = shiftplan.empty_plan(s, "RAMP", "imp")
    n = planops.import_roster(q, [{"Day": "Mo", "Start": "06:00", "End": "14:00", "Staff": "Ali"},
                                  {"Day": "2026-08-04", "Start": "22:00", "End": "06:00"}])
    assert n == 2 and q["shifts"][1]["e"] - q["shifts"][1]["s"] == 480 and q["shifts"][0]["staff"] == "Ali"
    c = planops.build_shift_class(s, p, "From plan")
    assert c["members"] and any(x["code"] == "From plan" for x in s["shift_model"]["shift_classes"])


@test
def reports_and_comparisons():
    s = base()
    p = a_plan(s)
    q = a_plan(s, name="Q", time_limit=5)
    s["shift_model"]["surcharges"] = [{"name": "Night", "from": "22:00", "to": "06:00", "pct": 25},
                                      {"name": "Sunday", "from": "00:00", "to": "00:00", "weekdays": "7", "pct": 50}]
    for key in ("s09", "s10", "s11"):
        rep = reports.shift_report(s, p, key)
        assert rep["rows"] is not None and rep["columns"]
    cost = reports.shift_report(s, p, "s09")
    assert cost["rows"][0][0] == "Paid hours"
    for key in ("w04", "w05"):
        assert reports.workload_report(s, "RAMP", key)["columns"]
    f08 = reports.flight_report(s, "f08")
    assert any("THY" in r[2] for r in f08["rows"]), "arrivals have no rule in this test"
    assert reports.flight_report(s, "f09")["columns"]
    tc = analysis.compare_tasks(p["tasks"], s["workloads"]["RAMP"]["tasks"])
    assert tc["rows"][-1][3] == 0
    sc = analysis.compare_shifts(p, q)
    assert sc["rows"][-2][0] == "Sum"


@test
def historical_database():
    s = base()
    a_plan(s)
    db = os.path.join(TMP, "hist.sqlite")
    ids = history.export(db, s)
    assert len(ids) == 1
    rows = history.listing(db)
    assert rows[0]["rt"] == "RAMP" and rows[0]["shifts"] > 0
    assert history.trend(db)["rows"]
    s["plans"].append(dict(s["plans"][0], id="dup"))
    try:
        history.export(db, s)
        raise AssertionError("two plans of one RT must be refused")
    except ValueError:
        pass
    assert history.delete(db, ids) == 1


@test
def batch_script_end_to_end():
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "flights.txt"), "w") as fh:
        fh.write(synthetic_text())
    s = base()
    s["plans"] = []
    s["workloads"] = {}
    s["flights"] = []
    scenario.save(s, os.path.join(d, "start.simplex"))
    script = """
    # weekly run
    SetLogFile run.log
    OpenScenario start.simplex
    LoadFlightScheduleFile flights.txt
    AutoJoinFlights min=20 max=300
    ApplyDefaultLoadData overwrite=no
    StartWorkloadPlanning RAMP
    StartShiftPlanning RAMP name="RAMP batch" time=10
    CreateReserveShifts 50
    FreezeShifts kind=reserve
    ExecuteReportForShiftPlan s01 csv=yes
    ExportShiftPlanToRoster
    ExportStaffingLevel
    WriteFlightScheduleFile
    ExportToHistoricalDatabase
    SaveScenarioAs result.simplex
    """
    r = batch.Runner(base_dir=d, scenario_dir=d, history_path=os.path.join(d, "h.sqlite"), log=lambda m: None)
    assert r.check(script) == []
    r.run_text(script)
    out = scenario.load(os.path.join(d, "result.simplex"))
    p = out["plans"][0]
    assert p["name"] == "RAMP batch" and any(x.get("kind") == "reserve" and x["locked"] for x in p["shifts"])
    assert len(r.outputs) >= 5 and os.path.exists(os.path.join(d, "run.log"))
    probs = batch.Runner().check("FreezeShifts\nFooBar")
    assert len(probs) >= 2, probs
    try:
        batch.Runner(scn=s).run_text("SystemCommand calc.exe")
        raise AssertionError("SystemCommand must be refused")
    except batch.BatchError:
        pass


@test
def server_routes_flights_plans_undo_batch():
    from planner import server
    c = server.app.test_client()
    with server.LOCK:
        server.STATE["scn"] = base()
    j = c.post("/api/plans/create", json={"rt": "RAMP", "name": "API", "time_limit": 8,
                                           "assign_time_limit": 4}).get_json()
    import time as _t
    for _ in range(300):
        st = c.get(f"/api/jobs/{j['job']}").get_json()
        if st["status"] != "running":
            break
        _t.sleep(0.2)
    assert st["status"] == "done", st
    pid = st["plan"]
    plan = c.get(f"/api/plans/{pid}").get_json()["plan"]
    n0 = len(plan["shifts"])
    r = c.post(f"/api/plans/{pid}/edit", json={"action": "reserve", "data": {"pct": 50}}).get_json()
    assert r["ok"] and len(r["plan"]["shifts"]) > n0 and r["plan"]["undo"] == 1
    r = c.post(f"/api/plans/{pid}/undo").get_json()
    assert len(r["plan"]["shifts"]) == n0 and r["plan"]["redo"] == 1
    r = c.post(f"/api/plans/{pid}/redo").get_json()
    assert len(r["plan"]["shifts"]) > n0
    assert c.get(f"/api/plans/{pid}/check").get_json()["ok"]
    fid = server.scn()["flights"][0]["id"]
    assert c.post("/api/flights/edit", json={"action": "exclude", "ids": [fid]}).get_json()["ok"]
    assert c.put("/api/flight_rules", json={"defaults": [{"airline": "*", "lf": 80}]}).get_json()["ok"]
    assert c.post("/api/flights/apply_rules", json={"kind": "defaults", "overwrite": True}).get_json()["stats"]["matched"]
    assert c.get("/api/flights/check").get_json()["ok"]
    assert c.post("/api/flights/reference/snapshot").get_json()["n"] > 0
    cmp_ = c.get("/api/flights/compare").get_json()
    assert cmp_["summary"]["matched"] > 0
    rep = c.get(f"/api/reports?kind=shift&key=s09&plan={pid}").get_json()
    assert rep["ok"], rep
    rep = c.get(f"/api/analysis/task_compare?cur=plan:{pid}&ref=RAMP").get_json()
    assert rep["ok"], rep
    cm = c.get("/api/batch/commands").get_json()
    assert len(cm["commands"]) > 50
    assert c.post("/api/batch/check", json={"text": "Foo"}).get_json()["problems"]
    assert c.get("/api/flights/export?fmt=csv").status_code == 200


@test
def workload_and_pattern_editing():
    from planner import editors, rosters
    s = base()
    wl = s["workloads"]["RAMP"]
    n0 = len(wl["tasks"])
    assert editors.edit_workload(wl, "RAMP", 2, "10:00", "12:00", 3) == 3
    at = editors.workload_at(wl, 2 * 1440 + 11 * 60)
    assert at["total"] >= 3
    assert editors.edit_workload(wl, "RAMP", 2, "10:00", "12:00", -1) == -1
    assert editors.restore_workload(wl) == 2 and len(wl["tasks"]) == n0
    cw = {"tasks": [], "curves": {"ALL": [2] * 2016}}
    editors.edit_workload(cw, "X", 0, "00:00", "01:00", 3)
    assert cw["curves"]["ALL"][0] == 5 and cw["curves"]["ALL"][12] == 2
    editors.restore_workload(cw)
    assert cw["curves"]["ALL"][0] == 2
    p = a_plan(s)
    r = rosters.build_roster(p, {"time_limit": 10}, log=lambda m: None)
    v0 = editors.roster_violations(r)
    a = next(i for i, ln in enumerate(r["lines"]) if ln["days"][0])
    b = next(i for i, ln in enumerate(r["lines"]) if not ln["days"][0])
    tot = sum(ln["days_on"] for ln in r["lines"])
    editors.roster_edit(r, "swap", {"a": a + 1, "b": b + 1, "day": 0})
    assert sum(ln["days_on"] for ln in r["lines"]) == tot and r["lines"][b]["days"][0]
    editors.roster_edit(r, "append_week", {})
    assert r["n_lines"] == len(r["lines"])
    editors.roster_edit(r, "delete_week", {"line": len(r["lines"])})
    editors.roster_edit(r, "freeze", {"line": 1})
    try:
        editors.roster_edit(r, "swap", {"a": 1, "b": 2, "day": 3})
        raise AssertionError("frozen week must not change")
    except ValueError:
        pass
    assert isinstance(v0, list)


if __name__ == "__main__":
    ok = sum(1 for _, p, _ in RESULTS if p)
    print(f"\n{ok}/{len(RESULTS)} passed")
    sys.exit(0 if ok == len(RESULTS) else 1)
