"""Simplex Planner tests (synthetic data; optional checks on planner/sample).

Run:  python planner/tests/test_planner.py
"""
import io
import os
import sys
import tempfile
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ.setdefault("SIMPLEX_DATA", tempfile.mkdtemp())

import numpy as np  # noqa: E402

from planner import exports, flights, reports, scenario, shiftplan, workload  # noqa: E402
from planner.basedata import empty_basedata  # noqa: E402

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
    s["basedata"]["airline_groups"] = [{"code": "TURKISH", "name": "", "members": ["PGT", "SXS", "THY"]}]
    scenario.load_flights(s, synthetic_text())
    return s


def rule(**kw):
    base = {"id": 1, "active": True, "desc": "r", "rt": "X", "phase": "Departure", "link": "*", "airline": "*",
            "airline_group": "*", "ftype": "*", "htype": "*", "actype": "*", "actype_group": "*", "routing": "*",
            "routing_group": "*", "trip": "*", "weekdays": "*", "min_gt": "", "max_gt": "", "min_pax": "",
            "max_pax": "", "start": -60, "end": 0, "count": 1, "setup": 0, "cleanup": 0, "qual": "X",
            "color": "", "group": "", "priority": 10, "location": ""}
    base.update(kw)
    return base


# ── flights ─────────────────────────────────────────────────────────────────
@test
def test_parse_and_rotations():
    s = scn_with_flights()
    assert s["week_start"] == "2026-08-03"
    f = {x["id"]: x for x in s["flights"]}
    a = f["PGT100_2026-08-03_A"]
    assert a["partner"] == "PGT101_2026-08-03_D" and a["gt"] == 60
    assert a["t"] == 8 * 60 and a["wd"] == 1
    assert f["THY300_2026-08-09_A"]["t"] == 6 * 1440 + 23 * 60 + 30
    rots = flights.rotations(s["flights"])
    assert sum(1 for r in rots if r["gt"] == 60) == 7
    n = flights.assign_lanes(rots)
    assert n >= 1 and all("lane" in r for r in rots)


@test
def test_group_matching():
    s = scn_with_flights()
    from planner.basedata import group_index
    g = group_index(s["basedata"])
    f = s["flights"][0]
    assert flights.match(f, {"airline_group": "TURKISH"}, g)
    assert not flights.match(f, {"airline_group": "OTHER"}, g)
    assert flights.match(f, {"airline": "PGT,SXS"}, g)
    assert not flights.match(f, {"weekdays": "7"}, g)


# ── task rules ──────────────────────────────────────────────────────────────
@test
def test_single_rule_phases_and_links():
    s = scn_with_flights()
    s["rules"] = {"static": [], "multi": [], "single": [
        rule(id=1, phase="Groundtime", link="Yes", start=-30, end=15),
        rule(id=2, phase="Departure", link="No", start=-60, end=15),
        rule(id=3, phase="Arrival", link="No", start=-30, end=45),
    ]}
    t = workload.calculate(s, ["X"])["X"]
    by = {}
    for x in t:
        by.setdefault(x["rule"], []).append(x)
    assert len(by[1]) == 7 and all(x["e"] - x["s"] == 105 for x in by[1])   # 07:30-09:15
    assert len(by[2]) == 7 and len(by[3]) == 7
    # Sunday 23:30 arrival task runs to 00:15 → wraps (circular week) as a task end > week
    sun = [x for x in by[3] if x["s"] >= 6 * 1440]
    assert sun and sun[0]["e"] == 6 * 1440 + 23 * 60 + 30 + 45


@test
def test_pax_bands_and_priority_groups():
    s = scn_with_flights()
    s["rules"] = {"static": [], "multi": [], "single": [
        rule(id=1, min_pax=1, max_pax=100, count=1, group="CI", priority=10),
        rule(id=2, min_pax=101, max_pax="", count=3, group="CI", priority=10),
        rule(id=3, airline="SXS", count=5, group="CI", priority=20),    # overrides for SXS
    ]}
    t = workload.calculate(s, ["X"])["X"]
    per_rule = {}
    for x in t:
        per_rule[x["rule"]] = per_rule.get(x["rule"], 0) + 1
    assert per_rule.get(2) == 7 * 3            # PGT101 180 pax → band 2
    assert per_rule.get(1) is None             # SXS (80 pax) is overridden by rule 3
    assert per_rule.get(3) == 7 * 5


@test
def test_ground_time_limits():
    s = scn_with_flights()
    s["rules"] = {"static": [], "multi": [], "single": [
        rule(id=1, phase="Groundtime", link="Yes", max_gt=60, start=0, end=0),
        rule(id=2, phase="Groundtime", link="Yes", min_gt=61, start=0, end=0),
    ]}
    t = workload.calculate(s, ["X"])["X"]
    assert {x["rule"] for x in t} == {1}


@test
def test_static_rule_crosses_midnight():
    t = workload.static_tasks([{"id": 1, "active": True, "rt": "X", "start": "23:59", "end": "02:00",
                                "count": 2, "weekdays": "*", "qual": "X"}])
    assert len(t) == 14 and all(x["e"] - x["s"] == 121 for x in t)


@test
def test_multi_flight_pooling():
    s = scn_with_flights()
    s["rules"] = {"static": [], "single": [], "multi": [
        {"id": 1, "active": True, "rt": "X", "phase": "Departure", "airline": "*", "basis": "flights",
         "factor": 0.7, "start": -60, "end": 0, "qual": "X", "fill_gap": 0, "min_len": 0}]}
    t = workload.calculate(s, ["X"])["X"]
    c = workload.curve(t)
    # PGT101 09:00 and SXS200 12:00 never overlap → ceil(0.7) = 1 person each hour
    assert c.max() == 1 and abs(c.sum() / 12 - 14) < 0.01


@test
def test_curve_circular_wrap():
    t = [{"s": 7 * 1440 - 30, "e": 7 * 1440 + 30}]
    c = workload.curve(t)
    assert c[-1] == 1 and c[0] == 1 and c.sum() == 12


# ── planning ────────────────────────────────────────────────────────────────
def plan_scn():
    s = scn_with_flights()
    s["rules"] = {"static": [], "multi": [], "single": [
        rule(id=1, rt="OPS", phase="Groundtime", link="Yes", start=-30, end=15, count=2, qual="OPS"),
        rule(id=2, rt="OPS", phase="Departure", link="No", start=-90, end=0, count=3, qual="OPS"),
        rule(id=3, rt="OPS", phase="Arrival", link="No", start=0, end=60, count=1, qual="OPS")]}
    s["workloads"]["OPS"] = {"tasks": workload.calculate(s, ["OPS"])["OPS"]}
    for st in s["shift_model"]["shift_types"]:
        st["break_rule"] = "AUTO"
    return s


@test
def test_task_based_plan_assigns_everything():
    s = plan_scn()
    p = shiftplan.create_plan(s, {"rt": "OPS", "mode": "task", "time_limit": 15, "assign_time_limit": 10},
                              log=lambda m: None)
    k = p["kpi"]
    assert k["unassigned"] == 0, k
    assert k["under_pct"] <= 1.0, k
    tasks = {t["id"]: t for t in p["tasks"]}
    for sh in p["shifts"]:                       # no overlaps, inside shift, outside break
        iv = []
        for tid in sh["tasks"]:
            a, b = shiftplan._fit_in(sh, tasks[tid])
            assert a is not None
            iv.append((a, b))
        if sh.get("brk"):
            iv.append((sh["brk"]["s"], sh["brk"]["e"]))
        iv.sort()
        assert all(iv[i][1] <= iv[i + 1][0] for i in range(len(iv) - 1)), sh["code"]
        if sh.get("brk"):
            assert sh["s"] + 120 <= sh["brk"]["s"] and sh["brk"]["e"] <= sh["e"] - 60


@test
def test_curve_plan_covers_curve():
    s = plan_scn()
    p = shiftplan.create_plan(s, {"rt": "OPS", "mode": "curve", "time_limit": 15, "apply_breaks": False},
                              log=lambda m: None)
    assert p["kpi"]["under_pct"] == 0.0


@test
def test_hall_deficits_detects_shared_window():
    # two overlapping tasks, one shift able to cover both windows → short by 1
    tasks = [{"s": 600, "e": 720}, {"s": 660, "e": 780}]
    shifts = [{"s": 540, "e": 800}]
    cuts = shiftplan.hall_deficits(tasks, shifts)
    assert cuts and cuts[0][2] == 2


@test
def test_manual_plan_edits():
    s = plan_scn()
    p = shiftplan.empty_plan(s, "OPS", "manual")
    assert p["kpi"]["unassigned"] == len(p["tasks"])
    shiftplan.edit_plan(p, s, "add_shifts", {"start": "06:00", "end": "14:00", "days": [0, 1], "count": 2})
    assert len(p["shifts"]) == 4
    shiftplan.edit_plan(p, s, "fill", {})
    before = p["kpi"]["unassigned"]
    sid = p["shifts"][0]["id"]
    shiftplan.edit_plan(p, s, "update_shift", {"id": sid, "start": "05:00", "end": "15:00", "locked": True})
    sh = next(x for x in p["shifts"] if x["id"] == sid)
    assert sh["code"] == "0500-1500" and sh["locked"]
    shiftplan.edit_plan(p, s, "delete_shifts", {"ids": [sid]})
    assert len(p["shifts"]) == 3 and p["kpi"]["unassigned"] >= before - 10


# ── reports / exports ───────────────────────────────────────────────────────
@test
def test_manpower_formulas_match_groundstar():
    # GroundStar example: 0830-1730 shifts 16,21,20,17,23,25,20 of 9 h → 37.845
    r = reports.manpower_calc([16, 21, 20, 17, 23, 25, 20], [144, 189, 180, 153, 207, 225, 180],
                              {"basic_hours": 40, "free_days": 2, "sundays_off": 1, "weeks": 26,
                               "buffer_pct": 0, "vacation": 18})
    assert abs(r["PS"] - 37.8451025) < 1e-6 and abs(r["PDASH"] - 29.5845998) < 1e-6


@test
def test_exports_and_curve_roundtrip():
    import datetime as dt
    import groundstar_import as gi
    from openpyxl import load_workbook
    s = plan_scn()
    b = exports.workload_curve_xlsx(s, "OPS")
    wf = gi.read_workload_file(type("F", (), {"name": "w.xlsx", "getvalue": lambda self: b, "read": lambda self: b})())
    std = [c for c in wf.curves if c.role == "Standard"][0]
    assert np.array_equal(gi.curve_week(std, dt.datetime(2026, 8, 3)), workload.curve(s["workloads"]["OPS"]["tasks"]))
    p = shiftplan.empty_plan(s, "OPS", "m")
    shiftplan.edit_plan(p, s, "add_shifts", {"start": "08:30", "end": "17:30", "days": list(range(7)), "count": 3})
    wb = load_workbook(io.BytesIO(exports.manpower_xlsx(s, p)))
    assert wb.sheetnames[0] == "Results" and "PS" in wb.defined_names
    assert wb["Results"]["E39"].value.startswith("=MAX((P),(PDASH))")
    for b2 in (exports.shift_curve_xlsx(s, p), exports.plan_xlsx(s, p)):
        assert len(b2) > 1000
    reps = [reports.shift_report(s, p, k) for k, _ in reports.shift_reports()]
    reps += [reports.flight_report(s, k) for k, _ in reports.flight_reports()]
    reps += [reports.workload_report(s, "OPS", k) for k, _ in reports.workload_reports()]
    assert len(exports.report_xlsx(reps)) > 1000


@test
def test_scenario_save_load():
    s = plan_scn()
    path = os.path.join(tempfile.mkdtemp(), "t.simplex")
    scenario.save(s, path)
    s2 = scenario.load(path)
    assert len(s2["flights"]) == len(s["flights"]) and s2["flights"][0]["t"] == s["flights"][0]["t"]


# ── server API ──────────────────────────────────────────────────────────────
@test
def test_server_api_flow():
    import time
    from planner import server
    c = server.app.test_client()
    assert c.post("/api/scenario/new", json={"name": "api"}).json["ok"]
    r = c.post("/api/flights/import", data={"file": (io.BytesIO(synthetic_text().encode()), "f.txt")},
               content_type="multipart/form-data").json
    assert r["ok"] and r["state"]["n_flights"] == 28
    assert c.put("/api/rules/single", json={"rows": plan_scn()["rules"]["single"]}).json["ok"]
    r = c.post("/api/workload/calc", json={"rts": ["OPS"]}).json
    assert r["ok"] and r["counts"]["OPS"] > 0
    assert c.get("/api/workload/OPS").json["ok"]
    j = c.post("/api/plans/create", json={"rt": "OPS", "mode": "task", "time_limit": 10,
                                          "assign_time_limit": 6, "name": "api plan"}).json["job"]
    for _ in range(240):
        st = c.get(f"/api/jobs/{j}").json
        if st["status"] != "running":
            break
        time.sleep(0.5)
    assert st["status"] == "done", st
    pid = st["plan"]
    plan = c.get(f"/api/plans/{pid}").json["plan"]
    assert plan["kpi"]["shifts"] > 0 and "coverage" in plan["curves"]
    assert c.post(f"/api/plans/{pid}/edit", json={"action": "lock_all", "data": {}}).json["ok"]
    for kind in ("plan", "curve", "manpower", "reports"):
        assert c.get(f"/api/plans/{pid}/export/{kind}").status_code == 200
    assert c.get("/api/reports?kind=shift&key=s07&plan=" + pid).json["ok"]
    assert c.get("/api/compare").json["rows"]
    assert c.post("/api/scenario/save", json={"file": "api_test"}).json["ok"]


# ── optional: real sample data ──────────────────────────────────────────────
@test
def test_sample_ops_matches_groundstar_export():
    sample = os.path.join(ROOT, "planner", "sample")
    fl = os.path.join(sample, "Inform_AYT_20260803_20260811.txt")
    ex = os.path.join(sample, "workload_OPS_example.xlsx")
    if not (os.path.exists(fl) and os.path.exists(ex)):
        print("      (sample files not present — skipped)")
        return
    import warnings
    import openpyxl
    warnings.filterwarnings("ignore")
    s = scenario.new_scenario("AYT")
    scenario.load_flights(s, open(fl, encoding="latin-1").read())
    hours = workload.curve(workload.calculate(s, ["OPS"])["OPS"]).sum() / 12
    ws = openpyxl.load_workbook(ex, data_only=True)["Curve Data"]
    gs = sum(r[5] for r in ws.iter_rows(min_row=29, max_row=29 + 2015, values_only=True)) / 12
    assert abs(hours - gs) / gs < 0.03, (hours, gs)


if __name__ == "__main__":
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\nTOTAL: {len(RESULTS)} tests | PASSED: {n_ok} | FAILED: {len(RESULTS) - n_ok}")
    sys.exit(0 if n_ok == len(RESULTS) else 1)
