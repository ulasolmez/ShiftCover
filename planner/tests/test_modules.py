"""Tests for the Plan Control modules (synthetic data).

Run:  python planner/tests/test_modules.py
"""
import os
import sys
import tempfile
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ.setdefault("SIMPLEX_DATA", tempfile.mkdtemp())

import numpy as np  # noqa: E402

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


W = 2016


@test
def peaks_and_valleys():
    from planner.curverules import detect_peaks, sensitivity_to_max_rel_error
    c = np.full(W, 5.0)
    c[100:130] = 20          # clear peak
    c[600:640] = 0           # clear valley
    peaks, valleys = detect_peaks(c, 5)
    assert any(a <= 110 < b for a, b in peaks), peaks
    assert any(a <= 620 < b for a, b in valleys), valleys
    assert sensitivity_to_max_rel_error(1) == 0.09 and sensitivity_to_max_rel_error(10) == 0.0


@test
def curve_rules_cut_smooth_bounds():
    from planner.curverules import apply_curve_rules
    c = np.full(W, 4.0)
    c[300:302] = 9            # 10-minute spike
    out = apply_curve_rules(c, [{"cut_peaks_min": 15}])
    assert out[300] == 4 and out.max() == 4
    out = apply_curve_rules(c, [{"smooth_min": 60, "smooth_op": "Maximum"}])
    assert (out[300:312] == 9).all() and out[299] == 4         # whole hour block raised
    out = apply_curve_rules(c, [{"max_demand": 3, "weekdays": "1", "start": "00:00", "end": "12:00"}])
    assert out[0] == 3 and out[200] == 4                        # only Monday morning capped
    out = apply_curve_rules(c, [{"adj_pct_round": 10}])
    assert out[0] == 5                                          # 4.4 → rounded up


@test
def restrictions_in_solver():
    import solver as S
    d = np.zeros(W, dtype=int)
    for day in range(7):
        b = day * 288
        d[b + 72: b + 108] = 3            # 06-09
        d[b + 132: b + 168] = 2           # 11-14
        d[b + 204: b + 240] = 4           # 17-20
    p = S.SolverParams(min_shift_hours=4, max_shift_hours=9, circular_week=True,
                       solver_time_limit_sec=15,
                       restrictions=[{"unit": "start_times", "max": 2, "days": list(range(7))},
                                     {"unit": "count", "window": (1000, 1100), "mode": "starts",
                                      "max": 0, "days": list(range(7))}])
    r = S.solve_multi([d], ["X"], p)
    p1 = r.combined_phase1
    assert p1.status in ("OPTIMAL", "FEASIBLE")
    sh = [(s.day, s.start_interval) for s, c in zip(p1.shifts, p1.counts) if c]
    for day in range(7):
        assert len({st for dd, st in sh if dd == day}) <= 2
    assert not any(1000 <= st * 5 < 1100 for _, st in sh)
    cov = np.asarray(p1.coverage)
    assert (cov >= d).all()


@test
def restriction_specs_from_tables():
    from planner.restrictions import build_specs
    from planner.seed import default_shift_model
    from planner.shiftplan import code_for
    m = default_shift_model()
    m["shift_restrictions"] = [{"active": True, "rt": "*", "codes": "*", "classes": "Day", "weekdays": "12",
                                "unit": "Shift Hours incl. paid Breaks", "mode": "Overlaps", "start": "06:00",
                                "end": "08:00", "max": 10, "max_avg_len": 9, "cost": 5}]
    m["headcount_rules"] = [{"active": True, "rt": "*", "contract": "Part time head count", "max_pct": 15}]
    sp = build_specs(m, "OPS", code_for)
    assert len(sp) == 2
    a, b = sp
    assert a["unit"] == "paid_minutes" and a["max"] == 600 and a["days"] == [0, 1]
    assert a["window"] == (360, 480) and a["mode"] == "overlaps" and a["max_avg_len"] == 540
    assert a["codes"] and all(len(c) == 9 for c in a["codes"])
    assert b["multi_days"] and b["max_pct"] == 15 and b["dur_range"][1] < 450


@test
def mf_profiles_and_queue():
    from planner.mfdemand import format_profiles, optimise_counters, parse_profiles
    p = parse_profiles("EUPROFIL;-120;-60;80%;-60;-30;10%;-30;-10;5%;-10;0;5%\n# comment\n")
    assert p["EUPROFIL"][0] == (-120, -60, 80.0) and len(p["EUPROFIL"]) == 4
    assert parse_profiles(format_profiles(p)) == p
    rng = np.random.default_rng(3)
    work = []
    for _ in range(150):
        t = int(rng.integers(0, W - 40))
        for k in range(12):
            work.append((t + k, 180 * 1.5 / 12, t + 14))
    lo, hi = np.zeros(W, int), np.full(W, 10 ** 4, int)
    c0, u0 = optimise_counters(work, 0, lo, hi)
    c2, u2 = optimise_counters(work, 20, lo, hi)
    assert u0 == 0 and u2 < 1e-6
    assert c2.max() <= c0.max()                   # waiting allowed → peak not higher
    hi[:] = 3
    c3, u3 = optimise_counters(work, 10, lo, hi)
    assert c3.max() <= 3 and u3 > 0              # capped: some work cannot be served


@test
def mf_market_matching():
    from planner.mfdemand import build_demands
    fl = [{"id": f"F{i}", "ad": "D", "airline": "THY" if i % 2 else "PGT", "number": str(i), "fno": f"X{i}",
           "ftype": "D", "htype": "S", "actype": "320", "routing": "IST", "t": 600 + i * 30, "tmin": 600 + i * 30,
           "wd": 1, "in_week": True, "pax": 150} for i in range(10)]
    mf = {"markets": [{"code": "ALL", "rt": "TRF", "sc": "GEN", "sg": "GEN", "phase": "Departure", "priority": 1, "profile": "P"},
                      {"code": "THY", "rt": "TRF", "sc": "THY", "sg": "THY", "phase": "Departure", "airline": "THY",
                       "priority": 9, "profile": "P"}],
          "service_times": [{"rt": "TRF", "sc": "GEN", "sg": "GEN", "service_time": 1.0, "ref_field": "Pax_T"},
                            {"rt": "TRF", "sc": "THY", "sg": "THY", "service_time": 2.0, "ref_field": "Pax_T"}],
          "profiles": {"P": [(-90, -30, 100.0)]}}
    dem = build_demands(fl, mf, {}, {"TRF"})
    assert dem[("TRF", "THY", "THY")]["flights"] == 5 and dem[("TRF", "GEN", "GEN")]["flights"] == 5
    w = sum(x[1] for x in dem[("TRF", "THY", "THY")]["work"])
    assert abs(w - 5 * 150 * 2.0) < 1e-6


@test
def presplit_long_tasks():
    from planner.presplit import presplit
    t = {"kind": "static", "rt": "X", "s": 360, "e": 360 + 720, "label": "desk"}
    out = presplit([t], {"static": {"min": 60, "pref": 240, "max": 300}, "avoid_peaks": False})
    assert len(out) == 3 and out[0]["s"] == 360 and out[-1]["e"] == 1080
    assert all(60 <= x["e"] - x["s"] <= 300 for x in out)
    assert all(out[i]["e"] == out[i + 1]["s"] for i in range(len(out) - 1))
    short = presplit([{**t, "e": 400}], {"static": {"min": 60, "max": 300, "prolong": True}})
    assert short[0]["e"] - short[0]["s"] == 60


@test
def demand_smoothing_lowers_peak():
    from planner.smoothing import smooth_tasks
    tasks = [{"kind": "multi", "rt": "X", "s": 600, "e": 660} for _ in range(6)]
    out = smooth_tasks(tasks, {"move_early": 60, "move_late": 60, "kinds": ["multi"], "time_limit": 10},
                       log=lambda m: None)
    load = np.zeros(W, int)
    for t in out:
        load[t["s"] // 5: t["e"] // 5] += 1
    assert load.max() <= 3, load.max()
    assert all(abs(t["s"] - 600) <= 60 for t in out)


@test
def travel_times_shortest_path():
    from planner.travel import TravelTimes
    net = {"points": ["A", "B", "C"], "edges": [["A", "B", 600], ["B", "C", 600], ["A", "C", 5000]],
           "stand_point": {"S1": "A", "S9": "C"}, "speed_kmh": {"X": 12}}
    tt = TravelTimes(net, "X")
    assert tt("S1", "S9") == 6            # 1200 m at 200 m/min via B
    assert tt("S1", "S1") == 0 and tt("S1", "ZZ") == 0


def _mini_plan(tasks, shifts):
    return {"rt": "X", "split_by_qual": False, "tasks": tasks, "shifts": shifts, "unassigned": [],
            "demand": {"ALL": [0] * W}}


@test
def assignment_qual_profile_and_travel():
    from planner.shiftplan import assign_tasks_exact
    from planner.seed import default_shift_model
    model = default_shift_model()
    model["break_rules"] = []
    tasks = [{"id": "a", "s": 480, "e": 540, "qual": "Q1", "loc": ""},
             {"id": "b", "s": 600, "e": 660, "qual": "Q2", "loc": ""}]
    sh = [{"id": "S1", "day": 0, "s": 420, "e": 900, "code": "0700-1500", "tasks": [], "brk": None,
           "break_rule": "*", "qual": "X", "occ": "ALL"}]
    p = _mini_plan(tasks, sh)
    assign_tasks_exact(p, model, 5, apply_breaks=False, max_q=1)
    assert len(p["unassigned"]) == 1                    # one shift, one qualification
    tasks = [{"id": "a", "s": 480, "e": 540, "qual": "Q", "loc": "S1"},
             {"id": "b", "s": 543, "e": 600, "qual": "Q", "loc": "S9"}]
    p = _mini_plan(tasks, [dict(sh[0], tasks=[])])
    assign_tasks_exact(p, model, 5, apply_breaks=False, travel=lambda a, b: 6 if a != b else 0)
    assert len(p["unassigned"]) == 1                    # 3 min gap < 6 min travel


@test
def auto_join_rotations():
    from planner.flights import auto_join
    fl = [{"id": "A1", "ad": "A", "t": 600, "airline": "PGT", "actype": "320"},
          {"id": "A2", "ad": "A", "t": 620, "airline": "PGT", "actype": "320"},
          {"id": "D1", "ad": "D", "t": 700, "airline": "PGT", "actype": "320"},
          {"id": "D2", "ad": "D", "t": 1500, "airline": "PGT", "actype": "320"},
          {"id": "D3", "ad": "D", "t": 680, "airline": "THY", "actype": "320"}]
    n = auto_join(fl, 25, 300)
    assert n == 1
    assert {f["id"] for f in fl if f.get("partner")} in ({"A1", "D1"}, {"A2", "D1"})


@test
def cyclic_roster_rules():
    from planner.rosters import build_roster
    shifts = []
    for d in range(7):
        for st, du in ((360, 480), (840, 480), (1320, 480)):
            for _ in range(2):
                shifts.append({"day": d, "s": d * 1440 + st, "e": d * 1440 + st + du,
                               "code": f"{st // 60:02d}00", "brk": {"s": 0, "e": 30, "paid": False}})
    r = build_roster({"shifts": shifts}, {"time_limit": 20, "days_on": 5, "min_rest_h": 11},
                     log=lambda m: None)
    used = {}
    for ln in r["lines"]:
        for d, c in enumerate(ln["days"]):
            if c:
                used[(d, c["code"])] = used.get((d, c["code"]), 0) + 1
    assert all(v == 2 for v in used.values()) and len(used) == 21
    seq = [c for ln in r["lines"] for c in ln["days"]]
    for i, c in enumerate(seq):                         # rest across line borders too
        n = seq[(i + 1) % len(seq)]
        if c and n:
            assert 1440 + n["start"] - (c["start"] + c["dur"]) >= 11 * 60
    assert all(ln["days_on"] <= 5 for ln in r["lines"])


@test
def wfp_exports():
    from planner.exports import wfp_modified_roster_csv, wfp_staffing_level_csv
    plan = {"rt": "OPS", "shifts": [{"s": 480, "e": 960, "code": "0800-1600", "qual": "OPS"},
                                    {"s": 480, "e": 960, "code": "0800-1600", "qual": "OPS"},
                                    {"s": 1440 + 480, "e": 1440 + 960, "code": "0800-1600", "qual": "OPS"}]}
    b = wfp_staffing_level_csv(plan, "2026-08-03").decode("utf-8-sig").splitlines()
    assert b[0] == "Resource Type,Shift Code,Planned Function,Shift Start DT,Number of Shifts"
    assert b[1] == "OPS,0800-1600,OPS,20260803,2" and b[2].endswith("20260804,1")
    roster = {"lines": [{"days": [{"code": "0800-1600", "start": 480, "dur": 480}] + [None] * 6}]}
    m = wfp_modified_roster_csv(plan, roster, "2026-08-03").decode("utf-8-sig").splitlines()
    assert m[0].startswith("<HEADER>") and 'ID="Modified Roster"' in m[0]
    assert m[1] == "OPS,L001,20260803,1,0800-1600,20260803,0800,20260803,1600,OPS"


if __name__ == "__main__":
    bad = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} passed")
    sys.exit(1 if bad else 0)
